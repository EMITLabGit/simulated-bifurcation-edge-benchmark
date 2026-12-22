// Tabu search for MIMO detection (small dense Ising, N = 32 or 64 spins), warp per problem.
// Start: MMSE-quantized spins. Move: flip the spin with the largest energy decrease g_i = -2 s_i f_i,
// f = J s + h, among non-tabu spins (aspiration: allowed if E - g < best). f updated in O(N) per move.
// G problems share J (block fading over a PRB): one block per group, J in shared memory.
// Modes:  cpuref P out.bin M          single-core CPU reference (+time), writes spins
//         cpu6   P M [threads]        OpenMP throughput, pinned threads
//         verify P out.bin M          GPU vs CPU spins, writes GPU spins
//         throughput P [csv]          whole batch (one 5G slot) at M = N/2, N, 2N, several block sizes
//         latency P [csv]             one problem, M = 0..4N
// Build: nvcc -O3 -arch=sm_87 -fmad=false -Xcompiler -fopenmp,-ffp-contract=off -o tabu_mimo tabu_mimo.cu
// (no FMA contraction on either side, so CPU reference and GPU match bit for bit; explicit fmaf stays fused)
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <cmath>
#include <vector>
#include <algorithm>
#include <chrono>
#include <string>
#include <omp.h>
#include <sched.h>
#ifndef CPU_ONLY
#include <cuda_runtime.h>
#else
#define __host__
#define __device__
#define __forceinline__ inline
#endif
#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { fprintf(stderr, "CUDA %s at %d\n", cudaGetErrorString(e_), __LINE__); exit(1); } } while (0)

struct Prob { int B, N, G, n; std::vector<float> J, h; std::vector<int8_t> s0; };
static Prob load(const char* path) {
  FILE* f = fopen(path, "rb"); if (!f) { perror(path); exit(1); }
  int32_t hd[5]; if (fread(hd, 4, 5, f) != 5 || hd[0] != 0x54424D31) { fprintf(stderr, "bad header\n"); exit(1); }
  Prob p; p.B = hd[1]; p.N = hd[2]; p.G = hd[3]; p.n = hd[4];
  size_t nJ = (size_t)(p.B / p.G) * p.N * p.N, nv = (size_t)p.B * p.N;
  p.J.resize(nJ); p.h.resize(nv); p.s0.resize(nv);
  if (fread(p.J.data(), 4, nJ, f) != nJ || fread(p.h.data(), 4, nv, f) != nv || fread(p.s0.data(), 1, nv, f) != nv) { fprintf(stderr, "short\n"); exit(1); }
  fclose(f); return p;
}
// deterministic tenure jitter in [0,3): same on CPU and GPU
__host__ __device__ __forceinline__ int jit(int pid, int m) { unsigned x = (unsigned)pid * 2654435761u ^ (unsigned)m * 40503u; x ^= x >> 13; x *= 0x5bd1e995u; x ^= x >> 15; return (int)(x % 3u); }
__host__ __device__ __forceinline__ unsigned f2u(float g) {
#ifdef __CUDA_ARCH__
  return __float_as_uint(g);
#else
  unsigned u; memcpy(&u, &g, 4); return u;
#endif
}
__host__ __device__ __forceinline__ unsigned ford(float g) { unsigned u = f2u(g); return (u & 0x80000000u) ? ~u : (u | 0x80000000u); }

// ------------------------------------------------------------------ CPU reference (same arithmetic order)
static void tabu_cpu_one(const float* J, const float* h, const int8_t* s0, int8_t* out, int N, int n, int M, int ten, int pid) {
  float s[64], f[64]; int until[64];
  for (int i = 0; i < N; i++) { s[i] = s0[i]; until[i] = 0; }
  for (int i = 0; i < N; i++) { float a = h[i]; for (int j = 0; j < N; j++) a = fmaf(J[i * N + j], s[j], a); f[i] = a; }
  float E = 0.f; for (int i = 0; i < N; i++) E -= s[i] * (0.5f * (f[i] - h[i]) + h[i]);
  float best = E; int8_t bs[64]; for (int i = 0; i < N; i++) bs[i] = (int8_t)s[i];
  for (int m = 0; m < M; m++) {
    unsigned long long K = 0;
    for (int i = 0; i < n; i++) {
      float g = -2.f * s[i] * f[i];
      bool ok = until[i] <= m || (E - g) < best;
      unsigned long long key = ok ? (((unsigned long long)ford(g) << 32) | (unsigned)(63 - i)) : 0ull;
      K = key > K ? key : K;
    }
    int bi = 63 - (int)(K & 0xffffffffu); float g = -2.f * s[bi] * f[bi];
    float c = -2.f * s[bi];
    for (int j = 0; j < N; j++) f[j] = fmaf(c, J[bi * N + j], f[j]);
    s[bi] = -s[bi]; E -= g; until[bi] = m + ten + jit(pid, m);
    if (E < best) { best = E; for (int i = 0; i < N; i++) bs[i] = (int8_t)s[i]; }
  }
  memcpy(out, bs, N);
}
static void tabu_cpu(const Prob& p, std::vector<int8_t>& out, int M, int lo, int hi) {
  int ten = std::max(2, p.n / 8);
  for (int b = lo; b < hi; b++)
    tabu_cpu_one(&p.J[(size_t)(b / p.G) * p.N * p.N], &p.h[(size_t)b * p.N], &p.s0[(size_t)b * p.N], &out[(size_t)b * p.N], p.N, p.n, M, ten, b);
}

#ifndef CPU_ONLY
// ------------------------------------------------------------------ GPU: warp per problem, block per group
template <int N>
__global__ void tabu_warp(const float* __restrict__ J, const float* __restrict__ h, const int8_t* __restrict__ s0,
                          int8_t* __restrict__ out, int B, int G, int n, int M, int ten) {
  constexpr int R = N / 32;                       // spins per lane
  extern __shared__ float Js[];                   // N*N
  const int grp = blockIdx.x, lane = threadIdx.x & 31, w = threadIdx.x >> 5, nw = blockDim.x >> 5;
  for (int t = threadIdx.x; t < N * N; t += blockDim.x) Js[t] = J[(size_t)grp * N * N + t];
  __syncthreads();
  for (int loc = w; loc < G; loc += nw) {
    const int pid = grp * G + loc; if (pid >= B) break;
    float s[R], f[R], hv[R]; int until[R];
#pragma unroll
    for (int r = 0; r < R; r++) { int i = lane + 32 * r; s[r] = s0[(size_t)pid * N + i]; hv[r] = h[(size_t)pid * N + i]; until[r] = 0; }
    // f_i = h_i + sum_j J_ij s_j, sequential j order like the CPU
    float a[R];
#pragma unroll
    for (int r = 0; r < R; r++) a[r] = hv[r];
#pragma unroll
    for (int r2 = 0; r2 < R; r2++)
      for (int jj = 0; jj < 32; jj++) {
        float sj = __shfl_sync(0xffffffffu, s[r2], jj); int j = 32 * r2 + jj;
#pragma unroll
        for (int r = 0; r < R; r++) a[r] = fmaf(Js[(lane + 32 * r) * N + j], sj, a[r]);
      }
#pragma unroll
    for (int r = 0; r < R; r++) f[r] = a[r];
    // energy, summed in index order like the CPU (once per problem)
    float term[R];
#pragma unroll
    for (int r = 0; r < R; r++) term[r] = s[r] * (0.5f * (f[r] - hv[r]) + hv[r]);
    float e = 0.f;
#pragma unroll
    for (int r2 = 0; r2 < R; r2++)
      for (int jj = 0; jj < 32; jj++) e -= __shfl_sync(0xffffffffu, term[r2], jj);
    float E = e, best = E;
    float bs[R];
#pragma unroll
    for (int r = 0; r < R; r++) bs[r] = s[r];
    for (int m = 0; m < M; m++) {
      unsigned long long K = 0;
#pragma unroll
      for (int r = 0; r < R; r++) {
        int i = lane + 32 * r; float g = -2.f * s[r] * f[r];
        bool ok = (i < n) && (until[r] <= m || (E - g) < best);
        unsigned long long key = ok ? (((unsigned long long)ford(g) << 32) | (unsigned)(63 - i)) : 0ull;
        K = key > K ? key : K;
      }
#pragma unroll
      for (int o = 16; o; o >>= 1) { unsigned long long q = __shfl_xor_sync(0xffffffffu, K, o); K = q > K ? q : K; }
      int bi = 63 - (int)(K & 0xffffffffu);
      unsigned gu = (unsigned)(K >> 32); gu = (gu & 0x80000000u) ? (gu & 0x7fffffffu) : ~gu;
      float g = __uint_as_float(gu);
      float sbi = 0.f;
#pragma unroll
      for (int r2 = 0; r2 < R; r2++) { float q = __shfl_sync(0xffffffffu, s[r2], bi & 31); if ((bi >> 5) == r2) sbi = q; }
      float c = -2.f * sbi;
#pragma unroll
      for (int r = 0; r < R; r++) {
        int j = lane + 32 * r;
        f[r] = fmaf(c, Js[bi * N + j], f[r]);
        if (j == bi) { s[r] = -s[r]; until[r] = m + ten + jit(pid, m); }
      }
      E -= g;
      if (E < best) { best = E;
#pragma unroll
        for (int r = 0; r < R; r++) bs[r] = s[r]; }
    }
#pragma unroll
    for (int r = 0; r < R; r++) out[(size_t)pid * N + lane + 32 * r] = (int8_t)bs[r];
  }
}

struct Dev { float *J, *h; int8_t *s0, *out; };
static void launch(const Prob& p, const Dev& d, int B, int G, int M, int threads, cudaStream_t st) {
  int ten = std::max(2, p.n / 8), grid = (B + G - 1) / G; size_t sm = (size_t)p.N * p.N * 4;
  if (p.N == 32) tabu_warp<32><<<grid, threads, sm, st>>>(d.J, d.h, d.s0, d.out, B, G, p.n, M, ten);
  else tabu_warp<64><<<grid, threads, sm, st>>>(d.J, d.h, d.s0, d.out, B, G, p.n, M, ten);
}

#endif
int main(int argc, char** argv) {
  if (argc < 3) { fprintf(stderr, "usage\n"); return 1; }
  std::string mode = argv[1]; Prob p = load(argv[2]);
  std::vector<int8_t> out((size_t)p.B * p.N);
  if (mode == "cpuref" || mode == "cpu6") {
    int M = atoi(argv[mode == "cpuref" ? 4 : 3]);
    int th = (mode == "cpu6") ? (argc > 4 ? atoi(argv[4]) : 6) : 1;
    double best_ms = 1e30;
    int nrep = getenv("REPS") ? atoi(getenv("REPS")) : 3;
    for (int rep = 0; rep < nrep; rep++) {
      auto t0 = std::chrono::high_resolution_clock::now();
#pragma omp parallel num_threads(th)
      {
        int t = omp_get_thread_num(); cpu_set_t cs; CPU_ZERO(&cs); CPU_SET(t % 6, &cs); sched_setaffinity(0, sizeof(cs), &cs);
        int lo = (int)((long long)p.B * t / th), hi = (int)((long long)p.B * (t + 1) / th);
        tabu_cpu(p, out, M, lo, hi);
      }
      double ms = std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - t0).count();
      best_ms = std::min(best_ms, ms);
    }
    printf("%s B=%d N=%d M=%d threads=%d: %.3f ms per batch, %.3f us/problem/thread\n", mode.c_str(), p.B, p.n, M, th, best_ms, best_ms * 1e3 * th / p.B);
    if (mode == "cpuref" && argc > 3) { FILE* f = fopen(argv[3], "wb"); fwrite(out.data(), 1, out.size(), f); fclose(f); }
    return 0;
  }
#ifndef CPU_ONLY
  cudaDeviceProp prop; CK(cudaGetDeviceProperties(&prop, 0));
  printf("# %s SMs=%d clock=%d MHz | B=%d N=%d(pad %d) G=%d\n", prop.name, prop.multiProcessorCount, prop.clockRate / 1000, p.B, p.n, p.N, p.G);
  Dev d; size_t nv = (size_t)p.B * p.N;
  CK(cudaMalloc(&d.J, p.J.size() * 4)); CK(cudaMalloc(&d.h, nv * 4)); CK(cudaMalloc(&d.s0, nv)); CK(cudaMalloc(&d.out, nv));
  CK(cudaMemcpy(d.J, p.J.data(), p.J.size() * 4, cudaMemcpyHostToDevice)); CK(cudaMemcpy(d.h, p.h.data(), nv * 4, cudaMemcpyHostToDevice));
  CK(cudaMemcpy(d.s0, p.s0.data(), nv, cudaMemcpyHostToDevice));
  cudaStream_t st; CK(cudaStreamCreate(&st)); cudaEvent_t e0, e1; CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
  if (mode == "verify") {
    int M = atoi(argv[4]); std::vector<int8_t> ref(nv); tabu_cpu(p, ref, M, 0, p.B);
    for (int th : {128, 256, 512}) {
      launch(p, d, p.B, p.G, M, th, st); CK(cudaStreamSynchronize(st)); CK(cudaGetLastError());
      CK(cudaMemcpy(out.data(), d.out, nv, cudaMemcpyDeviceToHost));
      size_t diff = 0, pd = 0; for (int b = 0; b < p.B; b++) { bool any = false; for (int i = 0; i < p.n; i++) { bool x = out[(size_t)b * p.N + i] != ref[(size_t)b * p.N + i]; diff += x; any |= x; } pd += any; }
      printf("verify threads=%d: spin mismatches %zu / %zu, problems differing %zu / %d\n", th, diff, (size_t)p.B * p.n, pd, p.B);
    }
    FILE* f = fopen(argv[3], "wb"); fwrite(out.data(), 1, out.size(), f); fclose(f); printf("VERIFY-DONE\n"); return 0;
  }
  FILE* csv = (argc > 3 && mode != "sustain") ? fopen(argv[3], "w") : stdout;
  if (mode == "throughput") {
    fprintf(csv, "mode,N,threads,B,G,M,batch_ms,problems_per_s\n");
    for (int M : {p.n / 4, p.n / 2, p.n, 2 * p.n}) for (int th : {64, 128, 256, 512}) {
      for (int w = 0; w < 3; w++) launch(p, d, p.B, p.G, M, th, st);
      CK(cudaStreamSynchronize(st)); CK(cudaGetLastError());
      const int R = 10; CK(cudaEventRecord(e0, st)); for (int r = 0; r < R; r++) launch(p, d, p.B, p.G, M, th, st);
      CK(cudaEventRecord(e1, st)); CK(cudaEventSynchronize(e1)); float ms; CK(cudaEventElapsedTime(&ms, e0, e1)); ms /= R;
      fprintf(csv, "throughput,%d,%d,%d,%d,%d,%.4f,%.4g\n", p.n, th, p.B, p.G, M, ms, p.B / (ms * 1e-3)); fflush(csv);
    }
  } else if (mode == "sustain") {          // sustain P M threads seconds: back-to-back slots for power measurement
    int M = atoi(argv[3]), th = atoi(argv[4]); double secs = atof(argv[5]); int n = 0;
    launch(p, d, p.B, p.G, M, th, st); CK(cudaStreamSynchronize(st));
    auto t0 = std::chrono::high_resolution_clock::now(); double el = 0;
    while (el < secs) { for (int r = 0; r < 10; r++) launch(p, d, p.B, p.G, M, th, st); CK(cudaStreamSynchronize(st)); n += 10;
      el = std::chrono::duration<double>(std::chrono::high_resolution_clock::now() - t0).count(); }
    printf("SUSTAIN tabu N=%d M=%d threads=%d slots=%d ms_per_slot=%.4f\n", p.n, M, th, n, el * 1e3 / n);
    return 0;
  } else if (mode == "latency") {
    fprintf(csv, "mode,N,M,wall_median_us,wall_p99_us\n");
    for (int M : {0, p.n / 2, p.n, 2 * p.n, 4 * p.n}) {
      for (int w = 0; w < 200; w++) launch(p, d, 1, 1, M, 32, st);
      CK(cudaStreamSynchronize(st)); const int Rr = 2000; std::vector<double> wall(Rr);
      for (int r = 0; r < Rr; r++) { auto t0 = std::chrono::high_resolution_clock::now(); launch(p, d, 1, 1, M, 32, st); CK(cudaStreamSynchronize(st));
        wall[r] = std::chrono::duration<double, std::micro>(std::chrono::high_resolution_clock::now() - t0).count(); }
      std::sort(wall.begin(), wall.end()); fprintf(csv, "latency,%d,%d,%.2f,%.2f\n", p.n, M, wall[Rr / 2], wall[(int)(Rr * 0.99)]); fflush(csv);
    }
  }
  if (csv != stdout) fclose(csv); printf("%s-DONE\n", mode.c_str()); return 0;
#else
  fprintf(stderr, "CPU_ONLY build\n"); return 1;
#endif
}
