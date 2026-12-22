// Fused (persistent) ballistic-SB kernel for MIMO detection on small dense Ising problems (N <= 64 spins).
// All K iterations run inside ONE kernel launch: no per-iteration launch overhead.
//  - one thread per spin row i; the row J[i][:] lives in registers (template N, fully unrolled)
//  - each thread advances PT problems that share the same J (block fading over a PRB group)
//  - x state double-buffered in shared memory -> one __syncthreads() per iteration
// Build:  nvcc -O3 -arch=sm_87 -o sb_mimo sb_mimo.cu         (Jetson Orin = sm_87)
// Modes:
//   ./sb_mimo cpuref     problems.bin out_spins.bin   CPU reference only (no GPU)
//   ./sb_mimo verify     problems.bin out_spins.bin   GPU vs CPU reference + write spins (for BER eval)
//   ./sb_mimo latency    problems.bin [out.csv]       single-problem latency vs K (per-iteration slope)
//   ./sb_mimo throughput problems.bin [out.csv]       whole batch (e.g. one 5G slot) wall time
// problems.bin (little endian): int32 magic=0x53424D31, B, N, K, G ; float dt ;
//   float Jc[B/G][N][N] (c0-scaled, zero diag, shared by G consecutive problems), float hc[B][N], x0[B][N], y0[B][N]
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <cmath>
#include <vector>
#include <algorithm>
#include <chrono>
#include <string>
#include <cuda_runtime.h>

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { \
  fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); exit(1); } } while (0)

struct Prob { int B, N, K, G; float dt; std::vector<float> J, h, x0, y0; };

static Prob load(const char* path) {
  FILE* f = fopen(path, "rb"); if (!f) { perror(path); exit(1); }
  int32_t hdr[5]; float dt;
  if (fread(hdr, 4, 5, f) != 5 || fread(&dt, 4, 1, f) != 1 || hdr[0] != 0x53424D31) { fprintf(stderr, "bad header\n"); exit(1); }
  Prob p; p.B = hdr[1]; p.N = hdr[2]; p.K = hdr[3]; p.G = hdr[4]; p.dt = dt;
  size_t nJ = (size_t)(p.B / p.G) * p.N * p.N, nv = (size_t)p.B * p.N;
  p.J.resize(nJ); p.h.resize(nv); p.x0.resize(nv); p.y0.resize(nv);
  bool ok = fread(p.J.data(), 4, nJ, f) == nJ && fread(p.h.data(), 4, nv, f) == nv &&
            fread(p.x0.data(), 4, nv, f) == nv && fread(p.y0.data(), 4, nv, f) == nv;
  fclose(f); if (!ok) { fprintf(stderr, "short file\n"); exit(1); }
  return p;
}

// grid: one block per J-group chunk.  blockDim = (N, Y).  Thread (i, ty) handles problems
// p = base + ty*PT + q, q < PT, for every chunk of Y*PT problems inside its group.
template <int N, int Y, int PT>
__global__ void __launch_bounds__(N * Y)
sb_fused(const float* __restrict__ J, const float* __restrict__ h, const float* __restrict__ x0,
         const float* __restrict__ y0, int8_t* __restrict__ out, int B, int G, int K, float dt) {
  constexpr int CH = Y * PT;                       // problems per chunk
  __shared__ __align__(16) float xs[2][CH][N];
  const int i = threadIdx.x, ty = threadIdx.y;
  const int chunks_per_group = (G + CH - 1) / CH;
  const int grp = blockIdx.x / chunks_per_group, chunk = blockIdx.x % chunks_per_group;
  float Jr[N];                                     // row i of this group's J, in registers
  const float* Jg = J + (size_t)grp * N * N + (size_t)i * N;
#pragma unroll
  for (int j = 0; j < N; j++) Jr[j] = __ldg(Jg + j);
  float xv[PT], yv[PT], hv[PT]; int pid[PT];
#pragma unroll
  for (int q = 0; q < PT; q++) {
    int local = chunk * CH + ty * PT + q;
    pid[q] = (local < G) ? grp * G + local : -1;
    size_t o = (size_t)(pid[q] < 0 ? 0 : pid[q]) * N + i;
    xv[q] = pid[q] < 0 ? 0.f : x0[o]; yv[q] = pid[q] < 0 ? 0.f : y0[o]; hv[q] = pid[q] < 0 ? 0.f : h[o];
    xs[0][ty * PT + q][i] = xv[q];
  }
  __syncthreads();
  const float invK = 1.f / (float)K;
  int cur = 0;
  for (int k = 0; k < K; k++) {
    const float a = (float)k * invK, damp = 1.f - a;
#pragma unroll
    for (int q = 0; q < PT; q++) {
      const float4* xr4 = reinterpret_cast<const float4*>(xs[cur][ty * PT + q]);
      float f0 = 0.f, f1 = 0.f, f2 = 0.f, f3 = 0.f;  // 4 accumulators for ILP
#pragma unroll
      for (int j4 = 0; j4 < N / 4; j4++) {
        float4 v = xr4[j4];                          // broadcast load (same address across the warp)
        f0 = fmaf(Jr[4 * j4 + 0], v.x, f0); f1 = fmaf(Jr[4 * j4 + 1], v.y, f1);
        f2 = fmaf(Jr[4 * j4 + 2], v.z, f2); f3 = fmaf(Jr[4 * j4 + 3], v.w, f3);
      }
      float f = (f0 + f1) + (f2 + f3);
      yv[q] += dt * (-damp * xv[q] + f + hv[q]);
      xv[q] += dt * yv[q];
      if (fabsf(xv[q]) > 1.f) { xv[q] = copysignf(1.f, xv[q]); yv[q] = 0.f; }
      xs[cur ^ 1][ty * PT + q][i] = xv[q];
    }
    cur ^= 1;
    __syncthreads();
  }
#pragma unroll
  for (int q = 0; q < PT; q++)
    if (pid[q] >= 0) out[(size_t)pid[q] * N + i] = xv[q] >= 0.f ? 1 : -1;
}

// CPU reference: identical update and the same 4-way accumulation order (fma vs mul+add may still differ in the last bit).
static void cpu_ref(const Prob& p, std::vector<int8_t>& out, int K) {
  const int N = p.N; out.resize((size_t)p.B * N);
  std::vector<float> x(N), y(N), xn(N);
  for (int b = 0; b < p.B; b++) {
    const float* Jg = &p.J[(size_t)(b / p.G) * N * N];
    for (int i = 0; i < N; i++) { x[i] = p.x0[(size_t)b * N + i]; y[i] = p.y0[(size_t)b * N + i]; }
    const float invK = 1.f / (float)K;
    for (int k = 0; k < K; k++) {
      const float a = (float)k * invK, damp = 1.f - a;
      for (int i = 0; i < N; i++) {
        float f0 = 0, f1 = 0, f2 = 0, f3 = 0;
        for (int j = 0; j < N; j += 4) {
          f0 = fmaf(Jg[i * N + j], x[j], f0); f1 = fmaf(Jg[i * N + j + 1], x[j + 1], f1);
          f2 = fmaf(Jg[i * N + j + 2], x[j + 2], f2); f3 = fmaf(Jg[i * N + j + 3], x[j + 3], f3);
        }
        float f = (f0 + f1) + (f2 + f3);
        float yi = y[i] + p.dt * (-damp * x[i] + f + p.h[(size_t)b * N + i]);
        float xi = x[i] + p.dt * yi;
        if (fabsf(xi) > 1.f) { xi = copysignf(1.f, xi); yi = 0.f; }
        y[i] = yi; xn[i] = xi;
      }
      std::swap(x, xn);
    }
    for (int i = 0; i < N; i++) out[(size_t)b * N + i] = x[i] >= 0.f ? 1 : -1;
  }
}

struct Dev { float *J, *h, *x0, *y0; int8_t* out; };
static Dev upload(const Prob& p) {
  Dev d; size_t nv = (size_t)p.B * p.N;
  CK(cudaMalloc(&d.J, p.J.size() * 4)); CK(cudaMalloc(&d.h, nv * 4)); CK(cudaMalloc(&d.x0, nv * 4));
  CK(cudaMalloc(&d.y0, nv * 4)); CK(cudaMalloc(&d.out, nv));
  CK(cudaMemcpy(d.J, p.J.data(), p.J.size() * 4, cudaMemcpyHostToDevice));
  CK(cudaMemcpy(d.h, p.h.data(), nv * 4, cudaMemcpyHostToDevice));
  CK(cudaMemcpy(d.x0, p.x0.data(), nv * 4, cudaMemcpyHostToDevice));
  CK(cudaMemcpy(d.y0, p.y0.data(), nv * 4, cudaMemcpyHostToDevice));
  return d;
}

typedef void (*KFn)(const float*, const float*, const float*, const float*, int8_t*, int, int, int, float);
struct Cfg { const char* name; int Y, PT; KFn fn; };

template <int N> static std::vector<Cfg> configs() {
  return { {"Y1_PT1", 1, 1, sb_fused<N, 1, 1>}, {"Y2_PT4", 2, 4, sb_fused<N, 2, 4>},
           {"Y4_PT4", 4, 4, sb_fused<N, 4, 4>}, {"Y4_PT8", 4, 8, sb_fused<N, 4, 8>},
           {"Y8_PT2", 8, 2, sb_fused<N, 8, 2>} };
}
static std::vector<Cfg> configs_for(int N) {
  if (N == 32) return configs<32>();
  if (N == 64) return configs<64>();
  fprintf(stderr, "N must be 32 or 64 (pad with zero rows/cols)\n"); exit(1);
}
static void launch(const Cfg& c, const Dev& d, int N, int B, int G, int K, float dt, cudaStream_t s) {
  int CH = c.Y * c.PT, cpg = (G + CH - 1) / CH, grid = (B / G) * cpg;
  c.fn<<<grid, dim3(N, c.Y), 0, s>>>(d.J, d.h, d.x0, d.y0, d.out, B, G, K, dt);
}

int main(int argc, char** argv) {
  if (argc < 3) { fprintf(stderr, "usage: %s verify|latency|throughput problems.bin [out]\n", argv[0]); return 1; }
  std::string mode = argv[1]; Prob p = load(argv[2]);
  if (mode == "cpuref") {  // no GPU needed: CPU reference spins + single-core time (validates file format / reference)
    std::vector<int8_t> ref; auto t0 = std::chrono::high_resolution_clock::now(); cpu_ref(p, ref, p.K);
    double ms = std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - t0).count();
    printf("cpuref B=%d N=%d K=%d: %.2f ms total, %.2f us/problem (1 core)\n", p.B, p.N, p.K, ms, ms * 1e3 / p.B);
    if (argc > 3) { FILE* f = fopen(argv[3], "wb"); fwrite(ref.data(), 1, ref.size(), f); fclose(f); }
    return 0;
  }
  cudaDeviceProp prop; CK(cudaGetDeviceProperties(&prop, 0));
  printf("# device %s sm_%d%d SMs=%d clock=%d MHz | B=%d N=%d K=%d G=%d dt=%.3f\n", prop.name, prop.major, prop.minor,
         prop.multiProcessorCount, prop.clockRate / 1000, p.B, p.N, p.K, p.G, p.dt);
  Dev d = upload(p); auto cfgs = configs_for(p.N);
  cudaStream_t s; CK(cudaStreamCreate(&s));
  cudaEvent_t e0, e1; CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));

  if (mode == "verify") {
    std::vector<int8_t> ref; cpu_ref(p, ref, p.K);
    std::vector<int8_t> got((size_t)p.B * p.N);
    for (auto& c : cfgs) {
      CK(cudaMemset(d.out, 0, got.size()));
      launch(c, d, p.N, p.B, p.G, p.K, p.dt, s); CK(cudaStreamSynchronize(s)); CK(cudaGetLastError());
      CK(cudaMemcpy(got.data(), d.out, got.size(), cudaMemcpyDeviceToHost));
      size_t diff = 0; for (size_t t = 0; t < got.size(); t++) diff += got[t] != ref[t];
      printf("verify %-7s spin mismatches vs CPU ref: %zu / %zu (%.2e)\n", c.name, diff, got.size(), (double)diff / got.size());
      if (&c == &cfgs[2] && argc > 3) { FILE* f = fopen(argv[3], "wb"); fwrite(got.data(), 1, got.size(), f); fclose(f); }
    }
    printf("VERIFY-DONE\n"); return 0;
  }

  FILE* csv = (argc > 3 && mode != "sustain") ? fopen(argv[3], "w") : stdout;
  if (mode == "latency") {
    // Single problem (B=1, G=1): host-observed latency (launch + kernel + sync) and GPU event time, vs K.
    fprintf(csv, "mode,N,cfg,K,wall_median_us,wall_p99_us,event_mean_us\n");
    const Cfg& c = cfgs[0];
    for (int K : {0, 1, 10, 25, 50, 100, 200}) {
      for (int w = 0; w < 200; w++) launch(c, d, p.N, 1, 1, K, p.dt, s);
      CK(cudaStreamSynchronize(s));
      const int R = 2000; std::vector<double> wall(R);
      for (int r = 0; r < R; r++) {
        auto t0 = std::chrono::high_resolution_clock::now();
        launch(c, d, p.N, 1, 1, K, p.dt, s); CK(cudaStreamSynchronize(s));
        wall[r] = std::chrono::duration<double, std::micro>(std::chrono::high_resolution_clock::now() - t0).count();
      }
      std::sort(wall.begin(), wall.end());
      CK(cudaEventRecord(e0, s)); for (int r = 0; r < R; r++) launch(c, d, p.N, 1, 1, K, p.dt, s); CK(cudaEventRecord(e1, s));
      CK(cudaEventSynchronize(e1)); float ms; CK(cudaEventElapsedTime(&ms, e0, e1));
      fprintf(csv, "latency,%d,%s,%d,%.2f,%.2f,%.2f\n", p.N, c.name, K, wall[R / 2], wall[(int)(R * 0.99)], ms * 1e3 / R);
      fflush(csv);
    }
  } else if (mode == "throughput") {
    // Whole batch (e.g. one slot's worth of REs) per launch, all configs; K from file and 2 others.
    fprintf(csv, "mode,N,cfg,B,G,K,batch_ms,problems_per_s,gflops\n");
    for (int K : {p.K / 2, p.K, p.K * 2}) for (auto& c : cfgs) {
      for (int w = 0; w < 3; w++) launch(c, d, p.N, p.B, p.G, K, p.dt, s);
      CK(cudaStreamSynchronize(s)); CK(cudaGetLastError());
      const int R = 10; CK(cudaEventRecord(e0, s));
      for (int r = 0; r < R; r++) launch(c, d, p.N, p.B, p.G, K, p.dt, s);
      CK(cudaEventRecord(e1, s)); CK(cudaEventSynchronize(e1)); float ms; CK(cudaEventElapsedTime(&ms, e0, e1)); ms /= R;
      double flops = 2.0 * p.N * p.N * (double)K * p.B;
      fprintf(csv, "throughput,%d,%s,%d,%d,%d,%.4f,%.4g,%.1f\n", p.N, c.name, p.B, p.G, K, ms, p.B / (ms * 1e-3), flops / (ms * 1e6));
      fflush(csv);
    }
  } else if (mode == "sustain") {   // sustain problems.bin cfg_index K seconds
    int ci = atoi(argv[3]), K = atoi(argv[4]); double secs = atof(argv[5]); const Cfg& c = cfgs[ci]; int n = 0;
    launch(c, d, p.N, p.B, p.G, K, p.dt, s); CK(cudaStreamSynchronize(s));
    auto t0 = std::chrono::high_resolution_clock::now(); double el = 0;
    while (el < secs) { for (int r = 0; r < 10; r++) launch(c, d, p.N, p.B, p.G, K, p.dt, s); CK(cudaStreamSynchronize(s)); n += 10;
      el = std::chrono::duration<double>(std::chrono::high_resolution_clock::now() - t0).count(); }
    printf("SUSTAIN sb N=%d cfg=%s K=%d slots=%d ms_per_slot=%.4f\n", p.N, c.name, K, n, el * 1e3 / n);
    return 0;
  } else { fprintf(stderr, "unknown mode\n"); return 1; }
  if (csv != stdout) fclose(csv);
  printf("%s-DONE\n", mode.c_str());
  return 0;
}
