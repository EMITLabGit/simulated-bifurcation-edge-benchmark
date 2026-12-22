// K-best sphere decoder (breadth-first, real-valued model, sorted-QR ordering) for MIMO detection.
// Same algorithm as edge-solver/ber/kbest.py: at level l (n-1 .. 0) every survivor (sorted by metric)
// is extended by every real constellation level; the K candidates of least metric survive, ties broken
// by candidate index parent*nA + sym (numpy stable argsort).  The sorted QR (one per channel group) and
// z = Q^T y (one per problem) are precomputed by gen_kbest.py, as tabu's J and h are for tabu_mimo.cu,
// so the timed region is the tree search only.
// Modes:  ref    P out.bin K            double precision, one core: the reference (+ time)
//         cpu    P out.bin K threads    float, OpenMP, pinned threads (+ time); threads=1 is latency per problem
//         verify P out.bin K            GPU (float) vs CPU float, writes GPU decisions
//         throughput P K [csv]          GPU, whole batch (one 5G slot), several block sizes
// Output file: int8 symbol index (0..nA-1) per real dimension, original (unpermuted) order.
// Build: nvcc -O3 -arch=sm_87 -fmad=false -Xcompiler -fopenmp,-ffp-contract=off -o kbest kbest.cu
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
#define KMAX 64
#define NMAX 64
#define AMAX 4

struct Prob { int B, n, G, nA, ng; std::vector<double> R, z; std::vector<int32_t> perm; double A[AMAX]; };
static Prob load(const char* path) {
  FILE* f = fopen(path, "rb"); if (!f) { perror(path); exit(1); }
  int32_t hd[5]; if (fread(hd, 4, 5, f) != 5 || hd[0] != 0x4B424531) { fprintf(stderr, "bad header\n"); exit(1); }
  Prob p; p.B = hd[1]; p.n = hd[2]; p.G = hd[3]; p.nA = hd[4]; p.ng = p.B / p.G;
  if (p.n > NMAX || p.nA > AMAX || p.B % p.G) { fprintf(stderr, "bad sizes\n"); exit(1); }
  if (fread(p.A, 8, p.nA, f) != (size_t)p.nA) exit(1);
  size_t nR = (size_t)p.ng * p.n * p.n, nz = (size_t)p.B * p.n, np_ = (size_t)p.ng * p.n;
  p.R.resize(nR); p.z.resize(nz); p.perm.resize(np_);
  if (fread(p.R.data(), 8, nR, f) != nR || fread(p.z.data(), 8, nz, f) != nz || fread(p.perm.data(), 4, np_, f) != np_) { fprintf(stderr, "short\n"); exit(1); }
  fclose(f); return p;
}

// One problem. T = double (reference) or float. Survivors: X[k][l] symbol index, M[k] metric, kept sorted
// by (metric, candidate index). New candidates are generated in index order and inserted only if strictly
// better than the current K-th, so equal metrics keep index order (stable, like numpy).
template <typename T>
__host__ __device__ __forceinline__ void kbest_one(const T* R, const T* z, const int32_t* perm, const T* A, int n, int nA, int K,
                                                   int8_t* out, T* M, T* M2, int8_t* X, int8_t* X2, short* par, int8_t* sym) {
  int nk = 1; M[0] = 0;
  for (int l = n - 1; l >= 0; l--) {
    const T* Rl = R + (size_t)l * n; int cnt = 0; const T rll = Rl[l], zl = z[l];
    for (int k = 0; k < nk; k++) {
      T intf = 0;
      for (int j = l + 1; j < n; j++) intf += Rl[j] * A[X[k * NMAX + j]];
      T base = zl - intf;
      for (int a = 0; a < nA; a++) {
        T r = base - rll * A[a]; T m = M[k] + r * r;
        if (cnt == K && !(m < M2[K - 1])) continue;
        int pos = cnt < K ? cnt : K - 1;                 // slot to fill, then shift left while strictly smaller
        while (pos > 0 && m < M2[pos - 1]) { M2[pos] = M2[pos - 1]; par[pos] = par[pos - 1]; sym[pos] = sym[pos - 1]; pos--; }
        M2[pos] = m; par[pos] = (short)k; sym[pos] = (int8_t)a; if (cnt < K) cnt++;
      }
    }
    for (int c = 0; c < cnt; c++) { const int8_t* src = X + par[c] * NMAX; int8_t* dst = X2 + c * NMAX;
      for (int j = l + 1; j < n; j++) dst[j] = src[j]; dst[l] = sym[c]; }
    for (int c = 0; c < cnt; c++) { M[c] = M2[c]; for (int j = l; j < n; j++) X[c * NMAX + j] = X2[c * NMAX + j]; }
    nk = cnt;
  }
  for (int j = 0; j < n; j++) out[perm[j]] = X[j];       // best survivor = X[0]; position j holds column perm[j]
}

template <typename T>
static void run_cpu(const Prob& p, const std::vector<T>& R, const std::vector<T>& z, std::vector<int8_t>& out, int K, int lo, int hi) {
  T A[AMAX]; for (int a = 0; a < p.nA; a++) A[a] = (T)p.A[a];
  std::vector<T> M(KMAX), M2(KMAX); std::vector<int8_t> X(KMAX * NMAX), X2(KMAX * NMAX), sym(KMAX); std::vector<short> par(KMAX);
  for (int b = lo; b < hi; b++) { int g = b / p.G;
    kbest_one<T>(&R[(size_t)g * p.n * p.n], &z[(size_t)b * p.n], &p.perm[(size_t)g * p.n], A, p.n, p.nA, K, &out[(size_t)b * p.n],
                 M.data(), M2.data(), X.data(), X2.data(), par.data(), sym.data()); }
}

#ifndef CPU_ONLY
__global__ void kbest_gpu(const float* __restrict__ R, const float* __restrict__ z, const int32_t* __restrict__ perm, int B, int G, int n, int nA,
                          float a0, float a1, float a2, float a3, int K, int8_t* __restrict__ out) {
  int b = blockIdx.x * blockDim.x + threadIdx.x; if (b >= B) return;
  float A[AMAX] = {a0, a1, a2, a3};
  float M[KMAX], M2[KMAX]; int8_t X[KMAX * NMAX], X2[KMAX * NMAX], sym[KMAX]; short par[KMAX];
  int g = b / G;
  kbest_one<float>(R + (size_t)g * n * n, z + (size_t)b * n, perm + (size_t)g * n, A, n, nA, K, out + (size_t)b * n, M, M2, X, X2, par, sym);
}
#endif

static void wr(const char* path, const std::vector<int8_t>& v) { FILE* f = fopen(path, "wb"); fwrite(v.data(), 1, v.size(), f); fclose(f); }

int main(int argc, char** argv) {
  if (argc < 4) { fprintf(stderr, "usage: kbest MODE P ...\n"); return 1; }
  std::string mode = argv[1]; Prob p = load(argv[2]);
  std::vector<int8_t> out((size_t)p.B * p.n);
  std::vector<float> Rf(p.R.begin(), p.R.end()), zf(p.z.begin(), p.z.end());
  if (mode == "ref" || mode == "cpu") {
    int K = atoi(argv[4]); int th = mode == "cpu" ? atoi(argv[5]) : 1; if (K < 1 || K > KMAX) return 1;
    double best_ms = 1e30;
    for (int rep = 0; rep < (mode == "ref" ? 1 : 3); rep++) {
      auto t0 = std::chrono::high_resolution_clock::now();
#pragma omp parallel num_threads(th)
      {
        int t = omp_get_thread_num(); cpu_set_t cs; CPU_ZERO(&cs); CPU_SET(t % 6, &cs); sched_setaffinity(0, sizeof(cs), &cs);
        int lo = (int)((long long)p.B * t / th), hi = (int)((long long)p.B * (t + 1) / th);
        if (mode == "ref") run_cpu<double>(p, p.R, p.z, out, K, lo, hi); else run_cpu<float>(p, Rf, zf, out, K, lo, hi);
      }
      best_ms = std::min(best_ms, std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - t0).count());
    }
    printf("%s B=%d n=%d nA=%d K=%d threads=%d: %.3f ms per batch, %.3f us per problem per thread\n", mode.c_str(), p.B, p.n, p.nA, K, th, best_ms, best_ms * 1e3 * th / p.B);
    wr(argv[3], out); return 0;
  }
#ifndef CPU_ONLY
  cudaDeviceProp prop; CK(cudaGetDeviceProperties(&prop, 0));
  printf("# %s SMs=%d | B=%d n=%d nA=%d G=%d\n", prop.name, prop.multiProcessorCount, p.B, p.n, p.nA, p.G);
  float *dR, *dz; int32_t* dp; int8_t* dout;
  CK(cudaMalloc(&dR, Rf.size() * 4)); CK(cudaMalloc(&dz, zf.size() * 4)); CK(cudaMalloc(&dp, p.perm.size() * 4)); CK(cudaMalloc(&dout, out.size()));
  CK(cudaMemcpy(dR, Rf.data(), Rf.size() * 4, cudaMemcpyHostToDevice)); CK(cudaMemcpy(dz, zf.data(), zf.size() * 4, cudaMemcpyHostToDevice));
  CK(cudaMemcpy(dp, p.perm.data(), p.perm.size() * 4, cudaMemcpyHostToDevice));
  float a[AMAX] = {0, 0, 0, 0}; for (int i = 0; i < p.nA; i++) a[i] = (float)p.A[i];
  auto launch = [&](int K, int th, int B) { kbest_gpu<<<(B + th - 1) / th, th>>>(dR, dz, dp, B, p.G, p.n, p.nA, a[0], a[1], a[2], a[3], K, dout); };
  if (mode == "verify") {
    int K = atoi(argv[4]); std::vector<int8_t> ref(out.size()); run_cpu<float>(p, Rf, zf, ref, K, 0, p.B);
    for (int th : {32, 64, 128}) {
      launch(K, th, p.B); CK(cudaDeviceSynchronize()); CK(cudaGetLastError()); CK(cudaMemcpy(out.data(), dout, out.size(), cudaMemcpyDeviceToHost));
      size_t d = 0, pd = 0; for (int b = 0; b < p.B; b++) { bool any = false; for (int i = 0; i < p.n; i++) { bool x = out[(size_t)b * p.n + i] != ref[(size_t)b * p.n + i]; d += x; any |= x; } pd += any; }
      printf("verify K=%d threads=%d: GPU vs CPU float, symbol mismatches %zu / %zu, problems differing %zu / %d\n", K, th, d, out.size(), pd, p.B);
    }
    wr(argv[3], out); printf("VERIFY-DONE\n"); return 0;
  }
  if (mode == "throughput") {
    int K = atoi(argv[3]); FILE* csv = argc > 4 ? fopen(argv[4], "a") : stdout;
    cudaEvent_t e0, e1; CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
    for (int th : {32, 64, 128, 256}) {
      for (int w = 0; w < 2; w++) launch(K, th, p.B); CK(cudaDeviceSynchronize()); CK(cudaGetLastError());
      const int Rr = 5; CK(cudaEventRecord(e0)); for (int r = 0; r < Rr; r++) launch(K, th, p.B);
      CK(cudaEventRecord(e1)); CK(cudaEventSynchronize(e1)); float ms; CK(cudaEventElapsedTime(&ms, e0, e1)); ms /= Rr;
      fprintf(csv, "gpu,%d,%d,%d,%d,%d,%.4f,%.4g\n", p.n, p.nA, K, th, p.B, ms, p.B / (ms * 1e-3)); fflush(csv);
    }
    if (csv != stdout) fclose(csv); printf("THROUGHPUT-DONE\n"); return 0;
  }
#endif
  fprintf(stderr, "unknown mode or CPU_ONLY build\n"); return 1;
}
