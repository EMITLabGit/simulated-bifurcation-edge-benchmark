// Fused single-kernel SB for 0/1 MaxCut: the whole solve (edge count,
// coupling scale, random init, K iterations, sign) runs in ONE cooperative persistent kernel with a
// grid-wide barrier per iteration. The adjacency is stored either as 1 bit per coupling (mode 1) or
// as int8 (mode 8); positions/momenta are FP32. Same update as sb_fast.py:
//   y += st_k * x - c (A x);  x += pg * y;  |x| > 1 -> y = 0, x clamped       (J = -A)
//   cc : st_k = -dt alpha,             pg = dt        c = dt * 0.5 sqrt(N-1) / ||A||_F
//   bsb: st_k = -dt (a0 - a0 k / K),   pg = dt a0     (same c)
//   variant 2 (bsbm) = bsb with the mean edge weight m = cnt / (N (N-1)) removed from the matrix (diagonal kept 0):
//        A x -> A x - m (sum(x) - x_i),   ||A||_F^2 = cnt -> cnt (1 - m).  sum(x) is formed by every block from its
//        own shared copy of x, before the barrier that is there anyway, so all blocks use the same value.
// P independent problems are solved in one launch (throughput mode); each problem gets R blocks.
// Layout: bits  -> row i of problem p = NW uint32 words at Ab + (p N + i) NW, bit b of word w = column 32w+b
//         int8  -> row i = Np bytes at A8 + (p N + i) Np, Np = N rounded up to a multiple of 4
#ifdef __CUDACC_RTC__
typedef unsigned int uint32_t; typedef unsigned char uint8_t; typedef signed char int8_t;
#else
#include <cstdint>
#include <cstdio>
#include <chrono>
#include <cuda_runtime.h>
#endif
#include <cooperative_groups.h>
namespace cg = cooperative_groups;

struct Prm {
    const uint32_t* Ab; const int8_t* A8;
    int N, NW, NWp, Np, P, K, R, variant;
    float dt, alpha, a0; unsigned seed;
    float *x0, *x1, *y; int8_t* spins; unsigned* cnt;
};

__device__ __forceinline__ float urand(unsigned seed, unsigned idx) {
    unsigned h = idx * 0x9E3779B1u ^ (seed * 0x85EBCA77u + 0x165667B1u);
    h ^= h >> 16; h *= 0x7feb352du; h ^= h >> 15; h *= 0x846ca68bu; h ^= h >> 16;
    return (h >> 8) * (1.0f / 16777216.0f);
}

template <int MODE>
__global__ void __launch_bounds__(512) sb_fused_kernel(Prm q)
{
    cg::grid_group grid = cg::this_grid();
    extern __shared__ float xs[];
    const int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5, nwarp = blockDim.x >> 5;
    const int N = q.N, P = q.P, R = q.R, units = P * R;
    const long long tot = (long long)P * N;
    float* part = xs + (MODE == 1 ? 32 * q.NWp : q.Np);      // one partial sum of x per warp (variant 2)
    const unsigned gt = blockIdx.x * blockDim.x + tid, gs = gridDim.x * blockDim.x;
    // phase 0: random init and edge count (counted in the timed region, like the PyTorch graph)
    for (long long g = gt; g < tot; g += gs) {
        q.x0[g] = 2.f * urand(q.seed, (unsigned)(2 * g)) - 1.f;
        q.y[g] = 2.f * urand(q.seed, (unsigned)(2 * g + 1)) - 1.f;
    }
    for (int u = blockIdx.x; u < units; u += gridDim.x) {
        const int p = u / R, r = u % R; unsigned c = 0;
        for (int i = r * nwarp + wid; i < N; i += R * nwarp) {
            if (MODE == 1) { const uint32_t* row = q.Ab + ((size_t)p * N + i) * q.NW;
                for (int w = lane; w < q.NW; w += 32) c += __popc(__ldg(row + w)); }
            else { const int* row = (const int*)(q.A8 + ((size_t)p * N + i) * q.Np);
                for (int w = lane; w < q.Np / 4; w += 32) { int v = __ldg(row + w); c += (v & 1) + ((v >> 8) & 1) + ((v >> 16) & 1) + ((v >> 24) & 1); } }
        }
        for (int o = 16; o; o >>= 1) c += __shfl_xor_sync(0xffffffffu, c, o);
        if (lane == 0 && c) atomicAdd(q.cnt + p, c);
    }
    grid.sync();
    const float pg = q.variant == 0 ? q.dt : q.dt * q.a0;
    for (int k = 0; k < q.K; k++) {
        const float st = q.variant == 0 ? -q.dt * q.alpha : -q.dt * (q.a0 - q.a0 * (float)k / (float)q.K);
        const float* xin = (k & 1) ? q.x1 : q.x0;
        float* xout = (k & 1) ? q.x0 : q.x1;
        for (int u = blockIdx.x; u < units; u += gridDim.x) {
            const int p = u / R, r = u % R;
            const float* xp = xin + (size_t)p * N;
            const float c = q.dt * 0.5f * sqrtf((float)(N - 1)) * rsqrtf((float)max(q.cnt[p], 1u) * (q.variant == 2 ? 1.f - (float)q.cnt[p] / ((float)N * (float)(N - 1)) : 1.f));
            if (MODE == 1) {   // transposed: xs[b * NWp + w] = x[32 w + b]; NWp odd -> conflict-free both ways
                for (int j = tid; j < 32 * q.NW; j += blockDim.x)
                    xs[(j & 31) * q.NWp + (j >> 5)] = j < N ? __ldcg(xp + j) : 0.f;
            } else {
                for (int j = tid; j < q.Np; j += blockDim.x) xs[j] = j < N ? __ldcg(xp + j) : 0.f;
            }
            float mean = 0.f, sx = 0.f;
            if (q.variant == 2) {
                for (int j = tid; j < N; j += blockDim.x) sx += __ldcg(xp + j);
                for (int o = 16; o; o >>= 1) sx += __shfl_xor_sync(0xffffffffu, sx, o);
                if (lane == 0) part[wid] = sx;
            }
            __syncthreads();
            if (q.variant == 2) {
                sx = 0.f; for (int v = 0; v < nwarp; v++) sx += part[v];
                mean = (float)q.cnt[p] / ((float)N * (float)(N - 1));
            }
            for (int i = r * nwarp + wid; i < N; i += R * nwarp) {
                float f = 0.f;
                if (MODE == 1) {
                    const uint32_t* row = q.Ab + ((size_t)p * N + i) * q.NW;
                    for (int w = lane; w < q.NW; w += 32) {
                        const uint32_t bits = __ldg(row + w); const float* xc = xs + w;
#pragma unroll
                        for (int b = 0; b < 32; b++) f += ((bits >> b) & 1u) ? xc[b * q.NWp] : 0.f;
                    }
                } else {
                    const int* row = (const int*)(q.A8 + ((size_t)p * N + i) * q.Np);
                    const float4* x4 = (const float4*)xs;
                    for (int w = lane; w < q.Np / 4; w += 32) {
                        const int v = __ldg(row + w); const float4 xv = x4[w];
                        f += (float)(signed char)(v) * xv.x + (float)(signed char)(v >> 8) * xv.y
                           + (float)(signed char)(v >> 16) * xv.z + (float)(signed char)(v >> 24) * xv.w;
                    }
                }
                for (int o = 16; o; o >>= 1) f += __shfl_xor_sync(0xffffffffu, f, o);
                if (lane == 0) {
                    const size_t g = (size_t)p * N + i;
                    float yi = q.y[g], xi = xs[MODE == 1 ? (i & 31) * q.NWp + (i >> 5) : i];
                    if (q.variant == 2) f -= mean * (sx - xi);
                    yi += st * xi - c * f;
                    xi += pg * yi;
                    if (fabsf(xi) > 1.f) { yi = 0.f; xi = fminf(fmaxf(xi, -1.f), 1.f); }
                    q.y[g] = yi; xout[g] = xi;
                }
            }
            __syncthreads();
        }
        grid.sync();
    }
    const float* xf = (q.K & 1) ? q.x1 : q.x0;
    for (long long g = gt; g < tot; g += gs) q.spins[g] = __ldcg(xf + g) >= 0.f ? 1 : -1;
}

// bits from a dense uint8 0/1 matrix on the device (reported separately as pack time)
__global__ void pack_bits(const uint8_t* A, uint32_t* Ab, int N, int NW, long long rows) {
    long long t = blockIdx.x * (long long)blockDim.x + threadIdx.x;
    if (t >= rows * NW) return;
    long long r = t / NW; int w = (int)(t % NW); uint32_t v = 0;
    for (int b = 0; b < 32; b++) { int j = 32 * w + b; if (j < N && A[r * N + j]) v |= 1u << b; }
    Ab[t] = v;
}

#ifndef __CUDACC_RTC__
static void* G_mat = nullptr; static size_t G_matsz = 0;
static float *G_x0, *G_x1, *G_y; static int8_t* G_sp; static unsigned* G_cnt; static size_t G_tot = 0; static int G_P = 0;

// Upload P problems. mode 1: A is packed bits (P*N*NW uint32); mode 8: int8 (P*N*Np).
extern "C" int sbf_load(const void* A_h, int mode, int P, int N) {
    int NW = (N + 31) / 32, Np = (N + 3) / 4 * 4;
    size_t sz = mode == 1 ? (size_t)P * N * NW * 4 : (size_t)P * N * Np;
    if (G_mat) { cudaFree(G_mat); cudaFree(G_x0); cudaFree(G_x1); cudaFree(G_y); cudaFree(G_sp); cudaFree(G_cnt); G_mat = nullptr; }
    size_t tot = (size_t)P * N;
    if (cudaMalloc(&G_mat, sz) || cudaMalloc(&G_x0, tot * 4) || cudaMalloc(&G_x1, tot * 4) || cudaMalloc(&G_y, tot * 4) ||
        cudaMalloc(&G_sp, tot) || cudaMalloc(&G_cnt, P * 4)) { fprintf(stderr, "sbf_load: %s\n", cudaGetErrorString(cudaGetLastError())); return -1; }
    cudaMemcpy(G_mat, A_h, sz, cudaMemcpyHostToDevice);
    G_matsz = sz; G_tot = tot; G_P = P;
    return cudaDeviceSynchronize() == cudaSuccess ? 0 : -2;
}

// Run reps solves (each one cooperative launch, host-timed incl. launch and sync, like solve_graph()).
// If sustain_s > 0, keep launching until sustain_s seconds pass (power measurement) and return the count in *nrun.
extern "C" int sbf_run(int mode, int P, int N, int K, int variant, float dt, float alpha, float a0, unsigned seed,
                       int threads, int reps, double sustain_s, float* ms_out, int8_t* spins_h, int* nrun, int* grid_out) {
    if (!G_mat || P != G_P) return -10;
    Prm q; q.N = N; q.NW = (N + 31) / 32; q.NWp = q.NW | 1; q.Np = (N + 3) / 4 * 4; q.P = P; q.K = K; q.variant = variant;
    q.dt = dt; q.alpha = alpha; q.a0 = a0; q.Ab = (const uint32_t*)G_mat; q.A8 = (const int8_t*)G_mat;
    q.x0 = G_x0; q.x1 = G_x1; q.y = G_y; q.spins = G_sp; q.cnt = G_cnt;
    size_t smem = (mode == 1 ? (size_t)32 * q.NWp * 4 : (size_t)q.Np * 4) + 16 * 4;
    void* fn = mode == 1 ? (void*)sb_fused_kernel<1> : (void*)sb_fused_kernel<8>;
    if (smem > 48 * 1024) cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
    int dev = 0, nsm = 0, per = 0; cudaGetDevice(&dev); cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, dev);
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per, fn, threads, smem);
    if (per < 1) { fprintf(stderr, "sbf_run: occupancy 0 (smem %zu)\n", smem); return -11; }
    int G = nsm * per;
    q.R = P >= G ? 1 : G / P;
    int grid = P >= G ? G : q.R * P;
    if (grid_out) *grid_out = grid;
    void* args[] = {&q};
    auto one = [&](unsigned s) -> int {
        q.seed = s;
        cudaMemsetAsync(G_cnt, 0, P * 4);
        cudaError_t e = cudaLaunchCooperativeKernel(fn, grid, threads, args, smem, 0);
        if (e != cudaSuccess) { fprintf(stderr, "launch: %s\n", cudaGetErrorString(e)); return -12; }
        e = cudaDeviceSynchronize();
        if (e != cudaSuccess) { fprintf(stderr, "kernel: %s\n", cudaGetErrorString(e)); return -13; }
        return 0;
    };
    for (int w = 0; w < 2; w++) if (int rc = one(seed + 7919u * (w + 1))) return rc;     // warm-up
    int n = 0;
    auto T0 = std::chrono::steady_clock::now();
    for (int r = 0; r < reps || (sustain_s > 0 && std::chrono::duration<double>(std::chrono::steady_clock::now() - T0).count() < sustain_s); r++) {
        auto t = std::chrono::steady_clock::now();
        if (int rc = one(seed + (unsigned)r)) return rc;
        float ms = std::chrono::duration<float, std::milli>(std::chrono::steady_clock::now() - t).count();
        if (r < reps) ms_out[r] = ms;
        if (r == 0 && spins_h) { q.seed = seed; }
        n++;
    }
    if (nrun) *nrun = n;
    // spins of a final solve with seed (deterministic, matches rep 0)
    if (spins_h) { if (int rc = one(seed)) return rc; cudaMemcpy(spins_h, G_sp, G_tot, cudaMemcpyDeviceToHost); }
    return 0;
}

// device-side bit packing time for one problem from a uint8 matrix (for the text: pack cost if A arrives dense)
extern "C" float sbf_pack_ms(const uint8_t* A_h, int N, int reps) {
    int NW = (N + 31) / 32; uint8_t* A; uint32_t* Ab;
    cudaMalloc(&A, (size_t)N * N); cudaMalloc(&Ab, (size_t)N * NW * 4);
    cudaMemcpy(A, A_h, (size_t)N * N, cudaMemcpyHostToDevice);
    long long th = (long long)N * NW; int bl = (int)((th + 255) / 256);
    pack_bits<<<bl, 256>>>(A, Ab, N, NW, N); cudaDeviceSynchronize();
    float best = 1e30f;
    for (int r = 0; r < reps; r++) {
        auto t = std::chrono::steady_clock::now();
        pack_bits<<<bl, 256>>>(A, Ab, N, NW, N); cudaDeviceSynchronize();
        float ms = std::chrono::duration<float, std::milli>(std::chrono::steady_clock::now() - t).count();
        if (ms < best) best = ms;
    }
    cudaFree(A); cudaFree(Ab); return best;
}
#endif
