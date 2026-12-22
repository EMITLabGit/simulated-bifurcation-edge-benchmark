// Batched simulated annealing (SA) for 0/1 MaxCut on the GPU, one thread block per independent chain.
// Same algorithm (both proposal orders), the same schedules and the same splitmix64 random stream as sa6_c.c and refsa.py, so given the same start
// spins and seed, every chain reproduces the CPU trajectory step for step (used as the self-check).
//
// Every thread of a block runs the random stream redundantly (same state, same draws), so the
// proposal index and the accept/reject decision are uniform across the block without communication.
// A rejected proposal costs no synchronization. An accepted flip costs two __syncthreads: one so that
// every warp has read s_i/h_i before they change, one so that the next step sees the updated fields.
// h (int16) and s (int8) live in shared memory; A (int8) is read from global memory/L2, one row per
// accepted flip. Each accepted flip is logged (global memory) and the best state is rebuilt at the end
// by undoing the flips after the best point, as in sa6_c.c.
#include <cstdint>
#include <cstdio>
#include <cuda_runtime.h>

__device__ __forceinline__ uint64_t splitmix64(uint64_t &x) {
    uint64_t z = (x += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

extern "C" __global__ void sa_kernel(const int8_t* __restrict__ A, long long a_stride, int n,
        const int* __restrict__ s0, int sweeps, double T0, double T1, int order, const unsigned long long* __restrict__ seeds,
        long long* __restrict__ out, int8_t* __restrict__ bests, int* __restrict__ flog_all, long long* __restrict__ stats)
{
    extern __shared__ unsigned char sm[];
    int16_t* h = (int16_t*)sm;                          // n
    signed char* s = (signed char*)(h + n);             // n
    __shared__ long long red[2][32];
    const int b = blockIdx.x, tid = threadIdx.x, nt = blockDim.x, lane = tid & 31, wid = tid >> 5;
    const int nw = (nt + 31) >> 5;
    const int8_t* Ab = A + (long long)b * a_stride;     // a_stride = n*n: one problem per block; 0: chains share A
    const int* sb = s0 + (long long)b * n;
    const long long total = (long long)sweeps * n;
    int* flog = flog_all + (long long)b * total;
    for (int j = tid; j < n; j += nt) s[j] = (signed char)sb[j];
    __syncthreads();
    long long tot_l = 0, sh_l = 0;
    for (int i = wid; i < n; i += nw) {                 // h = A s, one warp per row
        const int8_t* r = Ab + (long long)i * n;
        int acc = 0, t = 0;
        for (int j = lane; j < n; j += 32) { int a = r[j]; acc += a * s[j]; t += a; }
        for (int o = 16; o; o >>= 1) { acc += __shfl_xor_sync(0xffffffffu, acc, o); t += __shfl_xor_sync(0xffffffffu, t, o); }
        if (lane == 0) { h[i] = (int16_t)acc; tot_l += t; sh_l += (long long)s[i] * acc; }
    }
    if (lane == 0) { red[0][wid] = tot_l; red[1][wid] = sh_l; }
    __syncthreads();
    long long tot = 0, shs = 0;
    for (int w = 0; w < nw; w++) { tot += red[0][w]; shs += red[1][w]; }
    long long cut = (tot - shs) / 4, best = cut, nacc = 0, best_k = 0;
    const double rho = pow(T1 / T0, 1.0 / (double)(total - 1 > 1 ? total - 1 : 1));
    double T = T0;
    uint64_t st = seeds[b];
    for (long long t = 0; t < total; t++) {
        int i; double Tt;
        if (order == 0) { uint64_t r = splitmix64(st); i = (int)(((r >> 32) * (uint64_t)n) >> 32); Tt = T; }
        else {
            long long k = t / n; i = (int)(t - k * n);
            if (i == 0) T = sweeps > 1 ? T0 * pow(T1 / T0, (double)k / (double)(sweeps - 1)) : T1;   // one T per sweep
            Tt = T;
        }
        int si = s[i];
        int d = si * (int)h[i];
        bool ok = d >= 0;
        if (!ok) {
            double u = (double)(splitmix64(st) >> 11) * 0x1.0p-53;
            ok = u < exp((double)d / Tt);
        }
        if (ok) {                                       // uniform across the block
            __syncthreads();
            const int8_t* row = Ab + (long long)i * n;
            const int c = -2 * si;
            for (int j = tid; j < n; j += nt) h[j] = (int16_t)(h[j] + c * (int)row[j]);
            if (tid == 0) { s[i] = (signed char)(-si); flog[nacc] = i; }
            cut += d; nacc++;
            if (cut > best) { best = cut; best_k = nacc; }
            __syncthreads();
        }
        if (order == 0) T *= rho;
    }
    __syncthreads();
    if (tid == 0) for (long long k = nacc - 1; k >= best_k; k--) s[flog[k]] = (signed char)(-s[flog[k]]);
    __syncthreads();
    for (int j = tid; j < n; j += nt) bests[(long long)b * n + j] = s[j];
    if (tid == 0) { out[b] = best; stats[2 * b] = nacc; stats[2 * b + 1] = best_k; }
}

// Host API (ctypes). Copies inputs once, runs the kernel reps times, returns per-rep kernel ms.
extern "C" int sa_gpu_run(const int8_t* A_h, int P, int n, const int* s0_h, int B, int sweeps, double T0, double T1, int order,
        const unsigned long long* seeds_h, long long* out_h, int8_t* bests_h, long long* stats_h,
        int threads, int reps, float* ms_out, int chains_share_A)
{
    int8_t *A, *bests; int *s0, *flog; unsigned long long* seeds; long long *out, *stats;
    size_t asz = (size_t)P * n * n, fsz = (size_t)B * sweeps * n * 4;
    if (n > 32768) { fprintf(stderr, "n > 32768 not supported (int16 fields)\n"); return -4; }
    if (cudaMalloc(&A, asz) || cudaMalloc(&s0, (size_t)B * n * 4) || cudaMalloc(&seeds, (size_t)B * 8) ||
        cudaMalloc(&out, (size_t)B * 8) || cudaMalloc(&stats, (size_t)B * 16) || cudaMalloc(&bests, (size_t)B * n) ||
        cudaMalloc(&flog, fsz)) {
        fprintf(stderr, "cudaMalloc failed: %s\n", cudaGetErrorString(cudaGetLastError())); return -1; }
    cudaMemcpy(A, A_h, asz, cudaMemcpyHostToDevice);
    cudaMemcpy(s0, s0_h, (size_t)B * n * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(seeds, seeds_h, (size_t)B * 8, cudaMemcpyHostToDevice);
    size_t smem = (size_t)n * 3 + 16;
    if (smem > 48 * 1024) cudaFuncSetAttribute(sa_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
    long long stride = chains_share_A ? 0 : (long long)n * n;
    if (!chains_share_A && P != B) { fprintf(stderr, "P must equal B unless chains_share_A\n"); return -2; }
    cudaEvent_t e0, e1; cudaEventCreate(&e0); cudaEventCreate(&e1);
    for (int r = 0; r < reps; r++) {
        cudaEventRecord(e0);
        sa_kernel<<<B, threads, smem>>>(A, stride, n, s0, sweeps, T0, T1, order, seeds, out, bests, flog, stats);
        cudaEventRecord(e1); cudaEventSynchronize(e1);
        cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess) { fprintf(stderr, "kernel: %s\n", cudaGetErrorString(err)); return -3; }
        cudaEventElapsedTime(&ms_out[r], e0, e1);
    }
    cudaMemcpy(out_h, out, (size_t)B * 8, cudaMemcpyDeviceToHost);
    cudaMemcpy(bests_h, bests, (size_t)B * n, cudaMemcpyDeviceToHost);
    cudaMemcpy(stats_h, stats, (size_t)B * 16, cudaMemcpyDeviceToHost);
    cudaFree(A); cudaFree(s0); cudaFree(seeds); cudaFree(out); cudaFree(stats); cudaFree(bests); cudaFree(flog);
    return 0;
}
