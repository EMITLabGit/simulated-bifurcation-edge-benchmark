// Batched 1-flip tabu search for 0/1 MaxCut on GPU, one thread block per chain (ABS-style).
// Algorithm and tie-breaking are identical to tabu_c.c / heuristics.tabu: each move picks the first
// index of the maximum allowed cut gain d_i = s_i h_i (allowed: not tabu, or cut+d > best); the
// local fields h = A s are updated in O(N) from one row of A. Given the same start spins and
// tenure-random array, every chain reproduces the CPU trajectory exactly (used as the self-check).
// h, s, until live in shared memory; A (int8) is read from global memory/L2, one row per move.
// One __syncthreads per move: per-warp (gain, index, sign) keys go to a double-buffered array and
// every thread reduces the warp partials itself.
#include <cstdint>
#include <cstdio>
#include <cuda_runtime.h>
#define NEGV (-(1 << 30))
#define MAXW 32

__device__ __forceinline__ unsigned long long mkkey(int v, int idx, int sgn) {
    // larger gain first; among equal gains the smaller index wins; low bit carries s_idx (>0)
    return ((unsigned long long)(unsigned)(v + (1 << 30)) << 32) |
           ((unsigned long long)(0x3FFFFFFFu - (unsigned)idx) << 1) | (unsigned)(sgn > 0);
}

extern "C" __global__ void tabu_kernel(const int8_t* __restrict__ A, long long a_stride, int n,
        const int* __restrict__ s0, int moves, int tenure, const int* __restrict__ trand,
        const long long* __restrict__ cps, int ncp, long long* __restrict__ out,
        int8_t* __restrict__ bests)
{
    extern __shared__ unsigned char sm[];
    int* h = (int*)sm;                       // n
    int* until = h + n;                      // n
    unsigned long long* part = (unsigned long long*)(until + n);   // 2 * MAXW, 8B aligned
    signed char* s = (signed char*)(part + 2 * MAXW);   // n
    const int b = blockIdx.x, tid = threadIdx.x, nt = blockDim.x, lane = tid & 31, wid = tid >> 5;
    const int nw = (nt + 31) >> 5;
    const int8_t* Ab = A + (long long)b * a_stride;   // a_stride = n*n: one problem per block; 0: replicas share A
    const int* sb = s0 + (long long)b * n;
    const int* tr = trand + (long long)b * moves;
    int8_t* bs = bests + (long long)b * n;
    for (int j = tid; j < n; j += nt) { s[j] = (signed char)sb[j]; until[j] = 0; }
    __syncthreads();
    // h = A s, warp per row (coalesced); also edge count and cut
    long long tot_l = 0, sh_l = 0;
    for (int i = wid; i < n; i += nw) {
        const int8_t* r = Ab + (long long)i * n;
        int acc = 0, t = 0;
        for (int j = lane; j < n; j += 32) { int a = r[j]; acc += a * s[j]; t += a; }
        for (int o = 16; o; o >>= 1) { acc += __shfl_xor_sync(0xffffffffu, acc, o); t += __shfl_xor_sync(0xffffffffu, t, o); }
        if (lane == 0) { h[i] = acc; tot_l += t; sh_l += (long long)s[i] * acc; }
    }
    // block-reduce tot and sum(s h) through part[] (reuse as scratch)
    __shared__ long long red[2][MAXW];
    if (lane == 0) { red[0][wid] = tot_l; red[1][wid] = sh_l; }
    __syncthreads();
    long long tot = 0, shs = 0;
    for (int w = 0; w < nw; w++) { tot += red[0][w]; shs += red[1][w]; }
    long long cut = (tot - shs) / 4, best = cut;
    for (int j = tid; j < n; j += nt) bs[j] = s[j];
    int k = 0;
    int bi = -1, c = 0;
    long long thr = 0;
    for (int m = 0; m < moves; m++) {
        const int8_t* row = (bi >= 0) ? Ab + (long long)bi * n : nullptr;
        unsigned long long kmax = 0;
        int th = thr > (1 << 29) ? (1 << 29) : (int)thr;
        for (int j = tid; j < n; j += nt) {
            int hj = h[j], sj = s[j], uj = until[j];
            if (row) {
                hj += c * (int)row[j]; h[j] = hj;
                if (j == bi) { sj = -sj; s[j] = (signed char)sj; uj = m - 1 + tenure + tr[m - 1]; until[j] = uj; }
            }
            int d = sj * hj;
            int v = (uj <= m || d > th) ? d : NEGV;
            unsigned long long key = mkkey(v, j, sj);
            kmax = key > kmax ? key : kmax;
        }
        for (int o = 16; o; o >>= 1) { unsigned long long q = __shfl_xor_sync(0xffffffffu, kmax, o); kmax = q > kmax ? q : kmax; }
        if (lane == 0) part[(m & 1) * MAXW + wid] = kmax;
        __syncthreads();
        unsigned long long K = 0;
        for (int w = 0; w < nw; w++) { unsigned long long q = part[(m & 1) * MAXW + w]; K = q > K ? q : K; }
        int mx = (int)(K >> 32) - (1 << 30);
        bi = 0x3FFFFFFF - (int)((K & 0xFFFFFFFFull) >> 1);
        int si = (K & 1ull) ? 1 : -1;
        c = -2 * si;
        cut += mx;
        if (cut > best) {
            best = cut;
            for (int j = tid; j < n; j += nt) bs[j] = (j == bi) ? (int8_t)(-si) : s[j];
        }
        thr = best - cut;
        if (tid == 0) while (k < ncp && cps[k] == m + 1) { out[(long long)b * ncp + k] = best; k++; }
    }
    // note: s[] for the owner of bi is flipped lazily; bests[] already holds the best spins
}

// Host API (ctypes). Copies inputs once, runs the kernel reps times, returns per-rep kernel ms.
extern "C" int tabu_gpu_run(const int8_t* A_h, int P, int n, const int* s0_h, int B, int moves, int tenure,
        const int* trand_h, const long long* cps_h, int ncp, long long* out_h, int8_t* bests_h,
        int threads, int reps, float* ms_out, int replicas_share_A)
{
    int8_t *A, *bests; int *s0, *trand; long long *cps, *out;
    size_t asz = (size_t)P * n * n;
    if (cudaMalloc(&A, asz) || cudaMalloc(&s0, (size_t)B * n * 4) || cudaMalloc(&trand, (size_t)B * moves * 4) ||
        cudaMalloc(&cps, ncp * 8) || cudaMalloc(&out, (size_t)B * ncp * 8) || cudaMalloc(&bests, (size_t)B * n)) {
        fprintf(stderr, "cudaMalloc failed: %s\n", cudaGetErrorString(cudaGetLastError())); return -1; }
    cudaMemcpy(A, A_h, asz, cudaMemcpyHostToDevice);
    cudaMemcpy(s0, s0_h, (size_t)B * n * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(trand, trand_h, (size_t)B * moves * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(cps, cps_h, ncp * 8, cudaMemcpyHostToDevice);
    size_t smem = (size_t)n * 8 + 2 * MAXW * 8 + n + 16;
    if (smem > 48 * 1024) cudaFuncSetAttribute(tabu_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
    long long stride = replicas_share_A ? 0 : (long long)n * n;
    if (!replicas_share_A && P != B) { fprintf(stderr, "P must equal B unless replicas_share_A\n"); return -2; }
    cudaEvent_t e0, e1; cudaEventCreate(&e0); cudaEventCreate(&e1);
    for (int r = 0; r < reps; r++) {
        cudaEventRecord(e0);
        tabu_kernel<<<B, threads, smem>>>(A, stride, n, s0, moves, tenure, trand, cps, ncp, out, bests);
        cudaEventRecord(e1); cudaEventSynchronize(e1);
        cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess) { fprintf(stderr, "kernel: %s\n", cudaGetErrorString(err)); return -3; }
        cudaEventElapsedTime(&ms_out[r], e0, e1);
    }
    cudaMemcpy(out_h, out, (size_t)B * ncp * 8, cudaMemcpyDeviceToHost);
    cudaMemcpy(bests_h, bests, (size_t)B * n, cudaMemcpyDeviceToHost);
    cudaFree(A); cudaFree(s0); cudaFree(trand); cudaFree(cps); cudaFree(out); cudaFree(bests);
    return 0;
}
