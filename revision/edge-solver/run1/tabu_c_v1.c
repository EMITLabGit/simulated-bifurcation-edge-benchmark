// Optimized 1-flip tabu MaxCut on 0/1 int8 adjacency. Same algorithm and tie-break as heuristics.tabu
// (first index of the max allowed gain, aspiration if cut+d > best). Tenure randomness comes from a
// caller array so runs are reproducible across implementations. All 32-bit lanes so the fused
// update+score+max loop auto-vectorizes (NEON on Arm, AVX2 on x86).
#include <stdint.h>
#include <string.h>
#define NEG (-(1 << 30))
int64_t tabu_c(const int8_t *restrict A, int n, int32_t *restrict s, int moves, int tenure,
               const int32_t *restrict trand, const int64_t *restrict cps, int ncp, int64_t *restrict out,
               int32_t *restrict h, int32_t *restrict until, int32_t *restrict bests)
{
    int64_t tot = 0, cut = 0;
    for (int i = 0; i < n; i++) {
        int32_t acc = 0, t = 0; const int8_t *r = A + (size_t)i * n;
        for (int j = 0; j < n; j++) { acc += r[j] * s[j]; t += r[j]; }
        h[i] = acc; tot += t; cut -= (int64_t)s[i] * acc; until[i] = 0;
    }
    cut = (tot + cut) / 4;
    int64_t best = cut; memcpy(bests, s, n * sizeof(int32_t));
    int k = 0;
    int32_t thr = 0, mx = NEG;
    for (int i = 0; i < n; i++) { int32_t d = s[i] * h[i]; int32_t v = (until[i] <= 0 || d > thr) ? d : NEG; mx = v > mx ? v : mx; }
    for (int m = 0; m < moves; m++) {
        int bi = 0;
        for (int i = 0; i < n; i++) {
            int32_t d = s[i] * h[i]; int32_t v = (until[i] <= m || d > thr) ? d : NEG;
            if (v == mx) { bi = i; break; }
        }
        int32_t si = s[bi], c = -2 * si;
        s[bi] = -si; cut += mx;
        until[bi] = m + tenure + trand[m];
        if (cut > best) { best = cut; memcpy(bests, s, n * sizeof(int32_t)); }
        int64_t t64 = best - cut; thr = t64 > (1 << 29) ? (1 << 29) : (int32_t)t64;
        const int32_t m1 = m + 1, th = thr;
        const int8_t *restrict row = A + (size_t)bi * n;
        int32_t lmx = NEG;
        for (int j = 0; j < n; j++) {
            int32_t hj = h[j] + c * (int32_t)row[j]; h[j] = hj;
            int32_t d = s[j] * hj;
            int32_t ok = (until[j] <= m1) | (d > th);
            int32_t v = ok ? d : NEG;
            lmx = v > lmx ? v : lmx;
        }
        mx = lmx;
        while (k < ncp && cps[k] == m + 1) out[k++] = best;
    }
    memcpy(s, bests, n * sizeof(int32_t));
    return best;
}
