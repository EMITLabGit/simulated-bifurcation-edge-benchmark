#include <stdint.h>
#include <string.h>
#include <math.h>
static inline uint64_t xs(uint64_t *x) { uint64_t z = *x; z ^= z >> 12; z ^= z << 25; z ^= z >> 27; *x = z; return z * 2685821657736338717ULL; }
int64_t sa_c(const int8_t *restrict A, int n, int32_t *restrict s, int sweeps, double T0, double T1,
             uint64_t seed, int32_t *restrict h, int32_t *restrict bests)
{
    int64_t tot = 0, cut = 0;
    for (int i = 0; i < n; i++) {
        int32_t acc = 0, t = 0; const int8_t *r = A + (size_t)i * n;
        for (int j = 0; j < n; j++) { acc += r[j] * s[j]; t += r[j]; }
        h[i] = acc; tot += t; cut -= (int64_t)s[i] * acc;
    }
    cut = (tot + cut) / 4;
    int64_t best = cut; memcpy(bests, s, n * sizeof(int32_t));
    uint64_t x = seed * 0x9E3779B97F4A7C15ULL + 0x2545F4914F6CDD1DULL;
    for (int sw = 0; sw < sweeps; sw++) {
        double T = sweeps > 1 ? T0 * pow(T1 / T0, (double)sw / (sweeps - 1)) : T1;
        float invT = (float)(1.0 / T);
        for (int i = 0; i < n; i++) {
            int32_t d = s[i] * h[i];
            if (d < 0) { float u = (float)(xs(&x) >> 40) * (1.0f / 16777216.0f); if (u >= expf((float)d * invT)) continue; }
            int32_t c = -2 * s[i]; s[i] = -s[i]; cut += d;
            const int8_t *restrict row = A + (size_t)i * n;
            for (int j = 0; j < n; j++) h[j] += c * (int32_t)row[j];
            if (cut > best) { best = cut; memcpy(bests, s, n * sizeof(int32_t)); }
        }
    }
    memcpy(s, bests, n * sizeof(int32_t));
    return best;
}
