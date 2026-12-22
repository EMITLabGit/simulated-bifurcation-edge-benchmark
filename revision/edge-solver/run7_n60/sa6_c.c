// Optimized single-chain simulated annealing (SA) for MaxCut on a 0/1 int8 adjacency matrix, one CPU core.
// Two proposal orders (argument `order`), both Metropolis with the best cut seen returned:
//   order 0 "random-site": heuristics.sa (the paper's x86 SA). One uniformly random site per step,
//            geometric schedule per step, T_t = T0 * rho^t, rho = (T1/T0)^(1/(sweeps*N-1)).
//   order 1 "sequential" : sites visited in order 0..N-1 each sweep (as in run 5a's sa_c.c), one
//            temperature per sweep, T_k = T0 * (T1/T0)^(k/(sweeps-1)) (T1 if sweeps == 1).
// Random numbers come from a fixed, portable stream (splitmix64) so that refsa.py reproduces every
// proposal and every accept/reject exactly:
//   order 0: r = next(); i = ((r >> 32) * n) >> 32.          both: d = s_i h_i (cut gain of flipping i);
//   accept if d >= 0, else u = (next() >> 11) * 2^-53 and accept if u < exp(d / T).
//   accept: h -= 2 s_i A[i,:] (int16 lanes), s_i = -s_i, cut += d.
// The best spins are not copied on every improvement (that would double the cost of an accepted flip
// early in the schedule). Each accepted flip is logged and the best state is rebuilt at the end by
// undoing the flips after the best point. The rebuild is inside the timed call.
#include <stdint.h>
#include <string.h>
#include <math.h>

static inline uint64_t splitmix64(uint64_t *x) {
    uint64_t z = (*x += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

// A: n*n int8 (0/1, symmetric, zero diagonal). s: in = start spins (+-1), out = best spins.
// h: int16[n] scratch (|h_i| <= degree < 32768, so n <= 32768), flog: int32[sweeps*n] scratch. stats (may be NULL): [accepted, best_at_accept].
int64_t sa_c(const int8_t *restrict A, int n, int32_t *restrict s, int sweeps, double T0, double T1,
             uint64_t seed, int order, int16_t *restrict h, int32_t *restrict flog, int64_t *restrict stats)
{
    if (n > 32768) return -1;
    int64_t tot = 0, cut = 0;
    for (int i = 0; i < n; i++) {
        int32_t acc = 0, t = 0; const int8_t *r = A + (size_t)i * n;
        for (int j = 0; j < n; j++) { acc += r[j] * s[j]; t += r[j]; }
        h[i] = (int16_t)acc; tot += t; cut -= (int64_t)s[i] * acc;
    }
    cut = (tot + cut) / 4;
    int64_t best = cut, nacc = 0, best_k = 0;
    const int64_t total = (int64_t)sweeps * n;
    uint64_t st = seed;
#define SA_ACCEPT(i, T) do {                                                                          \
        int32_t si = s[i], d = si * h[i]; int ok = d >= 0;                                            \
        if (!ok) { double u = (double)(splitmix64(&st) >> 11) * 0x1.0p-53; ok = u < exp((double)d / (T)); } \
        if (ok) {                                                                                     \
            const int8_t *restrict row = A + (size_t)(i) * n;                                         \
            if (si > 0) for (int j = 0; j < n; j++) h[j] = (int16_t)(h[j] - 2 * row[j]);              \
            else        for (int j = 0; j < n; j++) h[j] = (int16_t)(h[j] + 2 * row[j]);              \
            s[i] = -si; cut += d; flog[nacc++] = (i);                                                 \
            if (cut > best) { best = cut; best_k = nacc; }                                            \
        } } while (0)
    if (order == 0) {
        const double rho = pow(T1 / T0, 1.0 / (double)(total - 1 > 1 ? total - 1 : 1));
        double T = T0;
        for (int64_t t = 0; t < total; t++) {
            uint64_t r = splitmix64(&st);
            int i = (int)(((r >> 32) * (uint64_t)n) >> 32);
            SA_ACCEPT(i, T);
            T *= rho;
        }
    } else {
        for (int k = 0; k < sweeps; k++) {
            const double T = sweeps > 1 ? T0 * pow(T1 / T0, (double)k / (double)(sweeps - 1)) : T1;
            for (int i = 0; i < n; i++) SA_ACCEPT(i, T);
        }
    }
#undef SA_ACCEPT
    // rebuild the best state: undo the accepted flips after the best point (cheaper than replaying from s0
    // when the best is late, and exact either way since flips commute)
    for (int64_t k = nacc - 1; k >= best_k; k--) s[flog[k]] = -s[flog[k]];
    if (stats) { stats[0] = nacc; stats[1] = best_k; }
    return best;
}
