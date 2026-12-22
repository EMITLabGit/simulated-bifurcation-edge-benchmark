// Batch drivers for the 60-node task: run reps x G solves back to back on the calling thread, no Python
// overhead per solve, and return elapsed ns per solve. Problem k = r*G + g uses start spins s0[k] and
// (SA) RNG seed seed0 + k or (tabu) tenure randomness trand[k] (as run 5's t60.c).
#include "tabu_c.c"
#include "sa6_c.c"
#include <time.h>
#include <stdlib.h>
static double now_ns(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec * 1e9 + t.tv_nsec; }
double sa_batch(const int8_t *A, int G, int n, const int32_t *s0, int reps, int sweeps, double T0, double T1,
                uint64_t seed0, int order, int64_t *best_out, int32_t *spins_out)
{
    int32_t *s = malloc(n * 4), *flog = malloc((size_t)sweeps * n * 4); int16_t *h = malloc(n * 2);
    double t0 = now_ns();
    for (int r = 0; r < reps; r++)
        for (int g = 0; g < G; g++) {
            size_t k = (size_t)r * G + g;
            memcpy(s, s0 + k * n, n * 4);
            best_out[k] = sa_c(A + (size_t)g * n * n, n, s, sweeps, T0, T1, seed0 + k, order, h, flog, 0);
            if (spins_out) memcpy(spins_out + k * n, s, n * 4);
        }
    double t1 = now_ns();
    free(s); free(flog); free(h);
    return (t1 - t0) / ((double)reps * G);
}
double tabu_batch(const int8_t *A, int G, int n, const int32_t *s0, int reps, int moves, int tenure,
                  const int32_t *trand, int64_t *best_out)
{
    int32_t *s = malloc(n * 4), *h = malloc(n * 4), *u = malloc(n * 4), *b = malloc(n * 4);
    int64_t cp = moves, o;
    double t0 = now_ns();
    for (int r = 0; r < reps; r++)
        for (int g = 0; g < G; g++) {
            size_t k = (size_t)r * G + g;
            memcpy(s, s0 + k * n, n * 4);
            best_out[k] = tabu_c(A + (size_t)g * n * n, n, s, moves, tenure, trand + k * moves, &cp, 1, &o, h, u, b);
        }
    double t1 = now_ns();
    free(s); free(h); free(u); free(b);
    return (t1 - t0) / ((double)reps * G);
}
