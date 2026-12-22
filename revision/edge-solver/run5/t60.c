// Batch driver for small-N tabu timing without Python call overhead: runs reps x G solves back to back
// on the calling thread and returns elapsed ns per solve. Start spins s0 are (reps*G, n); trand (reps*G, moves).
#include "tabu_c.c"
#include <time.h>
#include <stdlib.h>
double tabu_batch(const int8_t *A, int G, int n, const int32_t *s0, int reps, int moves, int tenure,
                  const int32_t *trand, int64_t *best_out)
{
    int32_t *s = malloc(n * 4), *h = malloc(n * 4), *u = malloc(n * 4), *b = malloc(n * 4);
    int64_t cp = moves, o; struct timespec t0, t1;
    clock_gettime(CLOCK_MONOTONIC, &t0);
    for (int r = 0; r < reps; r++)
        for (int g = 0; g < G; g++) {
            size_t k = (size_t)r * G + g;
            memcpy(s, s0 + k * n, n * 4);
            best_out[k] = tabu_c(A + (size_t)g * n * n, n, s, moves, tenure, trand + k * moves, &cp, 1, &o, h, u, b);
        }
    clock_gettime(CLOCK_MONOTONIC, &t1);
    free(s); free(h); free(u); free(b);
    return ((t1.tv_sec - t0.tv_sec) * 1e9 + (t1.tv_nsec - t0.tv_nsec)) / ((double)reps * G);
}
