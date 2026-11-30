/* Memory-hierarchy bandwidth microbenchmark (no communication between ranks).
 * Every rank streams its own private working set of S bytes; S sweeps from 16 KB to 512 MB so that
 * the data sits in L1, L2, the shared L3, or DRAM.  Kernels:
 *   read  : sum of one array of S bytes                 (S bytes per sweep)
 *   triad : a = b + s*c on three arrays of S/3 bytes    (S bytes per sweep, STREAM convention,
 *                                                         write-allocate traffic not counted)
 * Prints one line per (kernel, S) from rank 0: aggregate bandwidth over all ranks (GB/s, 1e9 B/s)
 * = P * bytes / (maximum time over ranks), best of 3 trials, and the per-rank value.
 * usage: bench_bw [target_bytes_per_trial=2e9] */
#define _POSIX_C_SOURCE 200112L
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <immintrin.h>
#include "msg.h"

static volatile double sink;

/* AVX2 loads into 8 independent accumulators (n must be a multiple of 32 doubles), so the loop is
 * limited by load bandwidth, not by add latency.  The pointer is laundered through an empty asm every
 * sweep so the compiler cannot prove that the sweeps read the same data and collapse them. */
static double kern_read(const double *a, size_t n, int sweeps)
{
    __m256d c0 = _mm256_setzero_pd(), c1 = c0, c2 = c0, c3 = c0, c4 = c0, c5 = c0, c6 = c0, c7 = c0;
    for (int r = 0; r < sweeps; r++) {
        const double *p = a;
        __asm__ volatile("" : "+r"(p) : : "memory");
        for (size_t i = 0; i < n; i += 32) {
            c0 = _mm256_add_pd(c0, _mm256_load_pd(p + i));      c1 = _mm256_add_pd(c1, _mm256_load_pd(p + i + 4));
            c2 = _mm256_add_pd(c2, _mm256_load_pd(p + i + 8));  c3 = _mm256_add_pd(c3, _mm256_load_pd(p + i + 12));
            c4 = _mm256_add_pd(c4, _mm256_load_pd(p + i + 16)); c5 = _mm256_add_pd(c5, _mm256_load_pd(p + i + 20));
            c6 = _mm256_add_pd(c6, _mm256_load_pd(p + i + 24)); c7 = _mm256_add_pd(c7, _mm256_load_pd(p + i + 28));
        }
    }
    c0 = _mm256_add_pd(_mm256_add_pd(c0, c1), _mm256_add_pd(c2, c3));
    c4 = _mm256_add_pd(_mm256_add_pd(c4, c5), _mm256_add_pd(c6, c7));
    c0 = _mm256_add_pd(c0, c4);
    double t[4]; _mm256_storeu_pd(t, c0);
    return t[0] + t[1] + t[2] + t[3];
}

static void kern_triad(double *a0, const double *b0, const double *c0, size_t n, int sweeps, double s)
{
    for (int r = 0; r < sweeps; r++) {
        double *restrict a = a0; const double *restrict b = b0, *restrict c = c0;
        __asm__ volatile("" : "+r"(a), "+r"(b), "+r"(c) : : "memory");
        for (size_t i = 0; i < n; i++) a[i] = b[i] + s * c[i];
        s = -s;
    }
}

static double gmax1(double v)
{
    int P = num_ranks(), p = msg_rank();
    double *a = calloc(2 * (size_t)P, sizeof(double)), mx = -1e300;
    a[p] = v;
    gsum_double(a, a + P, P);
    for (int r = 0; r < P; r++) mx = fmax(mx, a[P + r]);
    free(a);
    return mx;
}

int main(int argc, char **argv)
{
    msg_init(&argc, &argv);
    double target = argc > 1 ? atof(argv[1]) : 2e9;
    int P = num_ranks(), rank = msg_rank();
    size_t smax = (size_t)512 << 20;
    double *buf;                                            /* one block: read uses it whole, triad splits it in three */
    if (posix_memalign((void **)&buf, 64, smax + 64)) { fprintf(stderr, "alloc failed\n"); return 1; }
    memset(buf, 0, smax);
    for (size_t i = 0; i < smax / sizeof(double); i++) buf[i] = 1.0 + 1e-9 * (double)(i % 1000);
    if (rank == 0) printf("# P=%d  columns: kernel bytes_per_rank agg_GBs per_rank_GBs\n", P);
    for (int e = 14; e <= 29; e++) for (int h = 0; h < 2; h++) {
        size_t S = ((size_t)1 << e) + (h ? ((size_t)1 << e) / 2 : 0);
        S &= ~(size_t)63;
        if (S > smax) continue;
        for (int k = 0; k < 2; k++) {
            size_t n = k == 0 ? S / sizeof(double) / 32 * 32 : S / 3 / sizeof(double) / 4 * 4;
            double sweep_bytes = (k == 0 ? 1.0 : 3.0) * (double)n * sizeof(double);   /* exact bytes per sweep */
            int sweeps = (int)fmax(1.0, target / sweep_bytes);
            double best = 1e300;
            for (int t = 0; t < 3; t++) {
                msg_barrier();
                double t0 = msg_wtime();
                if (k == 0) sink = kern_read(buf, n, sweeps);
                else kern_triad(buf, buf + n, buf + 2 * n, n, sweeps, 1.0000001);
                double dt = gmax1(msg_wtime() - t0);
                if (dt < best) best = dt;
            }
            double bytes = sweep_bytes * sweeps;    /* per rank */
            if (rank == 0)
                printf("%s %zu %.2f %.2f\n", k == 0 ? "read" : "triad", (size_t)sweep_bytes, P * bytes / best / 1e9, bytes / best / 1e9);
        }
    }
    free(buf);
    msg_finalize();
    return 0;
}
