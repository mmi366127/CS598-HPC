/* Distributed driver.
 * usage: poisson_mpi [N=256] [method=jacobi|cg|jpcg|cpcg] [rtol=1e-10] [maxit=10000]
 *                    [grid=auto|PXxPY] [reps=1] [nc=16] [csv=FILE]
 * Runs the solve `reps` times and reports the fastest.  rtol=0 runs exactly maxit iterations (for
 * timing per iteration).  One line from rank 0; times are the maximum over ranks. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include "dist.h"
#include "coarse.h"
#include "msg.h"

#define NT 15

static void gmax(double *v, int m)            /* max over ranks via a sum-allreduce of a P x m table */
{
    int P = num_ranks(), p = msg_rank();
    double *a = calloc(2 * (size_t)P * m, sizeof(double)), *b = a + (size_t)P * m;
    for (int i = 0; i < m; i++) a[(size_t)i * P + p] = v[i];
    gsum_double(a, b, P * m);
    for (int i = 0; i < m; i++) {
        double mx = -INFINITY;
        for (int r = 0; r < P; r++) mx = fmax(mx, b[(size_t)i * P + r]);
        v[i] = mx;
    }
    free(a);
}

int main(int argc, char **argv)
{
    msg_init(&argc, &argv);
    int N = argc > 1 ? atoi(argv[1]) : 256;
    const char *ms = argc > 2 ? argv[2] : "jpcg";
    double rtol = argc > 3 ? atof(argv[3]) : 1e-10;
    int maxit = argc > 4 ? atoi(argv[4]) : 10000;
    const char *gs = argc > 5 ? argv[5] : "auto";
    int reps = argc > 6 ? atoi(argv[6]) : 1;
    int nc = argc > 7 ? atoi(argv[7]) : 16;
    const char *csv = argc > 8 ? argv[8] : NULL;
    int rank = msg_rank(), P = num_ranks();
    int method = !strcmp(ms, "jacobi") ? 0 : !strcmp(ms, "cg") ? 1 : !strcmp(ms, "jpcg") ? 2 : 3;
    pc_t pc = method == 1 ? PC_NONE : method == 2 ? PC_JACOBI : PC_COARSE;

    prob2 prob = prob_make(N);
    int dims[2];
    if (!strcmp(gs, "auto")) dist_choose_grid(prob.M, P, dims);
    else if (sscanf(gs, "%dx%d", &dims[0], &dims[1]) != 2 || dims[0] * dims[1] != P) {
        if (rank == 0) fprintf(stderr, "bad grid '%s' for %d ranks\n", gs, P);
        msg_finalize(); return 1;
    }
    dist_t D;
    dist_init(&D, &prob, dims);
    double *b = malloc(D.N * sizeof(double)), *u = malloc(D.N * sizeof(double));
    double *hist = malloc((maxit + 2) * sizeof(double));
    prob_rhs(&prob, D.i0, D.nx, D.j0, D.ny, b);

    pcg_info info = {0}, best_info = {0};
    double best[NT] = {1e300}, tt[NT], *rep_t = calloc(reps > 0 ? reps : 1, sizeof(double));
    if (getenv("PCG_WARMUP")) {                       /* untimed warm-up solve */
        memset(u, 0, D.N * sizeof(double));
        msg_barrier();
        if (method == 0) dist_jacobi(&D, b, u, 0.0, atoi(getenv("PCG_WARMUP")), hist, NULL);
        else dist_pcg(&D, b, u, pc, nc, 0.0, atoi(getenv("PCG_WARMUP")), hist, NULL);
    }
    for (int rep = 0; rep < reps; rep++) {
        memset(u, 0, D.N * sizeof(double));
        dist_times tm;
        msg_barrier();
        info = method == 0 ? dist_jacobi(&D, b, u, rtol, maxit, hist, &tm)
                           : dist_pcg(&D, b, u, pc, nc, rtol, maxit, hist, &tm);
        tt[0] = tm.total; tt[1] = tm.halo; tt[2] = tm.apply; tt[3] = tm.vec; tt[4] = tm.prec; tt[5] = tm.reduce;
        tt[6] = tm.h_pack; tt[7] = tm.h_wait; tt[8] = tm.h_unpack;
        tt[9] = tm.c_local; tt[10] = tm.c_reduce; tt[11] = tm.c_solve; tt[12] = tm.c_setup;
        gmax(tt, 13);
        rep_t[rep] = tt[0];
        if (tt[0] < best[0]) { memcpy(best, tt, sizeof best); best_info = info; }
    }
    info = best_info;

    double err = 0.0, st = 0.0, sg;
    for (int i = 0; i < D.nx; i++)
        for (int j = 0; j < D.ny; j++) {
            double v = u[(size_t)i * D.ny + j];
            err = fmax(err, fabs(v - ue((D.i0 + i + 1) * prob.h, (D.j0 + j + 1) * prob.h)));
            st += v * v;
        }
    gsum_double(&st, &sg, 1);
    gmax(&err, 1);
    double rn = dist_residual_norm(&D, b, u), bl = 0.0, bg;
    for (size_t i = 0; i < D.N; i++) bl += b[i] * b[i];
    gsum_double(&bl, &bg, 1);

    if (rank == 0) {
        int its = info.iters ? info.iters : 1;
        double flops = dist_flops_per_node(method) * (double)prob.M * prob.M * its;
        if (method == 3) flops += coarse_solve_flops(&(coarse_t){ .n = (nc - 1) * (nc - 1), .bw = nc }) * its;
        printf("N=%d P=%d grid=%dx%d method=%s nc=%d iters=%d converged=%d relres=%.3e true_relres=%.3e max_err=%.6e "
               "norm2=%.10e time=%.4e t_iter=%.4e t_halo=%.4e t_apply=%.4e t_vec=%.4e t_prec=%.4e t_reduce=%.4e "
               "h_pack=%.4e h_msgwait=%.4e h_unpack=%.4e c_local=%.4e c_reduce=%.4e c_solve=%.4e c_setup=%.4e gflops=%.4f\n",
               N, P, dims[0], dims[1], ms, method == 3 ? nc : 0, info.iters, info.converged, info.res / info.res0,
               rn / sqrt(bg), err, sqrt(sg), best[0], best[0] / its, best[1], best[2], best[3], best[4], best[5],
               best[6], best[7], best[8], best[9], best[10], best[11], best[12], flops / best[0] * 1e-9);
        printf("   t_reps:");
        for (int r = 0; r < reps; r++) printf(" %.4e", rep_t[r]);
        printf("\n");
        if (csv) {
            FILE *fp = fopen(csv, "w");
            fprintf(fp, "iter,residual\n");
            for (int k = 0; k <= info.iters; k++) fprintf(fp, "%d,%.16e\n", k, hist[k]);
            fclose(fp);
        }
    }
    dist_free(&D);
    free(b); free(u); free(hist);
    msg_finalize();
    return 0;
}
