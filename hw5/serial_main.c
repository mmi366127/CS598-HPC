/* Serial driver.
 * usage: poisson_serial [N=64] [method=jacobi|cg|jpcg|cpcg] [rtol=1e-10] [maxit=1000000] [nc=16] [csv=0|1] [kerr=0|1]
 * Prints one line.  With csv=1 writes convergence.csv (k, ||r_k||/||r_0||[, error vs reference]).
 * kerr=1 computes a reference solution (CG to 1e-15) and tracks the max-norm error history,
 * and also reports the iteration counts needed for 10^-d reduction of the residual and of the error. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include "problem.h"
#include "poisson.h"
#include "msg.h"

static int first_below(const double *h, int n, double thr)
{
    for (int k = 0; k <= n; k++) if (h[k] <= thr) return k;
    return -1;
}

int main(int argc, char **argv)
{
    msg_init(&argc, &argv);
    int N = argc > 1 ? atoi(argv[1]) : 64;
    const char *ms = argc > 2 ? argv[2] : "jacobi";
    double rtol = argc > 3 ? atof(argv[3]) : 1e-10;
    int maxit = argc > 4 ? atoi(argv[4]) : 1000000;
    int nc = argc > 5 ? atoi(argv[5]) : 16;
    int csv = argc > 6 ? atoi(argv[6]) : 0, kerr = argc > 7 ? atoi(argv[7]) : 0;
    prob2 P = prob_make(N); int M = P.M; size_t NN = (size_t)M * M;
    double *b = malloc(NN * sizeof(double)), *u = calloc(NN, sizeof(double));
    double *hist = malloc((maxit + 2) * sizeof(double)), *ehist = kerr ? malloc((maxit + 2) * sizeof(double)) : NULL;
    prob_rhs(&P, 0, M, 0, M, b);
    double *uref = NULL;
    if (kerr) {
        uref = calloc(NN, sizeof(double));
        double *hh = malloc((20000 + 1) * sizeof(double));
        pcg_solve(&P, b, uref, PC_JACOBI, 0, 1e-15, 20000, hh, NULL, NULL);
        free(hh);
    }
    double t0 = msg_wtime();
    pcg_info info;
    if (!strcmp(ms, "jacobi")) info = jacobi_solve(&P, b, u, rtol, maxit, hist, uref, ehist);
    else info = pcg_solve(&P, b, u, !strcmp(ms, "cg") ? PC_NONE : !strcmp(ms, "jpcg") ? PC_JACOBI : PC_COARSE,
                          nc, rtol, maxit, hist, uref, ehist);
    double t = msg_wtime() - t0;

    double err = 0.0, nrm = 0.0;
    for (int i = 0; i < M; i++)
        for (int j = 0; j < M; j++) {
            double v = u[(size_t)i * M + j];
            err = fmax(err, fabs(v - ue((i + 1) * P.h, (j + 1) * P.h)));
            nrm += v * v;
        }
    double kappa = prob_kappa(&P), bn = 0.0;
    for (size_t i = 0; i < NN; i++) bn += b[i] * b[i];
    printf("N=%d method=%s iters=%d converged=%d relres=%.3e true_relres=%.3e max_err_vs_ue=%.6e norm2=%.10e kappa=%.6e time=%.4f",
           N, ms, info.iters, info.converged, info.res / info.res0, residual_norm(&P, b, u) / sqrt(bn), err, sqrt(nrm), kappa, t);
    if (kerr) {
        /* iterations for 10^-d reduction: of the residual and of the error, d = 1..12 */
        printf(" kres:");
        for (int d = 1; d <= 12; d++) printf("%d,", first_below(hist, info.iters, pow(10.0, -d) * hist[0]));
        printf(" kerr:");
        for (int d = 1; d <= 12; d++) printf("%d,", first_below(ehist, info.iters, pow(10.0, -d) * ehist[0]));
    }
    printf("\n");
    if (csv) {
        FILE *fp = fopen("convergence.csv", "w");
        fprintf(fp, "iter,residual%s\n", kerr ? ",error" : "");
        for (int k = 0; k <= info.iters; k++) {
            fprintf(fp, "%d,%.16e", k, hist[k]);
            if (kerr) fprintf(fp, ",%.16e", ehist[k]);
            fprintf(fp, "\n");
        }
        fclose(fp);
    }
    msg_finalize();
    return 0;
}
