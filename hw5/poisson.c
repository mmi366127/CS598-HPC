#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include "problem.h"
#include "coarse.h"
#include "poisson.h"

/* padded index: (i,j) in [-1,M] */
#define PX(M, i, j) ((size_t)((i) + 1) * ((M) + 2) + (size_t)((j) + 1))

static double dot(size_t N, const double *a, const double *b)
{
    double s = 0.0;
    for (size_t i = 0; i < N; i++) s += a[i] * b[i];
    return s;
}

static double maxdiff(size_t N, const double *a, const double *b)
{
    double m = 0.0;
    for (size_t i = 0; i < N; i++) m = fmax(m, fabs(a[i] - b[i]));
    return m;
}

static void unpad(int M, const double *p, double *u)
{
    for (int i = 0; i < M; i++) memcpy(&u[(size_t)i * M], &p[PX(M, i, 0)], M * sizeof(double));
}

/* q = A p, p padded (ghosts zero), q compact; returns nothing */
static void apply_A(const prob2 *P, const double *p, double *q)
{
    int M = P->M; double c = 1.0 / (P->h * P->h);
    for (int i = 0; i < M; i++) {
        const double *pp = &p[PX(M, i, 0)];
        for (int j = 0; j < M; j++)
            q[(size_t)i * M + j] = c * (4.0 * pp[j] - pp[j - (M + 2)] - pp[j + (M + 2)] - pp[j - 1] - pp[j + 1]);
    }
}

double residual_norm(const prob2 *P, const double *b, const double *u)
{
    int M = P->M; size_t N = (size_t)M * M;
    double *p = calloc((size_t)(M + 2) * (M + 2), sizeof(double)), *q = malloc(N * sizeof(double));
    for (int i = 0; i < M; i++) memcpy(&p[PX(M, i, 0)], &u[(size_t)i * M], M * sizeof(double));
    apply_A(P, p, q);
    double s = 0.0;
    for (size_t i = 0; i < N; i++) s += (b[i] - q[i]) * (b[i] - q[i]);
    free(p); free(q);
    return sqrt(s);
}

pcg_info jacobi_solve(const prob2 *P, const double *b, double *u, double rtol, int maxit,
                      double *hist, const double *uref, double *ehist)
{
    int M = P->M; size_t N = (size_t)M * M, NP = (size_t)(M + 2) * (M + 2);
    double h2 = P->h * P->h;
    double *A = calloc(NP, sizeof(double)), *B = calloc(NP, sizeof(double)), *hb = malloc(N * sizeof(double));
    double *tmp = uref ? malloc(N * sizeof(double)) : NULL;
    for (size_t i = 0; i < N; i++) hb[i] = h2 * b[i];
    for (int i = 0; i < M; i++) memcpy(&A[PX(M, i, 0)], &u[(size_t)i * M], M * sizeof(double));
    pcg_info info = {0, 0.0, 0.0, 0};
    int k;
    for (k = 0; k < maxit; k++) {
        double nrm = 0.0;
        for (int i = 0; i < M; i++) {
            const double *a = &A[PX(M, i, 0)]; double *o = &B[PX(M, i, 0)]; const double *bb = &hb[(size_t)i * M];
            for (int j = 0; j < M; j++) {
                double rs = bb[j] - 4.0 * a[j] + (a[j - (M + 2)] + a[j + (M + 2)] + a[j - 1] + a[j + 1]);
                nrm += rs * rs;
                o[j] = a[j] + 0.25 * rs;
            }
        }
        double res = sqrt(nrm) / h2;
        if (k == 0) info.res0 = res;
        info.res = res;
        if (hist) hist[k] = res;
        if (uref) { unpad(M, A, tmp); ehist[k] = maxdiff(N, tmp, uref); }
        if (res <= rtol * info.res0) { info.converged = 1; break; }        /* A holds u_k */
        double *t = A; A = B; B = t;
    }
    info.iters = k;
    if (!info.converged) {                       /* ran out of iterations: record the last known entries */
        if (hist) hist[k] = info.res;
        if (uref) { unpad(M, A, tmp); ehist[k] = maxdiff(N, tmp, uref); }
    }
    unpad(M, A, u);
    free(A); free(B); free(hb); free(tmp);
    return info;
}

pcg_info pcg_solve(const prob2 *P, const double *b, double *u, pc_t pc, int nc, double rtol,
                   int maxit, double *hist, const double *uref, double *ehist)
{
    int M = P->M; size_t N = (size_t)M * M, NP = (size_t)(M + 2) * (M + 2);
    double h2 = P->h * P->h, dinv = h2 / 4.0;
    double *r = malloc(N * sizeof(double)), *q = malloc(N * sizeof(double));
    double *zb = pc == PC_NONE ? NULL : malloc(N * sizeof(double)), *z = pc == PC_NONE ? r : zb;
    double *p = calloc(NP, sizeof(double)), *cv = NULL;
    coarse_t C; memset(&C, 0, sizeof C);
    if (pc == PC_COARSE) {
        if (coarse_setup(&C, P->N, nc, P->h)) { fprintf(stderr, "coarse_setup failed (N=%d nc=%d)\n", P->N, nc); exit(1); }
        cv = malloc((size_t)C.mc * C.mc * sizeof(double));
    }
    pcg_info info = {0, 0.0, 0.0, 0};
#define PRECOND() do { \
        if (pc != PC_NONE) for (size_t i_ = 0; i_ < N; i_++) z[i_] = dinv * r[i_]; \
        if (pc == PC_COARSE) { \
            memset(cv, 0, (size_t)C.mc * C.mc * sizeof(double)); \
            coarse_restrict(&C, 0, M, 0, M, r, cv); coarse_solve(&C, cv); \
            coarse_prolong_add(&C, 0, M, 0, M, cv, z); } } while (0)

    for (int i = 0; i < M; i++) memcpy(&p[PX(M, i, 0)], &u[(size_t)i * M], M * sizeof(double));
    apply_A(P, p, q);
    for (size_t i = 0; i < N; i++) r[i] = b[i] - q[i];
    PRECOND();
    for (int i = 0; i < M; i++) memcpy(&p[PX(M, i, 0)], &z[(size_t)i * M], M * sizeof(double));
    double rz = dot(N, r, z);
    info.res0 = info.res = sqrt(dot(N, r, r));
    if (hist) hist[0] = info.res;
    if (uref) ehist[0] = maxdiff(N, u, uref);
    while (info.iters < maxit && info.res > rtol * info.res0) {
        apply_A(P, p, q);
        double pq = 0.0;
        for (int i = 0; i < M; i++) { const double *pp = &p[PX(M, i, 0)]; for (int j = 0; j < M; j++) pq += pp[j] * q[(size_t)i * M + j]; }
        double alpha = rz / pq;
        for (int i = 0; i < M; i++) {
            const double *pp = &p[PX(M, i, 0)];
            for (int j = 0; j < M; j++) { size_t t = (size_t)i * M + j; u[t] += alpha * pp[j]; r[t] -= alpha * q[t]; }
        }
        PRECOND();
        double rz_new = dot(N, r, z), beta = rz_new / rz;
        rz = rz_new;
        for (int i = 0; i < M; i++) {
            double *pp = &p[PX(M, i, 0)];
            for (int j = 0; j < M; j++) pp[j] = z[(size_t)i * M + j] + beta * pp[j];
        }
        info.res = sqrt(dot(N, r, r));
        info.iters++;
        if (hist) hist[info.iters] = info.res;
        if (uref) ehist[info.iters] = maxdiff(N, u, uref);
    }
    info.converged = info.res <= rtol * info.res0;
    free(r); free(q); free(zb); free(p); free(cv);
    if (pc == PC_COARSE) coarse_free(&C);
    return info;
}
