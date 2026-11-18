#include <stdio.h>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include "msg.h"
#include "coarse.h"
#include "dist.h"

void dist_choose_grid(int M, int nranks, int dims[2])
{
    double best = 1e300;
    dims[0] = nranks; dims[1] = 1;
    for (int a = 1; a <= nranks; a++) {
        if (nranks % a) continue;
        int b = nranks / a;
        double s = (double)M * (1.0 / b + 1.0 / a);          /* halo perimeter per rank / M */
        if (s < best - 1e-12 || (fabs(s - best) <= 1e-12 && a >= b)) { best = s; dims[0] = a; dims[1] = b; }
    }
}

void dist_init(dist_t *D, const prob2 *P, const int dims[2])
{
    int r = msg_rank();
    D->P = *P;
    D->dims[0] = dims[0]; D->dims[1] = dims[1];
    D->coord[0] = r / dims[1]; D->coord[1] = r % dims[1];
    int ext[2], off[2];
    for (int d = 0; d < 2; d++) {
        int base = P->M / dims[d], rem = P->M % dims[d], c = D->coord[d];
        ext[d] = base + (c < rem);
        off[d] = c * base + (c < rem ? c : rem);
    }
    D->nx = ext[0]; D->ny = ext[1]; D->i0 = off[0]; D->j0 = off[1];
    D->N = (size_t)D->nx * D->ny;
    for (int f = 0; f < 4; f++) {
        int d = f / 2, c[2] = { D->coord[0], D->coord[1] };
        c[d] += (f % 2) ? 1 : -1;
        D->nbr[f] = (c[d] < 0 || c[d] >= dims[d]) ? -1 : c[0] * dims[1] + c[1];
    }
    for (int s = 0; s < 2; s++) {
        D->sbuf[s] = D->nbr[2 + s] >= 0 ? malloc(D->nx * sizeof(double)) : NULL;
        D->rbuf[s] = D->nbr[2 + s] >= 0 ? malloc(D->nx * sizeof(double)) : NULL;
    }
}

void dist_free(dist_t *D) { for (int s = 0; s < 2; s++) { free(D->sbuf[s]); free(D->rbuf[s]); } }

/* padded index of local node (i,j), i in [-1,nx], j in [-1,ny] */
#define PIDX(D, i, j) ((size_t)((i) + 1) * ((D)->ny + 2) + (size_t)((j) + 1))
#define SY(D) ((ptrdiff_t)((D)->ny + 2))

static double h_pack, h_wait, h_unpack;

/* exchange the ghost layer of padded p */
static void halo(const dist_t *D, double *p)
{
    int nx = D->nx, ny = D->ny;
    double t0 = msg_wtime(), t1;
    /* x faces: rows are contiguous in p, so they are sent and received in place */
    if (D->nbr[0] >= 0) irecv(D->nbr[0], &p[PIDX(D, -1, 0)], ny * (int)sizeof(double), 1);
    if (D->nbr[1] >= 0) irecv(D->nbr[1], &p[PIDX(D, nx, 0)], ny * (int)sizeof(double), 0);
    if (D->nbr[2] >= 0) irecv(D->nbr[2], D->rbuf[0], nx * (int)sizeof(double), 3);
    if (D->nbr[3] >= 0) irecv(D->nbr[3], D->rbuf[1], nx * (int)sizeof(double), 2);
    if (D->nbr[0] >= 0) isend(D->nbr[0], &p[PIDX(D, 0, 0)], ny * (int)sizeof(double), 0);
    if (D->nbr[1] >= 0) isend(D->nbr[1], &p[PIDX(D, nx - 1, 0)], ny * (int)sizeof(double), 1);
    for (int s = 0; s < 2; s++)
        if (D->nbr[2 + s] >= 0) {
            const double *q = &p[PIDX(D, 0, s ? ny - 1 : 0)];
            for (int i = 0; i < nx; i++) D->sbuf[s][i] = q[i * SY(D)];
            isend(D->nbr[2 + s], D->sbuf[s], nx * (int)sizeof(double), 2 + s);
        }
    t1 = msg_wtime(); h_pack += t1 - t0; t0 = t1;
    msgwait();
    t1 = msg_wtime(); h_wait += t1 - t0; t0 = t1;
    for (int s = 0; s < 2; s++)
        if (D->nbr[2 + s] >= 0) {
            double *q = &p[PIDX(D, 0, s ? ny : -1)];
            for (int i = 0; i < nx; i++) q[i * SY(D)] = D->rbuf[s][i];
        }
    h_unpack += msg_wtime() - t0;
}

/* q = A p on the whole block; returns local p.q */
static double stencil(const dist_t *D, const double *p, double *q)
{
    double c = 1.0 / (D->P.h * D->P.h), s = 0.0;
    ptrdiff_t sx = SY(D);
    for (int i = 0; i < D->nx; i++) {
        const double *pp = &p[PIDX(D, i, 0)]; double *qq = &q[(size_t)i * D->ny];
        for (int j = 0; j < D->ny; j++) {
            double v = c * (4.0 * pp[j] - pp[j - sx] - pp[j + sx] - pp[j - 1] - pp[j + 1]);
            qq[j] = v; s += pp[j] * v;
        }
    }
    return s;
}

#define TICK(acc) do { t1 = msg_wtime(); T.acc += t1 - t0; t0 = t1; } while (0)

double dist_residual_norm(const dist_t *D, const double *b, const double *u)
{
    size_t NP = (size_t)(D->nx + 2) * (D->ny + 2);
    double *p = calloc(NP, sizeof(double)), *q = malloc(D->N * sizeof(double));
    for (int i = 0; i < D->nx; i++) memcpy(&p[PIDX(D, i, 0)], &u[(size_t)i * D->ny], D->ny * sizeof(double));
    halo(D, p);
    stencil(D, p, q);
    double l = 0.0, g;
    for (size_t i = 0; i < D->N; i++) l += (b[i] - q[i]) * (b[i] - q[i]);
    gsum_double(&l, &g, 1);
    free(p); free(q);
    return sqrt(g);
}

/* ---------- Jacobi iteration ---------- */

pcg_info dist_jacobi(const dist_t *D, const double *b, double *u, double rtol, int maxit,
                     double *hist, dist_times *tm)
{
    int nx = D->nx, ny = D->ny;
    size_t NP = (size_t)(nx + 2) * (ny + 2);
    double h2 = D->P.h * D->P.h;
    double *A = calloc(NP, sizeof(double)), *B = calloc(NP, sizeof(double)), *hb = malloc(D->N * sizeof(double));
    dist_times T; memset(&T, 0, sizeof T);
    h_pack = h_wait = h_unpack = 0.0;
    pcg_info info = {0, 0.0, 0.0, 0};
    double t0, t1, tstart = msg_wtime();
    t0 = tstart;
    for (size_t i = 0; i < D->N; i++) hb[i] = h2 * b[i];
    for (int i = 0; i < nx; i++) memcpy(&A[PIDX(D, i, 0)], &u[(size_t)i * ny], ny * sizeof(double));
    TICK(vec);
    int k;
    for (k = 0; k < maxit; k++) {
        t0 = msg_wtime();
        halo(D, A);                                   TICK(halo);
        double nrm = 0.0, red;
        ptrdiff_t sx = SY(D);
        for (int i = 0; i < nx; i++) {
            const double *a = &A[PIDX(D, i, 0)]; double *o = &B[PIDX(D, i, 0)]; const double *bb = &hb[(size_t)i * ny];
            for (int j = 0; j < ny; j++) {
                double rs = bb[j] - 4.0 * a[j] + (a[j - sx] + a[j + sx] + a[j - 1] + a[j + 1]);
                nrm += rs * rs;
                o[j] = a[j] + 0.25 * rs;
            }
        }
        TICK(apply);
        gsum_double(&nrm, &red, 1);                   TICK(reduce);
        double res = sqrt(red) / h2;
        if (k == 0) info.res0 = res;
        info.res = res;
        if (hist) hist[k] = res;
        if (res <= rtol * info.res0) { info.converged = 1; break; }     /* A holds u_k */
        double *t = A; A = B; B = t;
    }
    info.iters = k;
    if (hist && !info.converged) hist[k] = info.res;
    t0 = msg_wtime();
    for (int i = 0; i < nx; i++) memcpy(&u[(size_t)i * ny], &A[PIDX(D, i, 0)], ny * sizeof(double));
    TICK(vec);
    T.total = msg_wtime() - tstart;
    T.h_pack = h_pack; T.h_wait = h_wait; T.h_unpack = h_unpack;
    if (tm) *tm = T;
    free(A); free(B); free(hb);
    return info;
}

/* ---------- (preconditioned) CG ---------- */

pcg_info dist_pcg(const dist_t *D, const double *b, double *u, pc_t pc, int nc, double rtol,
                  int maxit, double *hist, dist_times *tm)
{
    int nx = D->nx, ny = D->ny;
    size_t N = D->N, NP = (size_t)(nx + 2) * (ny + 2);
    double dinv = D->P.h * D->P.h / 4.0;
    double *r = malloc(N * sizeof(double)), *q = malloc(N * sizeof(double));
    double *zb = pc == PC_NONE ? NULL : malloc(N * sizeof(double)), *z = pc == PC_NONE ? r : zb;
    double *p = calloc(NP, sizeof(double)), *cv = NULL;
    dist_times T; memset(&T, 0, sizeof T);
    h_pack = h_wait = h_unpack = 0.0;
    pcg_info info = {0, 0.0, 0.0, 0};
    double t0, t1, red[2], loc[2], tstart = msg_wtime();
    coarse_t C; memset(&C, 0, sizeof C);
    int mc2 = 0;
    if (pc == PC_COARSE) {
        t0 = msg_wtime();
        if (coarse_setup(&C, D->P.N, nc, D->P.h)) {
            if (msg_rank() == 0) fprintf(stderr, "coarse_setup failed (N=%d nc=%d)\n", D->P.N, nc);
            msg_finalize(); exit(1);
        }
        mc2 = C.mc * C.mc;
        cv = malloc(((size_t)mc2 * 2) * sizeof(double));       /* [local | reduced] */
        T.c_setup = msg_wtime() - t0;
        tstart = msg_wtime();
    }

#define PRECOND() do { \
        if (pc != PC_NONE) { for (size_t i_ = 0; i_ < N; i_++) z[i_] = dinv * r[i_]; TICK(prec); } \
        if (pc == PC_COARSE) { \
            memset(cv, 0, (size_t)mc2 * sizeof(double)); \
            coarse_restrict(&C, D->i0, nx, D->j0, ny, r, cv);          TICK(c_local); \
            gsum_double(cv, cv + mc2, mc2);                            TICK(c_reduce); \
            coarse_solve(&C, cv + mc2);                                TICK(c_solve); \
            coarse_prolong_add(&C, D->i0, nx, D->j0, ny, cv + mc2, z); TICK(c_local); } } while (0)

    t0 = msg_wtime();
    for (int i = 0; i < nx; i++) memcpy(&p[PIDX(D, i, 0)], &u[(size_t)i * ny], ny * sizeof(double));
    TICK(vec);
    halo(D, p);                                       TICK(halo);
    stencil(D, p, q);                                 TICK(apply);
    for (size_t i = 0; i < N; i++) r[i] = b[i] - q[i];
    TICK(vec);
    PRECOND();
    loc[0] = loc[1] = 0.0;
    for (size_t i = 0; i < N; i++) { loc[0] += r[i] * z[i]; loc[1] += r[i] * r[i]; }
    for (int i = 0; i < nx; i++) memcpy(&p[PIDX(D, i, 0)], &z[(size_t)i * ny], ny * sizeof(double));
    TICK(vec);
    gsum_double(loc, red, 2);                         TICK(reduce);
    double rz = red[0];
    info.res0 = info.res = sqrt(red[1]);
    if (hist) hist[0] = info.res;

    while (info.iters < maxit && info.res > rtol * info.res0) {
        t0 = msg_wtime();
        halo(D, p);                                   TICK(halo);
        double pq = stencil(D, p, q);                 TICK(apply);
        gsum_double(&pq, &red[0], 1);                 TICK(reduce);
        double alpha = rz / red[0], rr = 0.0;
        for (int i = 0; i < nx; i++) {
            const double *pp = &p[PIDX(D, i, 0)]; size_t bb = (size_t)i * ny;
            for (int j = 0; j < ny; j++) {
                u[bb + j] += alpha * pp[j];
                double rv = r[bb + j] - alpha * q[bb + j];
                r[bb + j] = rv; rr += rv * rv;
            }
        }
        TICK(vec);
        PRECOND();
        double rzl = rr;
        if (pc != PC_NONE) { rzl = 0.0; for (size_t i = 0; i < N; i++) rzl += r[i] * z[i]; }
        loc[0] = rzl; loc[1] = rr;
        TICK(vec);
        gsum_double(loc, red, 2);                     TICK(reduce);
        double beta = red[0] / rz;
        rz = red[0];
        for (int i = 0; i < nx; i++) {
            double *pp = &p[PIDX(D, i, 0)]; const double *zz = &z[(size_t)i * ny];
            for (int j = 0; j < ny; j++) pp[j] = zz[j] + beta * pp[j];
        }
        TICK(vec);
        info.res = sqrt(red[1]);
        info.iters++;
        if (hist) hist[info.iters] = info.res;
    }
    info.converged = info.res <= rtol * info.res0;
    T.total = msg_wtime() - tstart;
    T.h_pack = h_pack; T.h_wait = h_wait; T.h_unpack = h_unpack;
    if (tm) *tm = T;
    free(r); free(q); free(zb); free(p); free(cv);
    if (pc == PC_COARSE) coarse_free(&C);
    return info;
}

/* Flop model per interior node per iteration:
 *   Jacobi: 3 adds (neighbor sum) + 1 mul (4u) + 2 (b - 4u + s) + 2 (u += rs/4) + 2 (norm) = 10
 *   CG:     stencil 6 (incl. 1/h^2) + p.q 2 + u,r updates 4 + r.r 2 + p update 2 = 16
 *   JPCG:   CG + z = D^-1 r (1) + r.z (2) = 19
 *   coarse: JPCG + restrict 8 + prolong 8 = 35 (plus the banded solve, counted separately) */
double dist_flops_per_node(int method)
{
    static const double f[4] = { 10, 16, 19, 35 };
    return f[method];
}
