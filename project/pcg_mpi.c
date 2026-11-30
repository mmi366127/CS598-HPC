#include <stddef.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include "msg.h"
#include "pcg_mpi.h"
#include "mg_mpi.h"

/* ---------- decomposition ---------- */

void pcg_choose_grid(int n, int nranks, int dims[3])
{
    double best = 1e300;
    dims[0] = nranks; dims[1] = dims[2] = 1;
    for (int a = 1; a <= nranks; a++) {
        if (nranks % a) continue;
        for (int b = 1; b <= nranks / a; b++) {
            if ((nranks / a) % b) continue;
            int c = nranks / a / b;
            double s = (double)n * n * (1.0 / ((double)b * c) + 1.0 / ((double)a * c) + 1.0 / ((double)a * b));
            /* tie-break: prefer larger px >= py >= pz (k is the contiguous direction) */
            if (s < best - 1e-12 || (fabs(s - best) <= 1e-12 && a >= b && b >= c)) {
                best = s; dims[0] = a; dims[1] = b; dims[2] = c;
            }
        }
    }
}

void pcg_dist_init(pcg_dist *D, const pcg_prob *P, const int dims[3])
{
    int r = msg_rank();
    D->P = *P;
    for (int d = 0; d < 3; d++) D->dims[d] = dims[d];
    D->coord[0] = r / (dims[1] * dims[2]);
    D->coord[1] = (r / dims[2]) % dims[1];
    D->coord[2] = r % dims[2];
    D->N = 1;
    for (int d = 0; d < 3; d++) {
        int base = P->n / dims[d], rem = P->n % dims[d], c = D->coord[d];
        D->nl[d]  = base + (c < rem);
        D->off[d] = c * base + (c < rem ? c : rem);
        D->lo[d]  = c == 0;
        D->hi[d]  = c == dims[d] - 1;
        D->N *= (size_t)D->nl[d];
    }
    for (int f = 0; f < 6; f++) {
        int d = f / 2, c[3] = { D->coord[0], D->coord[1], D->coord[2] };
        c[d] += (f % 2) ? 1 : -1;
        D->nbr[f] = (c[d] < 0 || c[d] >= dims[d]) ? -1 : (c[0] * dims[1] + c[1]) * dims[2] + c[2];
        int a = (d + 1) % 3, b = (d + 2) % 3;
        D->fcount[f] = D->nl[a] * D->nl[b];
        D->sbuf[f] = D->nbr[f] >= 0 ? malloc(D->fcount[f] * sizeof(double)) : NULL;
        D->rbuf[f] = D->nbr[f] >= 0 ? malloc(D->fcount[f] * sizeof(double)) : NULL;
    }
}

static mgd_t *mg_cache;
static const pcg_dist *mg_cache_D;

void pcg_dist_free(pcg_dist *D)
{
    if (mg_cache_D == D) { mgd_free(mg_cache); mg_cache = NULL; mg_cache_D = NULL; }
    for (int f = 0; f < 6; f++) { free(D->sbuf[f]); free(D->rbuf[f]); }
}

/* ---------- padded search direction and halo exchange ---------- */

/* padded index of local cell (i,j,k); i,j,k may be -1 or nl (ghost) */
#define PIDX(D, i, j, k) ((((size_t)(i) + 1) * ((D)->nl[1] + 2) + (size_t)(j) + 1) * ((D)->nl[2] + 2) + (size_t)(k) + 1)
#define CIDX(D, i, j, k) (((size_t)(i) * (D)->nl[1] + (j)) * (D)->nl[2] + (k))

/* Face copies, row by row so that the contiguous direction k is the inner loop when the
 * face contains it.  Buffer order (must be identical on sender and receiver):
 *   d = 0 (x faces): j outer, k inner      d = 1 (y faces): i outer, k inner
 *   d = 2 (z faces): i outer, j inner (strided gather: one element per row) */
static void face_copy(const pcg_dist *D, double *p, int d, int layer, double *buf, int pack)
{
    int n0 = D->nl[0], n1 = D->nl[1], n2 = D->nl[2];
    if (d == 2) {
        for (int i = 0; i < n0; i++) {
            double *q = &p[PIDX(D, i, 0, layer)];
            ptrdiff_t st = n2 + 2;
            if (pack) for (int j = 0; j < n1; j++) *buf++ = q[j * st];
            else      for (int j = 0; j < n1; j++) q[j * st] = *buf++;
        }
        return;
    }
    int no = d == 0 ? n1 : n0;                       /* outer extent */
    for (int u = 0; u < no; u++) {
        double *q = d == 0 ? &p[PIDX(D, layer, u, 0)] : &p[PIDX(D, u, layer, 0)];
        if (pack) memcpy(buf, q, n2 * sizeof(double)); else memcpy(q, buf, n2 * sizeof(double));
        buf += n2;
    }
}

/* physical-boundary ghosts: ghost = g[d] * adjacent interior cell */
static void face_physical(const pcg_dist *D, double *p, int d, int side)
{
    int n0 = D->nl[0], n1 = D->nl[1], n2 = D->nl[2];
    int in = side ? D->nl[d] - 1 : 0, gh = side ? D->nl[d] : -1;
    double g = D->P.g[d];
    if (d == 2) {
        for (int i = 0; i < n0; i++) {
            double *q = &p[PIDX(D, i, 0, 0)];
            ptrdiff_t st = n2 + 2;
            for (int j = 0; j < n1; j++) q[j * st + gh] = g * q[j * st + in];
        }
        return;
    }
    int no = d == 0 ? n1 : n0;
    for (int u = 0; u < no; u++) {
        double *src = d == 0 ? &p[PIDX(D, in, u, 0)] : &p[PIDX(D, u, in, 0)];
        double *dst = d == 0 ? &p[PIDX(D, gh, u, 0)] : &p[PIDX(D, u, gh, 0)];
        for (int k = 0; k < n2; k++) dst[k] = g * src[k];
    }
}

static double h_pack, h_wait, h_unpack, h_phys;       /* halo sub-timers, reset per solve */

/* post receives, pack and send the faces of p, fill physical-boundary ghosts */
static void halo_start(const pcg_dist *D, double *p)
{
    for (int f = 0; f < 6; f++)
        if (D->nbr[f] >= 0) irecv(D->nbr[f], D->rbuf[f], D->fcount[f] * (int)sizeof(double), f ^ 1);
    for (int f = 0; f < 6; f++) {
        double t0 = msg_wtime();
        if (D->nbr[f] >= 0) {
            int d = f / 2, side = f % 2;
            face_copy(D, p, d, side ? D->nl[d] - 1 : 0, D->sbuf[f], 1);
            isend(D->nbr[f], D->sbuf[f], D->fcount[f] * (int)sizeof(double), f);
            h_pack += msg_wtime() - t0;
        } else {
            face_physical(D, p, f / 2, f % 2);
            h_phys += msg_wtime() - t0;
        }
    }
}

/* wait for the messages and unpack the received faces into the ghost layer */
static void halo_finish(const pcg_dist *D, double *p)
{
    double t0 = msg_wtime(), t1;
    msgwait();
    t1 = msg_wtime(); h_wait += t1 - t0;
    for (int f = 0; f < 6; f++)
        if (D->nbr[f] >= 0) {
            int d = f / 2, side = f % 2;
            face_copy(D, p, d, side ? D->nl[d] : -1, D->rbuf[f], 0);
        }
    h_unpack += msg_wtime() - t1;
}

static void halo(const pcg_dist *D, double *p) { halo_start(D, p); halo_finish(D, p); }

void pcg_dist_halo(const pcg_dist *D, double *p) { halo(D, p); }

/* q = A p on cells [i0,i1) x [j0,j1) x [k0,k1) (p padded, needed ghosts filled);
 * returns the local p.q over that range */
static double stencil_range(const pcg_dist *D, const double *p, double *q,
                            int i0, int i1, int j0, int j1, int k0, int k1)
{
    double c = 1.0 / (D->P.h * D->P.h), s = 0.0;
    ptrdiff_t sx = (ptrdiff_t)(D->nl[1] + 2) * (D->nl[2] + 2), sy = D->nl[2] + 2;
    for (int i = i0; i < i1; i++)
        for (int j = j0; j < j1; j++) {
            const double *pp = &p[PIDX(D, i, j, 0)];
            double *qq = &q[CIDX(D, i, j, 0)];
            for (int k = k0; k < k1; k++) {
                double v = c * (6.0 * pp[k] - pp[k - sx] - pp[k + sx] - pp[k - sy] - pp[k + sy]
                                - pp[k - 1] - pp[k + 1]);
                qq[k] = v;
                s += pp[k] * v;
            }
        }
    return s;
}

static double stencil(const pcg_dist *D, const double *p, double *q)
{
    return stencil_range(D, p, q, 0, D->nl[0], 0, D->nl[1], 0, D->nl[2]);
}

/* ---------- preconditioners ---------- */

/* h^2 * diagonal of local cell (i,j,k) */
static inline double dloc(const pcg_dist *D, int i, int j, int k)
{
    return 6.0 - D->P.g[0] * ((D->lo[0] && i == 0) + (D->hi[0] && i == D->nl[0] - 1))
               - D->P.g[1] * ((D->lo[1] && j == 0) + (D->hi[1] && j == D->nl[1] - 1))
               - D->P.g[2] * ((D->lo[2] && k == 0) + (D->hi[2] && k == D->nl[2] - 1));
}

static mgd_t *cur_mg;          /* hierarchy used by PC_MG, set by pcg_dist_solve */

static void precond(const pcg_dist *D, pc_t pc, const double *r, double *z)
{
    if (pc == PC_MG) { mgd_apply(cur_mg, r, z); return; }
    int n0 = D->nl[0], n1 = D->nl[1], n2 = D->nl[2];
    double c = 1.0 / (D->P.h * D->P.h);
    size_t s0 = (size_t)n1 * n2, s1 = n2;
    if (pc == PC_JACOBI) {
        for (int i = 0; i < n0; i++)
            for (int j = 0; j < n1; j++)
                for (int k = 0; k < n2; k++)
                    z[CIDX(D, i, j, k)] = r[CIDX(D, i, j, k)] / (c * dloc(D, i, j, k));
        return;
    }
    /* SSOR inside the block: forward (D+L) w = r, scale by D, backward (D+U) z = D w */
    for (int i = 0; i < n0; i++)
        for (int j = 0; j < n1; j++)
            for (int k = 0; k < n2; k++) {
                size_t p = CIDX(D, i, j, k);
                double s = r[p];
                if (i > 0) s += c * z[p - s0];
                if (j > 0) s += c * z[p - s1];
                if (k > 0) s += c * z[p - 1];
                z[p] = s / (c * dloc(D, i, j, k));
            }
    for (int i = 0; i < n0; i++)
        for (int j = 0; j < n1; j++)
            for (int k = 0; k < n2; k++)
                z[CIDX(D, i, j, k)] *= c * dloc(D, i, j, k);
    for (int i = n0 - 1; i >= 0; i--)
        for (int j = n1 - 1; j >= 0; j--)
            for (int k = n2 - 1; k >= 0; k--) {
                size_t p = CIDX(D, i, j, k);
                double s = z[p];
                if (i < n0 - 1) s += c * z[p + s0];
                if (j < n1 - 1) s += c * z[p + s1];
                if (k < n2 - 1) s += c * z[p + 1];
                z[p] = s / (c * dloc(D, i, j, k));
            }
}

/* ---------- solver ---------- */

/* global mean of a compact local vector (one allreduce) */
static double gmean(const pcg_dist *D, const double *v)
{
    double l = 0.0, g;
    for (size_t i = 0; i < D->N; i++) l += v[i];
    gsum_double(&l, &g, 1);
    return g / ((double)D->P.n * D->P.n * D->P.n);
}

static pcg_info solve_ref(const pcg_dist *D, const double *f, double *u, pc_t pc,
                          double rtol, int maxit, double *hist, pcg_times *tm)
{
    size_t N = D->N, NP = (size_t)(D->nl[0] + 2) * (D->nl[1] + 2) * (D->nl[2] + 2);
    double *r = malloc(N * sizeof(double)), *q = malloc(N * sizeof(double));
    double *zb = pc == PC_NONE ? NULL : malloc(N * sizeof(double));
    double *z = pc == PC_NONE ? r : zb;
    double *p = calloc(NP, sizeof(double));
    pcg_times T = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
    h_pack = h_wait = h_unpack = h_phys = 0.0;
    pcg_info info = {0, 0.0, 0.0, 0};
    double t0, t1, red[2], loc[2];
    double tstart = msg_wtime();

#define TICK(acc) do { t1 = msg_wtime(); T.acc += t1 - t0; t0 = t1; } while (0)
#define COPY_TO_P(src) \
    for (int i = 0; i < D->nl[0]; i++) for (int j = 0; j < D->nl[1]; j++) { \
        double *pp = &p[PIDX(D, i, j, 0)]; const double *ss = &(src)[CIDX(D, i, j, 0)]; \
        for (int k = 0; k < D->nl[2]; k++) pp[k] = ss[k]; }
#define UPDATE_P(beta) \
    for (int i = 0; i < D->nl[0]; i++) for (int j = 0; j < D->nl[1]; j++) { \
        double *pp = &p[PIDX(D, i, j, 0)]; const double *zz = &z[CIDX(D, i, j, 0)]; \
        for (int k = 0; k < D->nl[2]; k++) pp[k] = zz[k] + (beta) * pp[k]; }

    /* r0 = f - A u  (pure Neumann: f - mean(f) - A u) */
    t0 = msg_wtime();
    double fmean = D->P.singular ? gmean(D, f) : 0.0;     TICK(reduce);
    COPY_TO_P(u);                                   TICK(vec);
    halo(D, p);                                     TICK(halo);
    stencil(D, p, q);                               TICK(apply);
    for (size_t i = 0; i < N; i++) r[i] = f[i] - fmean - q[i];
    TICK(vec);
    if (pc != PC_NONE) { precond(D, pc, r, z); TICK(prec); }
    loc[0] = loc[1] = 0.0;
    for (size_t i = 0; i < N; i++) { loc[0] += r[i] * z[i]; loc[1] += r[i] * r[i]; }
    COPY_TO_P(z);                                   TICK(vec);
    gsum_double(loc, red, 2);                       TICK(reduce);
    double rz = red[0];
    info.res0 = info.res = sqrt(red[1]);
    if (hist) hist[0] = info.res;

    while (info.iters < maxit && info.res > rtol * info.res0) {
        t0 = msg_wtime();
        if (pcg_dist_sync) { msg_barrier();         TICK(wait); }
        halo(D, p);                                 TICK(halo);
        double pq = stencil(D, p, q);               TICK(apply);
        gsum_double(&pq, &red[0], 1);               TICK(reduce);
        double alpha = rz / red[0], rr = 0.0;
        for (int i = 0; i < D->nl[0]; i++)
            for (int j = 0; j < D->nl[1]; j++) {
                const double *pp = &p[PIDX(D, i, j, 0)];
                size_t b = CIDX(D, i, j, 0);
                for (int k = 0; k < D->nl[2]; k++) {
                    u[b + k] += alpha * pp[k];
                    double rv = r[b + k] - alpha * q[b + k];
                    r[b + k] = rv;
                    rr += rv * rv;
                }
            }
        TICK(vec);
        if (pc != PC_NONE) { precond(D, pc, r, z); TICK(prec); }
        double rzl = 0.0;
        if (pc == PC_NONE) rzl = rr;
        else for (size_t i = 0; i < N; i++) rzl += r[i] * z[i];
        loc[0] = rzl; loc[1] = rr;
        TICK(vec);
        gsum_double(loc, red, 2);                   TICK(reduce);
        double beta = red[0] / rz;
        rz = red[0];
        UPDATE_P(beta);                             TICK(vec);
        info.res = sqrt(red[1]);
        info.iters++;
        if (hist) hist[info.iters] = info.res;
    }
    info.converged = info.res <= rtol * info.res0;
    if (D->P.singular) {                              /* zero-mean solution */
        double m = gmean(D, u);
        for (size_t i = 0; i < N; i++) u[i] -= m;
    }
    T.total = msg_wtime() - tstart;
    T.h_pack = h_pack; T.h_wait = h_wait; T.h_unpack = h_unpack; T.h_phys = h_phys;
    if (tm) *tm = T;
    free(r); free(q); free(zb); free(p);
    return info;
}

int pcg_dist_sync = 0;

/* ---------- fused solver ----------
 * Same iteration, fewer passes over memory.  The updates are reorganized as
 *   A (after beta is known):  u += alpha_prev p_old;  p = z + beta p_old;  q = A p;  p.q
 *   B (after alpha is known): r -= alpha q;  r.r  [;  z = M^{-1} r;  r.z]
 * so plain CG streams 9 vectors per iteration instead of 12, and the boundary layer of p is
 * updated and sent first so the halo exchange overlaps the interior sweep.  u is one
 * step behind inside the loop and is completed after it. */

typedef struct { int lo[3], hi[3]; } range3;

/* disjoint boxes covering the boundary shell (cells with an index 0 or nl-1); returns count */
static int shell_ranges(const pcg_dist *D, range3 R[6])
{
    int n0 = D->nl[0], n1 = D->nl[1], n2 = D->nl[2], m = 0;
#define ADD(a0, a1, b0, b1, c0, c1) \
    if ((a0) < (a1) && (b0) < (b1) && (c0) < (c1)) { \
        R[m].lo[0] = a0; R[m].hi[0] = a1; R[m].lo[1] = b0; R[m].hi[1] = b1; \
        R[m].lo[2] = c0; R[m].hi[2] = c1; m++; }
    ADD(0, 1, 0, n1, 0, n2);
    if (n0 > 1) ADD(n0 - 1, n0, 0, n1, 0, n2);
    ADD(1, n0 - 1, 0, 1, 0, n2);
    if (n1 > 1) ADD(1, n0 - 1, n1 - 1, n1, 0, n2);
    ADD(1, n0 - 1, 1, n1 - 1, 0, 1);
    if (n2 > 1) ADD(1, n0 - 1, 1, n1 - 1, n2 - 1, n2);
#undef ADD
    return m;
}

/* u += alpha p_old;  p = z + beta p_old  on a box */
static void upd_box(const pcg_dist *D, double *u, double *p, const double *z, double alpha, double beta,
                    int i0, int i1, int j0, int j1, int k0, int k1)
{
    for (int i = i0; i < i1; i++)
        for (int j = j0; j < j1; j++) {
            double *pp = &p[PIDX(D, i, j, 0)];
            size_t b = CIDX(D, i, j, 0);
            for (int k = k0; k < k1; k++) {
                double po = pp[k];
                u[b + k] += alpha * po;
                pp[k] = z[b + k] + beta * po;
            }
        }
}

/* phase A: returns local p.q; adds halo time to T->halo */
static double sweep_A(const pcg_dist *D, double *u, double *p, const double *z, double *q,
                      double alpha, double beta, pcg_times *T)
{
    int n0 = D->nl[0], n1 = D->nl[1], n2 = D->nl[2];
    range3 R[6];
    int ns = shell_ranges(D, R);
    double pq = 0.0, t0 = msg_wtime(), t1;
    for (int b = 0; b < ns; b++)                                  /* boundary shell first */
        upd_box(D, u, p, z, alpha, beta, R[b].lo[0], R[b].hi[0], R[b].lo[1], R[b].hi[1], R[b].lo[2], R[b].hi[2]);
    t1 = msg_wtime(); T->apply += t1 - t0; t0 = t1;
    if (pcg_dist_sync) { msg_barrier(); t1 = msg_wtime(); T->wait += t1 - t0; t0 = t1; }
    halo_start(D, p);
    t1 = msg_wtime(); T->halo += t1 - t0; t0 = t1;
    if (n0 > 2 && n1 > 2 && n2 > 2) {                             /* interior: plane-lagged update + stencil */
        upd_box(D, u, p, z, alpha, beta, 1, 2, 1, n1 - 1, 1, n2 - 1);
        for (int i = 1; i < n0 - 1; i++) {
            if (i + 1 < n0 - 1) upd_box(D, u, p, z, alpha, beta, i + 1, i + 2, 1, n1 - 1, 1, n2 - 1);
            pq += stencil_range(D, p, q, i, i + 1, 1, n1 - 1, 1, n2 - 1);
        }
    }
    t1 = msg_wtime(); T->apply += t1 - t0; t0 = t1;
    halo_finish(D, p);
    t1 = msg_wtime(); T->halo += t1 - t0; t0 = t1;
    for (int b = 0; b < ns; b++)                                  /* shell stencil needs the ghosts */
        pq += stencil_range(D, p, q, R[b].lo[0], R[b].hi[0], R[b].lo[1], R[b].hi[1], R[b].lo[2], R[b].hi[2]);
    T->apply += msg_wtime() - t0;
    return pq;
}

static pcg_info solve_fused(const pcg_dist *D, const double *f, double *u, pc_t pc,
                            double rtol, int maxit, double *hist, pcg_times *tm)
{
    size_t N = D->N, NP = (size_t)(D->nl[0] + 2) * (D->nl[1] + 2) * (D->nl[2] + 2);
    double *r = malloc(N * sizeof(double)), *q = malloc(N * sizeof(double));
    double *zb = pc == PC_NONE ? NULL : malloc(N * sizeof(double));
    double *z = pc == PC_NONE ? r : zb;
    double *p = calloc(NP, sizeof(double));
    pcg_times T = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
    h_pack = h_wait = h_unpack = h_phys = 0.0;
    pcg_info info = {0, 0.0, 0.0, 0};
    double t0, t1, red[2], loc[2];
    double tstart = msg_wtime();

    /* r0 = f - A u  (pure Neumann: f - mean(f) - A u) */
    t0 = msg_wtime();
    double fmean = D->P.singular ? gmean(D, f) : 0.0;     TICK(reduce);
    for (int i = 0; i < D->nl[0]; i++) for (int j = 0; j < D->nl[1]; j++) {
        double *pp = &p[PIDX(D, i, j, 0)]; const double *ss = &u[CIDX(D, i, j, 0)];
        for (int k = 0; k < D->nl[2]; k++) pp[k] = ss[k]; }
    TICK(vec);
    halo(D, p);                                     TICK(halo);
    stencil(D, p, q);                               TICK(apply);
    for (size_t i = 0; i < N; i++) r[i] = f[i] - fmean - q[i];
    TICK(vec);
    if (pc != PC_NONE) { precond(D, pc, r, z); TICK(prec); }
    loc[0] = loc[1] = 0.0;
    for (size_t i = 0; i < N; i++) { loc[0] += r[i] * z[i]; loc[1] += r[i] * r[i]; }
    TICK(vec);
    gsum_double(loc, red, 2);                       TICK(reduce);
    double rz = red[0], alpha_prev = 0.0, beta = 0.0;   /* first sweep: p = z */
    info.res0 = info.res = sqrt(red[1]);
    if (hist) hist[0] = info.res;

    while (info.iters < maxit && info.res > rtol * info.res0) {
        double pq = sweep_A(D, u, p, z, q, alpha_prev, beta, &T);
        t0 = msg_wtime();
        gsum_double(&pq, &red[0], 1);               TICK(reduce);
        double alpha = rz / red[0], rr = 0.0;
        for (size_t i = 0; i < N; i++) { double rv = r[i] - alpha * q[i]; r[i] = rv; rr += rv * rv; }
        TICK(vec);
        if (pc != PC_NONE) { precond(D, pc, r, z); TICK(prec); }
        double rzl = 0.0;
        if (pc == PC_NONE) rzl = rr;
        else for (size_t i = 0; i < N; i++) rzl += r[i] * z[i];
        loc[0] = rzl; loc[1] = rr;
        TICK(vec);
        gsum_double(loc, red, 2);                   TICK(reduce);
        beta = red[0] / rz;
        rz = red[0];
        alpha_prev = alpha;
        info.res = sqrt(red[1]);
        info.iters++;
        if (hist) hist[info.iters] = info.res;
    }
    t0 = msg_wtime();
    for (int i = 0; i < D->nl[0]; i++)                /* finish u: last step's alpha * p */
        for (int j = 0; j < D->nl[1]; j++) {
            const double *pp = &p[PIDX(D, i, j, 0)];
            size_t b = CIDX(D, i, j, 0);
            for (int k = 0; k < D->nl[2]; k++) u[b + k] += alpha_prev * pp[k];
        }
    TICK(vec);
    info.converged = info.res <= rtol * info.res0;
    if (D->P.singular) {
        double m = gmean(D, u);
        for (size_t i = 0; i < N; i++) u[i] -= m;
    }
    T.total = msg_wtime() - tstart;
    T.h_pack = h_pack; T.h_wait = h_wait; T.h_unpack = h_unpack; T.h_phys = h_phys;
    if (tm) *tm = T;
    free(r); free(q); free(zb); free(p);
    return info;
}

int pcg_dist_fused = 0;

pcg_info pcg_dist_solve(const pcg_dist *D, const double *f, double *u, pc_t pc,
                        double rtol, int maxit, double *hist, pcg_times *tm)
{
    if (pc == PC_MG) {
        if (mg_cache_D != D) {                        /* hierarchy and coarse factor built once per D */
            mgd_free(mg_cache);
            mg_cache = mgd_setup(D);
            mg_cache_D = D;
            if (!mg_cache) exit(1);                   /* every rank reaches the same verdict */
            if (getenv("MG_VERBOSE")) mgd_print(mg_cache);
        }
        cur_mg = mg_cache;
        mgd_reset_times(cur_mg);
    }
    return pcg_dist_fused ? solve_fused(D, f, u, pc, rtol, maxit, hist, tm)
                          : solve_ref(D, f, u, pc, rtol, maxit, hist, tm);
}

void pcg_dist_mg_report(const pcg_dist *D) { if (mg_cache_D == D && mg_cache) mgd_report(mg_cache); }
