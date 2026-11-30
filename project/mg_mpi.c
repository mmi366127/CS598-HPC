#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include "msg.h"
#include "mg.h"
#include "mg_mpi.h"

/* padded (one ghost layer) and compact local indices, as in pcg_mpi.c */
#define PIDX(D, i, j, k) ((((size_t)(i) + 1) * ((D)->nl[1] + 2) + (size_t)(j) + 1) * ((D)->nl[2] + 2) + (size_t)(k) + 1)
#define CIDX(D, i, j, k) (((size_t)(i) * (D)->nl[1] + (j)) * (D)->nl[2] + (k))

typedef struct {
    const pcg_dist *D;        /* layout and halo buffers (level 0: the caller's) */
    pcg_dist        own;      /* storage for levels > 0 */
    size_t          NP;       /* padded size */
    double *x, *r;            /* padded: correction, residual */
    double *eb[4];            /* send/recv buffers for halo_full (side 0/1) */
    double t_smooth, t_halo, t_xfer, t_coarse;   /* seconds on this rank since mgd_reset_times */
    double *b;                /* compact rhs (levels > 0) */
    const double *bp;         /* rhs in use: b, or the caller's r on level 0 */
} lvl_t;

struct mgd_t {
    int     nlev, nu1, nu2;
    lvl_t  *L;
    double *chol;             /* factor of the coarsest global matrix */
    double *gb, *gx;          /* global coarsest rhs / solution */
    pcg_prob Pc;              /* coarsest global problem */
};

static int env_int(const char *name, int def)
{
    const char *s = getenv(name);
    return s ? atoi(s) : def;
}

static void slab_ranges(const pcg_dist *D, int d, int layer, int lo[3], int hi[3]);

/* ---------- hierarchy ---------- */

mgd_t *mgd_setup(const pcg_dist *D0)
{
    const pcg_prob *P = &D0->P;
    const int *dims = D0->dims;
    int nc = env_int("MG_NC", 8), rank = msg_rank();
    for (int d = 0; d < 3; d++)
        if (P->n % dims[d]) {
            if (!rank) fprintf(stderr, "mg: n=%d is not divisible by the process grid %dx%dx%d\n",
                               P->n, dims[0], dims[1], dims[2]);
            return NULL;
        }
    int nlev = 1, n = P->n;
    for (;;) {
        int ok = n > nc && n % 2 == 0;
        for (int d = 0; d < 3; d++) ok = ok && (n / 2) % dims[d] == 0;
        if (!ok) break;
        n /= 2; nlev++;
    }
    if (n > 16) {
        if (!rank) fprintf(stderr, "mg: coarsest grid is %d^3 (n=%d, grid %dx%dx%d); needs <= 16^3\n",
                           n, P->n, dims[0], dims[1], dims[2]);
        return NULL;
    }
    mgd_t *M = calloc(1, sizeof(*M));
    M->nlev = nlev;
    M->nu1 = env_int("MG_NU1", 1);
    M->nu2 = env_int("MG_NU2", 1);
    M->L = calloc(nlev, sizeof(lvl_t));
    for (int l = 0; l < nlev; l++) {
        lvl_t *Lv = &M->L[l];
        if (l == 0) Lv->D = D0;
        else {
            pcg_prob Pl = *P;
            Pl.n = P->n >> l;
            Pl.h = P->h * (double)(1 << l);
            pcg_dist_init(&Lv->own, &Pl, dims);
            Lv->D = &Lv->own;
            Lv->b = malloc(Lv->own.N * sizeof(double));
            Lv->bp = Lv->b;
        }
        Lv->NP = (size_t)(Lv->D->nl[0] + 2) * (Lv->D->nl[1] + 2) * (Lv->D->nl[2] + 2);
        Lv->x = calloc(Lv->NP, sizeof(double));
        Lv->r = calloc(Lv->NP, sizeof(double));
        size_t mx = 0;
        for (int d = 0; d < 3; d++) {
            int lo[3], hi[3];
            slab_ranges(Lv->D, d, 0, lo, hi);
            size_t c = 1;
            for (int e = 0; e < 3; e++) c *= (size_t)(hi[e] - lo[e] + 1);
            if (c > mx) mx = c;
        }
        for (int q = 0; q < 4; q++) Lv->eb[q] = malloc(mx * sizeof(double));
    }
    M->Pc = M->L[nlev - 1].D->P;
    size_t Nc = (size_t)M->Pc.n * M->Pc.n * M->Pc.n;
    M->chol = mg_dense_factor(&M->Pc);
    M->gb = malloc(Nc * sizeof(double));
    M->gx = malloc(Nc * sizeof(double));
    return M;
}

void mgd_free(mgd_t *M)
{
    if (!M) return;
    for (int l = 0; l < M->nlev; l++) {
        lvl_t *Lv = &M->L[l];
        if (l > 0) { pcg_dist_free(&Lv->own); free(Lv->b); }
        free(Lv->x); free(Lv->r);
        for (int q = 0; q < 4; q++) free(Lv->eb[q]);
    }
    free(M->L); free(M->chol); free(M->gb); free(M->gx); free(M);
}

void mgd_print(const mgd_t *M)
{
    if (msg_rank()) return;
    printf("mg: levels=%d (n=", M->nlev);
    for (int l = 0; l < M->nlev; l++) printf("%s%d", l ? "," : "", M->L[l].D->P.n);
    printf(") local block at finest %dx%dx%d, coarsest %dx%dx%d, nu1=%d nu2=%d\n",
           M->L[0].D->nl[0], M->L[0].D->nl[1], M->L[0].D->nl[2],
           M->L[M->nlev - 1].D->nl[0], M->L[M->nlev - 1].D->nl[1], M->L[M->nlev - 1].D->nl[2],
           M->nu1, M->nu2);
}

/* ---------- full halo (faces, edges and corners) for the transfer operators ---------- */

/* index ranges of the slab at `layer` of dimension d: dimensions before d include their ghost
 * layers (already exchanged), dimensions after d only the interior */
static void slab_ranges(const pcg_dist *D, int d, int layer, int lo[3], int hi[3])
{
    for (int e = 0; e < 3; e++) {
        if (e == d) lo[e] = hi[e] = layer;
        else if (e < d) { lo[e] = -1; hi[e] = D->nl[e]; }
        else { lo[e] = 0; hi[e] = D->nl[e] - 1; }
    }
}

static int slab_op(const pcg_dist *D, double *p, int d, int layer, double *buf, int pack)
{
    int lo[3], hi[3], n = 0;
    slab_ranges(D, d, layer, lo, hi);
    for (int i = lo[0]; i <= hi[0]; i++)
        for (int j = lo[1]; j <= hi[1]; j++)
            for (int k = lo[2]; k <= hi[2]; k++) {
                if (pack) buf[n++] = p[PIDX(D, i, j, k)]; else p[PIDX(D, i, j, k)] = buf[n++];
            }
    return n;
}

/* fill all ghost cells of p, edges and corners included; physical ghosts are g[d] times the
 * adjacent cell, applied dimension by dimension, which gives the product g_x g_y ... at edges */
static void halo_full(const lvl_t *Lv, double *p)
{
    const pcg_dist *D = Lv->D;
    for (int d = 0; d < 3; d++) {
        int lo[3], hi[3], cnt = 1;
        slab_ranges(D, d, 0, lo, hi);
        for (int e = 0; e < 3; e++) cnt *= hi[e] - lo[e] + 1;
        for (int side = 0; side < 2; side++) {
            int f = 2 * d + side;
            if (D->nbr[f] >= 0) irecv(D->nbr[f], Lv->eb[2 + side], cnt * (int)sizeof(double), 100 + (f ^ 1));
        }
        for (int side = 0; side < 2; side++) {
            int f = 2 * d + side;
            if (D->nbr[f] < 0) continue;
            slab_op(D, p, d, side ? D->nl[d] - 1 : 0, Lv->eb[side], 1);
            isend(D->nbr[f], Lv->eb[side], cnt * (int)sizeof(double), 100 + f);
        }
        msgwait();
        for (int side = 0; side < 2; side++) {
            int f = 2 * d + side;
            if (D->nbr[f] >= 0) { slab_op(D, p, d, side ? D->nl[d] : -1, Lv->eb[2 + side], 0); continue; }
            int gh = side ? D->nl[d] : -1, in = side ? D->nl[d] - 1 : 0, l2[3], h2[3];
            slab_ranges(D, d, in, l2, h2);
            for (int i = l2[0]; i <= h2[0]; i++)
                for (int j = l2[1]; j <= h2[1]; j++)
                    for (int k = l2[2]; k <= h2[2]; k++) {
                        int c[3] = { i, j, k };
                        size_t src = PIDX(D, i, j, k);
                        c[d] = gh;
                        p[PIDX(D, c[0], c[1], c[2])] = D->P.g[d] * p[src];
                    }
        }
    }
}

/* ---------- level kernels ---------- */

/* Gauss-Seidel on the cells with (global i+j+k) & 1 == color; x padded with filled ghosts */
static void gs_color(const pcg_dist *D, const double *b, double *x, int color)
{
    int n0 = D->nl[0], n1 = D->nl[1], n2 = D->nl[2];
    int o = D->off[0] + D->off[1] + D->off[2];
    double h2 = D->P.h * D->P.h;
    ptrdiff_t sx = (ptrdiff_t)(n1 + 2) * (n2 + 2), sy = n2 + 2;
    const double *g = D->P.g;
    for (int i = 0; i < n0; i++)
        for (int j = 0; j < n1; j++) {
            double gij = g[0] * ((D->lo[0] && i == 0) + (D->hi[0] && i == n0 - 1))
                       + g[1] * ((D->lo[1] && j == 0) + (D->hi[1] && j == n1 - 1));
            double *xx = &x[PIDX(D, i, j, 0)];
            const double *bb = &b[CIDX(D, i, j, 0)];
            for (int k = color ^ ((o + i + j) & 1); k < n2; k += 2) {
                /* a physical ghost holds g * x_old(this cell): it is part of the neighbour sum
                 * below, but the true equation has it moved into the diagonal (6 - gs) */
                double gs = gij + g[2] * ((D->lo[2] && k == 0) + (D->hi[2] && k == n2 - 1));
                double S = xx[k - sx] + xx[k + sx] + xx[k - sy] + xx[k + sy] + xx[k - 1] + xx[k + 1];
                xx[k] = (bb[k] * h2 + S - gs * xx[k]) / (6.0 - gs);
            }
        }
}

/* r = b - A x on the interior; x padded with filled ghosts */
static void residual(const pcg_dist *D, const double *b, const double *x, double *r)
{
    int n0 = D->nl[0], n1 = D->nl[1], n2 = D->nl[2];
    double c = 1.0 / (D->P.h * D->P.h);
    ptrdiff_t sx = (ptrdiff_t)(n1 + 2) * (n2 + 2), sy = n2 + 2;
    for (int i = 0; i < n0; i++)
        for (int j = 0; j < n1; j++) {
            const double *xx = &x[PIDX(D, i, j, 0)];
            const double *bb = &b[CIDX(D, i, j, 0)];
            double *rr = &r[PIDX(D, i, j, 0)];
            for (int k = 0; k < n2; k++)
                rr[k] = bb[k] - c * (6.0 * xx[k] - xx[k - sx] - xx[k + sx] - xx[k - sy] - xx[k + sy]
                                     - xx[k - 1] - xx[k + 1]);
        }
}

/* coarse cell I of a block takes fine local cells 2I-1 .. 2I+2 with these weights */
static const double RW[4] = { 0.25, 0.75, 0.75, 0.25 };

/* bc = R r = P^T r / 8; r padded with filled ghosts (physical ones included) */
static void restrict_to(const pcg_dist *Df, const pcg_dist *Dc, const double *r, double *bc)
{
    int m0 = Dc->nl[0], m1 = Dc->nl[1], m2 = Dc->nl[2];
    for (int I = 0; I < m0; I++)
        for (int J = 0; J < m1; J++)
            for (int K = 0; K < m2; K++) {
                double s = 0.0;
                for (int a = 0; a < 4; a++)
                    for (int b = 0; b < 4; b++) {
                        const double *rr = &r[PIDX(Df, 2 * I - 1 + a, 2 * J - 1 + b, 2 * K - 1)];
                        double t = RW[0] * rr[0] + RW[1] * rr[1] + RW[2] * rr[2] + RW[3] * rr[3];
                        s += RW[a] * RW[b] * t;
                    }
                bc[CIDX(Dc, I, J, K)] = 0.125 * s;
            }
}

/* x += P xc; xc padded with filled ghosts */
static void prolong_add(const pcg_dist *Df, const pcg_dist *Dc, const double *xc, double *x)
{
    int n0 = Df->nl[0], n1 = Df->nl[1], n2 = Df->nl[2];
    (void)Dc;
    for (int i = 0; i < n0; i++) {
        int I[2] = { i >> 1, (i >> 1) + ((i & 1) ? 1 : -1) };
        for (int j = 0; j < n1; j++) {
            int J[2] = { j >> 1, (j >> 1) + ((j & 1) ? 1 : -1) };
            double *xx = &x[PIDX(Df, i, j, 0)];
            for (int k = 0; k < n2; k++) {
                int K[2] = { k >> 1, (k >> 1) + ((k & 1) ? 1 : -1) };
                double s = 0.0;
                for (int a = 0; a < 2; a++)
                    for (int b = 0; b < 2; b++)
                        for (int c = 0; c < 2; c++)
                            s += (a ? 0.25 : 0.75) * (b ? 0.25 : 0.75) * (c ? 0.25 : 0.75)
                                 * xc[PIDX(Dc, I[a], J[b], K[c])];
                xx[k] += s;
            }
        }
    }
}

/* ---------- coarsest level: allreduce, replicated dense solve ---------- */

static void coarsest(mgd_t *M, lvl_t *Lv)
{
    double t0 = msg_wtime();
    const pcg_dist *D = Lv->D;
    int n = M->Pc.n;
    size_t Nc = (size_t)n * n * n;
    double *tmp = malloc(Nc * sizeof(double));
    memset(tmp, 0, Nc * sizeof(double));
    for (int i = 0; i < D->nl[0]; i++)
        for (int j = 0; j < D->nl[1]; j++)
            for (int k = 0; k < D->nl[2]; k++)
                tmp[((size_t)(D->off[0] + i) * n + D->off[1] + j) * n + D->off[2] + k] = Lv->bp[CIDX(D, i, j, k)];
    gsum_double(tmp, M->gb, (int)Nc);
    free(tmp);
    mg_dense_solve(M->chol, Nc, M->gb, M->gx);
    for (int i = 0; i < D->nl[0]; i++)
        for (int j = 0; j < D->nl[1]; j++)
            for (int k = 0; k < D->nl[2]; k++)
                Lv->x[PIDX(D, i, j, k)] = M->gx[((size_t)(D->off[0] + i) * n + D->off[1] + j) * n + D->off[2] + k];
    Lv->t_coarse += msg_wtime() - t0;
}

/* ---------- cycle ---------- */

static void cycle(mgd_t *M, int l)
{
    lvl_t *Lv = &M->L[l];
    const pcg_dist *D = Lv->D;
    if (l == M->nlev - 1) { coarsest(M, Lv); return; }
    lvl_t *Cv = &M->L[l + 1];
    double t0, t1;
#define TICK(acc) do { t1 = msg_wtime(); (acc) += t1 - t0; t0 = t1; } while (0)
#define HALO(lv, arr) do { pcg_dist_halo((lv)->D, (arr)); TICK((lv)->t_halo); } while (0)
    t0 = msg_wtime();
    memset(Lv->x, 0, Lv->NP * sizeof(double));      /* zero guess, zero ghosts */
    for (int s = 0; s < M->nu1; s++) {
        if (s) HALO(Lv, Lv->x);
        gs_color(D, Lv->bp, Lv->x, 0);              TICK(Lv->t_smooth);
        HALO(Lv, Lv->x);
        gs_color(D, Lv->bp, Lv->x, 1);              TICK(Lv->t_smooth);
    }
    HALO(Lv, Lv->x);
    residual(D, Lv->bp, Lv->x, Lv->r);              TICK(Lv->t_xfer);
    halo_full(Lv, Lv->r);                           TICK(Lv->t_halo);
    restrict_to(D, Cv->D, Lv->r, Cv->b);            TICK(Lv->t_xfer);
    cycle(M, l + 1);
    t0 = msg_wtime();
    halo_full(Cv, Cv->x);                           TICK(Cv->t_halo);
    prolong_add(D, Cv->D, Cv->x, Lv->x);            TICK(Lv->t_xfer);
    for (int s = 0; s < M->nu2; s++) {
        HALO(Lv, Lv->x);
        gs_color(D, Lv->bp, Lv->x, 1);              TICK(Lv->t_smooth);
        HALO(Lv, Lv->x);
        gs_color(D, Lv->bp, Lv->x, 0);              TICK(Lv->t_smooth);
    }
#undef HALO
#undef TICK
}

void mgd_reset_times(mgd_t *M)
{
    for (int l = 0; l < M->nlev; l++) M->L[l].t_smooth = M->L[l].t_halo = M->L[l].t_xfer = M->L[l].t_coarse = 0.0;
}

/* one line per level on rank 0: seconds accumulated since the last reset, maximum over ranks */
void mgd_report(const mgd_t *M)
{
    int P = num_ranks(), rank = msg_rank(), nm = 4 * M->nlev;
    double *loc = calloc((size_t)P * nm, sizeof(double)), *all = malloc((size_t)P * nm * sizeof(double));
    for (int l = 0; l < M->nlev; l++) {
        const lvl_t *Lv = &M->L[l];
        double *m = &loc[(size_t)rank * nm + 4 * l];
        m[0] = Lv->t_smooth; m[1] = Lv->t_halo; m[2] = Lv->t_xfer; m[3] = Lv->t_coarse;
    }
    gsum_double(loc, all, P * nm);
    if (!rank)
        for (int l = 0; l < M->nlev; l++) {
            double mx[4] = {0, 0, 0, 0};
            for (int p = 0; p < P; p++)
                for (int c = 0; c < 4; c++) mx[c] = fmax(mx[c], all[(size_t)p * nm + 4 * l + c]);
            const pcg_dist *D = M->L[l].D;
            printf("mglevel %d n=%d local=%dx%dx%d smooth=%.4e halo=%.4e xfer=%.4e coarse=%.4e\n",
                   l, D->P.n, D->nl[0], D->nl[1], D->nl[2], mx[0], mx[1], mx[2], mx[3]);
        }
    free(loc); free(all);
}

void mgd_apply(mgd_t *M, const double *r, double *z)
{
    lvl_t *L0 = &M->L[0];
    const pcg_dist *D = L0->D;
    L0->bp = r;
    cycle(M, 0);
    for (int i = 0; i < D->nl[0]; i++)
        for (int j = 0; j < D->nl[1]; j++)
            memcpy(&z[CIDX(D, i, j, 0)], &L0->x[PIDX(D, i, j, 0)], D->nl[2] * sizeof(double));
}
