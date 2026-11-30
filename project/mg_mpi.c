#include <stdio.h>
#include <stdlib.h>
#include <string.h>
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
}

/* ---------- cycle ---------- */

static void cycle(mgd_t *M, int l)
{
    lvl_t *Lv = &M->L[l];
    const pcg_dist *D = Lv->D;
    if (l == M->nlev - 1) { coarsest(M, Lv); return; }
    lvl_t *Cv = &M->L[l + 1];
    memset(Lv->x, 0, Lv->NP * sizeof(double));      /* zero guess, zero ghosts */
    for (int s = 0; s < M->nu1; s++) {
        if (s) pcg_dist_halo(D, Lv->x);
        gs_color(D, Lv->bp, Lv->x, 0);
        pcg_dist_halo(D, Lv->x);
        gs_color(D, Lv->bp, Lv->x, 1);
    }
    pcg_dist_halo(D, Lv->x);
    residual(D, Lv->bp, Lv->x, Lv->r);
    pcg_dist_halo(D, Lv->r);
    restrict_to(D, Cv->D, Lv->r, Cv->b);
    cycle(M, l + 1);
    pcg_dist_halo(Cv->D, Cv->x);
    prolong_add(D, Cv->D, Cv->x, Lv->x);
    for (int s = 0; s < M->nu2; s++) {
        pcg_dist_halo(D, Lv->x);
        gs_color(D, Lv->bp, Lv->x, 1);
        pcg_dist_halo(D, Lv->x);
        gs_color(D, Lv->bp, Lv->x, 0);
    }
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
