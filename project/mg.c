#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include "mg.h"

#define IDX(n, i, j, k) (((size_t)(i) * (n) + (j)) * (n) + (k))

typedef struct {
    pcg_prob P;
    double  *x, *b, *t, *d;  /* correction, rhs, residual scratch, W-cycle rhs; x, b, d NULL on level 0 */
    int     *c1[3];          /* per fine index a: second coarse neighbour (-1: none) */
    double  *w0[3], *w1[3];  /* weights on the nearest coarse cell / second neighbour */
} mg_level;

struct mg_t {
    int       nlev, nu1, nu2, gamma;
    mg_level *L;
    double   *chol;          /* dense Cholesky factor of the coarsest matrix, row-major */
};

static int env_int(const char *name, int def)
{
    const char *s = getenv(name);
    return s ? atoi(s) : def;
}

/* h^2 * diagonal of cell (i,j,k) */
static inline double diag(const pcg_prob *P, int i, int j, int k)
{
    int n = P->n;
    return 6.0 - P->g[0] * ((i == 0) + (i == n - 1))
               - P->g[1] * ((j == 0) + (j == n - 1))
               - P->g[2] * ((k == 0) + (k == n - 1));
}

/* ---------- transfer ---------- */

static void build_weights(mg_level *Lv)
{
    int n = Lv->P.n;
    for (int d = 0; d < 3; d++) {
        Lv->c1[d] = malloc(n * sizeof(int));
        Lv->w0[d] = malloc(n * sizeof(double));
        Lv->w1[d] = malloc(n * sizeof(double));
        for (int a = 0; a < n; a++) {
            int J = a / 2 + ((a & 1) ? 1 : -1);
            Lv->w0[d][a] = 0.75;
            if (J >= 0 && J < n / 2) { Lv->c1[d][a] = J; Lv->w1[d][a] = 0.25; }
            else { Lv->c1[d][a] = -1; Lv->w1[d][a] = 0.0; Lv->w0[d][a] += 0.25 * Lv->P.g[d]; }
        }
    }
}

/* visit the (up to 8) coarse cells that fine cell (i,j,k) interpolates from */
#define FOR_STENCIL(Lv, nc, i, j, k, BODY)                                              \
    do {                                                                                \
        int ci[2] = { (i) / 2, (Lv)->c1[0][i] }, cj[2] = { (j) / 2, (Lv)->c1[1][j] };   \
        int ck[2] = { (k) / 2, (Lv)->c1[2][k] };                                        \
        double wi[2] = { (Lv)->w0[0][i], (Lv)->w1[0][i] }, wj[2] = { (Lv)->w0[1][j], (Lv)->w1[1][j] }; \
        double wk[2] = { (Lv)->w0[2][k], (Lv)->w1[2][k] };                              \
        for (int a = 0; a < 2; a++) { if (ci[a] < 0) continue;                          \
        for (int b = 0; b < 2; b++) { if (cj[b] < 0) continue;                          \
        for (int c = 0; c < 2; c++) { if (ck[c] < 0) continue;                          \
            size_t q = IDX(nc, ci[a], cj[b], ck[c]); double w = wi[a] * wj[b] * wk[c];  \
            BODY } } }                                                                  \
    } while (0)

/* rc = R rf, R = P^T / 8 */
static void restrict_to(const mg_level *Lv, const double *rf, double *rc)
{
    int n = Lv->P.n, nc = n / 2;
    memset(rc, 0, (size_t)nc * nc * nc * sizeof(double));
    for (int i = 0; i < n; i++)
        for (int j = 0; j < n; j++)
            for (int k = 0; k < n; k++) {
                double v = rf[IDX(n, i, j, k)] * 0.125;
                FOR_STENCIL(Lv, nc, i, j, k, rc[q] += w * v;);
            }
}

/* zf += P ec */
static void prolong_add(const mg_level *Lv, const double *ec, double *zf)
{
    int n = Lv->P.n, nc = n / 2;
    for (int i = 0; i < n; i++)
        for (int j = 0; j < n; j++)
            for (int k = 0; k < n; k++) {
                double s = 0.0;
                FOR_STENCIL(Lv, nc, i, j, k, s += w * ec[q];);
                zf[IDX(n, i, j, k)] += s;
            }
}

/* ---------- smoother ---------- */

/* Gauss-Seidel on the cells of one color ((i+j+k) & 1 == color) */
static void gs_color(const pcg_prob *P, const double *b, double *x, int color)
{
    int n = P->n;
    double h2 = P->h * P->h;
    size_t sx = (size_t)n * n;
    for (int i = 0; i < n; i++)
        for (int j = 0; j < n; j++)
            for (int k = (color + i + j) & 1; k < n; k += 2) {
                size_t p = IDX(n, i, j, k);
                double s = b[p] * h2;
                if (i > 0)     s += x[p - sx];
                if (i < n - 1) s += x[p + sx];
                if (j > 0)     s += x[p - n];
                if (j < n - 1) s += x[p + n];
                if (k > 0)     s += x[p - 1];
                if (k < n - 1) s += x[p + 1];
                x[p] = s / diag(P, i, j, k);
            }
}

/* ---------- coarsest level ---------- */

/* Dense Cholesky factor (row-major, lower triangle) of the matrix of P, N = n^3.  In the
 * singular case (1/h^2) 1 1^T / N is added, which makes it SPD and the solution zero-mean. */
double *mg_dense_factor(const pcg_prob *P)
{
    int n = P->n;
    size_t N = (size_t)n * n * n;
    double *A = calloc(N * N, sizeof(double)), *e = calloc(N, sizeof(double)), *col = malloc(N * sizeof(double));
    for (size_t c = 0; c < N; c++) {
        e[c] = 1.0;
        apply_A(P, e, col);
        e[c] = 0.0;
        for (size_t r = 0; r < N; r++) A[r * N + c] = col[r];
    }
    if (P->singular)
        for (size_t r = 0; r < N * N; r++) A[r] += 1.0 / (P->h * P->h) / (double)N;
    for (size_t j = 0; j < N; j++) {
        double d = A[j * N + j];
        for (size_t k = 0; k < j; k++) d -= A[j * N + k] * A[j * N + k];
        d = sqrt(d);
        A[j * N + j] = d;
        for (size_t i = j + 1; i < N; i++) {
            double s = A[i * N + j];
            for (size_t k = 0; k < j; k++) s -= A[i * N + k] * A[j * N + k];
            A[i * N + j] = s / d;
        }
    }
    free(e); free(col);
    return A;
}

void mg_dense_solve(const double *A, size_t N, const double *b, double *x)
{
    for (size_t i = 0; i < N; i++) {
        double s = b[i];
        for (size_t k = 0; k < i; k++) s -= A[i * N + k] * x[k];
        x[i] = s / A[i * N + i];
    }
    for (size_t i = N; i-- > 0;) {
        double s = x[i];
        for (size_t k = i + 1; k < N; k++) s -= A[k * N + i] * x[k];
        x[i] = s / A[i * N + i];
    }
}

static void coarse_solve(const mg_t *M, const double *b, double *x)
{
    size_t n = (size_t)M->L[M->nlev - 1].P.n;
    mg_dense_solve(M->chol, n * n * n, b, x);
}

/* ---------- cycle ---------- */

/* x = approximate solution of A_l x = b, starting from x = 0 */
static void cycle(mg_t *M, int l, const double *b, double *x)
{
    mg_level *Lv = &M->L[l];
    size_t N = (size_t)Lv->P.n * Lv->P.n * Lv->P.n;
    if (l == M->nlev - 1) { coarse_solve(M, b, x); return; }
    memset(x, 0, N * sizeof(double));
    for (int s = 0; s < M->nu1; s++) { gs_color(&Lv->P, b, x, 0); gs_color(&Lv->P, b, x, 1); }
    mg_level *Cv = &M->L[l + 1];
    apply_A(&Lv->P, x, Lv->t);
    for (size_t i = 0; i < N; i++) Lv->t[i] = b[i] - Lv->t[i];
    restrict_to(Lv, Lv->t, Cv->b);
    cycle(M, l + 1, Cv->b, Cv->x);
    /* W cycle (gamma = 2): a second visit corrects the residual left by the first */
    size_t Nc = (size_t)Cv->P.n * Cv->P.n * Cv->P.n;
    for (int g = 1; g < M->gamma; g++) {
        apply_A(&Cv->P, Cv->x, Cv->t);
        for (size_t i = 0; i < Nc; i++) Cv->d[i] = Cv->b[i] - Cv->t[i];
        cycle(M, l + 1, Cv->d, Lv->t);          /* Lv->t is free: the residual was already restricted */
        for (size_t i = 0; i < Nc; i++) Cv->x[i] += Lv->t[i];
    }
    prolong_add(Lv, Cv->x, x);
    for (int s = 0; s < M->nu2; s++) { gs_color(&Lv->P, b, x, 1); gs_color(&Lv->P, b, x, 0); }
}

/* ---------- interface ---------- */

mg_t *mg_setup(const pcg_prob *P)
{
    int nc = env_int("MG_NC", 4);
    mg_t *M = calloc(1, sizeof(*M));
    M->nu1 = env_int("MG_NU1", 1);
    M->nu2 = env_int("MG_NU2", 1);
    M->gamma = env_int("MG_GAMMA", 1);
    int nlev = 1;
    for (int n = P->n; n > nc && n % 2 == 0; n /= 2) nlev++;
    M->nlev = nlev;
    int nco = P->n >> (nlev - 1);
    if (nco > 16) {   /* odd n stopped the coarsening: the dense coarsest solve would be too large */
        fprintf(stderr, "mg: n=%d cannot be coarsened below %d (use n = m * 2^k with small m)\n", P->n, nco);
        exit(1);
    }
    M->L = calloc(nlev, sizeof(mg_level));
    for (int l = 0; l < nlev; l++) {
        mg_level *Lv = &M->L[l];
        Lv->P = *P;
        Lv->P.n = P->n >> l;
        Lv->P.h = P->h * (double)(1 << l);
        size_t N = (size_t)Lv->P.n * Lv->P.n * Lv->P.n;
        Lv->t = malloc(N * sizeof(double));
        if (l > 0) { Lv->x = malloc(N * sizeof(double)); Lv->b = malloc(N * sizeof(double)); Lv->d = malloc(N * sizeof(double)); }
        if (l < nlev - 1) build_weights(Lv);
    }
    M->chol = mg_dense_factor(&M->L[nlev - 1].P);
    return M;
}

void mg_free(mg_t *M)
{
    for (int l = 0; l < M->nlev; l++) {
        mg_level *Lv = &M->L[l];
        free(Lv->x); free(Lv->b); free(Lv->t); free(Lv->d);
        for (int d = 0; d < 3; d++) { free(Lv->c1[d]); free(Lv->w0[d]); free(Lv->w1[d]); }
    }
    free(M->L); free(M->chol); free(M);
}

void mg_apply(mg_t *M, const double *r, double *z) { cycle(M, 0, r, z); }

int mg_levels(const mg_t *M) { return M->nlev; }

void mg_print(const mg_t *M)
{
    printf("mg: levels=%d (n=", M->nlev);
    for (int l = 0; l < M->nlev; l++) printf("%s%d", l ? "," : "", M->L[l].P.n);
    printf(") nu1=%d nu2=%d gamma=%d\n", M->nu1, M->nu2, M->gamma);
}
