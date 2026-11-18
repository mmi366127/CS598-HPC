#include <stdlib.h>
#include <math.h>
#include "coarse.h"

static double tent(int a, int b, int cf)       /* bilinear hat at fine offset (a,b) from a coarse node */
{
    double wa = 1.0 - (double)abs(a) / cf, wb = 1.0 - (double)abs(b) / cf;
    return (wa > 0 && wb > 0) ? wa * wb : 0.0;
}

int coarse_setup(coarse_t *C, int N, int nc, double h)
{
    C->N = N; C->nc = nc; C->mc = nc - 1;
    if (nc < 4 || N % nc) return 1;
    C->cf = N / nc;
    int cf = C->cf, mc = C->mc, R = 2 * cf + 1;
    /* Galerkin stencil from the patch of fine nodes [-R,R]^2 around one coarse node:
     * st[dI][dJ] = sum_x t_{dI,dJ}(x) (A t_{0,0})(x),  A = (4u - nbrs)/h^2 */
    double c = 1.0 / (h * h);
    for (int dI = -1; dI <= 1; dI++)
        for (int dJ = -1; dJ <= 1; dJ++) {
            double s = 0.0;
            for (int a = -R; a <= R; a++)
                for (int b = -R; b <= R; b++) {
                    double t = tent(a - cf * dI, b - cf * dJ, cf);
                    if (t == 0.0) continue;
                    double At = c * (4.0 * tent(a, b, cf) - tent(a - 1, b, cf) - tent(a + 1, b, cf)
                                     - tent(a, b - 1, cf) - tent(a, b + 1, cf));
                    s += t * At;
                }
            C->st[dI + 1][dJ + 1] = s;
        }
    C->n = mc * mc; C->bw = mc + 1;
    int n = C->n, bw = C->bw;
    C->L = calloc((size_t)n * (bw + 1), sizeof(double));
    /* banded Cholesky, row by row:  A = L L^T,  q = I*mc + J */
    for (int i = 0; i < n; i++) {
        for (int j = (i - bw > 0 ? i - bw : 0); j <= i; j++) {
            int Ii = i / mc, Ji = i % mc, Ij = j / mc, Jj = j % mc, dI = Ii - Ij, dJ = Ji - Jj;
            double s = (abs(dI) <= 1 && abs(dJ) <= 1) ? C->st[dI + 1][dJ + 1] : 0.0;
            int k0 = i - bw > j - bw ? i - bw : j - bw; if (k0 < 0) k0 = 0;
            for (int k = k0; k < j; k++) s -= C->L[(size_t)i * (bw + 1) + (i - k)] * C->L[(size_t)j * (bw + 1) + (j - k)];
            if (j < i) C->L[(size_t)i * (bw + 1) + (i - j)] = s / C->L[(size_t)j * (bw + 1)];
            else { if (s <= 0.0) return 2; C->L[(size_t)i * (bw + 1)] = sqrt(s); }
        }
    }
    C->ci = malloc((N - 1) * sizeof(int)); C->cw = malloc((N - 1) * sizeof(double));
    for (int a = 0; a < N - 1; a++) {
        int node = a + 1;
        C->ci[a] = node / cf;
        C->cw[a] = 1.0 - (double)(node % cf) / cf;
    }
    return 0;
}

void coarse_free(coarse_t *C) { free(C->L); free(C->ci); free(C->cw); C->L = NULL; C->ci = NULL; C->cw = NULL; }

/* coarse interior index I (1..mc) -> slot I-1; I = 0 or nc is the boundary (dropped) */
void coarse_restrict(const coarse_t *C, int i0, int nx, int j0, int ny, const double *r, double *c)
{
    int mc = C->mc;
    for (int i = 0; i < nx; i++) {
        int I0 = C->ci[i0 + i]; double wi = C->cw[i0 + i];
        for (int j = 0; j < ny; j++) {
            int J0 = C->ci[j0 + j]; double wj = C->cw[j0 + j], v = r[(size_t)i * ny + j];
            if (I0 >= 1) {
                if (J0 >= 1)  c[(I0 - 1) * mc + J0 - 1] += wi * wj * v;
                if (J0 + 1 <= mc) c[(I0 - 1) * mc + J0] += wi * (1 - wj) * v;
            }
            if (I0 + 1 <= mc) {
                if (J0 >= 1)  c[I0 * mc + J0 - 1] += (1 - wi) * wj * v;
                if (J0 + 1 <= mc) c[I0 * mc + J0] += (1 - wi) * (1 - wj) * v;
            }
        }
    }
}

void coarse_prolong_add(const coarse_t *C, int i0, int nx, int j0, int ny, const double *e, double *z)
{
    int mc = C->mc;
    for (int i = 0; i < nx; i++) {
        int I0 = C->ci[i0 + i]; double wi = C->cw[i0 + i];
        for (int j = 0; j < ny; j++) {
            int J0 = C->ci[j0 + j]; double wj = C->cw[j0 + j], v = 0.0;
            if (I0 >= 1) {
                if (J0 >= 1)  v += wi * wj * e[(I0 - 1) * mc + J0 - 1];
                if (J0 + 1 <= mc) v += wi * (1 - wj) * e[(I0 - 1) * mc + J0];
            }
            if (I0 + 1 <= mc) {
                if (J0 >= 1)  v += (1 - wi) * wj * e[I0 * mc + J0 - 1];
                if (J0 + 1 <= mc) v += (1 - wi) * (1 - wj) * e[I0 * mc + J0];
            }
            z[(size_t)i * ny + j] += v;
        }
    }
}

void coarse_solve(const coarse_t *C, double *c)
{
    int n = C->n, bw = C->bw;
    for (int i = 0; i < n; i++) {                      /* L w = c */
        double s = c[i];
        for (int k = (i - bw > 0 ? i - bw : 0); k < i; k++) s -= C->L[(size_t)i * (bw + 1) + (i - k)] * c[k];
        c[i] = s / C->L[(size_t)i * (bw + 1)];
    }
    for (int i = n - 1; i >= 0; i--) {                 /* L^T x = w */
        double s = c[i];
        int kmax = i + bw < n - 1 ? i + bw : n - 1;
        for (int k = i + 1; k <= kmax; k++) s -= C->L[(size_t)k * (bw + 1) + (k - i)] * c[k];
        c[i] = s / C->L[(size_t)i * (bw + 1)];
    }
}

double coarse_solve_flops(const coarse_t *C) { return 4.0 * C->n * C->bw + 2.0 * C->n; }
