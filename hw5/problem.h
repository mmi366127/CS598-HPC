#ifndef PROBLEM_H
#define PROBLEM_H
/* HW5 model problem:  -Laplace(u) = 0 on [0,1]^2,  u = ue on the boundary,  ue = sin(2x) exp(-2y).
 * N intervals per direction, h = 1/N, unknowns = the M x M interior nodes, M = N-1.
 * Global interior index i (0-based) is node i+1, x = (i+1) h.
 * We solve  A u0 = b  with  u0 = 0 on the boundary and  b = -A_grid u_b,  u_b = ue on the boundary
 * and 0 inside; the full solution is u0 + u_b.  For the 5-point stencil b is nonzero only next to
 * the boundary:  b_ij = (sum of the ue values of the boundary neighbors) / h^2. */
#include <math.h>

typedef struct { int N, M; double h; } prob2;

static inline prob2 prob_make(int N) { prob2 P = { N, N - 1, 1.0 / N }; return P; }

static inline double ue(double x, double y) { return sin(2.0 * x) * exp(-2.0 * y); }

/* b on the block [i0,i0+nx) x [j0,j0+ny) of the interior, compact storage b[i*ny + j] */
static inline void prob_rhs(const prob2 *P, int i0, int nx, int j0, int ny, double *b)
{
    double c = 1.0 / (P->h * P->h), h = P->h;
    for (int i = 0; i < nx; i++)
        for (int j = 0; j < ny; j++) {
            int gi = i0 + i, gj = j0 + j;
            double x = (gi + 1) * h, y = (gj + 1) * h, v = 0.0;
            if (gi == 0)        v += ue(0.0, y);
            if (gi == P->M - 1) v += ue(1.0, y);
            if (gj == 0)        v += ue(x, 0.0);
            if (gj == P->M - 1) v += ue(x, 1.0);
            b[(size_t)i * ny + j] = c * v;
        }
}

/* exact condition number of the Dirichlet 5-point Laplacian: lmax/lmin = cot^2(pi h / 2) */
static inline double prob_kappa(const prob2 *P)
{
    double t = tan(3.14159265358979323846 * P->h / 2.0);
    return 1.0 / (t * t);
}

typedef enum { PC_NONE = 0, PC_JACOBI, PC_COARSE } pc_t;
typedef struct { int iters; double res0, res; int converged; } pcg_info;

#endif
