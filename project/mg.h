#ifndef MG_H
#define MG_H

/* Serial geometric multigrid for the problem of pcg.h, used as a preconditioner:
 * z = one cycle applied to r with a zero initial guess.
 *
 * Levels: n, n/2, n/4, ... while n is even and n > nc (same g, spacing doubles); the
 * operator on each level is the 7-point stencil rediscretized with the level's h.
 * Transfer: trilinear prolongation P (cell-centered; weights 3/4, 1/4 per direction, a
 * neighbour beyond a physical face contributes g[d] times the edge cell, so it is consistent
 * with the boundary condition), restriction R = P^T / 8.
 * Smoother: red-black Gauss-Seidel, red then black before the coarse correction and black
 * then red after it, so the cycle is a symmetric positive definite operator (valid for CG).
 * Coarsest level: dense Cholesky.  In the singular case the matrix is shifted by
 * (1/h^2) 1 1^T / N, which makes it SPD and gives a zero-mean solution.
 *
 * Environment overrides: MG_NC (coarsest n, default 4), MG_NU1, MG_NU2 (sweeps, default 1),
 * MG_GAMMA (1 = V cycle, 2 = W cycle, default 1). */

#include <stddef.h>
#include "pcg.h"

typedef struct mg_t mg_t;

mg_t *mg_setup(const pcg_prob *P);
void  mg_free(mg_t *M);
void  mg_apply(mg_t *M, const double *r, double *z);   /* z = M^{-1} r */
int   mg_levels(const mg_t *M);
void  mg_print(const mg_t *M);

/* dense Cholesky of the whole matrix of P (n^3 x n^3, row-major lower triangle) and its solve;
 * shared with the distributed hierarchy for the replicated coarsest level */
double *mg_dense_factor(const pcg_prob *P);
void    mg_dense_solve(const double *A, size_t N, const double *b, double *x);

#endif
