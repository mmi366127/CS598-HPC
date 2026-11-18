#ifndef POISSON_H
#define POISSON_H
/* Serial solvers for the HW5 problem (problem.h).  Vectors are compact M*M arrays,
 * index i*M + j.  hist (optional, size maxit+1) receives ||r_k||_2, k = 0..iters.
 * If uref != NULL, ehist (size maxit+1) receives max|u_k - uref| (diagnostic, costs a pass). */

/* Jacobi iteration  u <- u + D^{-1}(b - A u),  D = 4/h^2.  Stops when ||r|| <= rtol ||r0||. */
pcg_info jacobi_solve(const prob2 *P, const double *b, double *u, double rtol, int maxit,
                      double *hist, const double *uref, double *ehist);

/* (Preconditioned) CG; pc = PC_NONE | PC_JACOBI | PC_COARSE (Jacobi + coarse-grid correction,
 * nc coarse intervals per direction). */
pcg_info pcg_solve(const prob2 *P, const double *b, double *u, pc_t pc, int nc, double rtol,
                   int maxit, double *hist, const double *uref, double *ehist);

/* ||b - A u||_2 */
double residual_norm(const prob2 *P, const double *b, const double *u);
#endif
