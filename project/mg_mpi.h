#ifndef MG_MPI_H
#define MG_MPI_H

/* Distributed geometric multigrid preconditioner (distributed counterpart of mg.h).
 *
 * Every level uses the same px x py x pz process grid as the fine grid, so restriction and
 * prolongation are local apart from one ghost layer; level l has n/2^l cells per direction.
 * Coarsening continues while the local block sizes stay even (n must be divisible by the
 * process grid), the level is above MG_NC, and n_l/2 is still divisible by the grid.
 * Coarsest level (at most 16^3 cells): the residual is summed into a global vector with one
 * allreduce, every rank solves it with a dense Cholesky factor and keeps its block.
 *
 * Same operators as mg.h: trilinear prolongation, restriction P^T / 8, red-black
 * Gauss-Seidel with global (i+j+k) colors, so the result does not depend on the process
 * grid (up to rounding in the reductions).  V cycle only; MG_GAMMA is ignored.
 * Environment: MG_NC (default 8), MG_NU1, MG_NU2 (default 1). */

#include "pcg_mpi.h"

typedef struct mgd_t mgd_t;

mgd_t *mgd_setup(const pcg_dist *D);     /* NULL (message on rank 0) if n cannot be coarsened enough */
void   mgd_free(mgd_t *M);
void   mgd_apply(mgd_t *M, const double *r, double *z);   /* compact local vectors */
void   mgd_print(const mgd_t *M);        /* rank 0 only */
void   mgd_reset_times(mgd_t *M);
void   mgd_report(const mgd_t *M);       /* collective; prints `mglevel` lines on rank 0 */

#endif
