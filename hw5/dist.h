#ifndef DIST_H
#define DIST_H
/* Distributed Jacobi / (preconditioned) CG for the HW5 problem (problem.h).
 *
 * The M x M interior nodes are cut into a px x py process grid of blocks (sizes differ by at
 * most one when M is not divisible).  Rank = cx*py + cy.  Local vectors are compact, index
 * i*ny + j (j contiguous); the iterate (Jacobi) / search direction (CG) is stored padded with a
 * one-node ghost layer, filled by a 4-neighbor halo exchange.  The ghost at a physical boundary
 * stays 0 (the boundary data is in b).
 *
 * Per iteration: Jacobi = 1 halo + 1 allreduce (residual norm);
 * CG = 1 halo + 2 allreduces ({p.q}, {r.z, r.r}) [+ 1 allreduce of the mc*mc coarse residual]. */
#include "problem.h"

typedef struct {
    prob2 P;
    int dims[2], coord[2];
    int nx, ny, i0, j0;
    int nbr[4];                 /* -x, +x, -y, +y neighbor ranks, -1 = physical boundary */
    size_t N;
    double *sbuf[2], *rbuf[2];  /* y-face pack buffers (x faces are contiguous rows, sent in place) */
} dist_t;

typedef struct {                /* seconds on this rank, accumulated over one solve */
    double total, halo, apply, vec, prec, reduce;
    double h_pack, h_wait, h_unpack;       /* halo split */
    double c_local, c_reduce, c_solve;     /* coarse correction: restrict+prolong, allreduce, banded solve */
    double c_setup;                        /* one-time factorization of the coarse operator (not in total) */
} dist_times;

void dist_choose_grid(int M, int nranks, int dims[2]);
void dist_init(dist_t *D, const prob2 *P, const int dims[2]);
void dist_free(dist_t *D);

pcg_info dist_jacobi(const dist_t *D, const double *b, double *u, double rtol, int maxit,
                     double *hist, dist_times *tm);
/* nc: coarse intervals per direction (PC_COARSE only) */
pcg_info dist_pcg(const dist_t *D, const double *b, double *u, pc_t pc, int nc, double rtol,
                  int maxit, double *hist, dist_times *tm);
/* ||b - A u||_2 (global) */
double dist_residual_norm(const dist_t *D, const double *b, const double *u);
/* flops of the coarse solve and flops per node per iteration (model, see report) */
double dist_flops_per_node(int method /*0 jacobi,1 cg,2 jpcg,3 cpcg*/);
#endif
