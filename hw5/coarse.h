#ifndef COARSE_H
#define COARSE_H
/* Coarse-grid correction  z += J Ac^{-1} J^T r,  Ac = J^T A J (Galerkin).
 * The coarse grid has nc intervals per direction (mc = nc-1 interior coarse nodes per
 * direction), coarse node I sits at fine node cf*I, cf = N/nc.  J is bilinear interpolation.
 * Ac is a 9-point stencil on the mc x mc coarse grid; it is factored once (banded Cholesky,
 * bandwidth mc+1) and applied redundantly on every rank, so the only communication is one
 * sum-allreduce of the mc*mc restricted residual. */
typedef struct {
    int N, nc, cf, mc;
    int n, bw;          /* system size mc*mc, half bandwidth mc+1 */
    double *L;          /* banded Cholesky factor, L[q*(bw+1) + d] = L(q, q-d) */
    double st[3][3];    /* Galerkin stencil */
    int *ci;            /* per fine interior index a (0..N-2): coarse index I0 = floor((a+1)/cf), */
    double *cw;         /*   weight on I0 (the weight on I0+1 is 1 - cw) */
} coarse_t;

int  coarse_setup(coarse_t *C, int N, int nc, double h);     /* 0 on success */
void coarse_free(coarse_t *C);
/* c (mc*mc) += J^T r over the block [i0,i0+nx) x [j0,j0+ny) (r compact nx*ny) */
void coarse_restrict(const coarse_t *C, int i0, int nx, int j0, int ny, const double *r, double *c);
void coarse_solve(const coarse_t *C, double *c);             /* c <- Ac^{-1} c, in place */
/* z += J e over the block */
void coarse_prolong_add(const coarse_t *C, int i0, int nx, int j0, int ny, const double *e, double *z);
/* flops of one coarse_solve */
double coarse_solve_flops(const coarse_t *C);
#endif
