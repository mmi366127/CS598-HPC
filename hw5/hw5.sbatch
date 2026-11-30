#!/bin/bash
#SBATCH --account=26fa-cs598pa-eng
#SBATCH --partition=eng-instruction
#SBATCH --constraint=AE7713
#SBATCH --time=02:00:00
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=128
#SBATCH --cpus-per-task=1
#SBATCH --exclusive
#SBATCH --exclude=ccc0393    # mpirun fails (exit 213) on this node
#SBATCH --job-name=hw5
#SBATCH --output=logfile_%x_%j
#
# usage: sbatch --export=ALL,SWEEP=<name> hw5.sbatch                       (one 128-core AMD node)
#        sbatch --nodes=2 --ntasks-per-node=8 --export=ALL,SWEEP=eff16 hw5.sbatch   (two nodes, 8 ranks each)
#   SWEEP = test     correctness: parallel vs serial (all four methods), P = 1..128, non-divisible grids
#           conv     serial: iteration counts vs kappa (residual and error criteria), discretization error  [1 core]
#           fixed    strong scaling, 100 fixed iterations: N = 1024/4096/8192, P = 1..128, jacobi/jpcg/cpcg
#           full     strong scaling to rtol 1e-10 (time to solution): jpcg, cpcg (+ jacobi at N = 256)
#           np2      non-power-of-two process counts, N = 960
#           decomp   process-grid shape at P = 8, 32, 128, N = 4096
#           weak     weak scaling: L x L nodes per rank, P = k^2 (N = L k + 1)
#           local    local-size sweep, P = 1, 4, 16, 64: nodes per rank L^2 for L = 8 .. 2048
#           place    rank placement (core | l3cache | numa | socket), N = 2048/4096, P = 2..64
#           transport  intra-node transport: default (UCX) vs ob1+vader
#           coarse   coarse-grid size sweep (nc) at N = 2048, P = 16, 128; full solves
#           eff16    HW question: P = 16 (+ P = 1 baseline) vs N, jacobi/jpcg/cpcg, 100 fixed iterations.
#                    nodes=2: 8 ranks per node (HW setup); nodes=1: all 16 ranks on one node.  LAYOUT=pack|spread
# Each run appends one line to results/<SWEEP><OUTSFX>_<mode>.txt (mode = fixed | full | test).
SWEEP=${SWEEP:-fixed}
export PCG_WARMUP=${PCG_WARMUP-20}     # untimed warm-up solve (the first solve at high P is much slower)

module load openmpi/5.0.1-gcc-13.3.0
echo "host=$(hostname) nodes=$SLURM_NNODES cores=$(nproc) $(grep -m1 'model name' /proc/cpuinfo)"
cd "$SLURM_SUBMIT_DIR"
BUILD=$(mktemp -d /tmp/hw5_build.XXXXXX)       # node-local, -march=native
cp Makefile *.c *.h "$BUILD"/
make -s -C "$BUILD" poisson_mpi poisson_serial || exit 1
EXE=$BUILD/poisson_mpi
RES=results
mkdir -p "$RES"
unset OMPI_MCA_ras_base_verbose
# one node: shared-memory BTL (the default UCX path is slower intra-node); several nodes: default (UCX)
if [ "${TRANSPORT:-vader}" = vader ] && [ "${SLURM_NNODES:-1}" = 1 ]; then export OMPI_MCA_pml=ob1 OMPI_MCA_btl=self,vader; fi
RAW=$BUILD/raw.txt
LOG=$RES/$SWEEP$OUTSFX.log; : > "$LOG"
POW2="1 2 4 8 16 32 64 128"
METHODS="jacobi jpcg cpcg"

# mpi_map <P>: Open MPI mapping options (MAP=core|l3cache|numa|socket on one node; LAYOUT=pack|spread across nodes)
mpi_map() {
    if [ "${SLURM_NNODES:-1}" -gt 1 ]; then
        local ppn=$(( $1 / SLURM_NNODES )); [ $ppn -lt 1 ] && ppn=1
        if [ "${LAYOUT:-pack}" = spread ]; then echo "--map-by ppr:$((ppn>1?ppn/2:1)):package:PE=$((64/(ppn>1?ppn/2:1))) --bind-to core"
        else echo "--map-by ppr:$ppn:node --bind-to core"; fi
    else echo "--map-by ${MAP:-l3cache} --bind-to core"; fi
}

# run <mode> <N> <P> <grid> <method> [nc]
run() {
    local mode=$1 N=$2 P=$3 grid=$4 m=$5 nc=${6:-${NC:-32}} out args
    out=$RES/${SWEEP}${OUTSFX}_$mode.txt
    if [ "$mode" = fixed ]; then args="$N $m 0 ${ITERS:-100} $grid ${REPS:-3} $nc"
    else args="$N $m 1e-10 ${MAXIT:-3000000} $grid ${FULLREPS:-1} $nc"; fi
    mpirun -np "$P" $(mpi_map $P) $EXE $args > "$RAW" 2>&1
    local rc=$?
    echo "[run mode=$mode N=$N P=$P grid=$grid method=$m nc=$nc exit=$rc]" >> "$LOG"
    [ $rc -ne 0 ] && { echo "--- failed ($(hostname)):"; head -n 20 "$RAW"; } >> "$LOG"
    grep -a -E '^N=|t_reps' "$RAW" | sed "/^N=/s/\$/ map=${MAP:-l3cache} layout=${LAYOUT:-pack} nodes=${SLURM_NNODES:-1} tag=${TAG:-default}/" | tee -a "$out"
}

case $SWEEP in
test)
    out=$RES/test_test.txt; : > "$out"
    for m in jacobi cg jpcg cpcg; do
        $BUILD/poisson_serial 96 $m 1e-8 1000000 16 | sed 's/^/SERIAL /' | tee -a "$out"
        for P in 1 4 6 16 27 64 100 128; do
            mpirun -np $P $(mpi_map $P) $EXE 96 $m 1e-8 1000000 auto 1 16 2>&1 | grep -a '^N=' | tee -a "$out"
        done
    done ;;
conv)
    out=$RES/conv_serial.txt; : > "$out"
    export OMPI_MCA_pml=ob1 OMPI_MCA_btl=self,vader
    for N in 8 16 24 32 48 64 96 128 192 256; do
        $BUILD/poisson_serial $N jacobi 1e-10 3000000 16 0 1 | tee -a "$out"
    done
    for m in cg jpcg; do for N in 8 16 24 32 48 64 96 128 192 256 384 512 768 1024 1536 2048; do
        $BUILD/poisson_serial $N $m 1e-12 100000 16 0 1 | tee -a "$out"
    done; done
    for nc in 8 16 32; do for N in 64 128 192 256 384 512 768 1024 1536 2048; do
        [ $((N % nc)) -eq 0 ] && $BUILD/poisson_serial $N cpcg 1e-12 100000 $nc 0 1 | tee -a "$out"
    done; done ;;
fixed)
    for N in 1024 4096 8192; do for m in $METHODS; do for P in $POW2; do run fixed $N $P auto $m; done; done; done ;;
full)
    for N in 256 1024 4096; do for m in jpcg cpcg; do for P in $POW2; do
        [ $N -eq 4096 ] && [ $P -lt 16 ] && continue
        run full $N $P auto $m
    done; done; done
    for P in $POW2; do run full 256 $P auto jacobi; done ;;
np2)
    for P in 1 2 4 6 9 12 16 25 36 49 64 81 100 121 128; do for m in $METHODS; do run fixed 960 $P auto $m; done; done ;;
decomp)
    for g in 8x1:8 1x8:8 4x2:8 2x4:8  32x1:32 1x32:32 8x4:32 4x8:32  128x1:128 1x128:128 16x8:128 8x16:128; do
        for m in jacobi jpcg; do run fixed 4096 ${g#*:} ${g%:*} $m; done
    done ;;
weak)
    for L in 128 512 1024; do for k in 1 2 3 4 5 6 7 8 9 10 11; do for m in jacobi jpcg; do
        run fixed $((L*k+1)) $((k*k)) ${k}x${k} $m
    done; done; done ;;
local)
    for k in 1 2 4 8; do for L in 8 16 32 64 128 256 512 1024 2048; do for m in jacobi jpcg; do
        [ $L -ge 2048 ] && [ $k -gt 2 ] && continue
        run fixed $((L*k+1)) $((k*k)) ${k}x${k} $m
    done; done; done ;;
place)
    echo "--- topology" >> "$LOG"; lscpu | grep -E "Model name|Socket|NUMA|L3|Thread|Core" >> "$LOG"
    for MAP in core l3cache numa socket; do
        echo "--- bindings MAP=$MAP P=8" >> "$LOG"
        mpirun -np 8 --map-by $MAP --bind-to core --report-bindings hostname 2>&1 | grep -a "MCW rank" >> "$LOG"
        for N in 2048 4096; do for P in 2 4 8 16 32 64; do for m in jacobi jpcg; do MAP=$MAP run fixed $N $P auto $m; done; done; done
    done ;;
transport)
    ompi_info --param pml all 2>/dev/null | grep -a -i "ucx\|ob1" | head -3 >> "$LOG"
    for T in default vader; do
        unset OMPI_MCA_pml OMPI_MCA_btl
        [ $T = vader ] && export OMPI_MCA_pml=ob1 OMPI_MCA_btl=self,vader
        for N in 512 2048; do for P in 8 16 64 128; do TAG=$T run fixed $N $P auto jpcg; done; done
    done ;;
coarse)
    for P in 16 128; do for N in 2048; do
        run full $N $P auto jpcg
        for nc in 8 16 32 64 128 256; do run full $N $P auto cpcg $nc; done
    done; done
    for nc in 8 16 32 64 128 256; do for P in 1 16 128; do run fixed 2048 $P auto cpcg $nc; done; done ;;
eff16)
    # P = 1 baseline and P = 16 (8 ranks/node when nodes = 2) for each N
    for N in 64 96 128 192 256 384 512 768 1024 1536 2048 3072 4096 6144 8192; do
        for m in $METHODS; do
            REPS=3 run fixed $N 1 1x1 $m
            run fixed $N 16 auto $m
        done
    done ;;
*) echo "unknown SWEEP=$SWEEP"; exit 1 ;;
esac
rm -rf "$BUILD"
echo "SWEEP-COMPLETE $SWEEP"
