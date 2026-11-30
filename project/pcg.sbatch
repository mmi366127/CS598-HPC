#!/bin/bash
#SBATCH --account=26fa-cs598pa-eng
#SBATCH --partition=eng-instruction
#SBATCH --constraint=AE7713
#SBATCH --time=01:00:00
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=128
#SBATCH --cpus-per-task=1
#SBATCH --exclusive
#SBATCH --exclude=ccc0393    # mpirun fails (exit 213) on this node
#SBATCH --job-name=pcg
#SBATCH --output=logfile_%x_%j
#
# usage: sbatch --export=ALL,SWEEP=<name> pcg.sbatch
#   SWEEP = test    correctness vs serial (cos, sincos; P up to 128)
#           fixed   strong scaling, n = 128/256/512, P = 1..128 (powers of 2), 100 fixed iterations
#           full    same, solved to rtol 1e-10 (n = 512 only for P >= 32)
#           n240    n = 240, non-power-of-2 process grids, fixed + full
#           decomp  n = 256, slab / pencil / block grids at P = 8, 32, 128 (fixed)
#           diag    P = 64..128 at n = 48, 128 (fixed): is P = 128 slowed by OS noise?
#           place   n = 256, 512: rank placement (MAP = core | l3cache | numa | socket), P = 2..64 (fixed)
#           fuse    fused vs unfused solver (PCG_FUSED), n = 128/256/512, P = 1..128, MAP=l3cache (fixed)
#           fullfuse  fused solver, MAP=l3cache, full solves (n = 512 only for P >= 16)
#           sync    t_halo without waiting: barrier before the halo (PCG_SYNC), n = 128/256, MAP=l3cache
#           halo    halo cost after the face-copy rewrite, with pack/wait/unpack/physical sub-timers, MAP=l3cache
#           transport  intra-node MPI transport: default (UCX) vs ob1+vader vs UCX shared memory (TAG)
#           weak    weak scaling: fixed cells per rank (L = 32, 64, 96), P = k^3 = 1..125, n = L*k (fixed)
#           local   local-size sweep: P = k^3 = 1, 8, 27, 64, cells per rank L^3 for L = 8..128 (fixed)
#           neumann Neumann case (3 pi cos cos cos, zero-flux on all faces): serial reference + parallel P = 1..128
#           resid   per-iteration residual histories (csv) in results/convergence/: neumann and sincos, n = 128,
#                   none/jacobi/ssor, serial and P = 8, 64
#           bw      cache/memory bandwidth microbenchmark (bench_bw): P and placement configurations
#           mg      multigrid-preconditioned CG (case cos): n = 128/256/512, P = 1..128, solved to rtol 1e-10, MAP=l3cache,
#                   with per-level timers (mglevel lines, last repetition)
#           mgtune  n = 256, P = 8, 64, 128: smoothing sweeps (MG_NU1=MG_NU2) 1/2 and coarsest size (MG_NC) 8/16
#           ssor    n = 256, block-SSOR and Jacobi, P = 1..128 (fixed + full)
# Case is sincos, preconditioner none unless stated.  Each run prints one line,
# appended to results/amd/<SWEEP>_<mode>.txt (mode = fixed | full | test).
SWEEP=${SWEEP:-fixed}
# extra env: PC=none|jacobi|ssor (preconditioner for the scaling sweeps, default none), TRANSPORT=vader|default, MAP=core|l3cache (rank placement), OUTSFX=_tag (suffix of result files), PCG_FUSED, PCG_SYNC
export PCG_WARMUP=${PCG_WARMUP-20}     # untimed warm-up solve: the first solve at P=128 is ~18x slower (diag2)
CASE=${CASE:-sincos}

module load openmpi/5.0.1-gcc-13.3.0
echo "host=$(hostname) cores=$(nproc) $(grep -m1 'model name' /proc/cpuinfo)"
cd "$SLURM_SUBMIT_DIR"
BUILD=$(mktemp -d /tmp/pcg_build.XXXXXX)       # node-local, -march=native
cp Makefile *.c *.h "$BUILD"/
make -s -C "$BUILD" pcg_mpi pcg_serial bench_bw || exit 1
EXE=$BUILD/pcg_mpi
RES=results/amd
mkdir -p "$RES"
unset OMPI_MCA_ras_base_verbose
# Intra-node transport: Open MPI's default (pml ucx) is 1.7-3x slower for the halo exchange here
# (see the `transport` sweep); use the shared-memory BTL unless TRANSPORT=default.
if [ "${TRANSPORT:-vader}" = vader ]; then export OMPI_MCA_pml=ob1 OMPI_MCA_btl=self,vader; fi
RAW=$BUILD/raw.txt
LOG=$RES/$SWEEP$OUTSFX.log; : > "$LOG"
POW2="1 2 4 8 16 32 64 128"

# run <mode> <n> <P> <grid> <pc> [case]
run() {
    local mode=$1 n=$2 P=$3 grid=$4 pc=$5 cs=${6:-$CASE} out
    out=$RES/${SWEEP}${OUTSFX}_$mode.txt
    if [ "$mode" = fixed ]; then args="$n $pc 0 100 $cs $grid 3"; else args="$n $pc 1e-10 20000 $cs $grid ${FULLREPS:-$([ $n -le 256 ] && echo 2 || echo 1)}"; fi
    mpirun -np "$P" --map-by ${MAP:-core} --bind-to core $EXE $args > "$RAW" 2>&1
    local rc=$?
    echo "[run mode=$mode n=$n P=$P grid=$grid pc=$pc exit=$rc]" >> "$LOG"
    [ $rc -ne 0 ] && { echo "--- failed ($(hostname)):"; head -n 20 "$RAW"; } >> "$LOG"
    grep -a -E '^n=|t_reps|^mglevel|^mg:' "$RAW" | sed "/^n=/s/\$/ map=${MAP:-core} tag=${TAG:-default}/" | tee -a "$out"
}

case $SWEEP in
mg)
    export PCG_WARMUP=3 MG_VERBOSE=1
    for n in 128 256 512; do for P in $POW2; do MAP=l3cache run full $n $P auto mg cos; done; done ;;
mgtune)
    export PCG_WARMUP=3 MG_VERBOSE=1
    for nu in 1 2; do for nc in 8 16; do for P in 8 64 128; do
        MG_NU1=$nu MG_NU2=$nu MG_NC=$nc TAG=nu${nu}_nc$nc MAP=l3cache run full 256 $P auto mg cos
    done; done; done ;;
test)
    out=$RES/test_test.txt; : > "$out"
    for cs in cos sincos; do for pc in none ssor; do
        $BUILD/pcg_serial 48 $pc 1e-10 5000 $cs | sed 's/^/SERIAL /' | tee -a "$out"
        for P in 1 8 27 64 128; do run test 48 $P auto $pc $cs; done
    done; done ;;
fixed)
    for n in 128 256 512; do for P in $POW2; do run fixed $n $P auto ${PC:-none}; done; done ;;
full)
    for n in 128 256 512; do for P in $POW2; do
        [ $n -eq 512 ] && [ $P -lt 32 ] && continue
        run full $n $P auto ${PC:-none}
    done; done ;;
n240)
    for g in 1x1x1:1 2x2x2:8 3x3x3:27 4x4x3:48 4x4x4:64 6x4x4:96 5x5x5:125 8x4x4:128; do
        P=${g#*:}; grid=${g%:*}
        run fixed 240 $P $grid ${PC:-none}; run full 240 $P $grid ${PC:-none}
    done ;;
decomp)
    for g in 8x1x1:8 4x2x1:8 2x2x2:8  32x1x1:32 16x2x1:32 8x4x1:32 4x4x2:32 \
             128x1x1:128 32x4x1:128 16x8x1:128 8x4x4:128; do
        run fixed 256 ${g#*:} ${g%:*} ${PC:-none}
    done ;;
ssor)
    for pc in ssor jacobi; do for P in $POW2; do
        run fixed 256 $P auto $pc; run full 256 $P auto $pc
    done; done ;;
diag)
    for n in 48 128; do for P in 64 96 112 120 126 128; do run fixed $n $P auto ${PC:-none}; done; done ;;
diag2)   # per-repetition times: is the first solve slow?  (FULLREPS reps in full mode)
    export FULLREPS=4; unset PCG_WARMUP
    for P in 8 64 128; do run full 48 $P auto ${PC:-none}; done
    export PCG_WARMUP=20
    for P in 8 64 128; do run full 48 $P auto ${PC:-none}; done ;;
place)
    echo "--- topology" >> "$LOG"; lscpu | grep -E "Model name|Socket|NUMA|L3|Thread|Core" >> "$LOG"
    for MAP in core l3cache numa socket; do
        echo "--- bindings MAP=$MAP P=8" >> "$LOG"
        mpirun -np 8 --map-by $MAP --bind-to core --report-bindings hostname 2>&1 | grep -a "MCW rank" >> "$LOG"
        for n in 256 512; do for P in 2 4 8 16 32 64; do MAP=$MAP run fixed $n $P auto ${PC:-none}; done; done
    done ;;
fuse)
    for U in 1 0; do
        if [ $U = 1 ]; then unset PCG_FUSED; else export PCG_FUSED=1; fi   # U=1: unfused, U=0: fused
        for n in 128 256 512; do for P in $POW2; do MAP=l3cache run fixed $n $P auto ${PC:-none}; done; done
    done ;;
fullfuse)
    for n in 128 256 512; do for P in $POW2; do
        [ $n -eq 512 ] && [ $P -lt 16 ] && continue
        MAP=l3cache run full $n $P auto ${PC:-none}
    done; done ;;
sync)
    export PCG_SYNC=1
    for n in 128 256; do for P in 8 16 32 64 128; do
        MAP=l3cache run fixed $n $P auto ${PC:-none}
        MAP=l3cache PCG_FUSED=1 run fixed $n $P auto ${PC:-none}
    done; done ;;
halo)
    for n in 128 256 512; do for P in 8 16 32 64 128; do MAP=l3cache run fixed $n $P auto ${PC:-none}; done; done ;;
transport)
    ompi_info --param pml all 2>/dev/null | grep -a -i "ucx\|ob1" | head -3 >> "$LOG"; ucx_info -v 2>&1 | head -2 >> "$LOG"
    for T in default vader ucxsm; do
        unset OMPI_MCA_pml OMPI_MCA_btl UCX_TLS
        case $T in
            vader) export OMPI_MCA_pml=ob1 OMPI_MCA_btl=self,vader ;;
            ucxsm) export UCX_TLS=sm,self ;;
        esac
        for n in 128 256; do for P in 8 64 128; do TAG=$T MAP=l3cache run fixed $n $P auto ${PC:-none}; done; done
    done ;;
weak)
    for L in 32 64 96; do for k in 1 2 3 4 5; do
        run fixed $((L*k)) $((k*k*k)) ${k}x${k}x${k} ${PC:-none}
    done; done ;;
local)
    for k in 1 2 3 4; do for L in 8 12 16 24 32 48 64 96 128; do
        run fixed $((L*k)) $((k*k*k)) ${k}x${k}x${k} ${PC:-none}
    done; done ;;
neumann)
    out=$RES/neumann_full.txt; : > "$out"
    for n in 16 32 64 128 256; do for pc in none jacobi ssor; do
        [ $n -eq 256 ] && [ $pc = ssor ] && continue
        $BUILD/pcg_serial $n $pc 1e-10 20000 neumann | sed 's/^/SERIAL /' | tee -a "$out"
    done; done
    for n in 96 128; do for P in 1 8 27 64 128; do for pc in none jacobi ssor; do
        run full $n $P auto $pc neumann
    done; done; done ;;
resid)
    OUT=$SLURM_SUBMIT_DIR/results/convergence; mkdir -p "$OUT"; T=$BUILD/ser; mkdir -p "$T"
    for cs in neumann sincos; do for pc in none jacobi ssor; do
        ( cd "$T" && $BUILD/pcg_serial 128 $pc 1e-10 20000 $cs > /dev/null && cp convergence.csv "$OUT/${cs}_n128_${pc}_serial.csv" )
        for P in 8 64; do
            mpirun -np $P --map-by ${MAP:-core} --bind-to core $EXE 128 $pc 1e-10 20000 $cs auto 1 "$OUT/${cs}_n128_${pc}_P$P.csv" > "$RAW" 2>&1
            echo "[resid $cs $pc P=$P exit=$?]" >> "$LOG"
            grep -a '^n=' "$RAW" | cut -c1-110 >> "$LOG"
        done
    done; done ;;
bw)
    out=$RES/bw.txt; : > "$out"
    for cfg in "1 core" "2 l3cache" "8 core" "8 l3cache" "16 l3cache" "32 l3cache" "64 l3cache" "128 l3cache"; do
        set -- $cfg
        echo "### P=$1 map=$2" >> "$out"
        mpirun -np $1 --map-by $2 --bind-to core $BUILD/bench_bw 2e9 2>&1 | grep -a -E "^#|^read|^triad" >> "$out"
    done ;;
*) echo "unknown SWEEP=$SWEEP"; exit 1 ;;
esac
rm -rf "$BUILD"
echo "SWEEP-COMPLETE $SWEEP"
