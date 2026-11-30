#!/bin/bash
# Hybrid MPI + OpenMP + CUDA test of the lens tracer on CARC (layout as in as06 pi3.sl):
#   2 nodes x 1 MPI rank x 2 OpenMP threads, one GPU per thread.
#
# Submit from src/:   sbatch lens.sl
# Output:             lens.out  (log)   and   carc_test/  (images, src-maps)
#
# The job builds `lens` with MPI=1, renders a reference on ONE rank / ONE GPU,
# renders the same scenes on 2 nodes x 2 GPUs, and checks the outputs are byte-identical.
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=2
#SBATCH --partition=gpu
#SBATCH --gpus-per-task=2
#SBATCH --time=00:10:00
#SBATCH --output=lens.out
#SBATCH --account=anakano_429

# ---- environment: use the same modules you used to build pi3 (edit if names differ) ----
module purge
module load usc cuda          # gcc + openmpi + cuda
module list 2>&1

cd "$SLURM_SUBMIT_DIR" || exit 1
set -o pipefail

echo "##### build #####"
make clean && make MPI=1 || { echo "BUILD FAILED"; exit 1; }

OUT=carc_test
mkdir -p "$OUT"
PLY=../test_inputs/point_mass.ply        # a real point-cloud scene in addition to the built-in demo
MULTI=../test_inputs/two_lens_planes.ply # multi-plane lensing: lenses at z=30 and z=70, per-point k
fail=0

# run NAME RANKS GPUS ARGS... : RANKS MPI ranks (one per node); GPUS=1 restricts each rank to GPU 0
run() {
    local name=$1 ranks=$2 gpus=$3; shift 3
    local vis=0,1; [ "$gpus" = 1 ] && vis=0
    echo "----- $name: $ranks rank(s) x $gpus GPU(s): $* -----"
    mpirun -bind-to none -n "$ranks" -x CUDA_VISIBLE_DEVICES=$vis \
        ./lens "$@" --out "$OUT/$name.ppm" --src-map "$OUT/$name.bin" | tail -1
}

# compare REF NEW : byte-compare src-map and image
compare() {
    for ext in bin ppm; do
        if cmp -s "$OUT/$1.$ext" "$OUT/$2.$ext"; then echo "  $2.$ext: identical to $1.$ext"
        else echo "  $2.$ext: DIFFERS from $1.$ext"; fail=1; fi
    done
}

for scene in "demo:--ss 2" "uneven:--height 767 --ss 3" "ply:--ply $PLY --ss 2" \
             "multiplane:--ply $MULTI --z-src 50,100 --height 767 --ss 2"; do
    name=${scene%%:*}; args=${scene#*:}
    [ "$name" = ply ] && [ ! -f "$PLY" ] && { echo "skip ply scene ($PLY not found)"; continue; }
    [ "$name" = multiplane ] && [ ! -f "$MULTI" ] && { echo "skip multiplane scene ($MULTI not found)"; continue; }
    echo "##### scene: $name #####"
    run "${name}_ref" 1 1 $args || fail=1     # 1 rank, 1 GPU   (reference)
    run "${name}_mpi" 2 2 $args || fail=1     # 2 ranks x 2 GPUs (hybrid)
    compare "${name}_ref" "${name}_mpi"
done

echo "##### result #####"
[ $fail = 0 ] && echo "ALL IDENTICAL" || echo "SOME RUNS FAILED OR DIFFER"
exit $fail
