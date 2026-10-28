#!/bin/bash
#SBATCH --account=g34
#SBATCH --job-name=e2e-raster
#SBATCH --partition=normal
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=288
#SBATCH --time=01:45:00
#SBATCH --uenv=pytorch/v2.9.1:v2
#SBATCH --view=default
#SBATCH --output=logs/e2e-raster-%j.log

# End-to-end leave-one-out of the warp-autonomous rasterizer: two full Rubble
# runs (train_rubble_fast.sbatch, --budget 32e6, linear schedule, 200k
# images) back to back on the same node and code, with gsplat's rasterizer
# (--fast_raster gsplat) and with the warp rasterizer (default).
# Set SRC to a worktree of the commit to run, as for train_rubble_fast.sbatch.

set -euxo pipefail
export MODE=budget SCHEDULE=linear SRC=${SRC:-$HOME/Grendel-GS}
for NAME in gsplat warp; do
    EXTRA_ARGS=""
    [ $NAME = gsplat ] && EXTRA_ARGS="--fast_raster gsplat"
    NAME=$NAME EXTRA_ARGS=$EXTRA_ARGS bash $SRC/train_rubble_fast.sbatch || echo "$NAME failed"
done
