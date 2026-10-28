#!/bin/bash
#SBATCH --account=g34
#SBATCH --job-name=e2e-raster-truck
#SBATCH --partition=debug
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=288
#SBATCH --time=00:30:00
#SBATCH --uenv=pytorch/v2.9.1:v2
#SBATCH --view=default
#SBATCH --output=logs/e2e-raster-truck-%j.log

# End-to-end leave-one-out of the warp-autonomous rasterizer on a small model:
# T&T Truck, 4 GPUs, bsz 4, 30k images, --budget $BUDGET (default 1.5M), as
# test_fast.sbatch's truck_budget4. Runs gsplat's rasterizer
# (--fast_raster gsplat) and the warp rasterizer alternately, REPS times each,
# on the same node. Rubble counterpart: e2e_raster.sbatch.
# Set SRC to a worktree of the commit to run.

set -euxo pipefail
export VENV=/capstor/scratch/cscs/scurdin/venvs/grendel
export TRUCK=/capstor/scratch/cscs/scurdin/data/tandt/truck
export SRC=${SRC:-$HOME/Grendel-GS} BUDGET=${BUDGET:-1500000} REPS=${REPS:-2}
export OUT=/capstor/scratch/cscs/scurdin/output/e2e_raster_truck_$SLURM_JOB_ID
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
git -C $SRC log -1 --format="commit %h %s" || true
mkdir -p $OUT

srun -u bash <<'EOF'
    set -uxo pipefail
    . $VENV/bin/activate
    cd $SRC
    for REP in $(seq $REPS); do
        for RAST in gsplat warp; do
            RUN=${RAST}_$REP
            echo "=== $RUN $(date)"
            python -m torch.distributed.run --standalone --nnodes=1 --nproc-per-node=4 \
                train.py -s $TRUCK --backend fast --fast_raster $RAST --budget $BUDGET \
                --bsz 4 --iterations 30000 --eval --log_interval 250 \
                --test_iterations 7000 15000 30000 --save_iterations 30000 \
                --enable_timer --end2end_time --model_path $OUT/$RUN < /dev/null
            echo "${RUN}_exit $?"
        done
    done
EOF

for RUN in $(ls $OUT); do
    LOG=$OUT/$RUN/python_ws=4_rk=0.log
    echo "--- $RUN"
    grep -h "Evaluating\|end2end total_time" $LOG | tail -n 7
    TOTAL=0
    for PLY in $OUT/$RUN/point_cloud/iteration_*/point_cloud*.ply; do
        TOTAL=$((TOTAL + $(head -c 4096 $PLY | grep -a -m1 '^element vertex' | awk '{print $3}')))
    done
    echo "final gaussians: $TOTAL"
done
python3 $SRC/profiling/analyze_timers.py $OUT/* || true
