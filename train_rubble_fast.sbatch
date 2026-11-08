#!/bin/bash
#SBATCH --account=g34
#SBATCH --job-name=rubble-fast
#SBATCH --partition=normal
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=288
#SBATCH --time=01:45:00
#SBATCH --uenv=pytorch/v2.9.1:v2
#SBATCH --view=default
#SBATCH --output=logs/train-rubble-fast-%j.log

# Rubble with the authors' EXP 7 arguments (train_rubble_paper_exp7_1n.sbatch:
# 1 node, bsz 16, 200k images, densify to 50k at 0.0001 / 0.002, opacity
# reset every 9000, sqrt LR scaling, llffhold 83) on --backend fast.
# Default backend, same setup: 31,890,301 Gaussians, 27.50 test PSNR,
# 3h57m (job 4950985).
#   MODE=threshold  Grendel's gradient-threshold densification
#   MODE=budget     --budget $BUDGET (default 32M), SCHEDULE=taming|linear
#   ITERS           images to train (default 200000; e.g. 50000 for the
#                   densification phase only)
#   SRC             checkout to run (default ~/Grendel-GS), e.g. a git worktree
#                   of a commit, so later edits don't reach a queued job
#   EXTRA_ARGS      more train.py arguments
#   NAME            suffix of the output directory (several runs in one job)
#   DENSIFY_UNTIL, GRAD, PDENSE  densification stop and thresholds (default
#                   EXP 7: 50000, 0.0001, 0.002; paper_rubble.sbatch sets them)
# e.g. `sbatch --export=ALL,MODE=budget,BUDGET=32000000 train_rubble_fast.sbatch`

set -euxo pipefail
export VENV=/capstor/scratch/cscs/scurdin/venvs/grendel
export DATA=/capstor/scratch/cscs/scurdin/data/rubble/rubble-colmap
export MODE=${MODE:-threshold}
export BUDGET=${BUDGET:-32000000}
export ITERS=${ITERS:-200000}
export SCHEDULE=${SCHEDULE:-linear}
export SRC=${SRC:-$HOME/Grendel-GS} EXTRA_ARGS=${EXTRA_ARGS:-}
export DENSIFY_UNTIL=${DENSIFY_UNTIL:-50000} GRAD=${GRAD:-0.0001} PDENSE=${PDENSE:-0.002}
git -C $SRC log -1 --format="commit %h %s" || true
TAG=$MODE; [ $MODE = budget ] && TAG=budget$((BUDGET / 1000000))M_$SCHEDULE
[ $ITERS != 200000 ] && TAG=${TAG}_$((ITERS / 1000))k
[ -n "${NAME:-}" ] && TAG=${TAG}_$NAME
export OUT=/capstor/scratch/cscs/scurdin/output/rubble_fast_${TAG}_$SLURM_JOB_ID
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
[ $MODE = budget ] && export EXTRA="--budget $BUDGET --budget_schedule $SCHEDULE" || export EXTRA=""

srun -u bash <<'EOF'
    . $VENV/bin/activate
    cd $SRC
    python -m torch.distributed.run --standalone --nnodes=1 --nproc-per-node=4 \
        train.py -s $DATA --model_path $OUT --backend fast $EXTRA \
        --llffhold 83 --eval --bsz 16 --iterations $ITERS \
        --densify_until_iter $DENSIFY_UNTIL --densify_grad_threshold $GRAD --percent_dense $PDENSE \
        --opacity_reset_interval 9000 --lr_scale_mode sqrt \
        --log_interval 1000 \
        --test_iterations $(for i in 7000 15000 30000 50000 100000 150000 $ITERS; do [ $i -le $ITERS ] && echo -n "$i "; done) \
        --save_iterations $ITERS \
        --enable_timer --end2end_time --check_gpu_memory $EXTRA_ARGS < /dev/null
EOF

LOG=$OUT/python_ws=4_rk=0.log
grep -h "Evaluating\|end2end total_time\|stop densification" $LOG | tail -n 20
grep -h "Now num of 3dgs" $LOG | awk 'NR % 50 == 0' | cut -c1-140 | tail -n 12
TOTAL=0
for PLY in $OUT/point_cloud/iteration_*/point_cloud_rk*_ws4.ply; do
    TOTAL=$((TOTAL + $(head -c 4096 $PLY | grep -a -m1 '^element vertex' | awk '{print $3}')))
done
echo "final gaussians: $TOTAL"
python3 $SRC/profiling/analyze_timers.py $OUT || true
