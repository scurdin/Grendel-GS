#!/bin/bash
#SBATCH --account=g34
#SBATCH --job-name=rubble-sweep
#SBATCH --partition=normal
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=288
#SBATCH --time=01:45:00
#SBATCH --uenv=pytorch/v2.9.1:v2
#SBATCH --view=default
#SBATCH --output=logs/sweep-rubble-%j.log

# One point of the primitive sweep on Rubble: --backend fast, --budget $BUDGET,
# bsz 16 on 4 GPUs, the schedule in epochs (1 epoch = 1657 train views,
# llffhold 83). Defaults are the authors' EXP 7 schedule converted to epochs
# (train_rubble_fast.sbatch; image counts within 1%):
#   EPOCHS=120      length (EXP 7: 200k images = 120.7 ep)
#   DENSIFY=30      linear budget growth from 0.3 ep to here (EXP 7: 50k = 30.2)
#   LR=18           position LR decay (EXP 7: 30k = 18.1; not tied to EPOCHS)
#   opacity reset every 5.4 ep (9000), densification every 0.06 ep (100)
# Every event is at a fixed epoch, so the evaluation at E epochs (every
# EVAL_EVERY from DENSIFY on) is the end of an E-epoch run. Evaluations
# before DENSIFY can land just after an opacity reset (truck: 6.4 PSNR).
# Time: ~42 min at 32M (job 5078276), roughly linear in BUDGET after
# densification; set --time accordingly.
# e.g. `sbatch --time=00:30:00 --export=ALL,BUDGET=8000000 sweep_rubble.sbatch`

set -euxo pipefail
export VENV=/capstor/scratch/cscs/scurdin/venvs/grendel
export DATA=/capstor/scratch/cscs/scurdin/data/rubble/rubble-colmap
export BUDGET=${BUDGET:-32000000}
export EPOCHS=${EPOCHS:-120}
export DENSIFY=${DENSIFY:-30}
export LR=${LR:-18}
export EVAL_EVERY=${EVAL_EVERY:-10}
export OUT=/capstor/scratch/cscs/scurdin/output/sweep_rubble/n$((BUDGET / 1000000))M_e${EPOCHS}_d${DENSIFY}_lr${LR}_$SLURM_JOB_ID
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TEST_EPOCHS="5 $(seq -s ' ' $DENSIFY $EVAL_EVERY $EPOCHS) $EPOCHS"

srun -u bash <<'EOF'
    . $VENV/bin/activate
    cd $HOME/Grendel-GS
    python -m torch.distributed.run --standalone --nnodes=1 --nproc-per-node=4 \
        train.py -s $DATA --model_path $OUT --backend fast --budget $BUDGET \
        --llffhold 83 --eval --bsz 16 --lr_scale_mode sqrt --percent_dense 0.002 \
        --epochs $EPOCHS --densify_from_epoch 0.3 --densify_until_epoch $DENSIFY \
        --densification_interval_epochs 0.06 --opacity_reset_interval_epochs 5.4 \
        --position_lr_epochs $LR \
        --test_epochs $TEST_EPOCHS --save_epochs $EPOCHS \
        --log_interval 1000 --enable_timer --end2end_time --check_gpu_memory < /dev/null
EOF

LOG=$OUT/python_ws=4_rk=0.log
grep -h -A 10 "^schedule:" $LOG
grep -h "Evaluating\|end2end total_time" $LOG
TOTAL=0
for PLY in $OUT/point_cloud/iteration_*/point_cloud_rk*_ws4.ply; do
    TOTAL=$((TOTAL + $(head -c 4096 $PLY | grep -a -m1 '^element vertex' | awk '{print $3}')))
done
echo "final gaussians: $TOTAL"
