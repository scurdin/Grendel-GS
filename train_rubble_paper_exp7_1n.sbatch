#!/bin/bash
#SBATCH --account=g34
#SBATCH --job-name=grendel-rubble-exp7-1n
#SBATCH --partition=normal
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --time=06:00:00
#SBATCH --uenv=pytorch/v2.9.1:v2
#SBATCH --view=default
#SBATCH --output=logs/train-rubble-exp7-1n-%j.log

# 1-node (4 GPUs) version of train_rubble_paper_exp7.sbatch: the Grendel
# authors' Rubble EXP 7 arguments (neurips branch, final_scripts/rub_16g_b.sh;
# paper Table 4: 30,474,202 Gaussians, 27.06 test PSNR):
#   bsz 16, 200k iterations, --eval --llffhold 83, densify_until_iter 50000,
#   densify_grad_threshold 0.0001, percent_dense 0.002, opacity_reset_interval
#   9000, lr_scale_mode sqrt, other settings at defaults (position_lr_max_steps 30k).
# Adam betas: main's rule (beta**bsz; beta1 0.185 at bsz 16), not the paper
# branch's (beta1 0.5); --adam_betas_mode linear is left out on purpose.
# Differences from the paper's 16 GPUs: bsz 16 on 4 GPUs means 4 images per GPU
# per batch. The optimisation is the same (same batches, summed loss), only
# per-GPU memory and wall time grow:
#   - Memory: our earlier 1-node Rubble run peaked at ~3.4 GB allocated per 1M
#     Gaussians per GPU (15.9 GB at 1.4M). With expandable_segments that points to
#     a ceiling of ~22M before Grendel's 90% guard stops densification for good,
#     below the paper's 30.5M. The end of this job greps for "stop densification".
#   - Time: the 4-node run did 42.5 img/s on 16 GPUs; the earlier 1-node run did
#     14.3 img/s at 9.6M. At ~20-30M on 4 GPUs, expect ~10-12 img/s -> ~4.5-5.5 h.
#     Checkpoints at 50k/100k/150k/175k; resubmitting resumes from the latest one.
# Needs the data from download_rubble.sbatch.

set -euxo pipefail
export VENV=/capstor/scratch/cscs/scurdin/venvs/grendel
export DATA=/capstor/scratch/cscs/scurdin/data/rubble/rubble-colmap
export ITERS=200000
export OUT=/capstor/scratch/cscs/scurdin/output/grendel_rubble_paper_exp7_1n
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

test -d $DATA/sparse/0
echo "images: $(ls $DATA/images | wc -l)"

srun -u bash <<'EOF'
    . $VENV/bin/activate
    cd $HOME/Grendel-GS
    # not `torchrun`: that's the uenv's script, which runs outside the venv
    python -m torch.distributed.run --standalone --nnodes=1 --nproc-per-node=4 train.py \
        -s $DATA \
        --model_path $OUT \
        --llffhold 83 \
        --eval \
        --bsz 16 \
        --iterations $ITERS \
        --densify_until_iter 50000 \
        --densify_grad_threshold 0.0001 \
        --percent_dense 0.002 \
        --opacity_reset_interval 9000 \
        --lr_scale_mode sqrt \
        --log_interval 1000 \
        --test_iterations 7000 15000 30000 50000 100000 150000 $ITERS \
        --save_iterations 50000 100000 $ITERS \
        --checkpoint_iterations 50000 100000 150000 175000 \
        --auto_start_checkpoint \
        --enable_timer --end2end_time --check_gpu_memory --check_cpu_memory
EOF

WS=4
grep -h "betas" $OUT/python_ws=${WS}_rk=0.log | head -n 6 || true
grep -h "stop densification" $OUT/python_ws=${WS}_rk=0.log | head -n 5 || true
grep -h "Evaluating\|end2end total_time" $OUT/python_ws=${WS}_rk=0.log | tail -n 20

# Gaussian count per saved model: sum the per-rank shards
for DIR in $(ls -d $OUT/point_cloud/iteration_* | sort -V); do
    TOTAL=0
    for PLY in $DIR/point_cloud_rk*_ws${WS}.ply; do
        COUNT=$(head -c 4096 $PLY | grep -a -m1 '^element vertex' | awk '{print $3}')
        TOTAL=$((TOTAL + COUNT))
    done
    echo "gaussians ($(basename $DIR)): $TOTAL (paper EXP 7: 30,474,202, 27.06 PSNR)"
done
