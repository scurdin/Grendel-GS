#!/bin/bash
#SBATCH --account=g34
#SBATCH --job-name=grendel-rubble-4n
#SBATCH --partition=normal
#SBATCH --nodes=4
#SBATCH --ntasks-per-node=1
#SBATCH --time=01:30:00
#SBATCH --uenv=pytorch/v2.9.1:v2
#SBATCH --view=default
#SBATCH --output=logs/train-rubble-4n-%j.log

# Reproduce the Grendel paper's 30.5M-Gaussian Rubble run (Appendix C.3,
# Table 4, EXP 7: 30,474,202 Gaussians, 27.06 test PSNR), matching the paper's
# setup as closely as it is stated:
#   - 16 GPUs (4 nodes x 4 GH200; paper: 16 A100 40GB), bsz 16 -> 1 image per GPU
#   - full 4591x3436 resolution, 200k images (~120 epochs)
#   - densification stops at 50k, grad threshold 0.0001, percent_dense 0.002
#   - otherwise default hyperparameters with sqrt(bsz) LR scaling (Grendel default)
# Changes vs the 1-node run (train_rubble.sbatch: 9.6M, 22.33 PSNR, loss rising
# during densification; see insights.md):
#   - 16 GPUs instead of 4: 1 image per GPU per batch, so per-GPU memory is well
#     below the 90% densification guard even at 30M+
#   - position LR schedule left at Grendel's default (position_lr_max_steps 30k)
#     instead of stretched to 200k: the paper says "default" learning rates, and
#     the stretched, 4x-scaled position LR is a suspect for the divergence
#   - PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True to cut the fragmentation
#     that the (reserved-memory based) 90% guard sees
# Still assumed (not stated in the paper): bsz 16; test split every 80th image
# (21 test / 1657 train, the official counts but not necessarily its images).
# Time estimate: the 1-node run took 3h52m of training at 9.6M; 4x the GPUs with
# 1 image each vs 3x the Gaussians -> roughly 1.5-2.5 h. Checkpoints at
# 50k/100k/150k/175k; resubmitting resumes from the latest one.
# Needs the data from download_rubble.sbatch.

set -euxo pipefail
export VENV=/capstor/scratch/cscs/scurdin/venvs/grendel
export DATA=/capstor/scratch/cscs/scurdin/data/rubble/rubble-colmap
export ITERS=200000
export DENSIFY_UNTIL=50000
export GRAD_THRESH=0.0001
export PERCENT_DENSE=0.002
export BSZ=16
export OUT=/capstor/scratch/cscs/scurdin/output/grendel_rubble_4n_g${GRAD_THRESH}_p${PERCENT_DENSE}_u${DENSIFY_UNTIL}
export MASTER_ADDR=$(scontrol show hostnames $SLURM_JOB_NODELIST | head -n 1)
export MASTER_PORT=29500
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

test -d $DATA/sparse/0
echo "images: $(ls $DATA/images | wc -l)"

# One launcher per node, each starting 4 ranks. Each node's first rank keeps the
# decoded images (~79 GB) in host memory and scatters slices to its node's GPUs.
# NCCL/libfabric settings for multi-node come from the uenv.
srun -u bash <<'EOF'
    . $VENV/bin/activate
    cd $HOME/Grendel-GS
    # not `torchrun`: that's the uenv's script, which runs outside the venv
    python -m torch.distributed.run \
        --nnodes=$SLURM_NNODES --nproc-per-node=4 --node-rank=$SLURM_NODEID \
        --master-addr=$MASTER_ADDR --master-port=$MASTER_PORT \
        train.py \
        -s $DATA \
        --model_path $OUT \
        --bsz $BSZ \
        --iterations $ITERS \
        --densify_until_iter $DENSIFY_UNTIL \
        --densify_grad_threshold $GRAD_THRESH \
        --percent_dense $PERCENT_DENSE \
        --llffhold 80 \
        --eval \
        --log_interval 1000 \
        --test_iterations 7000 15000 30000 50000 100000 150000 $ITERS \
        --save_iterations 50000 100000 $ITERS \
        --checkpoint_iterations 50000 100000 150000 175000 \
        --auto_start_checkpoint \
        --enable_timer --end2end_time --check_gpu_memory --check_cpu_memory
EOF

WS=$((SLURM_NNODES * 4))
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
