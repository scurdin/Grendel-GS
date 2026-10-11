#!/bin/bash
#SBATCH --account=g34
#SBATCH --job-name=grendel-rubble-exp7
#SBATCH --partition=normal
#SBATCH --nodes=4
#SBATCH --ntasks-per-node=1
#SBATCH --time=02:00:00
#SBATCH --uenv=pytorch/v2.9.1:v2
#SBATCH --view=default
#SBATCH --output=logs/train-rubble-exp7-%j.log

# Reproduce the Grendel paper's Rubble EXP 7 (Appendix C.3, Table 4:
# 30,474,202 Gaussians, 27.06 test PSNR) with the authors' own arguments.
# Source: the repo's `neurips` branch (commit 67f09d2, "finish neurips"),
# final_scripts/rub_16g_b.sh. The rub_16g_* scripts match Table 4 row by row
# (e=EXP1, 9=EXP3, c=EXP4, 8=EXP5, 6=EXP6, b=EXP7, f=EXP8). Their arguments:
#   4 nodes x 4 GPUs, bsz 16, 200k iterations, --eval --llffhold 83,
#   densify_until_iter 50000, densify_grad_threshold 0.0001, percent_dense 0.002,
#   opacity_reset_interval 9000 (not stated in the paper; default is 3000),
#   lr_scale_mode sqrt, everything else at the branch defaults, which match main's
#   (incl. position_lr_max_steps 30000, densification_interval 100).
# Differences from the paper-era code that affect the math, reproduced here:
#   - Adam betas for bsz > 1: that branch uses max(0.5, 1 - (1 - beta) * bsz)
#     (beta1 0.5, beta2 0.984 at bsz 16); main uses beta**bsz (beta1 0.185).
#     --adam_betas_mode linear (local patch) selects the branch's rule.
# Not reproducible exactly:
#   - Data: they used "rubble-pixsfm-from-fred"; this uses the COLMAP release the
#     first author put on Hugging Face (probably the same, not verified).
#   - --use_final_system2 / image_distribution_mode 3 / redistribute mode 1 are
#     that branch's load-balancing options; main's "final" mode is the successor.
#     They affect speed, not the optimisation.
# Time estimate: our 4-node EXP 7 settings run (20.2M) trained in 78.5 min;
# ~1.5x the count -> ~1h45m. Checkpoints at 50k/100k/150k/175k; resubmitting
# resumes from the latest one.
# Needs the data from download_rubble.sbatch.

set -euxo pipefail
export VENV=/capstor/scratch/cscs/scurdin/venvs/grendel
export DATA=/capstor/scratch/cscs/scurdin/data/rubble/rubble-colmap
export ITERS=200000
export OUT=/capstor/scratch/cscs/scurdin/output/grendel_rubble_paper_exp7
export MASTER_ADDR=$(scontrol show hostnames $SLURM_JOB_NODELIST | head -n 1)
export MASTER_PORT=29500
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

test -d $DATA/sparse/0
echo "images: $(ls $DATA/images | wc -l)"

# One launcher per node, each starting 4 ranks. NCCL/libfabric settings for
# multi-node come from the uenv.
#        --adam_betas_mode linear \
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

WS=$((SLURM_NNODES * 4))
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
