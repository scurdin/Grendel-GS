#!/bin/bash
#SBATCH --account=g34
#SBATCH --job-name=grendel-rubble
#SBATCH --partition=normal
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --time=08:00:00
#SBATCH --uenv=pytorch/v2.9.1:v2
#SBATCH --view=default
#SBATCH --output=logs/train-rubble-%j.log

# Reproduce the Grendel paper's 30.5M-Gaussian Rubble run (Appendix C.3,
# Table 4, EXP 7: 30,474,202 Gaussians, 27.06 test PSNR):
#   - full 4591x3436 resolution, 125 epochs = 200k images
#   - densification stops at 50k, grad threshold 0.0001, percent_dense 0.002
#   - default 3DGS hyperparameters with sqrt(bsz) LR scaling (Grendel default)
# The paper used 16 GPUs (16 A100 40GB). This runs on 1 node (4 GH200, 95 GB
# each) with the same batch size 16, so each GPU handles 4 images per batch.
# Batches, LR scaling and the densification schedule are unchanged; only the
# wall time grows. Time estimate: the paper measures 7.28 img/s on Rubble with
# 4 A100s, bsz 4 (Table 7) -> 7.6 h for 200k images on A100, ~3-4 h on GH200;
# scaling our dense alameda run (50 img/s, 4.4 MP, 2.75M) gives ~5.5-8 h.
# 4x95 GB vs 16x40 GB of GPU memory: if a GPU goes over
# 90% (reserved), Grendel stops densifying for good ("Reserved Memory usage is
# reaching the upper bound of GPU memory. stop densification."), which would
# cap the count; the end of this job greps for it.
# Assumptions (not stated in the paper):
#   - batch size 16
#   - position LR decays over the whole run (position_lr_max_steps = ITERS)
#   - test split: every 80th image -> 21 test / 1657 train views, the same counts
#     as Mega-NeRF's official split but not necessarily the same images
# Checkpoints at 50k/100k/150k/175k; if the job times out, resubmitting resumes from the
# latest one (--auto_start_checkpoint).
# Needs the data from download_rubble.sbatch.

set -euxo pipefail
export VENV=/capstor/scratch/cscs/scurdin/venvs/grendel
export DATA=/capstor/scratch/cscs/scurdin/data/rubble/rubble-colmap
export ITERS=200000
export DENSIFY_UNTIL=50000
export GRAD_THRESH=0.0001
export PERCENT_DENSE=0.002
export BSZ=16
export OUT=/capstor/scratch/cscs/scurdin/output/grendel_rubble_g${GRAD_THRESH}_p${PERCENT_DENSE}_u${DENSIFY_UNTIL}

test -d $DATA/sparse/0
echo "images: $(ls $DATA/images | wc -l)"

srun -u bash <<'EOF'
    . $VENV/bin/activate
    cd $HOME/Grendel-GS
    # not `torchrun`: that's the uenv's script, which runs outside the venv
    python -m torch.distributed.run --standalone --nnodes=1 --nproc-per-node=4 train.py \
        -s $DATA \
        --model_path $OUT \
        --bsz $BSZ \
        --iterations $ITERS \
        --position_lr_max_steps $ITERS \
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

WS=4
grep -h "stop densification" $OUT/python_ws=${WS}_rk=0.log | head -n 5 || true
grep -h "Evaluating\|end2end total_time" $OUT/python_ws=${WS}_rk=0.log | tail -n 20

# Gaussian count per saved model: sum the per-rank shards
for DIR in $(ls -d $OUT/point_cloud/iteration_* | sort -V); do
    TOTAL=0
    for PLY in $DIR/point_cloud_rk*_ws${WS}.ply; do
        COUNT=$(head -c 4096 $PLY | grep -a -m1 '^element vertex' | awk '{print $3}')
        TOTAL=$((TOTAL + COUNT))
    done
    echo "gaussians ($(basename $DIR)): $TOTAL (paper EXP 7: 30,474,202)"
done
