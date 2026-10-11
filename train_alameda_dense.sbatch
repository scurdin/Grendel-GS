#!/bin/bash
#SBATCH --account=g34
#SBATCH --job-name=grendel-alameda-dense
#SBATCH --partition=normal
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --time=06:00:00
#SBATCH --uenv=pytorch/v2.9.1:v2
#SBATCH --view=default
#SBATCH --output=logs/train-alameda-dense-%j.log

# Same as train_alameda.sbatch, but with the densification settings the Grendel
# paper uses to scale up the Gaussian count (Appendix C.3, Tables 4 and 6).
# The paper varies three knobs and keeps the rest (interval 100, start 500,
# opacity reset every 3000) fixed:
#   DENSIFY_UNTIL  densification stop iteration (default 15k)
#   GRAD_THRESH    2D position-gradient threshold to densify (default 0.0002)
#   PERCENT_DENSE  scale threshold for clone vs split, as a fraction of the
#                  scene extent (default 0.01)
# Rubble (4591x3436, 200k images seen):
#   stop 15k,  0.0002,  0.01    ->  5.8M   (Grendel defaults)
#   stop 50k,  0.0002,  0.01    ->  9.2M
#   stop 50k,  0.0001,  0.002   -> 30.5M   (also examples/mip360_4k)
#   stop 50k,  0.00008, 0.0016  -> 40.4M
# The values below are the 30.5M row. Densification runs until DENSIFY_UNTIL,
# so ITERS must be well past it to let the model converge afterwards.
# Opacity resets follow DENSIFY_UNTIL automatically; SH degree does not (it
# still reaches 3 at 3k). The position LR decays over position_lr_max_steps,
# fixed at 30k by default, so it is stretched to ITERS here; otherwise it
# would sit at its final value (100x lower) from 30k on.

set -euxo pipefail
export VENV=/capstor/scratch/cscs/scurdin/venvs/grendel
export DATA=/capstor/scratch/cscs/scurdin/data/zipnerf-undistorted/alameda
export ITERS=100000
export DENSIFY_UNTIL=50000
export GRAD_THRESH=0.0001
export PERCENT_DENSE=0.002
export OUT=/capstor/scratch/cscs/scurdin/output/grendel_alameda_g${GRAD_THRESH}_p${PERCENT_DENSE}_u${DENSIFY_UNTIL}

srun -u bash <<'EOF'
    . $VENV/bin/activate
    cd $HOME/Grendel-GS
    # not `torchrun`: that's the uenv's script, which runs outside the venv
    python -m torch.distributed.run --standalone --nnodes=1 --nproc-per-node=4 train.py \
        -s $DATA \
        --model_path $OUT \
        --bsz 4 \
        --iterations $ITERS \
        --position_lr_max_steps $ITERS \
        --densify_until_iter $DENSIFY_UNTIL \
        --densify_grad_threshold $GRAD_THRESH \
        --percent_dense $PERCENT_DENSE \
        --log_interval 250 \
        --test_iterations 7000 15000 30000 50000 $ITERS \
        --save_iterations 30000 50000 $ITERS \
        --enable_timer --end2end_time --check_gpu_memory --check_cpu_memory
EOF

grep -h "Evaluating\|end2end total_time" $OUT/python_ws=4_rk=0.log | tail -n 12

# Gaussian count per saved checkpoint: sum the per-rank shards
for DIR in $(ls -d $OUT/point_cloud/iteration_* | sort -V); do
    TOTAL=0
    for PLY in $DIR/point_cloud_rk*_ws4.ply; do
        COUNT=$(head -c 4096 $PLY | grep -a -m1 '^element vertex' | awk '{print $3}')
        TOTAL=$((TOTAL + COUNT))
    done
    echo "gaussians ($(basename $DIR)): $TOTAL"
done
