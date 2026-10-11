#!/bin/bash
#SBATCH --account=g34
#SBATCH --job-name=grendel-alameda
#SBATCH --partition=normal
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --time=02:00:00
#SBATCH --uenv=pytorch/v2.9.1:v2
#SBATCH --view=default
#SBATCH --output=logs/train-alameda-%j.log

# Zip-NeRF "alameda", undistorted release, at full resolution (2789x1586,
# 1734 images) like the taming-3dgs run; Grendel has no downsampling option.
# All images are used for training (no --eval), also matching taming. The
# dataset (~23 GB as uint8) is over Grendel's 10 GB GPU-preload threshold, so
# it stays in host memory and is broadcast from rank 0.
# Gaussians are distributed across ranks and each rank saves its own shard,
# so the total is the sum over shards.

set -euxo pipefail
export VENV=/capstor/scratch/cscs/scurdin/venvs/grendel
export DATA=/capstor/scratch/cscs/scurdin/data/zipnerf-undistorted/alameda
export OUT=/capstor/scratch/cscs/scurdin/output/grendel_alameda

srun -u bash <<'EOF'
    . $VENV/bin/activate
    cd $HOME/Grendel-GS
    # not `torchrun`: that's the uenv's script, which runs outside the venv
    python -m torch.distributed.run --standalone --nnodes=1 --nproc-per-node=4 train.py \
        -s $DATA \
        --model_path $OUT \
        --bsz 4 \
        --iterations 30000 \
        --log_interval 250 \
        --test_iterations 7000 15000 30000 \
        --save_iterations 7000 30000 \
        --enable_timer --end2end_time --check_gpu_memory --check_cpu_memory
EOF

grep -h "Evaluating\|end2end total_time" $OUT/python_ws=4_rk=0.log | tail -n 7

# Total gaussians in the final model: sum the per-rank shards
DIR=$(ls -d $OUT/point_cloud/iteration_* | sort -V | tail -1)
TOTAL=0
for PLY in $DIR/point_cloud_rk*_ws4.ply; do
    COUNT=$(head -c 4096 $PLY | grep -a -m1 '^element vertex' | awk '{print $3}')
    echo "$(basename $PLY): $COUNT"
    TOTAL=$((TOTAL + COUNT))
done
echo "final gaussians ($(basename $DIR)): $TOTAL"
