#!/bin/bash
#SBATCH --account=g34
#SBATCH --job-name=grendel-truck
#SBATCH --partition=normal
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --time=01:00:00
#SBATCH --uenv=pytorch/v2.9.1:v2
#SBATCH --view=default
#SBATCH --output=logs/train-truck-%j.log

# Full 30k-iteration run on T&T truck, 4 GPUs (one node), batch size 4, with
# the MipNeRF360-style train/test split. Gaussians are distributed across ranks
# and each rank saves its own shard, so the total is the sum over shards.

set -euxo pipefail
export VENV=/capstor/scratch/cscs/scurdin/venvs/grendel
export DATA=/capstor/scratch/cscs/scurdin/data/tandt/truck
export OUT=/capstor/scratch/cscs/scurdin/output/grendel_truck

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
        --enable_timer --end2end_time --check_gpu_memory \
        --eval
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
