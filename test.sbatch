#!/bin/bash
#SBATCH --account=g34
#SBATCH --job-name=grendel-test
#SBATCH --partition=normal
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --time=00:20:00
#SBATCH --uenv=pytorch/v2.9.1:v2
#SBATCH --view=default
#SBATCH --output=logs/test-%j.log

# Smoke test: short run on T&T truck, 4 GPUs (one node) with batch size 4,
# evaluated on the held-out views at the end.

set -euxo pipefail
export VENV=/capstor/scratch/cscs/scurdin/venvs/grendel
export DATA=/capstor/scratch/cscs/scurdin/data/tandt/truck
export OUT=/capstor/scratch/cscs/scurdin/output/grendel_truck_test

srun -u bash <<'EOF'
    . $VENV/bin/activate
    cd $HOME/Grendel-GS
    # not `torchrun`: that's the uenv's script, which runs outside the venv
    python -m torch.distributed.run --standalone --nnodes=1 --nproc-per-node=4 train.py \
        -s $DATA \
        --model_path $OUT \
        --bsz 4 \
        --iterations 7000 \
        --log_interval 250 \
        --test_iterations 7000 \
        --save_iterations 7000 \
        --enable_timer --end2end_time --check_gpu_memory \
        --eval
EOF

tail -n 20 $OUT/python_ws=4_rk=0.log || true
