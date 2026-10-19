#!/bin/bash
#SBATCH --account=g34
#SBATCH --job-name=limit-fast
#SBATCH --partition=normal
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=288
#SBATCH --time=01:15:00
#SBATCH --uenv=pytorch/v2.9.1:v2
#SBATCH --view=default
#SBATCH --output=logs/limit-fast-%j.log

# Largest Gaussian count --backend fast trains on one node (4 GPUs) on Rubble.
# Same flags and epoch schedule as sweep_rubble.sbatch (bsz 16, densify
# 0.3-30 ep every 0.06 ep, opacity reset every 5.4 ep, position LR over
# 18 ep), but with a budget that cannot fit (BUDGET=300M, i.e. +10M per
# epoch). Grendel's memory guard stops densification once the peak reserved
# memory on any GPU exceeds LIMIT (0.9) of device memory (95.6 GiB); training
# then continues at that count to EPOCHS (=30, the sweep's densification
# end), with evaluations at 10/20/30 and a save at 30, to check that
# evaluation and saving fit at the limit.
# Output (profiling/analyze_limit.py): count where the guard fired, and per
# epoch N, peak reserved memory, allocator retries, intersections and step
# time, i.e. memory and throughput against N for planning the sweep.
# Expected from job 5078276 (peak reserved 7.3 GB + 0.42 GB per 1M): ~180M,
# ~30-45 min. The count is only a limit: densification and opacity resets
# stop at the guard, so the evaluations are not sweep points.
# e.g. `sbatch limit_fast.sbatch`, `sbatch --export=ALL,LIMIT=0.95 limit_fast.sbatch`

set -euxo pipefail
export VENV=/capstor/scratch/cscs/scurdin/venvs/grendel
export DATA=/capstor/scratch/cscs/scurdin/data/rubble/rubble-colmap
export BUDGET=${BUDGET:-300000000}
export LIMIT=${LIMIT:-0.9}
export EPOCHS=${EPOCHS:-30}
export DENSIFY=${DENSIFY:-30}
export LR=${LR:-18}
export OUT=/capstor/scratch/cscs/scurdin/output/limit_fast/n$((BUDGET / 1000000))M_lim${LIMIT}_e${EPOCHS}_$SLURM_JOB_ID
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p $OUT

srun -u bash <<'EOF' || echo "TRAINING FAILED"
    . $VENV/bin/activate
    cd $HOME/Grendel-GS
    # job 5097598 got a node whose GPUs torch could not see: fail fast
    nvidia-smi -L
    python -c "import torch; assert torch.cuda.device_count() == 4, torch.cuda.device_count()" || exit 1
    # host memory (GB used), the PLY save at ~45M Gaussians per rank is the peak
    while sleep 30; do echo "$(date +%s) $(free -g | awk '/^Mem/{print $3}')"; done > $OUT/host_mem.log &
    python -m torch.distributed.run --standalone --nnodes=1 --nproc-per-node=4 \
        train.py -s $DATA --model_path $OUT --backend fast --budget $BUDGET \
        --densify_memory_limit_percentage $LIMIT \
        --llffhold 83 --eval --bsz 16 --lr_scale_mode sqrt --percent_dense 0.002 \
        --epochs $EPOCHS --densify_from_epoch 0.3 --densify_until_epoch $DENSIFY \
        --densification_interval_epochs 0.06 --opacity_reset_interval_epochs 5.4 \
        --position_lr_epochs $LR \
        --test_epochs 10 20 $EPOCHS --save_epochs $EPOCHS \
        --log_interval 1000 --enable_timer --end2end_time --check_gpu_memory \
        --log_step_times --log_render_work < /dev/null
    STATUS=$?
    kill %1
    exit $STATUS
EOF

set +e
grep -h -A 10 "^schedule:" $OUT/python_ws=4_rk=0.log
python3 $HOME/Grendel-GS/profiling/analyze_limit.py $OUT
echo "peak host memory: $(sort -k2 -n $OUT/host_mem.log | tail -1 | cut -d' ' -f2) GB"
TOTAL=0
shopt -s nullglob
for PLY in $OUT/point_cloud/iteration_*/point_cloud_rk*_ws4.ply; do
    TOTAL=$((TOTAL + $(head -c 4096 $PLY | grep -a -m1 '^element vertex' | awk '{print $3}')))
done
echo "saved gaussians: $TOTAL"
