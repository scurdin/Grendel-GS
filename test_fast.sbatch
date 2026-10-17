#!/bin/bash
#SBATCH --account=g34
#SBATCH --job-name=test-fast
#SBATCH --partition=debug
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=288
#SBATCH --time=00:30:00
#SBATCH --uenv=pytorch/v2.9.1:v2
#SBATCH --view=default
#SBATCH --output=logs/test-fast-%j.log

# Does --backend fast work and train as well as the default backend?
#   unit          profiling/test_fast_kernels.py (SH, tile lists, bands, SSIM)
#   truck_fast4   4 GPUs, bsz 4, 30k, --eval, the threshold densification:
#                 against the default backend (25.40 test PSNR, 2.48M, 3.0 min;
#                 insights.md) and gsplat (25.38, 2.48M, 2.6 min; job 5059199)
#   truck_budget4 the same with --budget 2500000 (about the default's count)
#   truck_fast1   1 GPU, bsz 4: the single-GPU path (no all-to-all)
# Run a subset with `sbatch --export=ALL,PHASES="unit" test_fast.sbatch`.
# Expected: ~1 min unit, ~3-4 min per truck run.

set -euxo pipefail
export VENV=/capstor/scratch/cscs/scurdin/venvs/grendel
export TRUCK=/capstor/scratch/cscs/scurdin/data/tandt/truck
export OUT=/capstor/scratch/cscs/scurdin/output/test_fast_$SLURM_JOB_ID
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PHASES=${PHASES:-unit truck_fast4 truck_budget4 truck_fast1}
mkdir -p $OUT

srun -u bash <<'EOF'
    set -uxo pipefail
    . $VENV/bin/activate
    cd $HOME/Grendel-GS
    if [[ " $PHASES " == *" unit "* ]]; then
        echo "=== unit $(date)"
        CUDA_VISIBLE_DEVICES=0 python profiling/test_fast_kernels.py < /dev/null
        echo "unit_exit $?"
    fi
    TRUCK_ARGS="-s $TRUCK --backend fast --iterations 30000 --eval
        --log_interval 250 --test_iterations 7000 15000 30000
        --save_iterations 30000 --enable_timer --end2end_time --check_gpu_memory"
    for RUN in truck_fast4 truck_budget4 truck_fast1; do
        [[ " $PHASES " == *" $RUN "* ]] || continue
        echo "=== $RUN $(date)"
        case $RUN in
            truck_fast4) NP=4; EXTRA="" ;;
            truck_budget4) NP=4; EXTRA="--budget 2500000" ;;
            truck_fast1) NP=1; EXTRA="" ;;
        esac
        python -m torch.distributed.run --standalone --nnodes=1 --nproc-per-node=$NP \
            train.py $TRUCK_ARGS --bsz 4 --model_path $OUT/$RUN $EXTRA < /dev/null
        echo "${RUN}_exit $?"
    done
EOF

for RUN in truck_fast4 truck_budget4 truck_fast1; do
    LOG=$(ls $OUT/$RUN/python_ws=*_rk=0.log 2>/dev/null | head -1)
    [ -n "$LOG" ] || continue
    echo "--- $RUN"
    grep -h "Evaluating\|end2end total_time\|Max Memory" $LOG | tail -n 8
    DIR=$(ls -d $OUT/$RUN/point_cloud/iteration_* | sort -V | tail -1)
    TOTAL=0
    for PLY in $DIR/point_cloud*.ply; do
        TOTAL=$((TOTAL + $(head -c 4096 $PLY | grep -a -m1 '^element vertex' | awk '{print $3}')))
    done
    echo "final gaussians: $TOTAL"
done
RUNS=$(ls -d $OUT/truck_* 2>/dev/null || true)
[ -n "$RUNS" ] && python3 $HOME/Grendel-GS/profiling/analyze_timers.py $RUNS || true
