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
#   truck_epochs4 truck_budget4 with the schedule in epochs (219 train views:
#                 30k = 137 ep, densify 500-15k = 2.28-68.5 ep, interval 100
#                 = 0.457 ep, reset 3000 = 13.7 ep): same counts within 1%
#                 (job 5087712: 25.14 test PSNR, 2,500,000, 89.7 s; the
#                 68.5-ep eval falls 2 images after an opacity reset: 6.4)
#   truck_rep4    truck_fast4 again (run-to-run spread)
#   truck_keep4   truck_fast4 with --densify_empty_cache (Grendel's default)
#   truck_nan4    truck_fast4 with GRENDEL_FILL_UNINIT=1: every uninitialized
#                 allocation is NaN, so reads of unwritten memory break it
#                 (job 5113874: 25.36 test PSNR, as truck_fast4 / truck_rep4
#                 25.33 / 25.36)
#   build         rebuild submodules/grendel-fast first (not in the default)
# Run a subset with `sbatch --export=ALL,PHASES="unit" test_fast.sbatch`.
# Expected: ~1 min unit, ~3-4 min per truck run.

set -euxo pipefail
export VENV=/capstor/scratch/cscs/scurdin/venvs/grendel
export TRUCK=/capstor/scratch/cscs/scurdin/data/tandt/truck
export OUT=/capstor/scratch/cscs/scurdin/output/test_fast_$SLURM_JOB_ID
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PHASES=${PHASES:-unit truck_fast4 truck_budget4 truck_fast1 truck_epochs4}
mkdir -p $OUT

srun -u bash <<'EOF'
    set -uxo pipefail
    . $VENV/bin/activate
    cd $HOME/Grendel-GS
    if [[ " $PHASES " == *" build "* ]]; then
        # rebuild grendel-fast only (setup.sbatch builds everything); fatal
        echo "=== build $(date)"
        export TORCH_CUDA_ARCH_LIST=9.0 MAX_JOBS=64
        export CUDA_HOME=$(dirname $(dirname $(which nvcc)))
        GCC_BIN=$(dirname $(ls /user-environment/linux-neoverse_v2/gcc-14.2.0-*/bin/gcc | head -1))
        export CC=$GCC_BIN/gcc CXX=$GCC_BIN/g++
        export NVCC_PREPEND_FLAGS="-include cstdint -include cfloat"
        pip install --no-build-isolation --no-deps submodules/grendel-fast || exit 1
    fi
    if [[ " $PHASES " == *" unit "* ]]; then
        echo "=== unit $(date)"
        CUDA_VISIBLE_DEVICES=0 python profiling/test_fast_kernels.py < /dev/null
        UNIT=$?
        echo "unit_exit $UNIT"
        # with build: a failing test stops the job, so dependent jobs don't run
        [[ " $PHASES " == *" build "* && $UNIT != 0 ]] && exit 1
        python profiling/test_epoch_schedule.py < /dev/null
        echo "unit_epochs_exit $?"
    fi
    TRUCK_ARGS="-s $TRUCK --backend fast --iterations 30000 --eval
        --log_interval 250 --test_iterations 7000 15000 30000
        --save_iterations 30000 --enable_timer --end2end_time --check_gpu_memory"
    for RUN in truck_fast4 truck_budget4 truck_fast1 truck_epochs4 truck_rep4 truck_keep4 truck_nan4; do
        [[ " $PHASES " == *" $RUN "* ]] || continue
        echo "=== $RUN $(date)"
        unset GRENDEL_FILL_UNINIT
        case $RUN in
            truck_fast4|truck_rep4) NP=4; EXTRA="" ;;
            truck_keep4) NP=4; EXTRA="--densify_empty_cache" ;;
            truck_nan4) NP=4; EXTRA=""; export GRENDEL_FILL_UNINIT=1 ;;
            truck_budget4) NP=4; EXTRA="--budget 2500000" ;;
            truck_fast1) NP=1; EXTRA="" ;;
            truck_epochs4) NP=4; EXTRA="--budget 2500000 --epochs 137
                --densify_from_epoch 2.28 --densify_until_epoch 68.5
                --densification_interval_epochs 0.457
                --opacity_reset_interval_epochs 13.7 --position_lr_epochs 137
                --test_epochs 32 68.5 137 --save_epochs 137" ;;
        esac
        python -m torch.distributed.run --standalone --nnodes=1 --nproc-per-node=$NP \
            train.py $TRUCK_ARGS --bsz 4 --model_path $OUT/$RUN $EXTRA < /dev/null
        echo "${RUN}_exit $?"
    done
EOF

for RUN in truck_fast4 truck_budget4 truck_fast1 truck_epochs4 truck_rep4 truck_keep4 truck_nan4; do
    LOG=$(ls $OUT/$RUN/python_ws=*_rk=0.log 2>/dev/null | head -1 || true)
    [ -n "$LOG" ] || continue
    echo "--- $RUN"
    grep -h "Evaluating\|end2end total_time\|Max Memory" $LOG | tail -n 8
    grep -h -A 10 "^schedule:" $LOG || true
    DIR=$(ls -d $OUT/$RUN/point_cloud/iteration_* | sort -V | tail -1)
    TOTAL=0
    for PLY in $DIR/point_cloud*.ply; do
        TOTAL=$((TOTAL + $(head -c 4096 $PLY | grep -a -m1 '^element vertex' | awk '{print $3}')))
    done
    echo "final gaussians: $TOTAL"
done
RUNS=$(ls -d $OUT/truck_* 2>/dev/null || true)
[ -n "$RUNS" ] && python3 $HOME/Grendel-GS/profiling/analyze_timers.py $RUNS || true
