#!/bin/bash
#SBATCH --account=g34
#SBATCH --job-name=bench-raster
#SBATCH --partition=debug
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=288
#SBATCH --time=00:20:00
#SBATCH --uenv=pytorch/v2.9.1:v2
#SBATCH --view=default
#SBATCH --output=logs/bench-raster-%j.log

# Rasterizer kernels of the fast backend on real inputs, offline on 1 GPU.
#   dump   4 GPUs, bsz 16, Rubble 31.9M (EXP 7 1-node checkpoint at 150k
#          images), 40 steps; saves rank 0's rasterizer inputs and render
#          gradient of training calls 30 and 31 to $DUMP (~1-2 GB each)
#   build  rebuild submodules/grendel-fast
#   bench  profiling/bench_raster.py on the dumps: images and gradients of
#          each kernel against gsplat's, and kernel times (with MINB="4 5"
#          also the warp backward capped at 4 and 5 blocks per SM)
#   ncu    ncu --set full on the warp rasterizer's culled forward and backward
#          (2 pixels per thread: launches 53-54 of bench_raster.py), first dump
# e.g. `sbatch --export=ALL,PHASES="build bench" bench_raster.sbatch`

set -euxo pipefail
export VENV=/capstor/scratch/cscs/scurdin/venvs/grendel
export DATA=/capstor/scratch/cscs/scurdin/data/rubble/rubble-colmap
export CKPT=/capstor/scratch/cscs/scurdin/output/grendel_rubble_paper_exp7_1n/checkpoints/149985
export START=150001
export DUMP=/capstor/scratch/cscs/scurdin/output/raster_dump
export OUT=/capstor/scratch/cscs/scurdin/output/bench_raster_$SLURM_JOB_ID
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PHASES=${PHASES:-bench}
mkdir -p $OUT $DUMP

srun -u bash <<'EOF'
    set -uxo pipefail
    . $VENV/bin/activate
    cd $HOME/Grendel-GS
    if [[ " $PHASES " == *" dump "* ]]; then
        echo "=== dump $(date)"
        FAST_DUMP_DIR=$DUMP FAST_DUMP_CALLS=30,31 \
        python -m torch.distributed.run --standalone --nnodes=1 --nproc-per-node=4 \
            train.py -s $DATA --llffhold 83 --eval --backend fast \
            --densify_until_iter 50000 --densify_grad_threshold 0.0001 --percent_dense 0.002 \
            --opacity_reset_interval 9000 --lr_scale_mode sqrt \
            --start_checkpoint $CKPT --model_path $OUT/dump \
            --bsz 16 --iterations $((START + 40 * 16 - 1)) \
            --test_iterations 999999999 --log_interval 160 < /dev/null
        echo "dump_exit $?"
        rm -rf $OUT/dump/point_cloud
        ls -la $DUMP
    fi
    if [[ " $PHASES " == *" build "* ]]; then
        echo "=== build $(date)"
        export TORCH_CUDA_ARCH_LIST=9.0 MAX_JOBS=64
        export CUDA_HOME=$(dirname $(dirname $(which nvcc)))
        GCC_BIN=$(dirname $(ls /user-environment/linux-neoverse_v2/gcc-14.2.0-*/bin/gcc | head -1))
        export CC=$GCC_BIN/gcc CXX=$GCC_BIN/g++
        export NVCC_PREPEND_FLAGS="-include cstdint -include cfloat"
        pip install --no-build-isolation --no-deps submodules/grendel-fast || exit 1
    fi
    if [[ " $PHASES " == *" bench "* ]]; then
        echo "=== bench $(date)"
        CUDA_VISIBLE_DEVICES=0 python profiling/bench_raster.py $DUMP/raster_rk0_call*.pt < /dev/null
        echo "bench_exit $?"
        for M in ${MINB:-}; do
            echo "=== bench, backward capped at $M blocks per SM"
            GRENDEL_RASTER_BWD_MINB=$M CUDA_VISIBLE_DEVICES=0 \
                python profiling/bench_raster.py $DUMP/raster_rk0_call*.pt < /dev/null | grep "bwd\|FAIL"
        done
    fi
    if [[ " $PHASES " == *" ncu "* ]]; then
        echo "=== ncu $(date)"
        TORCH_LIB=$(python -c "import os, torch; print(os.path.join(os.path.dirname(torch.__file__), 'lib'))")
        CUDA_VISIBLE_DEVICES=0 ncu --set full --import-source yes \
            -k regex:'raster_(fwd|bwd)_kernel' --launch-skip 52 --launch-count 2 \
            -f -o $OUT/raster_ncu env LD_LIBRARY_PATH=$TORCH_LIB:$LD_LIBRARY_PATH \
            python profiling/bench_raster.py $DUMP/raster_rk0_call30.pt < /dev/null > $OUT/ncu.log 2>&1
        echo "ncu_exit $?"
        ncu --import $OUT/raster_ncu.ncu-rep --page details --csv > $OUT/raster_ncu_details.csv || true
    fi
EOF
