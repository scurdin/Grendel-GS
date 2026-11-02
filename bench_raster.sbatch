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
#   truckdump  T&T Truck, 4 GPUs, bsz 4, --budget 1.5e6, 30k images (as
#          e2e_raster_truck.sbatch); saves rank 0's inputs of training calls
#          7400 and 7401 (of 7500) to $DUMP_TRUCK
#   playdump  DB Playroom (1264x832), as truckdump, to $DUMP_PLAY
#   build  rebuild submodules/grendel-fast
#   bench  profiling/bench_raster.py on the dumps (Rubble, and Truck if
#          dumped): images and gradients of each kernel against gsplat's, and
#          kernel times (with MINB="4 5" also the warp backward capped at 4 and
#          5 blocks per SM)
#   truckprof  Truck dumps, warp1 against warp2 with the band copied
#          1-16 times (BENCH_COPIES); ncu --set full on both at 1 and 8 copies
#   ncu    ncu --set full on the forward and backward of warp1, warp2, yang,
#          yang pair, yang ell pair (bench_raster.py untimed), first Rubble dump
#   pixsweep  pixels per thread 1, 2, 4 (warp1, warp2, warp4), 10 interleaved
#          rounds with 95% intervals: Truck and Playroom dumps copied 1-32
#          times, Rubble's first band, Rubble's dumps
#   pixncu  ncu --set full (+ global reductions) on warp1, warp2, warp4: Truck
#          and Playroom at 1 and 16 copies, Rubble's first band, Rubble;
#          summarized by profiling/ncu_summary.py
#   pixsweep and pixncu take other variants from PIX_VARIANTS, e.g. the rect
#          shapes "warp1w4,warp1,warp1w16,warp2w4,warp2,warp2w16,warp4,warp4w16";
#          export it in the shell, since sbatch --export splits at commas
# e.g. `sbatch --export=ALL,PHASES="build bench" bench_raster.sbatch`

set -euxo pipefail
export VENV=/capstor/scratch/cscs/scurdin/venvs/grendel
export DATA=/capstor/scratch/cscs/scurdin/data/rubble/rubble-colmap
export CKPT=/capstor/scratch/cscs/scurdin/output/grendel_rubble_paper_exp7_1n/checkpoints/149985
export START=150001
export DUMP=/capstor/scratch/cscs/scurdin/output/raster_dump
export DUMP_TRUCK=/capstor/scratch/cscs/scurdin/output/raster_dump_truck
export TRUCK=/capstor/scratch/cscs/scurdin/data/tandt/truck
export DUMP_PLAY=/capstor/scratch/cscs/scurdin/output/raster_dump_playroom
export PLAYROOM=/capstor/scratch/cscs/scurdin/data/db/playroom
export OUT=/capstor/scratch/cscs/scurdin/output/bench_raster_$SLURM_JOB_ID
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PHASES=${PHASES:-bench}
mkdir -p $OUT $DUMP $DUMP_TRUCK $DUMP_PLAY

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
    if [[ " $PHASES " == *" truckdump "* ]]; then
        echo "=== truckdump $(date)"
        FAST_DUMP_DIR=$DUMP_TRUCK FAST_DUMP_CALLS=7400,7401 \
        python -m torch.distributed.run --standalone --nnodes=1 --nproc-per-node=4 \
            train.py -s $TRUCK --backend fast --budget 1500000 --bsz 4 --iterations 30000 \
            --eval --log_interval 250 --test_iterations 999999999 \
            --model_path $OUT/truckdump < /dev/null
        echo "truckdump_exit $?"
        rm -rf $OUT/truckdump/point_cloud
        ls -la $DUMP_TRUCK
    fi
    if [[ " $PHASES " == *" playdump "* ]]; then
        echo "=== playdump $(date)"
        FAST_DUMP_DIR=$DUMP_PLAY FAST_DUMP_CALLS=7400,7401 \
        python -m torch.distributed.run --standalone --nnodes=1 --nproc-per-node=4 \
            train.py -s $PLAYROOM --backend fast --budget 1500000 --bsz 4 --iterations 30000 \
            --eval --log_interval 250 --test_iterations 30000 \
            --model_path $OUT/playdump < /dev/null
        echo "playdump_exit $?"
        grep -h "Evaluating test" $OUT/playdump/python_ws=4_rk=0.log | tail -1
        rm -rf $OUT/playdump/point_cloud
        ls -la $DUMP_PLAY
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
        CUDA_VISIBLE_DEVICES=0 python profiling/bench_raster.py $DUMP/raster_rk0_call*.pt \
            $(ls $DUMP_TRUCK/raster_rk0_call*.pt 2>/dev/null) < /dev/null
        echo "bench_exit $?"
        for M in ${MINB:-}; do
            echo "=== bench, backward capped at $M blocks per SM"
            GRENDEL_RASTER_BWD_MINB=$M CUDA_VISIBLE_DEVICES=0 \
                python profiling/bench_raster.py $DUMP/raster_rk0_call*.pt < /dev/null | grep "bwd\|FAIL"
        done
    fi
    if [[ " $PHASES " == *" truckprof "* ]]; then
        echo "=== truckprof $(date)"
        BENCH_ONLY="warp1,warp2" BENCH_COPIES=1,2,4,8,16 BENCH_REPS=50 CUDA_VISIBLE_DEVICES=0 \
            python profiling/bench_raster.py $DUMP_TRUCK/raster_rk0_call*.pt < /dev/null
        echo "truckbench_exit $?"
        TORCH_LIB=$(python -c "import os, torch; print(os.path.join(os.path.dirname(torch.__file__), 'lib'))")
        BENCH_ONLY="warp1,warp2" BENCH_COPIES=1,8 BENCH_NOTIME=1 \
        CUDA_VISIBLE_DEVICES=0 ncu --set full --import-source yes \
            --metrics sm__cycles_active.min,sm__cycles_active.max,sm__cycles_active.avg \
            -k regex:'raster_(fwd|bwd)_kernel' \
            -f -o $OUT/truck_ncu env LD_LIBRARY_PATH=$TORCH_LIB:$LD_LIBRARY_PATH \
            python profiling/bench_raster.py $DUMP_TRUCK/raster_rk0_call7400.pt < /dev/null > $OUT/truck_ncu.log 2>&1
        echo "truckncu_exit $?"
        ncu --import $OUT/truck_ncu.ncu-rep --page details --csv > $OUT/truck_ncu_details.csv || true
        ncu --import $OUT/truck_ncu.ncu-rep --page raw --csv > $OUT/truck_ncu_raw.csv || true
    fi
    if [[ " $PHASES " == *" ncu "* ]]; then
        echo "=== ncu $(date)"
        TORCH_LIB=$(python -c "import os, torch; print(os.path.join(os.path.dirname(torch.__file__), 'lib'))")
        BENCH_ONLY="warp1,warp2,yang,yang pair,yang ell pair" BENCH_NOTIME=1 \
        CUDA_VISIBLE_DEVICES=0 ncu --set full --import-source yes \
            -k regex:'(raster|yang)_(fwd|bwd)_kernel' \
            -f -o $OUT/raster_ncu env LD_LIBRARY_PATH=$TORCH_LIB:$LD_LIBRARY_PATH \
            python profiling/bench_raster.py $DUMP/raster_rk0_call30.pt < /dev/null > $OUT/ncu.log 2>&1
        echo "ncu_exit $?"
        ncu --import $OUT/raster_ncu.ncu-rep --page details --csv > $OUT/raster_ncu_details.csv || true
    fi
    PIX=${PIX_VARIANTS:-warp1,warp2,warp4}
    if [[ " $PHASES " == *" pixsweep "* ]]; then
        echo "=== pixsweep $(date)"
        for D in $DUMP_TRUCK $DUMP_PLAY; do
            BENCH_ONLY=$PIX BENCH_COPIES=1,2,4,8,16,32 BENCH_ROUNDS=10 CUDA_VISIBLE_DEVICES=0 \
                python profiling/bench_raster.py $D/raster_rk0_call*.pt < /dev/null
            echo "pixsweep_exit $?"
        done
        for BANDS in 1 ""; do
            BENCH_BANDS=$BANDS BENCH_ONLY=$PIX BENCH_ROUNDS=10 CUDA_VISIBLE_DEVICES=0 \
                python profiling/bench_raster.py $DUMP/raster_rk0_call*.pt < /dev/null
            echo "pixsweep_rubble${BANDS}_exit $?"
        done
    fi
    if [[ " $PHASES " == *" pixncu "* ]]; then
        echo "=== pixncu $(date)"
        TORCH_LIB=$(python -c "import os, torch; print(os.path.join(os.path.dirname(torch.__file__), 'lib'))")
        # name, dump, copies, bands (0 for all)
        for SPEC in "truck $DUMP_TRUCK/raster_rk0_call7400.pt 1,16 0" \
                    "playroom $DUMP_PLAY/raster_rk0_call7400.pt 1,16 0" \
                    "rubble1 $DUMP/raster_rk0_call30.pt 1 1" \
                    "rubble $DUMP/raster_rk0_call30.pt 1 0"; do
            set -- $SPEC
            BANDS=$4; [[ $BANDS == 0 ]] && BANDS=""
            BENCH_ONLY=$PIX BENCH_COPIES=$3 BENCH_BANDS=$BANDS BENCH_NOTIME=1 \
            CUDA_VISIBLE_DEVICES=0 ncu --set full --import-source yes \
                --metrics sm__cycles_active.min,sm__cycles_active.max,sm__cycles_active.avg,sm__sass_inst_executed_op_global_red.sum \
                -k regex:'raster_(fwd|bwd)_kernel' \
                -f -o $OUT/pix_$1 env LD_LIBRARY_PATH=$TORCH_LIB:$LD_LIBRARY_PATH \
                python profiling/bench_raster.py $2 < /dev/null > $OUT/pix_$1.log 2>&1
            echo "pixncu_$1_exit $?"
            ncu --import $OUT/pix_$1.ncu-rep --page raw --csv > $OUT/pix_$1_raw.csv || true
            python profiling/ncu_summary.py $OUT/pix_$1_raw.csv
        done
    fi
EOF
