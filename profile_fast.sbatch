#!/bin/bash
#SBATCH --account=g34
#SBATCH --job-name=profile-fast
#SBATCH --partition=normal
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=288
#SBATCH --time=01:00:00
#SBATCH --uenv=pytorch/v2.9.1:v2
#SBATCH --view=default
#SBATCH --output=logs/profile-fast-%j.log

# --backend fast on Rubble at steady state, in profile_rubble.sbatch's setup
# (1-node EXP 7 checkpoint at 150k images, 31.9M Gaussians, densification
# over), against the default and gsplat backends measured there:
#
#   A_pairs    4 GPUs, bsz 16, 300 steps, split balanced by this step's pairs.
#              Default 1032 ms/step (job 4989733), gsplat 921 (job 5059199).
#              nsys on rank 0 for 15 steps from step 250.
#   A_uniform  the same with --balance uniform (equal rows per GPU): what the
#              pair-count balancing buys at 4 GPUs.
#   *_rt8      the same with 8x8 raster tiles (--raster_tile 8)
#   B_sparse   B with --sparse_adam (Adam on Gaussians with a tile only)
# B runs restart Adam (--fresh_optimizer): the checkpoint's moments come from
# bsz 16 and destabilise bsz 1 (job 5078337: 26.4 -> 24.0 dB in 500 steps).
#   B          1 GPU, bsz 1, 500 steps, nsys for 30 steps from step 400, test
#              PSNR at the end. Default 303 ms/image (job 4989733), LiteGS
#              48.3 ms on its own 32M model (job 4990050).
# Timers every 10th step (--log_interval 160 at bsz 16) for per-rank stage
# times and imbalance (profiling/analyze_timers.py); throughput from the
# other steps. Each phase reloads the 79 GB of images (~3 min).
# Expected: ~6 min per A run, ~5 min for B.

set -euxo pipefail
export VENV=/capstor/scratch/cscs/scurdin/venvs/grendel
export DATA=/capstor/scratch/cscs/scurdin/data/rubble/rubble-colmap
export CKPT=/capstor/scratch/cscs/scurdin/output/grendel_rubble_paper_exp7_1n/checkpoints/149985
export START=150001
export OUT=/capstor/scratch/cscs/scurdin/output/profile_fast_$SLURM_JOB_ID
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PHASES=${PHASES:-A_pairs A_uniform B}
mkdir -p $OUT
test -f $CKPT/chkpnt_ws=4_rk=0.pth

export COMMON="-s $DATA --llffhold 83 --eval --backend fast
    --densify_until_iter 50000 --densify_grad_threshold 0.0001 --percent_dense 0.002
    --opacity_reset_interval 9000 --lr_scale_mode sqrt
    --start_checkpoint $CKPT --log_step_times"

srun -u bash <<'EOF'
    set -uxo pipefail
    . $VENV/bin/activate
    cd $HOME/Grendel-GS
    nvidia-smi --query-gpu=timestamp,index,memory.used --format=csv,noheader,nounits \
        -l 5 > $OUT/gpu_mem.csv &
    SMI=$!

    CUDA_VISIBLE_DEVICES=0 python profiling/test_fast_kernels.py < /dev/null
    echo "unit_exit $?"

    BSZ=16
    # A_<balance>[_rt8]: --balance <balance>, optionally 8x8 raster tiles
    for RUN in $PHASES; do
        [[ $RUN == A_* ]] || continue
        echo "=== $RUN $(date)"
        BAL=${RUN#A_}; BAL=${BAL%_rt8}
        [[ $RUN == *_rt8 ]] && RT="--raster_tile 8" || RT=""
        [ $BAL = pairs ] && NSYS="--nsys_profile --nsys_profile_from_iter $((START + 250 * BSZ)) --nsys_profile_steps 15" || NSYS=""
        NSYS_RANKS="0" NSYS_OUT=$OUT/$RUN \
        python -m torch.distributed.run --standalone --nnodes=1 --nproc-per-node=4 --no-python \
            profiling/nsys_rank.sh python train.py $COMMON \
            --model_path $OUT/$RUN --balance $BAL $RT \
            --bsz $BSZ --iterations $((START + 300 * BSZ - 1)) \
            --test_iterations 999999999 --log_interval 160 --enable_timer \
            --log_render_work $NSYS < /dev/null
        echo "${RUN}_exit $?"
        rm -rf $OUT/$RUN/point_cloud
    done

    for RUN in $PHASES; do
        [[ $RUN == B* ]] || continue
        echo "=== $RUN $(date)"
        RT=""
        [[ $RUN == *_rt8* ]] && RT="--raster_tile 8"
        [[ $RUN == *_sparse* ]] && RT="$RT --sparse_adam"
        CUDA_VISIBLE_DEVICES=0 nsys profile --trace=cuda,nvtx \
            --capture-range=cudaProfilerApi --capture-range-end=stop \
            --sample=none --cpuctxsw=none --force-overwrite=true -o $OUT/$RUN \
            python train.py $COMMON --model_path $OUT/$RUN $RT --fresh_optimizer \
            --bsz 1 --iterations $((START + 500 - 1)) \
            --test_iterations $((START + 499)) --log_interval 1000 \
            --log_render_work \
            --nsys_profile --nsys_profile_from_iter $((START + 400)) --nsys_profile_steps 30 \
            < /dev/null
        echo "${RUN}_exit $?"
        rm -rf $OUT/$RUN/point_cloud
    done
    kill $SMI
EOF

for REP in $OUT/*.nsys-rep; do
    nsys stats --force-export=true --format csv --report cuda_gpu_kern_sum \
        -o ${REP%.nsys-rep} $REP > /dev/null || true
done
grep "Evaluating test" $OUT/B*/python_ws=1_rk=0.log || true

# Step times: skip 150 warm-up steps, timer-sampled steps (they sync every
# stage), the nsys window and the last step (saving)
python3 - <<'PY'
import os, statistics as st
out, start = os.environ["OUT"], int(os.environ["START"])
for run in os.environ["PHASES"].split():
    bsz, ws, interval = (16, 4, 160) if run.startswith("A_") else (1, 1, 1000)
    nsys = (250, 266) if run.startswith("A_pairs") else (400, 431) if run.startswith("B") else None
    path = f"{out}/{run}/step_times_ws={ws}_rk=0.log"
    if not os.path.exists(path):
        continue
    t = [float(l.split()[1]) for l in open(path)]
    sampled = lambda i: any((start + bsz * i + k) % interval == 1 for k in range(bsz))
    d = [t[i] - t[i - 1] for i in range(150, len(t) - 1)
         if not sampled(i) and not (nsys and nsys[0] <= i <= nsys[1])]
    print(f"{run}: {len(d)} steps, mean {1000 * st.mean(d):.1f} ms/step, median {1000 * st.median(d):.1f},"
          f" {bsz / st.mean(d):.1f} images/s")
PY
python3 $HOME/Grendel-GS/profiling/analyze_timers.py $(ls -d $OUT/A_*/ 2>/dev/null) || true
echo "GPU memory peak (MiB):"
awk -F, '{m[$2]=($3>m[$2]?$3:m[$2])} END {for (g in m) print " GPU" g, m[g]}' $OUT/gpu_mem.csv
ls -la $OUT
