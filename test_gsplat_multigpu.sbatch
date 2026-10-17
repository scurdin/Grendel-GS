#!/bin/bash
#SBATCH --account=g34
#SBATCH --job-name=gsplat-multigpu
#SBATCH --partition=normal
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=288
#SBATCH --time=01:00:00
#SBATCH --uenv=pytorch/v2.9.1:v2
#SBATCH --view=default
#SBATCH --output=logs/gsplat-multigpu-%j.log

# Does Grendel's gsplat backend (warp-reduced backward, 4.1x faster render
# backward on 1 GPU, profiling.md) train correctly and fast on several GPUs?
# Its multi-GPU path (gsplat_all_to_all_communication_final, masked
# rasterize_to_pixels, gsplat_densification) hasn't been used in our runs.
#
#   truck_default  4 GPUs, bsz 4, 30k, --eval: train_truck.sbatch rerun in this
#                  job (25.40 test / 26.47 train PSNR, 2.48M, 3.0 min on 2026-09-26)
#   truck_gsplat   the same with --backend gsplat: quality from scratch
#                  (PSNR, Gaussian count) and speed, per-stage timers
#   rubble_gsplat  4 GPUs, bsz 16, the 1-node EXP 7 checkpoint at 150k images
#                  (32M), 300 steps: speed at scale against the default
#                  backend's 1032 ms/step (profile_rubble.sbatch phase A, job
#                  4989733). The checkpoint was trained with the default
#                  backend, which doesn't matter for timing. Per-stage
#                  timers every 10th step (--log_interval 160), to see how
#                  unbalanced the ranks get: the gsplat path reports a fixed
#                  render time (0.1) to the load balancer, so the pixel split
#                  can't adapt ("Merge gsplat without adaptive load balancing").
#
# Run a subset with e.g. `sbatch --export=ALL,PHASES="rubble_gsplat" ...`.
# Expected: ~3-4 min per truck run, ~10 min for Rubble (3 min of image loading).

set -euxo pipefail
export VENV=/capstor/scratch/cscs/scurdin/venvs/grendel
export TRUCK=/capstor/scratch/cscs/scurdin/data/tandt/truck
export RUBBLE=/capstor/scratch/cscs/scurdin/data/rubble/rubble-colmap
export CKPT=/capstor/scratch/cscs/scurdin/output/grendel_rubble_paper_exp7_1n/checkpoints/149985
export START=150001
export OUT=/capstor/scratch/cscs/scurdin/output/gsplat_multigpu_$SLURM_JOB_ID
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PHASES=${PHASES:-truck_default truck_gsplat rubble_gsplat}
mkdir -p $OUT

srun -u bash <<'EOF'
    set -uxo pipefail
    . $VENV/bin/activate
    cd $HOME/Grendel-GS
    RUN4="python -m torch.distributed.run --standalone --nnodes=1 --nproc-per-node=4 train.py"

    for RUN in truck_default truck_gsplat; do
        [[ " $PHASES " == *" $RUN "* ]] || continue
        [ $RUN = truck_gsplat ] && BACKEND="--backend gsplat" || BACKEND=""
        echo "=== $RUN $(date)"
        # as train_truck.sbatch, minus --check_gpu_memory (it syncs every stage)
        $RUN4 -s $TRUCK --model_path $OUT/$RUN $BACKEND \
            --bsz 4 --iterations 30000 --eval \
            --log_interval 250 \
            --test_iterations 7000 15000 30000 \
            --save_iterations 30000 \
            --enable_timer --end2end_time \
            < /dev/null
        echo "${RUN}_exit $?"
    done

    if [[ " $PHASES " == *" rubble_gsplat "* ]]; then
        echo "=== rubble_gsplat $(date)"
        BSZ=16
        $RUN4 -s $RUBBLE --model_path $OUT/rubble_gsplat --backend gsplat \
            --llffhold 83 --eval \
            --densify_until_iter 50000 --densify_grad_threshold 0.0001 --percent_dense 0.002 \
            --opacity_reset_interval 9000 --lr_scale_mode sqrt \
            --start_checkpoint $CKPT \
            --bsz $BSZ --iterations $((START + 300 * BSZ - 1)) \
            --test_iterations 999999999 --log_interval 160 \
            --log_step_times --enable_timer \
            < /dev/null
        echo "rubble_gsplat_exit $?"
        rm -rf $OUT/rubble_gsplat/point_cloud  # 32M model saved at the end
    fi
EOF

# Truck: quality, count, time
for RUN in truck_default truck_gsplat; do
    LOG=$OUT/$RUN/python_ws=4_rk=0.log
    [ -f $LOG ] || continue
    echo "--- $RUN"
    grep -h "Evaluating\|end2end total_time" $LOG | tail -n 7
    DIR=$(ls -d $OUT/$RUN/point_cloud/iteration_* | sort -V | tail -1)
    TOTAL=0
    for PLY in $DIR/point_cloud_rk*_ws4.ply; do
        TOTAL=$((TOTAL + $(head -c 4096 $PLY | grep -a -m1 '^element vertex' | awk '{print $3}')))
    done
    echo "final gaussians: $TOTAL"
done
RUNS=$(ls -d $OUT/truck_* 2>/dev/null || true)
[ -n "$RUNS" ] && python3 $HOME/Grendel-GS/profiling/analyze_timers.py $RUNS || true
# Rubble per-stage times and rank imbalance ("late" phase), next to the
# default backend's 1-node EXP 7 run (same model and setup, its own timer logs)
[ -d $OUT/rubble_gsplat ] && python3 $HOME/Grendel-GS/profiling/analyze_timers.py \
    $OUT/rubble_gsplat \
    /capstor/scratch/cscs/scurdin/output/grendel_rubble_paper_exp7_1n || true

# Rubble: steady-state step time (skip warm-up: the workload-division
# strategy restarts empty and uses the first epoch, ~104 steps; skip the last
# step, which saves the model)
python3 - <<'PY'
import os, statistics as st
path = os.path.join(os.environ["OUT"], "rubble_gsplat", "step_times_ws=4_rk=0.log")
if os.path.exists(path):
    t = [float(l.split()[1]) for l in open(path)]
    # steps 150+ minus the timer-sampled ones (every 10th step syncs all ranks
    # around each stage): step i covers images [START + 16 i, START + 16 (i + 1)),
    # sampled when that window contains a multiple of 160 plus 1
    start = int(os.environ["START"])
    sampled = lambda i: any((start + 16 * i + k) % 160 == 1 for k in range(16))
    d = [t[i] - t[i - 1] for i in range(150, len(t) - 1) if not sampled(i)]
    print(f"rubble_gsplat: {len(d)} steps, mean {1000 * st.mean(d):.0f} ms/step, median"
          f" {1000 * st.median(d):.0f}, {16 / st.mean(d):.1f} images/s"
          f" (default backend, job 4989733: 1032 ms/step, 15.5 images/s)")
PY
ls -la $OUT
