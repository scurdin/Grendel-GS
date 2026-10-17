#!/bin/bash
#SBATCH --account=g34
#SBATCH --job-name=scale-fast
#SBATCH --partition=normal
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=288
#SBATCH --time=00:30:00
#SBATCH --uenv=pytorch/v2.9.1:v2
#SBATCH --view=default
#SBATCH --output=logs/scale-fast-%j.log

# Strong scaling of --backend fast on Rubble: the 1-node EXP 7 checkpoint at
# 150k images (31.9M Gaussians with Adam state, densification over), split
# over or merged onto the ranks, bsz 16, 200 steps, on $SLURM_NNODES nodes x
# 4 GPUs. Submit once per node count, e.g. `sbatch -N 4 scale_fast.sbatch`.
#
#   pairs     split balanced by this step's Gaussian-tile pairs per row
#   uniform   equal rows per GPU (what the balancing buys)
#   pairs_snapX  pairs, moving split points to image borders when that costs
#             at most 0.X of a GPU's share (--balance_snap)
#   ws1       1 GPU, bsz 16: the baseline for the speedup at equal batch
#             (run with -N 1 only)
# (A first attempt, jobs 5078020-22, started from the PLY: empty Adam state
# reshaped the model within 200 steps, 3x fewer pairs; discarded.)
# Default backend for comparison:
# 1032 ms/step on 1 node (job 4989733), 332 on 4 nodes (late phase of the
# 4-node EXP 7 run, timer-sampled steps).
# Each run reloads the 79 GB of images (~3 min); CAMS=600 trains on the first
# 600 views only (~1 min), for comparisons within one job.

set -euxo pipefail
export VENV=/capstor/scratch/cscs/scurdin/venvs/grendel
export DATA=/capstor/scratch/cscs/scurdin/data/rubble/rubble-colmap
export CKPT=/capstor/scratch/cscs/scurdin/output/grendel_rubble_paper_exp7_1n/checkpoints/149985
export START=150001
export OUT=/capstor/scratch/cscs/scurdin/output/scale_fast_${SLURM_NNODES}n_$SLURM_JOB_ID
export MASTER_ADDR=$(scontrol show hostnames $SLURM_JOB_NODELIST | head -n 1)
export MASTER_PORT=29500
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PHASES=${PHASES:-pairs uniform}
export STEPS=200
mkdir -p $OUT
test -f $CKPT/chkpnt_ws=4_rk=0.pth

export COMMON="-s $DATA --llffhold 83 --eval --backend fast
    --start_checkpoint $CKPT --densify_until_iter 50000 --densify_grad_threshold 0.0001
    --percent_dense 0.002 --opacity_reset_interval 9000 --lr_scale_mode sqrt
    --bsz 16 --iterations $((START + 16 * STEPS - 1)) --test_iterations 999999999
    --log_interval 160 --enable_timer --log_step_times --log_render_work
    $([ -n "${CAMS:-}" ] && echo "--num_train_cameras $CAMS")"

srun -u bash <<'EOF'
    set -uxo pipefail
    . $VENV/bin/activate
    cd $HOME/Grendel-GS
    nvidia-smi --query-gpu=timestamp,index,memory.used --format=csv,noheader,nounits \
        -l 5 > $OUT/gpu_mem_node$SLURM_NODEID.csv &
    SMI=$!
    for RUN in $PHASES; do
        echo "=== $RUN $(date)"
        if [ $RUN = ws1 ]; then
            [ $SLURM_NODEID = 0 ] && CUDA_VISIBLE_DEVICES=0 python train.py $COMMON \
                --model_path $OUT/$RUN < /dev/null
        else
            # NSYS=1: nsys on the first rank of each node for 40 steps from step 100
            [ "${NSYS:-0}" = 1 ] && NSYS_ARGS="--nsys_profile --nsys_profile_from_iter $((START + 100 * 16)) --nsys_profile_steps 40" || NSYS_ARGS=""
            NSYS_RANKS="$(seq 0 4 $((4 * SLURM_NNODES - 1)) | tr '\n' ' ')" NSYS_OUT=$OUT/$RUN \
            python -m torch.distributed.run \
                --nnodes=$SLURM_NNODES --nproc-per-node=4 --node-rank=$SLURM_NODEID \
                --master-addr=$MASTER_ADDR --master-port=$MASTER_PORT \
                $([ "${NSYS:-0}" = 1 ] && echo "--no-python profiling/nsys_rank.sh python") \
                train.py $COMMON $NSYS_ARGS --model_path $OUT/$RUN --balance ${RUN%%_*} \
                $([[ $RUN == *_snap* ]] && echo "--balance_snap 0.${RUN##*_snap}") < /dev/null
        fi
        echo "${RUN}_exit $?"
        rm -rf $OUT/$RUN/point_cloud
    done
    kill $SMI
EOF

# ms per step without the timer-sampled steps (they sync every stage), the
# first 20 steps and the last (saving)
python3 - <<'PY'
import glob, os, statistics as st
out, start = os.environ["OUT"], int(os.environ["START"])
for run in os.environ["PHASES"].split():
    paths = glob.glob(f"{out}/{run}/step_times_ws=*_rk=0.log")
    if not paths:
        continue
    t = [float(l.split()[1]) for l in open(paths[0])]
    sampled = lambda i: any((start + 16 * i + k) % 160 == 1 for k in range(16))
    d = [t[i] - t[i - 1] for i in range(20, len(t) - 1) if not sampled(i)]
    print(f"{run} ({os.path.basename(paths[0])}): {len(d)} steps, mean {1000 * st.mean(d):.1f} ms/step,"
          f" median {1000 * st.median(d):.1f}, {16 / st.mean(d):.1f} images/s")
PY
python3 $HOME/Grendel-GS/profiling/analyze_timers.py $(ls -d $OUT/*/) || true
for F in $OUT/gpu_mem_node*.csv; do
    echo "peak GPU memory (MiB), $(basename $F): $(cut -d, -f3 $F | sort -n | tail -1)"
done
