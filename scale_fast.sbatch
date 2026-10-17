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

# Strong scaling of --backend fast on Rubble: the 31.9M model (1-node EXP 7
# at 150.5k images, as PLY, split evenly over the ranks), bsz 16, 200 steps,
# densification off, on $SLURM_NNODES nodes x 4 GPUs. Submit once per node
# count, e.g. `sbatch -N 4 scale_fast.sbatch`.
#
#   pairs     split balanced by this step's Gaussian-tile pairs per row
#   uniform   equal rows per GPU (what the balancing buys)
#   ws1       1 GPU, bsz 16: the baseline for the speedup at equal batch
#             (run with -N 1 only)
# Starting from a PLY leaves the position LR at 0 and Adam's state empty; the
# runs measure time per step, not training. Default backend for comparison:
# 1032 ms/step on 1 node (job 4989733), 332 on 4 nodes (late phase of the
# 4-node EXP 7 run, timer-sampled steps).
# Each run reloads the 79 GB of images (~3 min).

set -euxo pipefail
export VENV=/capstor/scratch/cscs/scurdin/venvs/grendel
export DATA=/capstor/scratch/cscs/scurdin/data/rubble/rubble-colmap
export PLY=/capstor/scratch/cscs/scurdin/output/profile_grendel_rubble_4989733/B_ws1/point_cloud/iteration_150500
export OUT=/capstor/scratch/cscs/scurdin/output/scale_fast_${SLURM_NNODES}n_$SLURM_JOB_ID
export MASTER_ADDR=$(scontrol show hostnames $SLURM_JOB_NODELIST | head -n 1)
export MASTER_PORT=29500
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PHASES=${PHASES:-pairs uniform}
export STEPS=200
mkdir -p $OUT
test -f $PLY/point_cloud_rk0_ws1.ply

export COMMON="-s $DATA --llffhold 83 --eval --backend fast
    --init_ply_folder $PLY --disable_auto_densification --lr_scale_mode sqrt
    --bsz 16 --iterations $((16 * STEPS)) --test_iterations 999999999
    --log_interval 160 --enable_timer --log_step_times --log_render_work"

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
            python -m torch.distributed.run \
                --nnodes=$SLURM_NNODES --nproc-per-node=4 --node-rank=$SLURM_NODEID \
                --master-addr=$MASTER_ADDR --master-port=$MASTER_PORT \
                train.py $COMMON --model_path $OUT/$RUN --balance $RUN < /dev/null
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
out = os.environ["OUT"]
for run in os.environ["PHASES"].split():
    paths = glob.glob(f"{out}/{run}/step_times_ws=*_rk=0.log")
    if not paths:
        continue
    t = [float(l.split()[1]) for l in open(paths[0])]
    sampled = lambda i: any((1 + 16 * i + k) % 160 == 1 for k in range(16))
    d = [t[i] - t[i - 1] for i in range(20, len(t) - 1) if not sampled(i)]
    print(f"{run} ({os.path.basename(paths[0])}): {len(d)} steps, mean {1000 * st.mean(d):.1f} ms/step,"
          f" median {1000 * st.median(d):.1f}, {16 / st.mean(d):.1f} images/s")
PY
python3 $HOME/Grendel-GS/profiling/analyze_timers.py $(ls -d $OUT/*/) || true
for F in $OUT/gpu_mem_node*.csv; do
    echo "peak GPU memory (MiB), $(basename $F): $(cut -d, -f3 $F | sort -n | tail -1)"
done
