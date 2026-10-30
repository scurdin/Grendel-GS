#!/bin/bash
#SBATCH --account=g34
#SBATCH --job-name=ablate-fast
#SBATCH --partition=normal
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=288
#SBATCH --time=01:15:00
#SBATCH --uenv=pytorch/v2.9.1:v2
#SBATCH --view=default
#SBATCH --output=logs/ablate-fast-%j.log

# Which part of --backend fast buys how much? Rubble, the 1-node EXP 7
# checkpoint at 150k images (31.9M, Adam state, densification over), 4 GPUs,
# bsz 16, first 600 training views, 200 steps per run.
#
# Baselines (Grendel's own paths):
#   default   3DGS rasterizer (per-lane gradient atomics, 3-sigma squares),
#             per-camera preprocess and all-to-all, PyTorch SSIM, foreach
#             Adam, split from measured render times
#   gsplat    gsplat rasterizer (warp-reduced backward), batched dense
#             (camera x Gaussian) preprocess, per-(rank, camera) gathers
# Fast backend, parts added one at a time (cumulative):
#   F0  packed pairs + one gather/all-to-all, everything else at baseline:
#       lane atomics, 3-sigma squares, PyTorch SSIM, foreach Adam, uniform
#       split. F0 against default: the multi-GPU pipeline without gsplat's
#       backward.
#   F1  + warp-reduced backward (gsplat). F1 against gsplat: the pipeline on
#       top of gsplat's rasterizer.
#   F2  + opacity-aware tile lists   F3 + fused SSIM   F4 + fused Adam
#   F5  + pair-count split = the fast backend as of job 5112905
#   F6  + coalesced SH backward (16 threads per pair)
#   F7  + warp-autonomous rasterizer (csrc/raster.cu)
#   F8  + depth-presorted tile lists (32-bit tile keys)
#   F9  + fused pair routing (gather into the send buffer, one all-to-all)
#   F10 + one L1 + SSIM kernel pair over all bands = the full fast backend
# Leave one out of F5: Lbwd, Lbounds, Lssim, Ladam (Lbalance = F4).
# Leave one out of F10: Lraster (gsplat's rasterizer instead of the warp one).
# Swap in Yang et al. 2026's rasterizer (csrc/raster_yang.cu) for F10's: Yraster
# (bbox cull, gsplat's gradient reduction), Yraster_pair (raster.cu's pair
# reduction).
#
# Run a subset with `sbatch --export=ALL,PHASES="F0 F5" ablate_fast.sbatch`.
# Expected: ~1.5 min per run to load, 1-4 min per 200 steps; ~45 min in all.

set -euxo pipefail
export VENV=/capstor/scratch/cscs/scurdin/venvs/grendel
export DATA=/capstor/scratch/cscs/scurdin/data/rubble/rubble-colmap
export CKPT=/capstor/scratch/cscs/scurdin/output/grendel_rubble_paper_exp7_1n/checkpoints/149985
export START=150001
export OUT=/capstor/scratch/cscs/scurdin/output/ablate_fast_$SLURM_JOB_ID
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PHASES=${PHASES:-default gsplat F0 F1 F2 F3 F4 F5 F6 F7 F8 F9 F10 Lbwd Lbounds Lssim Ladam}
export STEPS=200 CAMS=600
mkdir -p $OUT
test -f $CKPT/chkpnt_ws=4_rk=0.pth

export COMMON="-s $DATA --llffhold 83 --eval --start_checkpoint $CKPT
    --densify_until_iter 50000 --densify_grad_threshold 0.0001
    --percent_dense 0.002 --opacity_reset_interval 9000 --lr_scale_mode sqrt
    --bsz 16 --iterations $((START + 16 * STEPS - 1)) --test_iterations 999999999
    --log_interval 160 --enable_timer --log_step_times --num_train_cameras $CAMS"

srun -u bash <<'EOF'
    set -uxo pipefail
    . $VENV/bin/activate
    cd $HOME/Grendel-GS
    nvidia-smi --query-gpu=timestamp,index,memory.used --format=csv,noheader,nounits \
        -l 5 > $OUT/gpu_mem.csv &
    SMI=$!
    BASE="--backend fast --log_render_work --fast_raster gsplat --fast_sh_bwd pair
        --fast_sort keys64 --fast_route separate --fast_raster_bwd lane
        --fast_bounds 3sigma --fast_ssim torch --fast_adam foreach --balance uniform"
    FULL="--backend fast --log_render_work"
    # F9 .. F5 by removing one more part each; the leave-one-out runs start
    # from F5
    F9="$FULL --fast_ssim fused"
    F8="$F9 --fast_route separate"
    F7="$F8 --fast_sort keys64"
    F6="$F7 --fast_raster gsplat"
    F5="$F6 --fast_sh_bwd pair"
    for RUN in $PHASES; do
        case $RUN in
            default) ARGS="--backend default" ;;
            gsplat) ARGS="--backend gsplat" ;;
            F0) ARGS="$BASE" ;;
            F1) ARGS="$BASE --fast_raster_bwd gsplat" ;;
            F2) ARGS="$BASE --fast_raster_bwd gsplat --fast_bounds tight" ;;
            F3) ARGS="$BASE --fast_raster_bwd gsplat --fast_bounds tight --fast_ssim fused" ;;
            F4) ARGS="$BASE --fast_raster_bwd gsplat --fast_bounds tight --fast_ssim fused
                --fast_adam fused" ;;
            F5) ARGS="$F5" ;;
            F6) ARGS="$F6" ;;
            F7) ARGS="$F7" ;;
            F8) ARGS="$F8" ;;
            F9) ARGS="$F9" ;;
            F10) ARGS="$FULL" ;;
            Lbwd) ARGS="$F5 --fast_raster_bwd lane" ;;
            Lbounds) ARGS="$F5 --fast_bounds 3sigma" ;;
            Lssim) ARGS="$F5 --fast_ssim torch" ;;
            Ladam) ARGS="$F5 --fast_adam foreach" ;;
            Lraster) ARGS="$FULL --fast_raster gsplat" ;;
            Yraster) ARGS="$FULL --fast_raster yang" ;;
            Yraster_pair) ARGS="$FULL --fast_raster yang --yang_reduce pair" ;;
            *) echo "unknown run $RUN"; continue ;;
        esac
        echo "=== $RUN $(date): $ARGS"
        python -m torch.distributed.run --standalone --nnodes=1 --nproc-per-node=4 \
            train.py $COMMON $ARGS --model_path $OUT/$RUN < /dev/null
        echo "${RUN}_exit $?"
        rm -rf $OUT/$RUN/point_cloud
    done
    kill $SMI
EOF

# ms per step on rank 0 without timer-sampled steps (they sync every stage),
# the first 40 steps (one pass over the 600 views, which the default
# backend's balancer needs) and the last (saving)
python3 - <<'PY'
import glob, os, statistics as st
out, start = os.environ["OUT"], int(os.environ["START"])
print("run: steps, mean / median ms per step, images/s")
for run in os.environ["PHASES"].split():
    paths = glob.glob(f"{out}/{run}/step_times_ws=*_rk=0.log")
    if not paths:
        continue
    t = [float(l.split()[1]) for l in open(paths[0])]
    sampled = lambda i: any((start + 16 * i + k) % 160 == 1 for k in range(16))
    d = [t[i] - t[i - 1] for i in range(40, len(t) - 1) if not sampled(i)]
    print(f"{run}: {len(d)}, {1000 * st.mean(d):.1f} / {1000 * st.median(d):.1f}, "
          f"{16 / st.mean(d):.1f}")
PY
python3 $HOME/Grendel-GS/profiling/analyze_timers.py $(for R in $PHASES; do ls -d $OUT/$R/ 2>/dev/null; done) || true
# fast runs: pairs sent in the all-to-all and tile intersections rendered,
# per step, summed over ranks
python3 - <<'PY'
import glob, os, re, statistics as st
out = os.environ["OUT"]
for run in os.environ["PHASES"].split():
    sent, isects = {}, {}
    for f in glob.glob(f"{out}/{run}/render_work_ws=*_rk=*.log"):
        for line in open(f):
            m = re.match(r"(\d+) send \[([^\]]*)\] isects (\d+)", line)
            if m:
                it = int(m[1])
                sent[it] = sent.get(it, 0) + sum(int(x) for x in m[2].split(",") if x.strip())
                isects[it] = isects.get(it, 0) + int(m[3])
    if sent:
        print(f"{run}: sent {st.mean(sent.values()) / 1e6:.1f}M pairs/step, "
              f"isects {st.mean(isects.values()) / 1e6:.1f}M/step")
PY
echo "peak GPU memory (MiB): $(cut -d, -f3 $OUT/gpu_mem.csv | sort -n | tail -1)"
