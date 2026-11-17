#!/bin/bash
#SBATCH --account=g34
#SBATCH --job-name=vanilla-warp
#SBATCH --partition=normal
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=288
#SBATCH --time=00:50:00
#SBATCH --uenv=pytorch/v2.9.1:v2
#SBATCH --view=default
#SBATCH --output=logs/vanilla-warp-%j.log

# The per-warp cull without the fast backend. Rubble, the 1-node EXP 7
# checkpoint at 150k images (31.9M, Adam state, densification over), 4 GPUs,
# bsz 16, first 600 training views, $STEPS steps per run.
#
# Arm V, Grendel's own gsplat backend (branch vanilla-warp = upstream main +
# the rasterizers of submodules/warp-raster, gaussian_renderer/gsplat_raster.py):
# dense (camera x Gaussian) preprocess, per-(rank, camera) all-to-all, gsplat's
# 3-sigma tile lists, PyTorch SSIM, Grendel's split. Only the rasterizer varies:
#   Vg    gsplat's rasterize_to_pixels
#   Vy    Yang et al. 2026 (bbox cull, batch 192, gsplat's warp sums)
#   Vye   Yang et al. with the warp rasterizer's ellipse cull
#   Vw0   warp rasterizer, cull off (pixels per thread as Vw)
#   Vw1   warp rasterizer, 1 pixel per thread
#   Vw    warp rasterizer, pixels per thread by tiles per SM (auto: 1 on
#         small slices of an image, else 2)
# Arm F, ablate_fast.sbatch's F1 (branch yang-raster, SRC_F): packed pairs and
# one gather + all-to-all, gsplat's 3-sigma lists, everything else at baseline.
#   Fg    F1 (gsplat's rasterizer)
#   Fy    Yang et al.
#   Fw0   warp rasterizer, cull off
#   Fw    warp rasterizer
#   test  profiling/test_gsplat_raster.py on 1 GPU (images, gradients)
#
# SRC_V, SRC_F: worktrees of the commits to run. warp_raster must be installed
# from SRC_V (setup.sbatch). e.g.
#   sbatch --export=ALL,SRC_V=...,SRC_F=...,PHASES="test Vg Vw" vanilla_warp.sbatch
# Expected: ~1.5 min to load per run, ~2 min (V) or ~1 min (F) per 120 steps.

set -euxo pipefail
export VENV=/capstor/scratch/cscs/scurdin/venvs/grendel
export DATA=/capstor/scratch/cscs/scurdin/data/rubble/rubble-colmap
export CKPT=/capstor/scratch/cscs/scurdin/output/grendel_rubble_paper_exp7_1n/checkpoints/149985
export START=150001
export OUT=/capstor/scratch/cscs/scurdin/output/vanilla_warp_$SLURM_JOB_ID
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PHASES=${PHASES:-test Vg Vy Vye Vw0 Vw1 Vw Fg Fy Fw0 Fw}
export STEPS=${STEPS:-120} CAMS=600
export SRC_V=${SRC_V:-$HOME/Grendel-GS}
export SRC_F=${SRC_F:?worktree of yang-raster with --fast_raster_cull}
mkdir -p $OUT
test -f $CKPT/chkpnt_ws=4_rk=0.pth
git -C $SRC_V log -1 --format="SRC_V %H %s" | tee $OUT/src.txt
git -C $SRC_F log -1 --format="SRC_F %H %s" | tee -a $OUT/src.txt

export COMMON="-s $DATA --llffhold 83 --eval --start_checkpoint $CKPT
    --densify_until_iter 50000 --densify_grad_threshold 0.0001
    --percent_dense 0.002 --opacity_reset_interval 9000 --lr_scale_mode sqrt
    --bsz 16 --iterations $((START + 16 * STEPS - 1)) --test_iterations 999999999
    --log_interval 160 --enable_timer --log_step_times --num_train_cameras $CAMS"

srun -u bash <<'EOF'
    set -uxo pipefail
    . $VENV/bin/activate
    python -c "import gsplat, warp_raster; print('gsplat', gsplat.__version__, 'warp_raster', warp_raster.__file__)"
    nvidia-smi --query-gpu=timestamp,index,memory.used --format=csv,noheader,nounits \
        -l 2 > $OUT/gpu_mem.csv &
    SMI=$!
    F1="--backend fast --fast_raster gsplat --fast_sh_bwd pair --fast_sort keys64
        --fast_route separate --fast_raster_bwd gsplat --fast_bounds 3sigma
        --fast_ssim torch --fast_adam foreach --balance uniform"
    for RUN in $PHASES; do
        SRC=$SRC_V
        case $RUN in
            test)
                cd $SRC_V
                CUDA_VISIBLE_DEVICES=0 python profiling/test_gsplat_raster.py
                RC=$?
                echo "test_exit $RC"
                # no timing runs on a wrong rasterizer
                [ $RC -eq 0 ] || { kill $SMI; exit 1; }
                continue ;;
            Vg) ARGS="--backend gsplat --gsplat_raster gsplat" ;;
            Vy) ARGS="--backend gsplat --gsplat_raster yang" ;;
            Vye) ARGS="--backend gsplat --gsplat_raster yang --yang_cull ellipse" ;;
            Vw0) ARGS="--backend gsplat --gsplat_raster warp --warp_cull off" ;;
            Vw1) ARGS="--backend gsplat --gsplat_raster warp --warp_pix 1" ;;
            Vw) ARGS="--backend gsplat --gsplat_raster warp" ;;
            Fg) SRC=$SRC_F; ARGS="$F1" ;;
            Fy) SRC=$SRC_F; ARGS="$F1 --fast_raster yang" ;;
            Fw0) SRC=$SRC_F; ARGS="$F1 --fast_raster warp --fast_raster_cull off" ;;
            Fw) SRC=$SRC_F; ARGS="$F1 --fast_raster warp" ;;
            *) echo "unknown run $RUN"; continue ;;
        esac
        cd $SRC
        echo "=== $RUN $(date): $SRC $ARGS"
        echo "$RUN start $(date +%s)" >> $OUT/runs.txt
        python -m torch.distributed.run --standalone --nnodes=1 --nproc-per-node=4 \
            train.py $COMMON $ARGS --model_path $OUT/$RUN < /dev/null
        echo "${RUN}_exit $?"
        echo "$RUN end $(date +%s)" >> $OUT/runs.txt
        rm -rf $OUT/$RUN/point_cloud
    done
    kill $SMI
EOF

# ms per step on rank 0 without timer-sampled steps (they sync every stage),
# the first 40 steps (warm-up, as ablate_fast.sbatch) and the last (saving);
# peak nvidia-smi memory per GPU between each run's start and end
python3 - <<'PY'
import datetime, glob, os, statistics as st
out, start = os.environ["OUT"], int(os.environ["START"])
if not os.path.exists(f"{out}/runs.txt"):  # PHASES=test only
    raise SystemExit(0)
marks = {}
for l in open(f"{out}/runs.txt"):
    run, what, t = l.split()
    marks.setdefault(run, {})[what] = float(t)
mem = []
for l in open(f"{out}/gpu_mem.csv"):
    t, g, m = [x.strip() for x in l.split(",")]
    mem.append((datetime.datetime.strptime(t, "%Y/%m/%d %H:%M:%S.%f").timestamp(), int(g), int(m)))
print("run: steps, mean / median ms per step, images/s, peak GiB per GPU")
for run in os.environ["PHASES"].split():
    paths = glob.glob(f"{out}/{run}/step_times_ws=*_rk=0.log")
    if not paths:
        continue
    t = [float(l.split()[1]) for l in open(paths[0])]
    sampled = lambda i: any((start + 16 * i + k) % 160 == 1 for k in range(16))
    d = [t[i] - t[i - 1] for i in range(40, len(t) - 1) if not sampled(i)]
    a, b = marks[run]["start"], marks[run].get("end", 1e18)
    peak = [max([m for s, g, m in mem if a <= s <= b and g == k] or [0]) / 1024 for k in range(4)]
    print(f"{run}: {len(d)}, {1000 * st.mean(d):.1f} / {1000 * st.median(d):.1f}, "
          f"{16 / st.mean(d):.1f}, {' '.join(f'{p:.1f}' for p in peak)}")
PY
python3 $SRC_F/profiling/analyze_timers.py $(for R in $PHASES; do ls -d $OUT/$R/ 2>/dev/null; done) || true
