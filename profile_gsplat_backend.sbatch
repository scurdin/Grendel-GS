#!/bin/bash
#SBATCH --account=g34
#SBATCH --job-name=gsplat-backend
#SBATCH --partition=normal
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=72
#SBATCH --time=01:00:00
#SBATCH --uenv=pytorch/v2.9.1:v2
#SBATCH --view=default
#SBATCH --output=logs/gsplat-backend-%j.log

# How much of Grendel's slow backward is the per-lane gradient atomics?
# Grendel's default rasterizer issues 9 atomicAdds per Gaussian-pixel pair
# from every lane (~18 L1 sectors per atomic instruction, IPC ~1; see
# profiling.md, "Why Grendel's backward is 6x its forward"). Its bundled
# gsplat backend (--backend gsplat) sums each gradient over the warp first
# (warpSum) and issues the atomics from lane 0. It also uses 3-sigma radii and
# 16x16 tiles, so the pair counts stay the same and the comparison isolates
# the gradient reduction.
#
# Same setup as G_on_G in profile_model_swap.sbatch: Grendel's 31.9M model
# (1-node EXP 7 at 150.5k images), 1 GPU, bsz 1, frozen (no optimizer step,
# no densification), 400 steps, nsys over steps 300-330.
#
#   G_on_G    default backend (rerun here, same node and job, for a fair comparison)
#   Gs_on_G   --backend gsplat
#   ncu       gsplat's rasterize_to_pixels fwd/bwd kernels, 2 views after a
#             5-view warm-up: IPC, atomic sectors, stalls, against the default
#             backend's numbers in profiling.md
#
# Checks: test PSNR of the frozen model under both backends (default 26.63 in
# job 5031096). gsplat caps alpha at 0.999 instead of 0.99, so a small
# difference is expected; a large one means the gsplat path is broken.
# Expected: ~8 min per run plus ~10 min for ncu.

set -euxo pipefail
export DATA=/capstor/scratch/cscs/scurdin/data/rubble/rubble-colmap
export O=/capstor/scratch/cscs/scurdin/output
export GRENDEL_MODEL=$O/profile_grendel_rubble_4989733/B_ws1/point_cloud/iteration_150500
export OUT=$O/gsplat_backend_$SLURM_JOB_ID
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
# Phases: `sbatch --export=ALL,PHASES=ncu profile_gsplat_backend.sbatch`
export PHASES=${PHASES:-runs ncu}
mkdir -p $OUT

test -f $GRENDEL_MODEL/point_cloud_rk0_ws1.ply

# Training reads stdin from /dev/null (this script is bash's stdin)
srun -u --cpu-bind=none bash <<'EOF'
    set -uxo pipefail
    export CUDA_VISIBLE_DEVICES=0
    BIND="numactl --cpunodebind=0 --membind=0,1,2,3"
    . /capstor/scratch/cscs/scurdin/venvs/grendel/bin/activate
    cd $HOME/Grendel-GS
    python -c "import gsplat; print('gsplat', gsplat.__version__, gsplat.__file__)"

    nvidia-smi --query-gpu=timestamp,memory.used --format=csv,noheader,nounits \
        -i 0 -l 5 > $OUT/gpu_mem.csv &
    SMI=$!

    COMMON="-s $DATA --llffhold 83 --eval
        --init_ply_folder $GRENDEL_MODEL
        --disable_auto_densification --stop_update_param
        --bsz 1 --test_iterations 1 --log_interval 1000"

    for RUN in G_on_G Gs_on_G; do
        [[ " $PHASES " == *" runs "* ]] || break
        [ $RUN = Gs_on_G ] && BACKEND="--backend gsplat" || BACKEND=""
        echo "=== $RUN $(date)"
        $BIND nsys profile --trace=cuda,nvtx --capture-range=cudaProfilerApi \
            --capture-range-end=stop --sample=none --cpuctxsw=none --force-overwrite=true \
            -o $OUT/$RUN \
            python train.py $COMMON $BACKEND \
            --model_path $OUT/$RUN --iterations 400 \
            --log_step_times --log_render_work \
            --nsys_profile --nsys_profile_from_iter 300 --nsys_profile_steps 30 \
            < /dev/null > $OUT/$RUN.log 2>&1
        echo "${RUN}_exit $?"
        grep -h "Evaluating test" $OUT/$RUN/python_ws=1_rk=0.log || tail -n 20 $OUT/$RUN.log
        rm -rf $OUT/$RUN/point_cloud  # the unchanged model, saved at the end
    done

    # ncu on gsplat's raster kernels: 1 forward + 1 backward per step,
    # no evaluation (its forward-only renders would fill the window; the
    # first run of job 5057407 profiled only those),
    # skip 5 steps, profile 2. torch/lib on the search path for ncu (see
    # profile_rubble.sbatch, phase C).
    TORCH_LIB=$(python -c "import os, torch; print(os.path.join(os.path.dirname(torch.__file__), 'lib'))")
    if [[ " $PHASES " == *" ncu "* ]]; then
    echo "=== ncu $(date)"
    $BIND ncu --set full \
        -k regex:'rasterize_to_pixels_(fwd|bwd)_kernel' \
        --launch-skip 10 --launch-count 4 \
        -f -o $OUT/Gs_ncu \
        env LD_LIBRARY_PATH=$TORCH_LIB:$LD_LIBRARY_PATH \
        python train.py $COMMON --backend gsplat \
        --model_path $OUT/Gs_ncu --iterations 8 \
        --test_iterations 999999999 \
        < /dev/null > $OUT/Gs_ncu.log 2>&1
    echo "ncu_exit $?"
    rm -rf $OUT/Gs_ncu/point_cloud
    fi

    kill $SMI
EOF

for REP in $OUT/*.nsys-rep; do
    nsys stats --force-export=true --format csv --report cuda_gpu_kern_sum \
        -o ${REP%.nsys-rep} $REP > /dev/null || true
done
python3 $HOME/Grendel-GS/profiling/summarize_model_swap.py $OUT 1657 \
    "G_on_G=Grendel (default)=Grendel's" "Gs_on_G=Grendel (gsplat)=Grendel's" | tee $OUT/summary.md

# ncu: the counters that explained the default backend's stall
if [ -f $OUT/Gs_ncu.ncu-rep ]; then
    ncu --import $OUT/Gs_ncu.ncu-rep --page raw --csv > $OUT/Gs_ncu_raw.csv
    python3 - <<'PY' | tee -a $OUT/summary.md
import csv, os, re
rows = list(csv.reader(open(os.path.join(os.environ["OUT"], "Gs_ncu_raw.csv"))))
hdr, data = rows[0], rows[2:]
col = lambda name: hdr.index(name) if name in hdr else None
metrics = [
    ("duration (ms)", "gpu__time_duration.sum", 1),
    ("warp instructions (G)", "smsp__inst_executed.sum", 1e-9),
    ("atomic instructions (M)", "smsp__inst_executed_op_global_red.sum", 1e-6),
    ("atomic L1 sectors (M)", "l1tex__t_sectors_pipe_lsu_mem_global_op_red.sum", 1e-6),
    ("registers per thread", "launch__registers_per_thread", 1),
    ("warps active (% of peak)", "sm__warps_active.avg.pct_of_peak_sustained_active", 1),
]
stalls = [i for i, h in enumerate(hdr)
          if re.match(r"smsp__average_warps_issue_stalled_.*_per_issue_active\.ratio$", h)]
print("\nncu, gsplat raster kernels (default backend: profiling.md):")
for row in data:
    name = row[hdr.index("Kernel Name")]
    kind = "bwd" if "bwd" in name else "fwd"
    vals = []
    for label, m, scale in metrics:
        i = col(m)
        v = float(row[i].replace(",", "")) * scale if i is not None and row[i] else float("nan")
        vals.append(f"{label} {v:.2f}")
    top = sorted(((float(row[i] or 0), hdr[i].split("stalled_")[1].split("_per_issue")[0]) for i in stalls),
                 reverse=True)[:3]
    print(f"  {kind}: " + ", ".join(vals) + "; top stalls " + ", ".join(f"{n} {v:.1f}" for v, n in top))
PY
fi
echo "peak_gpu_mem_MiB $(cut -d, -f2 $OUT/gpu_mem.csv | sort -n | tail -1)"
ls -la $OUT
