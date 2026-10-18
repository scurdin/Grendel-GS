#!/bin/bash
#SBATCH --account=g34
#SBATCH --job-name=fast-ncu
#SBATCH --partition=debug
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=288
#SBATCH --time=00:30:00
#SBATCH --uenv=pytorch/v2.9.1:v2
#SBATCH --view=default
#SBATCH --output=logs/fast-ncu-%j.log

# Nsight Compute on --backend fast's kernels, in profile_fast.sbatch's B setup
# (1 GPU, bsz 1, Rubble 31.9M checkpoint at 150k images, fresh Adam).
# ncu --set full on 2 training steps (steps 6-7, via cudaProfilerStart/Stop
# from --nsys_profile*): raster fwd/bwd, packed projection, tile count/emit,
# SH fwd/bwd, fused SSIM. Not Adam (93 bandwidth-bound launches per step;
# nsys covers it). Counters to compare with the default backend and LiteGS
# (profiling.md, "Why Grendel's backward is 6x its forward"): IPC, atomics,
# L1 sectors per atomic, occupancy, stalls.
# Expected: ~3 min image loading, ~5-10 min ncu replay.

set -euxo pipefail
export VENV=/capstor/scratch/cscs/scurdin/venvs/grendel
export DATA=/capstor/scratch/cscs/scurdin/data/rubble/rubble-colmap
export CKPT=/capstor/scratch/cscs/scurdin/output/grendel_rubble_paper_exp7_1n/checkpoints/149985
export START=150001
export OUT=/capstor/scratch/cscs/scurdin/output/fast_ncu_$SLURM_JOB_ID
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p $OUT
test -f $CKPT/chkpnt_ws=4_rk=0.pth

srun -u bash <<'EOF'
    set -uxo pipefail
    . $VENV/bin/activate
    cd $HOME/Grendel-GS
    export CUDA_VISIBLE_DEVICES=0
    # torch/lib on the search path for ncu (see profile_rubble.sbatch, phase C)
    TORCH_LIB=$(python -c "import os, torch; print(os.path.join(os.path.dirname(torch.__file__), 'lib'))")
    ncu --set full --profile-from-start off \
        -k regex:'rasterize_to_pixels_(fwd|bwd)|fully_fused_projection_packed|count_kernel|emit_kernel|sh_(fwd|bwd)_kernel|fusedssim' \
        -f -o $OUT/fast_ncu \
        env LD_LIBRARY_PATH=$TORCH_LIB:$LD_LIBRARY_PATH \
        python train.py -s $DATA --llffhold 83 --eval --backend fast \
        --densify_until_iter 50000 --densify_grad_threshold 0.0001 --percent_dense 0.002 \
        --opacity_reset_interval 9000 --lr_scale_mode sqrt \
        --start_checkpoint $CKPT --fresh_optimizer \
        --model_path $OUT/run --bsz 1 --iterations $((START + 9)) \
        --test_iterations 999999999 --log_interval 1000 \
        --nsys_profile --nsys_profile_from_iter $((START + 5)) --nsys_profile_steps 2 \
        < /dev/null > $OUT/fast_ncu.log 2>&1
    echo "ncu_exit $?"
    rm -rf $OUT/run/point_cloud
EOF

test -f $OUT/fast_ncu.ncu-rep
ncu --import $OUT/fast_ncu.ncu-rep --page raw --csv --print-units base > $OUT/fast_ncu_raw.csv
python3 - <<'PY' | tee $OUT/summary.md
import csv, os, re
rows = list(csv.reader(open(os.path.join(os.environ["OUT"], "fast_ncu_raw.csv"))))
hdr, data = rows[0], rows[2:]
col = lambda name: hdr.index(name) if name in hdr else None
def val(row, m, scale=1):
    i = col(m)
    return float(row[i].replace(",", "")) * scale if i is not None and row[i] else float("nan")
stalls = [i for i, h in enumerate(hdr)
          if re.match(r"smsp__average_warps_issue_stalled_.*_per_issue_active\.ratio$", h)]
print("| kernel | ms | warp instr (G) | IPC | SM % | warps active % | regs | atomics (M) | L1 sectors / atomic | top stalls |")
print("|---|---|---|---|---|---|---|---|---|---|")
for row in data:
    name = row[hdr.index("Kernel Name")].replace("<unnamed>::", "").replace("void ", "")
    name = re.sub(r"[<(].*", "", name)
    red = val(row, "smsp__inst_executed_op_global_red.sum")
    sec = val(row, "l1tex__t_sectors_pipe_lsu_mem_global_op_red.sum")
    top = sorted(((float(row[i] or 0), hdr[i].split("stalled_")[1].split("_per_issue")[0]) for i in stalls),
                 reverse=True)[:2]
    print(f"| {name} | {val(row, 'gpu__time_duration.sum', 1e-6):.2f} "
          f"| {val(row, 'smsp__inst_executed.sum', 1e-9):.2f} "
          f"| {val(row, 'sm__inst_executed.avg.per_cycle_active'):.2f} "
          f"| {val(row, 'sm__throughput.avg.pct_of_peak_sustained_elapsed'):.0f} "
          f"| {val(row, 'sm__warps_active.avg.pct_of_peak_sustained_active'):.0f} "
          f"| {val(row, 'launch__registers_per_thread'):.0f} "
          f"| {red * 1e-6:.1f} | {sec / red if red else float('nan'):.1f} "
          f"| " + ", ".join(f"{n} {v:.1f}" for v, n in top) + " |")
PY
grep -i "error\|Traceback" $OUT/fast_ncu.log | head || true
ls -la $OUT
