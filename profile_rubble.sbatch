#!/bin/bash
#SBATCH --account=g34
#SBATCH --job-name=grendel-profile
#SBATCH --partition=normal
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --time=01:30:00
#SBATCH --uenv=pytorch/v2.9.1:v2
#SBATCH --view=default
#SBATCH --output=logs/profile-rubble-%j.log

# Profile Grendel at steady state on Rubble: the 32M model of the 1-node
# authors' EXP 7 run (checkpoint at 150k images, after densification), trained
# on for a few hundred more steps. Compared against LiteGS on the same 32M
# scene (~/LiteGS/profile_rubble.sbatch). See insights.md for the run itself
# and profiling/analyze_timers.py for its per-stage timer breakdown.
#
#   A. 4 GPUs, bsz 16 (the EXP 7 setup): 300 steps = 4800 images, ~2.9
#      epochs. The workload-division strategy restarts empty and uses the
#      first epoch as warm-up, so throughput is taken from the last 1.5
#      epochs. nsys on ranks 0 and 1 for 15 steps from step 250.
#   B. 1 GPU, bsz 1, all 32M Gaussians: the setup LiteGS runs in, for GPU time
#      per image. 500 steps; nsys for 30 steps from step 400.
#   C. ncu on 1 GPU, bsz 1: render forward/backward and preprocess kernels,
#      2 steps after a 5-step warm-up. First a probe of whether ncu may read
#      the GPU performance counters (ERR_NVGPUCTRPERM otherwise); if not, C is
#      skipped and the job still has A and B.
# Each phase reloads the 79 GB of images (~3 min). Training resumes the
# checkpoint without changing it; output goes to its own folder.
# Expected: A ~1.03 s/step (5 min), B ~0.25 s/step (2 min), C a few min.

set -euxo pipefail
export VENV=/capstor/scratch/cscs/scurdin/venvs/grendel
export DATA=/capstor/scratch/cscs/scurdin/data/rubble/rubble-colmap
export CKPT=/capstor/scratch/cscs/scurdin/output/grendel_rubble_paper_exp7_1n/checkpoints/149985
export START=150001  # first image index after the checkpoint
export OUT=/capstor/scratch/cscs/scurdin/output/profile_grendel_rubble_$SLURM_JOB_ID
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
# Phases to run, e.g. `sbatch --export=ALL,PHASES=C profile_rubble.sbatch`
export PHASES=${PHASES:-A B C}
# Rasterizer backend: default or gsplat, e.g.
# `sbatch --export=ALL,PHASES=A,BACKEND=gsplat profile_rubble.sbatch`
export BACKEND=${BACKEND:-default}
mkdir -p $OUT

test -d $DATA/sparse/0
test -f $CKPT/chkpnt_ws=4_rk=0.pth
nsys --version
ncu --version

# Same arguments as train_rubble_paper_exp7_1n.sbatch, minus evaluation and
# checkpointing. Densification ended at 50k, so its settings have no effect.
export COMMON="-s $DATA --llffhold 83 --eval
    --densify_until_iter 50000 --densify_grad_threshold 0.0001 --percent_dense 0.002
    --opacity_reset_interval 9000 --lr_scale_mode sqrt
    --start_checkpoint $CKPT --backend $BACKEND
    --test_iterations 999999999 --log_interval 1000"

srun -u bash <<'EOF'
    set -uxo pipefail
    . $VENV/bin/activate
    cd $HOME/Grendel-GS

    nvidia-smi --query-gpu=timestamp,index,memory.used --format=csv,noheader,nounits \
        -l 5 > $OUT/gpu_mem.csv &
    SMI=$!

    # --- A: 4 GPUs, bsz 16 ---
    if [[ " $PHASES " == *" A "* ]]; then
    BSZ=16
    NSYS_RANKS="0 1" NSYS_OUT=$OUT/A_ws4 \
    python -m torch.distributed.run --standalone --nnodes=1 --nproc-per-node=4 --no-python \
        profiling/nsys_rank.sh python train.py $COMMON \
        --model_path $OUT/A_ws4 \
        --bsz $BSZ --iterations $((START + 300 * BSZ - 1)) \
        --log_step_times --nsys_profile \
        --nsys_profile_from_iter $((START + 250 * BSZ)) --nsys_profile_steps 15 < /dev/null
    echo "A_exit $?"
    fi

    # --- B: 1 GPU, bsz 1 (no launcher: WORLD_SIZE defaults to 1) ---
    export CUDA_VISIBLE_DEVICES=0
    if [[ " $PHASES " == *" B "* ]]; then
    nsys profile --trace=cuda,nvtx \
        --capture-range=cudaProfilerApi --capture-range-end=stop \
        --sample=none --cpuctxsw=none --force-overwrite=true -o $OUT/B_ws1 \
        python train.py $COMMON \
        --model_path $OUT/B_ws1 \
        --bsz 1 --iterations $((START + 500 - 1)) \
        --log_step_times --nsys_profile \
        --nsys_profile_from_iter $((START + 400)) --nsys_profile_steps 30 < /dev/null
    echo "B_exit $?"
    fi

    # --- C: ncu, 1 GPU, bsz 1 ---
    # torch finds libtorch_cuda_linalg.so (lazily dlopen'ed by the first
    # matrix inverse) through its RUNPATH, which doesn't apply under ncu's
    # dlopen interception; the first attempt failed on it. Put torch/lib on
    # the search path explicitly.
    TORCH_LIB=$(python -c "import os, torch; print(os.path.join(os.path.dirname(torch.__file__), 'lib'))")
    if [[ " $PHASES " == *" C "* ]] && ncu --launch-count 1 -o $OUT/ncu_probe -f \
            python -c "import torch; (torch.ones(1 << 20, device='cuda') * 2).sum().item()"; then
        # 5 kernels per step: preprocess, render (forward); render,
        # computeCov2D, preprocess (backward). Skip 5 steps, profile 2.
        ncu --set full \
            -k regex:'renderCUDA|preprocessCUDA|computeCov2DCUDA' \
            --launch-skip 25 --launch-count 10 \
            -f -o $OUT/C_ncu \
            env LD_LIBRARY_PATH=$TORCH_LIB:$LD_LIBRARY_PATH \
            python train.py $COMMON \
            --model_path $OUT/C_ncu \
            --bsz 1 --iterations $((START + 15 - 1)) < /dev/null
        echo "C_exit $?"
    else
        echo "C skipped (not in PHASES, or ncu can't read the GPU performance counters)"
    fi

    kill $SMI
EOF

# Summaries next to the reports (open the .nsys-rep / .ncu-rep files in the
# Nsight GUIs for timelines and per-kernel detail)
for REP in $OUT/*.nsys-rep; do
    nsys stats --force-export=true --format csv \
        --report cuda_gpu_kern_sum,nvtx_gpu_proj_sum,cuda_api_sum \
        -o ${REP%.nsys-rep} $REP > /dev/null || true
done
for REP in $OUT/C_ncu.ncu-rep; do
    [ -f $REP ] && ncu --import $REP --page details --csv > ${REP%.ncu-rep}_details.csv || true
done

# Throughput from the per-step wall times
python3 - <<'PY'
import os
out = os.environ["OUT"]
for name, bsz, skip, nsys_from, nsys_steps in [("A_ws4", 16, 150, 250, 15), ("B_ws1", 1, 100, 400, 30)]:
    path = f"{out}/{name}/step_times_ws={4 if name == 'A_ws4' else 1}_rk=0.log"
    if not os.path.exists(path):
        print(f"{name}: no step times"); continue
    t = [float(l.split()[1]) for l in open(path)]
    # step durations, minus warm-up, the nsys window (and the step after it)
    # and the last step (it includes saving the 32M model)
    d = [(i, t[i] - t[i - 1]) for i in range(1, len(t) - 1)]
    d = [x for i, x in d if i > skip and not (nsys_from <= i <= nsys_from + nsys_steps + 1)]
    d.sort()
    mean = sum(d) / len(d)
    print(f"{name}: {len(d)} steps, mean {1000 * mean:.0f} ms/step, median {1000 * d[len(d) // 2]:.0f},"
          f" {bsz / mean:.1f} images/s")
PY
echo "GPU memory peak (MiB) per GPU:"
sort -t, -k2,2n -k3,3n $OUT/gpu_mem.csv | awk -F, '{m[$2]=($3>m[$2]?$3:m[$2])} END {for (g in m) print " GPU" g, m[g]}'
ls -la $OUT
