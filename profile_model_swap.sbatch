#!/bin/bash
#SBATCH --account=g34
#SBATCH --job-name=model-swap
#SBATCH --partition=normal
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=72
#SBATCH --time=02:00:00
#SBATCH --uenv=pytorch/v2.9.1:v2
#SBATCH --view=default
#SBATCH --output=logs/model-swap-%j.log

# Is Grendel's ~5x more render work per view (profiling.md, "Grendel kernels
# under ncu") caused by its model or by its renderer? Each renderer runs on
# each 32M Rubble model, with the model frozen (forward + loss + backward,
# no optimizer step, no densification):
#
#   G_on_G  Grendel renderer, Grendel's model   (1-node EXP 7, 150.5k images, 31.9M)
#   G_on_L  Grendel renderer, LiteGS's model    (60-epoch 32M run)
#   L_on_L  LiteGS renderer,  LiteGS's model
#   L_on_G  LiteGS renderer,  Grendel's model
#
# Per run (one GPU, bsz 1, sequentially on GPU 0):
#   - time per view: Grendel median over steps 50-400 (minus the nsys
#     window); LiteGS from epoch 61 (60 is warm-up);
#   - Gaussian-tile pairs per view: Grendel sum of n_render (16x16 tiles),
#     LiteGS its binning size (8x16 tiles); Grendel also Gaussian-pixel steps
#     (sum of per-pixel last contributors);
#   - test PSNR of the loaded model (21 views, llffhold 83). A swapped model
#     should score about what it scored in its own code; if not, the PLY
#     conventions or the renderers differ;
#   - nsys over 30 (Grendel) / 40 (LiteGS) views.
# Both models are in the standard 3DGS PLY layout. LiteGS gets each model
# through scripts/run_patched.py (LITEGS_INIT_PLY, LITEGS_FREEZE,
# LITEGS_PAIRS_LOG); Grendel through --init_ply_folder, --stop_update_param
# and --log_render_work.
# Risk: if Grendel's model really has several times LiteGS's pairs per view,
# L_on_G can overflow LiteGS's 32-bit binning table (as the 50M run did). It
# runs last, and its pair counts are still written at exit.
# Expected: ~8 min per Grendel run, ~10-15 min per LiteGS run.

set -euxo pipefail
export DATA=/capstor/scratch/cscs/scurdin/data/rubble/rubble-colmap
export O=/capstor/scratch/cscs/scurdin/output
export GRENDEL_MODEL=$O/profile_grendel_rubble_4989733/B_ws1/point_cloud/iteration_150500
export LITEGS_MODEL=$O/cmp_rubble_60ep_rerun/litegs_32M/point_cloud/finish
export OUT=$O/model_swap_$SLURM_JOB_ID
export N_TRAIN=1657
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p $OUT

test -f $GRENDEL_MODEL/point_cloud_rk0_ws1.ply
test -f $LITEGS_MODEL/point_cloud.ply
test -f $DATA/train_test_split.json  # Grendel's llffhold-83 split for LiteGS

# Training reads stdin from /dev/null: this script is bash's stdin, and
# LiteGS has breakpoint() calls that would read it as pdb commands
srun -u --cpu-bind=none bash <<'EOF'
    set -uxo pipefail
    export CUDA_VISIBLE_DEVICES=0
    BIND="numactl --cpunodebind=0 --membind=0,1,2,3"
    NSYS="nsys profile --trace=cuda,nvtx --capture-range=cudaProfilerApi
        --capture-range-end=stop --sample=none --cpuctxsw=none --force-overwrite=true"

    nvidia-smi --query-gpu=timestamp,memory.used --format=csv,noheader,nounits \
        -i 0 -l 5 > $OUT/gpu_mem.csv &
    SMI=$!

    # --- Grendel renderer (no launcher: WORLD_SIZE 1) ---
    . /capstor/scratch/cscs/scurdin/venvs/grendel/bin/activate
    cd $HOME/Grendel-GS
    for RUN in G_on_G G_on_L; do
        [ $RUN = G_on_G ] && MODEL=$GRENDEL_MODEL || MODEL=$LITEGS_MODEL
        echo "=== $RUN $(date)"
        $BIND $NSYS -o $OUT/$RUN python train.py \
            -s $DATA --llffhold 83 --eval \
            --model_path $OUT/$RUN \
            --init_ply_folder $MODEL \
            --disable_auto_densification --stop_update_param \
            --bsz 1 --iterations 400 \
            --test_iterations 1 --log_interval 1000 \
            --log_step_times --log_render_work \
            --nsys_profile --nsys_profile_from_iter 300 --nsys_profile_steps 30 \
            < /dev/null > $OUT/$RUN.log 2>&1
        echo "${RUN}_exit $?"
        rm -rf $OUT/$RUN/point_cloud  # the unchanged model, saved at the end
    done
    deactivate

    # --- LiteGS renderer: epochs 60-62, evaluation after 62 ---
    . /capstor/scratch/cscs/scurdin/venvs/litegs/bin/activate
    cd $HOME/LiteGS
    for RUN in L_on_L L_on_G; do
        [ $RUN = L_on_L ] && PLY=$LITEGS_MODEL/point_cloud.ply || PLY=$GRENDEL_MODEL/point_cloud_rk0_ws1.ply
        echo "=== $RUN $(date)"
        mkdir -p $OUT/$RUN
        LITEGS_INIT_PLY=$PLY LITEGS_START_EPOCH=60 LITEGS_NO_SAVE=1 LITEGS_FREEZE=1 \
        LITEGS_STEP_LOG=$OUT/$RUN/step_times.log LITEGS_PAIRS_LOG=$OUT/$RUN/pairs.log \
        LITEGS_PROFILE_FROM=$((2 * N_TRAIN + 600)) LITEGS_PROFILE_STEPS=40 \
        $BIND $NSYS -o $OUT/$RUN python $HOME/LiteGS/scripts/run_patched.py litegs example_train.py \
            -s $DATA -i images -r 1 --eval --sh_degree 3 \
            --iterations $((63 * N_TRAIN)) \
            --densify_until 31 --target_primitives 32000000 \
            --start_checkpoint $PLY --test_epochs 62 \
            -m $OUT/$RUN \
            < /dev/null > $OUT/$RUN/train.log 2>&1
        echo "${RUN}_exit $?"
        tail -n 5 $OUT/$RUN/train.log
    done

    kill $SMI
EOF

for REP in $OUT/*.nsys-rep; do
    nsys stats --force-export=true --format csv --report cuda_gpu_kern_sum \
        -o ${REP%.nsys-rep} $REP > /dev/null || true
done
python3 $HOME/Grendel-GS/profiling/summarize_model_swap.py $OUT $N_TRAIN | tee $OUT/summary.md
echo "peak_gpu_mem_MiB $(cut -d, -f2 $OUT/gpu_mem.csv | sort -n | tail -1)"
ls -la $OUT
