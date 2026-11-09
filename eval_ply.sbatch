#!/bin/bash
#SBATCH --account=g34
#SBATCH --job-name=eval-ply
#SBATCH --partition=debug
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=288
#SBATCH --time=00:30:00
#SBATCH --uenv=pytorch/v2.9.1:v2
#SBATCH --view=default
#SBATCH --output=logs/eval-ply-%j.log

# Re-score saved Rubble models (4-rank PLYs at their last iteration) on every
# test view, one PSNR per view (profiling/eval_ply.py), and the range of the
# random 16-of-21 subset mean that in-training evaluation used before
# --eval_all_test_views. RUNS: output directory names under $ROOT, or
# checkpoint folders (RUN/checkpoints/ITER, loaded with --start_checkpoint).
#   SRC   checkout to run (default ~/Grendel-GS)

set -euxo pipefail
export VENV=/capstor/scratch/cscs/scurdin/venvs/grendel
export DATA=/capstor/scratch/cscs/scurdin/data/rubble/rubble-colmap
export ROOT=/capstor/scratch/cscs/scurdin/output
export SRC=${SRC:-$HOME/Grendel-GS}
export RUNS=${RUNS:-"rubble_fast_budget30M_linear_paper_exp7_s0_5301141 rubble_fast_budget32M_linear_5113933 rubble_fast_budget32M_linear_warp_5185881 rubble_fast_budget32M_linear_gsplat_5185881"}
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
git -C $SRC log -1 --format="commit %h %s" || true

srun -u bash <<'EOS'
    . $VENV/bin/activate
    cd $SRC
    for RUN in $RUNS; do
        if [[ $RUN == */checkpoints/* ]]; then
            # a training checkpoint folder (4 ranks), e.g. RUN/checkpoints/149985
            MODEL="--start_checkpoint $ROOT/$RUN"; NAME=${RUN//\//_}
        else
            MODEL="--init_ply_folder $(ls -d $ROOT/$RUN/point_cloud/iteration_* | sort -t_ -k2 -n | tail -1)"; NAME=$RUN
        fi
        echo "=== $RUN ($MODEL) $(date)"
        python -m torch.distributed.run --standalone --nnodes=1 --nproc-per-node=4 \
            profiling/eval_ply.py -s $DATA --llffhold 83 --eval --bsz 16 --backend fast \
            --model_path $ROOT/eval_ply/$NAME $MODEL < /dev/null \
            || echo "$RUN failed"
    done
EOS
grep -h "all 21 views\|subsets" $ROOT/eval_ply/*/eval_ws=4_rk=0.log 2>/dev/null || true
