#!/bin/bash
#SBATCH --account=g34
#SBATCH --job-name=paper-rubble
#SBATCH --partition=normal
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=288
#SBATCH --time=00:50:00
#SBATCH --uenv=pytorch/v2.9.1:v2
#SBATCH --view=default
#SBATCH --output=logs/paper-rubble-%j.log

# One run of Grendel's Rubble scalability table (Zhao et al., ICLR 2025,
# Table 4, EXP 1-8) on the faster backend, 1 node (4 GPUs). Arguments from the
# authors' bsz-16 scripts (`neurips` branch, final_scripts/ and
# last_scripts/rub/): bsz 16, 200k images, opacity reset 9000, sqrt LR
# scaling, llffhold 83 (train_rubble_fast.sbatch); EXP sets the densification
# stop and (grad threshold, percent_dense):
#   EXP  script        stop    thresholds        paper: N, test PSNR
#   1    rub_16g_e.sh   5000   0.0002   0.01      2,114,045  24.84
#   2    rub_16g_g.sh  15000   0.0002   0.01      5,793,396  25.85
#   3    rub_16g_9.sh  50000   0.0002   0.01      9,173,931  26.14
#   4    rub_16g_c.sh  50000   0.00018  0.008    11,168,630  26.28
#   5    rub_16g_8.sh  50000   0.00015  0.005    15,754,744  26.61
#   6    rub_16g_6.sh  50000   0.00013  0.003    21,177,774  26.91
#   7    rub_16g_b.sh  50000   0.0001   0.002    30,474,202  27.06
#   8    rub_16g_f.sh  50000   0.00008  0.0016   40,397,406  27.28
#   EXP, SEED       required; SEED goes to --seed (repetitions)
#   VARIANT         threshold (default): the authors' densification;
#                   budget: --budget = the paper's N, linear, same stop
#   SRC             worktree of the commit to run (as train_rubble_fast.sbatch)
# Test PSNR over all 21 test views (--eval_all_test_views).
# Analysis and plot: profiling/paper_rubble.py.
# e.g. `sbatch --export=ALL,EXP=3,SEED=1,SRC=... paper_rubble.sbatch`

set -euxo pipefail
: $EXP $SEED
case $EXP in
    1) U=5000  G=0.0002  P=0.01   N=2114045 ;;
    2) U=15000 G=0.0002  P=0.01   N=5793396 ;;
    3) U=50000 G=0.0002  P=0.01   N=9173931 ;;
    4) U=50000 G=0.00018 P=0.008  N=11168630 ;;
    5) U=50000 G=0.00015 P=0.005  N=15754744 ;;
    6) U=50000 G=0.00013 P=0.003  N=21177774 ;;
    7) U=50000 G=0.0001  P=0.002  N=30474202 ;;
    8) U=50000 G=0.00008 P=0.0016 N=40397406 ;;
    *) echo "EXP must be 1-8"; exit 1 ;;
esac
VARIANT=${VARIANT:-threshold}
export SRC=${SRC:-$HOME/Grendel-GS}
export DENSIFY_UNTIL=$U GRAD=$G PDENSE=$P NAME=paper_exp${EXP}_s$SEED
export EXTRA_ARGS="--seed $SEED --eval_all_test_views ${EXTRA_ARGS:-}"
if [ $VARIANT = budget ]; then
    export MODE=budget BUDGET=$N SCHEDULE=linear
else
    export MODE=threshold
fi
bash $SRC/train_rubble_fast.sbatch
