#!/bin/bash
# Run one torch.distributed.run worker under nsys if its RANK is listed in
# $NSYS_RANKS (space-separated), otherwise run it as is. One report per
# profiled rank: $NSYS_OUT_rk<RANK>.nsys-rep. Launch with
#   python -m torch.distributed.run --no-python ... profiling/nsys_rank.sh python train.py ...
# Capture follows cudaProfilerStart/Stop (train.py --nsys_profile_from_iter).
if [[ " $NSYS_RANKS " == *" $RANK "* ]]; then
    exec nsys profile \
        --trace=cuda,nvtx \
        --capture-range=cudaProfilerApi --capture-range-end=stop \
        --sample=none --cpuctxsw=none \
        --force-overwrite=true \
        -o "${NSYS_OUT}_rk${RANK}" \
        "$@"
fi
exec "$@"
