#!/bin/bash
#SBATCH --account=g34
#SBATCH --job-name=grendel-setup
#SBATCH --partition=debug
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --time=00:30:00
#SBATCH --uenv=pytorch/v2.9.1:v2
#SBATCH --view=default
#SBATCH --output=logs/setup-%j.log

# Builds a venv for Grendel-GS on top of the uenv's torch. The upstream
# submodules use SSH URLs, so they are fetched over HTTPS instead.

set -euxo pipefail

REPO=$HOME/Grendel-GS
VENV=/capstor/scratch/cscs/scurdin/venvs/grendel

if [ ! -d $REPO ]; then
    git clone https://github.com/nyu-systems/Grendel-GS.git $REPO
fi
git -C $REPO -c url."https://github.com/".insteadOf="git@github.com:" \
    submodule update --init --recursive

srun -ul bash <<EOF
    cd $REPO
    python -m venv --system-site-packages $VENV
    . $VENV/bin/activate
    export TORCH_CUDA_ARCH_LIST=9.0
    export CUDA_HOME=\$(dirname \$(dirname \$(which nvcc)))
    export MAX_JOBS=64

    GCC_BIN=\$(dirname \$(ls /user-environment/linux-neoverse_v2/gcc-14.2.0-*/bin/gcc | head -1))
    export CC=\$GCC_BIN/gcc
    export CXX=\$GCC_BIN/g++
    export NVCC_PREPEND_FLAGS="-include cstdint -include cfloat"

    pip install plyfile tqdm psutil pandas scipy matplotlib ninja jaxtyping "rich>=12"
    pip install --no-build-isolation submodules/diff-gaussian-rasterization
    pip install --no-build-isolation submodules/simple-knn
    # --no-deps so pip doesn't try to replace the uenv's torch
    pip install --no-build-isolation --no-deps submodules/gsplat
    pip install --no-build-isolation --no-deps submodules/warp-raster  # --gsplat_raster warp, yang
    python -c "import torch, diff_gaussian_rasterization, simple_knn, gsplat, warp_raster; print('build ok', torch.__version__)"
EOF
