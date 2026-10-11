#!/bin/bash
#SBATCH --account=g34
#SBATCH --job-name=download-rubble
#SBATCH --partition=xfer
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --time=03:00:00
#SBATCH --output=logs/download-rubble-%j.log

# Mega-NeRF Rubble in COLMAP format, redistributed by the Grendel authors
# (https://huggingface.co/datasets/HexuZhao/mega_nerf_rubble_colmap): 1678 JPEGs
# at 4591x3436 plus sparse/0 (cameras, images, points3D.bin/.ply). ~16 GB zip.

set -euxo pipefail
export DATA_ROOT=/capstor/scratch/cscs/scurdin/data/rubble
export DATA=$DATA_ROOT/rubble-colmap
export URL=https://huggingface.co/datasets/HexuZhao/mega_nerf_rubble_colmap/resolve/main/rubble-colmap.zip

if [ ! -d $DATA/sparse/0 ] || [ "$(ls $DATA/images | wc -l)" -ne 1678 ]; then
    mkdir -p $DATA_ROOT
    curl -L -C - --retry 5 -o $DATA_ROOT/rubble-colmap.zip $URL
    unzip -q -o $DATA_ROOT/rubble-colmap.zip -d $DATA_ROOT -x '__MACOSX/*' '*.DS_Store'
    rm $DATA_ROOT/rubble-colmap.zip
fi
ls $DATA $DATA/sparse/0
echo "images: $(ls $DATA/images | wc -l)"
