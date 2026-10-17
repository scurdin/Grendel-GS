"""GPU time per training step, by kernel category, from `nsys stats`
cuda_gpu_kern_sum CSVs (written by profile_rubble.sbatch and
~/LiteGS/profile_rubble.sbatch).

    python compare_kernels.py <label>=<csv>:<steps> [...]

<steps> is the number of training steps in the nsys capture window; values
are ms of kernel time per step. Kernels run back to back on one stream, so
the sum is close to the GPU-busy time of a step.
"""
import collections
import csv
import re
import sys

# (category, regex on the kernel name); first match wins. Grendel's forward
# and backward renderCUDA have the same name; they're told apart by their
# signatures (the backward one takes const float* as 5th argument).
CATEGORIES = [
    ("render backward", r"^void renderCUDA<.*>\(const uint2 \*, const unsigned int \*, int, int, const float \*,|raster_backward_kernel|rasterize_to_pixels_bwd"),
    ("render forward", r"renderCUDA|raster_forward_kernel|rasterize_to_pixels_fwd"),
    ("binning + sort", r"duplicateWithKeys|duplicate_with_keys|RadixSort|identifyTileRanges|tile_range_kernel|get_allocate_size|updateTileTouched|get_n_render|checkFrustum|DeviceScan|DeviceReduce|isect_tiles|isect_offset_encode"),
    ("preprocess fwd+bwd", r"preprocessCUDA|computeCov2DCUDA|activate_(forward|backward)|create_cov2d|create_transform_matrix|jacobian_rayspace|world2ndc|sh2rgb|eigh_and_inv|inv_2x2|mvp_|pack_forward_params|unpack_gradient|frustum_culling|sparse_scatter|compact|fully_fused_projection|compute_sh_|quat_scale_to_covar|persp_proj|world_to_cam"),
    ("loss (SSIM + L1)", r"conv_depthwise2d|fusedssim|fusedl1ssim"),
    ("optimizer", r"multi_tensor_apply|adam"),
    ("communication", r"nccl"),
    ("concat / copies", r"CatArrayBatchedCopy|copy_kernel|direct_copy"),
    ("other elementwise / reductions", r"."),
]


def categorize(name):
    for cat, rx in CATEGORIES:
        if re.search(rx, name):
            return cat
    return "other"


def load(path, steps):
    out = collections.Counter()
    for r in csv.DictReader(open(path)):
        out[categorize(r["Name"])] += float(r["Total Time (ns)"]) / 1e6 / steps
    return out


def main(specs):
    runs = []
    for spec in specs:
        label, rest = spec.split("=", 1)
        path, steps = rest.rsplit(":", 1)
        runs.append((label, load(path, int(steps))))
    cats = [c for c, _ in CATEGORIES]
    print("| Category | " + " | ".join(l for l, _ in runs) + " |")
    print("|---|" + "---|" * len(runs))
    for c in cats:
        cells = []
        for _, r in runs:
            tot = sum(r.values())
            cells.append(f"{r[c]:.1f} ms ({100 * r[c] / tot:.0f}%)")
        print(f"| {c} | " + " | ".join(cells) + " |")
    print("| **total** | " + " | ".join(f"**{sum(r.values()):.1f} ms**" for _, r in runs) + " |")


if __name__ == "__main__":
    main(sys.argv[1:])
