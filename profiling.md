# Profiling Grendel against LiteGS (Rubble, 32M Gaussians, GH200)

Runs on 2026-10-06, uenv `pytorch/v2.9.1:v2`, Nsight Systems 2025.1.3 and
Nsight Compute 2025.2.1 (both in the uenv's CUDA 12.9.1, on PATH with
`--view=default`). Training runs and Grendel's timer breakdown: see
`insights.md` ("Profiling: where Grendel's time goes").

## Setup

| Job | What | Model |
|---|---|---|
| Grendel `profile_rubble.sbatch`, job 4989733 | A: 4 GPUs, bsz 16 (the EXP 7 setup), 300 steps, nsys on ranks 0 and 1 for 15 steps. B: 1 GPU, bsz 1, 500 steps, nsys for 30 steps. C: ncu (failed, see below). | 1-node EXP 7 checkpoint at 150k images (31.9M) |
| LiteGS `~/LiteGS/profile_rubble.sbatch`, job 4990050 | A: 1 GPU, 3 epochs from epoch 60, nsys for 40 views in the third. B: ncu on raster and loss kernels. | final PLY of the 32M / 60-epoch run (26.36 test PSNR) |

- Both are at steady state: densification is over, SH degree 3, position LR
  at its final value. The first epoch (LiteGS) or the first 1.4 epochs
  (Grendel) are excluded as warm-up.
- **The two 32M models are different**: each was trained by its own method.
  So per-image work (Gaussian-tile pairs) can differ, as well as kernel
  efficiency. See "Caveats".
- Outputs: `/capstor/scratch/cscs/scurdin/output/profile_grendel_rubble_4989733/`
  and `.../profile_litegs_rubble_4990050/` (`*.nsys-rep`, `*.ncu-rep`, the
  `nsys stats` CSVs, step-time logs, `gpu_mem.csv`).
- Tables below: `profiling/compare_kernels.py` on the `*_cuda_gpu_kern_sum.csv`
  files.

## Throughput

| Run | Wall time per step | Images/s | GPU time per image | Peak GPU memory |
|---|---|---|---|---|
| Grendel, 4 GPUs, bsz 16 | 1032 ms (median 1028) | 15.5 | 258 GPU-ms | 57-60 GB per GPU |
| Grendel, 1 GPU, bsz 1 | 303 ms (median 301) | 3.3 | 303 GPU-ms | 50 GB |
| LiteGS, 1 GPU, bsz 1 | 48.3 ms | 20.7 | 48 GPU-ms | 67 GB |

- **LiteGS is 6.3x faster per image on one GPU** (5.3x against Grendel's
  4-GPU GPU time per image).
- Grendel's 4-GPU rate matches the original training run (1025 ms/step after
  100k), so the profiling setup didn't change the behaviour.
- **Both are GPU-bound.** Kernel time is 97% of wall time for Grendel at 1 GPU
  (294 of 303 ms) and LiteGS (47 of 48 ms). So the gap is in the kernels, not
  in Python or launch overhead. But Grendel launches ~770 GPU operations per
  image, against ~86 for LiteGS.
- On 4 GPUs, rank 0 and rank 1 have the same kernel profile to within 1%.
  Communication (NCCL) is 16-26 ms per step (2-3%).
- Single steps take 1.0-3.5 s in a few places: the steps where nsys starts or
  stops, plus one 1.47 s outlier in A. The final step includes saving the
  model (31 s in A, 125 s in B). All of these are left out of the means above.

## GPU kernel time by category

Kernel time per step (4 GPUs: per bsz-16 step on rank 0, i.e. ~4 images per
GPU) and per image (1 GPU).

| Category | Grendel 4 GPUs, per step | Grendel 1 GPU, per image | LiteGS 1 GPU, per image | Grendel / LiteGS (1 GPU) |
|---|---|---|---|---|
| render backward | 564.8 ms (56%) | 141.2 ms (48%) | 16.5 ms (35%) | **8.6x** |
| render forward | 87.2 ms (9%) | 20.7 ms (7%) | 4.0 ms (9%) | 5.2x |
| binning + sort | 61.9 ms (6%) | 14.9 ms (5%) | 14.6 ms (31%) | 1.0x |
| preprocess fwd+bwd | 17.1 ms (2%) | 4.2 ms (1%) | 3.3 ms (7%) | 1.3x |
| loss (SSIM + L1) | 103.3 ms (10%) | 25.8 ms (9%) | 2.1 ms (5%) | **12x** |
| optimizer | 11.0 ms (1%) | 44.0 ms (15%) | 3.5 ms (7%) | **13x** |
| communication | 16.4 ms (2%) | — | — | — |
| concat / copies | 46.5 ms (5%) | 20.0 ms (7%) | 0.3 ms (1%) | 67x |
| other elementwise / reductions | 92.7 ms (9%) | 23.1 ms (8%) | 2.6 ms (6%) | 9x |
| **total** | **1000.7 ms** | **293.9 ms** | **46.9 ms** | **6.3x** |

What's behind each category:

- **Render backward (`BACKWARD::renderCUDA`).** 141 ms per image, against
  16.5 ms for LiteGS's `raster_backward_kernel`. It's Grendel's single largest
  cost, about half the GPU time in both setups. The ncu run that would show
  why failed (see "Grendel ncu"). The 3DGS-style backward adds every
  per-Gaussian gradient with global `atomicAdd`. LiteGS reduces within a warp
  first. That's the prime suspect.
- **Render forward.** 20.7 ms against 4.0 ms. The difference could be kernel
  design (LiteGS uses 8x16 tiles, Grendel 16x16) or the model (pairs per
  view). This is the clearest place to separate the two (see "Caveats").
- **Binning + sort.** The same in both (~15 ms per image), so there's nothing
  to gain against LiteGS here. Within LiteGS it's 31%, mostly
  `duplicate_with_keys_kernel` (10.8 ms).
- **Loss.** Grendel's SSIM is plain PyTorch (`utils/loss_utils.py`,
  `pixelwise_ssim_with_mask`): 5 depthwise `conv2d` calls plus elementwise
  ops, forward and backward. LiteGS calls one fused CUDA kernel each way
  (`fused_ssim`, 1.1 + 1.6 ms). Most of Grendel's "other elementwise" time is
  probably this SSIM's elementwise work too.
- **Optimizer.** PyTorch's foreach Adam over all 32M Gaussians, ~93 launches
  per step. At bsz 1 that's 44 ms per image (15%). At bsz 16 it runs once per
  16 images (11 ms per step, 1%). LiteGS updates only the visible chunks
  (`sparse_chunk_adam_kernel`, 3.5 ms). This matters only for small batches
  per optimizer step.
- **Concat.** One `CatArrayBatchedCopy` of 10.7 ms per step at 1 GPU. That's
  `GaussianModel.get_features`, which concatenates the SH DC and rest
  coefficients of all 32M Gaussians (~6 GB) every step. It runs at about HBM
  bandwidth (12 GB moved in 10.7 ms). The backward splits the gradients again.
  Several smaller copies come from `gaussian_renderer/__init__.py`, which packs
  means2D/rgb/conic for the all-to-all (those are needed only with more than
  one GPU).

## LiteGS kernels under ncu (steady state, 1 view)

| Kernel | Duration | SM throughput | DRAM throughput | Achieved / theoretical occupancy | Registers | Branch efficiency |
|---|---|---|---|---|---|---|
| `raster_forward_kernel<8,16>` | 3.9 ms | 83% | 3% | 88% / 100% | 32 | 100% |
| `raster_backward_kernel<8,16>` | 16.6 ms | 85% | 1% | 55% / 62.5% | 46 | 59% |
| `fusedl1ssim_lossCUDA` | 1.1 ms | 78% | 24% | 98% / 100% | 32 | 98% |
| `fusedl1ssim_loss_backwardCUDA` | 1.6 ms | 64% | 21% | 99% / 100% | 32 | 85% |

- **LiteGS's render kernels are compute-bound and close to the SM limit**
  (83-85% SM throughput, at most 3% DRAM). They're not wasting much, so
  they're a realistic target for Grendel.
- The backward kernel's 46 registers cap occupancy at 62.5%, and 59% branch
  efficiency shows divergence. Both are LiteGS's own headroom, smaller than
  Grendel's gap.
- The view in the first ncu pass took 27 ms in the backward kernel, against
  16.6 ms in the second. Per-view cost varies with the view.

## Grendel kernels under ncu (job 4990394, 1 GPU, bsz 1, 2 views)

- **The first attempt (job 4989733) crashed** with `dlopen:
  libtorch_cuda_linalg.so`. Torch loads that library lazily, through its
  RUNPATH, which doesn't apply under ncu's `dlopen` interception.
- **The rerun worked** after putting `torch/lib` on `LD_LIBRARY_PATH`
  (`sbatch --export=ALL,PHASES=C profile_rubble.sbatch`).
- The report is `.../profile_grendel_rubble_4990394/C_ncu.ncu-rep`, also in
  `~/profiling_reports/grendel/`. Each kernel's duration is longer under ncu
  than under nsys (cache flushes between passes).

| Kernel | Duration | SM throughput | IPC | Achieved / theoretical occupancy | Registers | L1 / L2 hit |
|---|---|---|---|---|---|---|
| render forward (`FORWARD::renderCUDA`, 16x16 tiles) | 27 ms | 90% | 3.6 | 99% / 100% | 32 | 49% / 76-85% |
| **render backward** (`BACKWARD::renderCUDA`) | **160-169 ms** | **36%** | **0.9-1.0** | 50% / 50% | **62** | **3-4% / 99%** |
| preprocess forward / backward | 1.7-2.0 / 2.0-3.3 ms | 30-52% | 1.2-2.1 | 38-53% | 41 / 62 | — |
| computeCov2D (backward) | 0.6-0.7 ms | 64-66% | 2.6 | 47-50% | 48 | — |
| *LiteGS render forward* | *3.9-6.6 ms* | *83%* | *3.3* | *85-88% / 100%* | *32* | *69-76% / 72-85%* |
| *LiteGS render backward* | *16.6-27 ms* | *85%* | *3.4* | *55% / 62.5%* | *46* | *19-20% / 95-96%* |

**The backward kernel is latency-bound, not limited by compute or memory.**
- It reaches 36% SM throughput at an IPC of 0.9-1.0, against 85% and 3.4 for
  LiteGS. DRAM traffic is below 1%.
- Each scheduler has ~8 warps resident but only 0.46 eligible per cycle. The
  top stall is a short-scoreboard (MIO) wait of 10.6 cycles per warp.
- 62 registers per thread cap occupancy at 50%.
- 37% of global-memory sectors are excess traffic from uncoalesced access.
  Only 7 of every 32 bytes loaded are used.
- The L1 hit rate is 3-4% and the L2 hit rate 99%. That's the signature of
  global atomics, which bypass L1 and resolve in L2: the per-Gaussian gradient
  `atomicAdd`s, plus the shared-memory and MIO traffic around them.
- ncu's own estimates: up to 44% from more eligible warps or occupancy, and
  up to 36% from coalescing.

**The forward kernel is efficient, yet still 5-7x slower than LiteGS's.**
- Both forward kernels run at 83-90% of SM throughput. So the time ratio
  roughly equals the ratio of work: Grendel evaluates about 5x more
  Gaussian-pixel pairs per view.
- That comes from the model (each method trained its own 32M Gaussians), the
  tile size (16x16 against 8x16) or LiteGS's tighter per-Gaussian bounds. It's
  not inefficiency in the kernel.
- **So the 8.6x backward gap is about 5x more work times about 1.7-2.5x lower
  efficiency.** Porting a faster backward kernel addresses only the second
  factor. Reducing the work (per-view pairs) addresses the first, and helps
  forward, binning and backward together.

## Optimization candidates for Grendel

Ranked by expected saving. Percentages are of the 1-GPU image (294 ms of
kernels) and of the 4-GPU step (1001 ms).

0. **First, split work from efficiency.** The ncu results show Grendel's
   renderer does ~5x more Gaussian-pixel work per view (see "Grendel kernels
   under ncu"). Render Grendel's 32M model with LiteGS's kernels (its shards
   merged into one PLY, loaded through `LITEGS_INIT_PLY`) and count the pairs
   per view in both.
   - If LiteGS gets much slower on Grendel's model, the model is the cause.
     Densification or bounds, not kernels, would then be the lever.
   - If it stays fast, LiteGS's tighter tiles and bounds are, and they can be
     ported.
1. **Render backward, up to -125 ms per image (42%) / ~-490 ms per step (49%)
   at LiteGS's speed.**
   - Roughly 5x of the 8.6x gap is work (item 0) and about 2x is efficiency.
   - The kernel is latency-bound: 36% SM throughput, 50% occupancy from 62
     registers, atomics resolving in L2, 37% uncoalesced loads.
   - Options: port LiteGS's warp-reduced backward or taming-3dgs's
     splat-parallel backward into `diff-gaussian-rasterization`.
2. **Fused SSIM, ~-24 ms per image (8%) / ~-95 ms per step (10%).**
   - Replace `pixelwise_ssim_with_mask` with `fused_ssim` (already in
     `~/LiteGS/litegs/submodules/fused_ssim`).
   - Catch: Grendel needs the per-pixel SSIM map to mask each GPU's pixel slice.
     So it needs a fused kernel that returns the map, rather than one that
     returns only the mean.
   - Also removes part of "other elementwise".
3. **Drop the per-step `get_features` concat, ~-11 ms per image (4%), plus
   its backward copies.**
   - Store DC and rest coefficients in one tensor and slice it, or pass the
     two to the rasterizer separately.
   - Small and self-contained.
4. **Render forward, up to -17 ms per image (6%) / ~-70 ms per step (7%).**
   Same kernel family as item 1; likely comes with the same port.
5. **Sparse Adam: -40 ms per image at bsz 1, but only ~1% at bsz 16.** Only
   worth doing if smaller per-step batches are a goal.
6. **Not worth it now:** binning and sort (same as LiteGS), preprocess (1-2%),
   communication (2-3% on 1 node).

If items 1-3 reach LiteGS's speed, Grendel's 1-GPU image drops from ~294 ms
to ~130 ms of kernels. The rest is the optimizer at bsz 1, the remaining
elementwise and copy work, binning and the forward render.

## Caveats

- **Different models.** Each method's 32M model has its own sizes and
  opacities, so the number of Gaussian-tile pairs per view can differ a lot.
  That can't be told apart from kernel efficiency in these numbers. To
  separate them:
  - log the pair count per view in both runs (`num_rendered` in Grendel; the
    binning allocation size in LiteGS);
  - or render Grendel's model with LiteGS's kernels.
- **LiteGS starts with an empty Adam state** (it saved no checkpoint). The
  first epoch is warm-up and isn't counted, and epochs 60 and 61 took the
  same time (78.9 s against 80.1 s).
- **Short capture windows** (15, 30 and 40 steps) on random views. Per-view
  cost varies (Grendel's 1-GPU steps range 250-360 ms), so the kernel shares
  are good to a few percent.
- On 4 GPUs, "per step" kernel time is per GPU for its ~4 images, including
  the pixel-slice overlap Grendel renders for load balancing.

## How to look at the reports

The `.nsys-rep` and `.ncu-rep` files open in NVIDIA's desktop GUIs, free from
developer.nvidia.com:
- Nsight Systems 2025.1 or newer: timeline per rank, NVTX `iteration[...]`
  ranges, kernels and NCCL;
- Nsight Compute 2025.2 or newer: per-kernel roofline, occupancy, memory
  charts, source hotspots.

Copy them to a laptop:

```
scp 'daint:/capstor/scratch/cscs/scurdin/output/profile_grendel_rubble_4989733/*.nsys-rep' .
scp 'daint:/capstor/scratch/cscs/scurdin/output/profile_litegs_rubble_4990050/*.nsys-rep' .
scp 'daint:/capstor/scratch/cscs/scurdin/output/profile_litegs_rubble_4990050/B_ncu.ncu-rep' .
```

The nsys reports are 1-3 MB each; the LiteGS ncu report is 21 MB. Good
things to open:
- `B_ws1.nsys-rep` next to LiteGS `A.nsys-rep`: one image each, on one GPU;
- `A_ws4_rk0.nsys-rep`: the multi-GPU step, with the all-to-all and the
  gradient adds between renders.
