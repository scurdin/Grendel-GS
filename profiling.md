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

## Model swap: each renderer on each model (job 5031096)

Setup: `profile_model_swap.sbatch`, summary by
`profiling/summarize_model_swap.py`, output in
`.../output/model_swap_5031096/summary.md`. One GPU, bsz 1, model frozen (no
optimizer step, so ~44 ms less for Grendel and ~3.5 ms less for LiteGS than in
the runs above). Grendel's model is the 31.9M one at 150.5k images, LiteGS's
the 32M final model.

| Renderer | Model | ms per view | Gaussian-tile pairs per view | Test PSNR |
|---|---|---|---|---|
| Grendel | Grendel's | 255 | 113M (16x16 tiles) | 26.63 |
| Grendel | LiteGS's | 549 | 393M | 11.18 (wrong colours, see below) |
| LiteGS | LiteGS's | 46.4 | 94M (8x16 tiles) | 26.36 |
| LiteGS | Grendel's | 28.2 | 34M | 25.08 |

Kernel time per view (ms, nsys):

| Category | Grendel on its model | Grendel on LiteGS's | LiteGS on its model | LiteGS on Grendel's |
|---|---|---|---|---|
| render backward | 140.0 | 332.1 | 17.6 | 7.0 |
| render forward | 21.8 | 56.8 | 4.3 | 1.8 |
| binning + sort | 14.6 | 51.0 | 15.6 | 3.9 |
| preprocess | 4.2 | 4.5 | 3.5 | 2.3 |
| loss (SSIM + L1) | 26.0 | 26.1 | 2.1 | 2.1 |
| concat / copies | 19.9 | 19.9 | 0.3 | 0.3 |
| other elementwise | 23.2 | 22.8 | 2.6 | 2.3 |
| **total** | **249.7** | **513.2** | **46.1** | **19.7** |

**The model isn't the cause. The renderer is.**
- **Grendel's model is the cheaper one, in both renderers.**
  - It has 0.28x (Grendel renderer) and 0.35x (LiteGS renderer) the pairs of
    LiteGS's model per view, median over the same views.
  - LiteGS renders it in 28 ms against 46 ms for its own model.
  - Reason: LiteGS's Gaussians are larger and more transparent. Median longest
    axis is 3.2x Grendel's (log-scale -4.52 against -5.68), median opacity
    0.10 against 0.42.
- **On the same model, Grendel's renderer makes 6.9-8.4x more work.**
  Measured as pairs x tile area, i.e. the pixels each Gaussian is tested
  against: 6.9x on Grendel's model, 8.4x on LiteGS's. That's the "~5x more
  work" seen in the ncu run.
  - Grendel assigns each Gaussian a square of 3 sigma around its centre,
    whatever its opacity.
  - LiteGS computes each Gaussian's extent from its opacity (where alpha
    falls below 1/255) and uses 8x16 tiles. Faint Gaussians get small or no
    footprints.
- **Per unit of work, Grendel's kernels are 1.7-3x slower.** On Grendel's
  model, Grendel against LiteGS:

  | | Time ratio | Per unit of work (÷ 6.9) |
  |---|---|---|
  | render backward | 20x | ~2.9x |
  | render forward | 12x | ~1.75x |
  | binning | 3.7x | below 1 |

- **About 70 ms per view is fixed overhead.** SSIM (26 ms), concat (20 ms)
  and other elementwise work (23 ms) don't depend on the model: they're the
  same on both models in Grendel, and add up to 28% of Grendel-on-Grendel.

**PSNR checks:**
- **Grendel on its own model: 26.63.** Its own training eval at 150k was
  26.34, and this model trained 500 images further.
- **LiteGS on its own model: 26.36.** Matches.
- **Grendel on LiteGS's model: 11.18, wrong colours.** LiteGS doesn't clamp
  each Gaussian's colour at 0 (it clamps only the final image). Its model
  uses that: 11% of its Gaussians have a negative base colour (4.3% below -0.1,
  down to -0.44), mostly faint ones that darken the image. Grendel (stock
  3DGS) clamps them to 0. Only 2.2% of Grendel's Gaussians are negative, and
  only slightly.
- **LiteGS on Grendel's model: 25.08**, 1.55 dB below Grendel's own render.
  Unclamped colours (Grendel's slightly negative Gaussians render darker) and
  LiteGS's tighter bounds dropping faint tails are possible reasons; not
  separated.
- **The timings and pair counts are valid even where colours are wrong.**
  Coverage, sorting and early termination depend on positions, shapes and
  opacities, not colour.

## Why Grendel's backward is 6x its forward, and LiteGS's 4x

From the raw ncu counters (`ncu --import ... --page raw`) of both reports.
Each code is on its own model, two views each.

| | Grendel forward | Grendel backward | LiteGS forward | LiteGS backward |
|---|---|---|---|---|
| Duration | 27 ms | 160-169 ms | 3.9-6.6 ms | 16.5-27 ms |
| Warp instructions executed | 19.6-19.8 G | 28.1-33.9 G | 2.6-4.4 G | 11.4-18.6 G |
| IPC | 3.6 | 0.9-1.0 | 3.3 | 3.4 |
| Atomic (RED) instructions | — | 525-557 M | — | 300-485 M |
| L1 sectors per atomic instruction | — | **~18** | — | **1** |
| Top stalls (cycles per instruction) | not_selected 6, barrier 3 | **short_scoreboard 11-13, mio_throttle 7-10** | not_selected 5 | not_selected 3.5 |

**LiteGS's 4x is reasonable.**
- Its backward executes 4.2-4.4x the forward's instructions and runs at the
  same IPC (3.4 against 3.3) and SM throughput (85% against 83%). So the time
  ratio is just the arithmetic of the gradient: re-evaluating each
  Gaussian's weight, undoing transmittance, 9 gradient terms per
  Gaussian-pixel pair, and warp reductions of them.
- Nothing stalls. The kernel issues an instruction almost every cycle a
  warp is ready.
- Lowering the ratio further would take an algorithmic change, such as
  per-Gaussian accumulation (taming-3dgs below), not tuning.

**Grendel's 6x is a stall, not work.**
- Its backward executes only 1.4-1.7x the forward's instructions, but at
  IPC 0.9-1.0 instead of 3.6.
- The cause is the gradient atomics. `BACKWARD::renderCUDA`
  (`backward.cu`, ~lines 556-588) issues 9 `atomicAdd`s per Gaussian-pixel
  pair (3 colour, 2 mean2D, 3 conic, 1 opacity) from every lane.
- All 32 lanes of a warp process the same Gaussian at the same time, so each
  atomic instruction is 32 updates to one address. They serialize in L2:
  ~10 G sector updates per view, against 0.3-0.5 G for LiteGS.
- The atomics queue in the memory pipe (`mio_throttle`), and dependent
  instructions wait for them (`short_scoreboard`). 62 registers per thread
  (50% occupancy) leave few other warps to hide this.
- LiteGS sums each gradient across the warp with shuffles first
  (`warp_reduce_sum`, `raster.cu` ~lines 796-850), and lane 0 issues one
  atomic per value. It also skips a Gaussian for the whole warp when no lane
  uses it (`__any_sync`), and packs two pixels per thread in `half2`.
- **Estimate:** with warp reduction, the instructions grow by the shuffles
  (~5-6 G) to ~35-40 G. At forward-like IPC that's ~50-60 ms under ncu
  instead of ~165, i.e. backward about 2x the forward rather than 6x. In nsys
  terms, ~45-50 ms per view instead of 140.

### Ways to close the gap, cheapest first

1. **Measure Grendel's existing gsplat backend (`--backend gsplat`).** It's
   already built and selectable. Its backward
   (`submodules/gsplat/gsplat/cuda/csrc/rasterize_to_pixels_bwd.cu`)
   already does what LiteGS does:
   - `warpSum` over the warp, then `atomicAdd` from lane 0 only;
   - `warp.any(valid)` to skip a Gaussian no lane uses.

   It still uses 3-sigma radii and 16x16 tiles, so pair counts stay the same.
   A frozen run on Grendel's model (like G_on_G, plus `--backend gsplat`)
   isolates the effect of warp reduction alone.
   - Check first that the gsplat path supports `--log_render_work` and the
     PSNR eval. Its `stats_collector` has a "TODO: fix".
2. **Port warp reduction into `diff-gaussian-rasterization`'s backward.**
   - A local change in one kernel. The early `continue`s (past the last
     contributor, `alpha < 1/255`) must become zero contributions so that
     every lane reaches the reduction.
   - Then `cg::reduce` the 9 values over the warp, and lane 0 does the
     atomics. Skip the reduction when no lane is valid.
   - Keeps Grendel's own pipeline and pixel-slice logic unchanged.
3. **Cut register pressure** (62 → ≤48 for 62.5%+ occupancy), e.g. with
   `__launch_bounds__(256, 3)`. Second-order once atomics are gone; check
   with ncu for spills.
4. **Per-Gaussian (splat-parallel) backward, as in taming-3dgs**
   (`~/taming-3dgs/submodules/diff-gaussian-rasterization`, kernel
   `PerGaussianRenderCUDA`).
   - Each thread owns a Gaussian, walks the tile's pixels and accumulates in
     registers. That's one set of atomics per Gaussian per 32-Gaussian
     bucket.
   - Needs the forward to save per-bucket transmittance and colour state:
     more memory, and interaction with Grendel's pixel slices.
   - Larger port; worth it only if 1-2 fall short.
5. **Tighter bounds (Speedy-Splat, item 1 below)** don't change the
   backward/forward ratio. They shrink both by ~7x and multiply with 1-4.

## Grendel's gsplat backend: warp-reduced backward (job 5057407)

Setup: `profile_gsplat_backend.sbatch`, same as Grendel-on-Grendel in the
model swap (Grendel's 31.9M model, 1 GPU, bsz 1, frozen), with the default
backend rerun in the same job. Output: `.../output/gsplat_backend_5057407/`.

| | Default backend | `--backend gsplat` | Ratio |
|---|---|---|---|
| ms per view (wall) | 255.1 | **146.3** | **1.74x faster** |
| render backward (ms, nsys) | 139.3 | **34.1** | **4.1x** |
| render forward | 21.6 | 19.1 | 1.13x |
| binning + sort | 14.6 | 11.3 | 1.29x |
| preprocess | 4.2 | 4.9 | — |
| loss (SSIM + L1) | 25.8 | 25.9 | — |
| concat / copies | 19.9 | 16.3 | — |
| other elementwise | 23.2 | 29.3 | — |
| **kernel total** | **248.6** | **140.9** | 1.76x |
| backward / forward | 6.4x | **1.8x** | |
| pairs per view | 113M | 115M | +2% |
| test PSNR (frozen model) | 26.63 | 26.31 | -0.31 dB |

**The per-lane atomics explain the slow backward.**
- Same bounds, same tiles, same pairs (+2%). Summing over the warp before
  the atomics makes the backward 4.1x faster, and the backward/forward ratio
  drops from 6.4x to 1.8x.
- That's even below LiteGS's ~4x, and it fits the ~2x estimated from the ncu
  counters.
- **Per unit of work, gsplat's backward now matches LiteGS's.** LiteGS
  renders this model's backward in 7.0 ms with 6.9x fewer pixel tests. At
  that work, gsplat's 34.1 ms would be ~4.9 ms.
- So what's left between Grendel and LiteGS is the bounds (work) and the
  fixed overhead, not backward efficiency.

**The fixed overhead is now half the time.** Loss, concat and other
elementwise work total 71.5 ms of 141 (51%), and none of it depends on the
renderer.
- Rough budget with the remaining known fixes:
  - tighter bounds cut backward + forward + binning (64.5 ms) by ~7x, ~-55 ms;
  - fused SSIM and removing the concat save ~-65 ms.
- That gives ~20 ms per view, about LiteGS on the same model (19.7 ms).
- **This makes it concrete that kernel-level work on Grendel would only
  re-implement gsplat, Speedy-Splat and fused-ssim.** It supports putting
  the contribution in the distributed part.

**PSNR -0.31 dB on the same frozen model.**
- The model was trained with the default backend. gsplat differs in small
  ways: alpha cap 0.999 against 0.99, near plane 0.01 against 0.2, slightly
  different radii (+2% pairs).
- A model trained with gsplat would adapt to those. Not yet checked:
  training quality with `--backend gsplat` from scratch, and its multi-GPU
  path (`gsplat_all_to_all_communication_final`).

**ncu:** the first attempt profiled only forward kernels. The evaluation at
step 1 (40 forward-only renders) filled the skip/count window. Fixed (no
evaluation in the ncu run); rerun with
`sbatch --export=ALL,PHASES=ncu profile_gsplat_backend.sbatch`.
- The forward numbers it did get (eval views): 40 registers, 75% warps
  active, 14-20 G instructions, 20-29 ms, no atomics. That's comparable to
  the default forward (32 registers, 99% warps active, 19.6 G, 27 ms).

## gsplat backend on 4 GPUs (job 5059199)

Setup: `test_gsplat_multigpu.sbatch`, 1 node.

**Truck (bsz 4, 30k, from scratch): gsplat trains correctly, 1.14x faster.**

| | Default | gsplat |
|---|---|---|
| Test PSNR (30k) | 25.43 | 25.38 |
| Train PSNR | 26.54 | 26.45 |
| Gaussians | 2,501,144 | 2,476,364 |
| Training time | 177.2 s | 155.6 s |
| Backward per step (after 15k) | 11.7 ms | 9.7 ms |

- Quality and count agree within run-to-run noise (the default's Sept. run
  gave 25.40). So gsplat's densification-gradient scaling matches.
- Truck is too small to show the kernel gains. During densification,
  gsplat's preprocess is slower (10.0 against 1.4 ms per step).

**Rubble (bsz 16, from the 150k checkpoint, 32M, 300 steps): only 1.12x.**

| Per step, rank 0 (timers) | Default (1-node EXP 7, after 100k) | gsplat |
|---|---|---|
| backward | 737.9 ms | 622.0 ms (1.19x) |
| forward render | 161.4 | 122.2 (1.32x) |
| loss | 74.1 | 70.6 |
| all-to-all | 35.4 | 36.2 |
| preprocess | 10.8 | 23.8 (2.2x slower) |
| load cameras | 9.8 | 14.8 |
| optimizer | 12.5 | 12.3 |
| **wall per step** | **1032 ms** (job 4989733) | **921 ms** (17.4 images/s) |
| Imbalance, render forward (max/mean) | 1.05 (p90 1.10) | 1.09 (p90 1.17) |
| Imbalance, backward | 1.01 | 1.02 |

- **The 1-GPU gain doesn't carry over.** On 1 GPU, gsplat's render backward
  was 4.1x faster (139 → 34 ms per image).
  - Each GPU here renders ~4 image-equivalents per step. If the render
    backward is ~4 x 139 ≈ 556 ms of the default's 738, gsplat should
    reach ~320 ms. It takes 622.
  - So ~300 ms per step in gsplat's multi-GPU backward isn't the
    rasterizer.
- **Load balancing isn't the cause.** The gsplat path reports fixed times
  to the balancer, but on 4 GPUs Rubble stays balanced: 1.09 against 1.05.
  That may change at 16 GPUs.
- **Suspect: the batched preprocess on dense (camera x Gaussian) tensors.**
  At WORLD_SIZE > 1, gsplat projects and evaluates SH for all 16 cameras on
  all ~8M local Gaussians at once (`fully_fused_projection`, unpacked;
  `spherical_harmonics` on `shs.expand(B, ...)`).
  - Its backward produces dense gradients, e.g. SH coefficients of
    16 x 8M x 48 floats ≈ 25 GB, and then sums them over the cameras.
  - The default backend's preprocess backward per camera writes into the
    shared gradients directly.
  - The forward preprocess being 2.2x slower points the same way.
  - The mask isn't it: masked tiles exit early in both gsplat raster
    kernels.
- **nsys (job 5070645, `PHASES=A,BACKEND=gsplat`): the dense-preprocess
  suspicion was wrong. The cause is the all-to-all's per-camera indexing.**
  - Render backward is 4.2x faster here too: 565 → 135 ms per step.
  - 320 `add` + 400 `fill` kernels per step take 328 ms (37%). Peak memory
    is 93-96 GB, against 57-60 GB for the default backend.
  - Source: `gsplat_all_to_all_communication_final` (~line 763) indexes
    `batched_tensors[k][send_ids]` for every destination rank and camera.
    Each slice of a dense (B, N, c) tensor gets a full-size zero gradient,
    which autograd then adds: 4 x 16 x 5 tensors = 320.
  - Fix: one flat gather per tensor (global index k·N + id). Expected
    ~600 ms per step (~1.7x over the default backend). Summary in
    `~/thesis/profile.md`.

## Optimization candidates for Grendel

Ranked by expected saving, after the model swap. Numbers are for Grendel
on its own model, 1 GPU, bsz 1 (250 ms of kernels per view, frozen).

1. **Tighter Gaussian-tile bounds: the biggest lever (~-150 ms of 250).**
   - Grendel tests each Gaussian against ~7x the pixels LiteGS does, on the
     same model. That inflates binning, forward and backward together.
   - The change: compute each Gaussian's extent from its opacity (the radius
     where alpha drops below 1/255, as LiteGS does) instead of 3 sigma. Then
     intersect tiles with that ellipse rather than with its bounding square.
   - Optionally smaller tiles (LiteGS: 8x16).
   - Where: preprocess (radius) and `duplicateWithKeys` in
     `diff-gaussian-rasterization`. Contained, and the image stays the same:
     the dropped tests are ones the kernel already skips with
     `alpha < 1/255`.
   - Estimate at the current per-pair costs, with 7x fewer pairs: backward
     140 → ~20 ms, forward 22 → ~3, binning 15 → ~2.
2. **Fixed overhead, ~-65 ms of 250.**
   - Fused SSIM: 26 → ~2 ms. Needs a variant that returns the per-pixel map
     for Grendel's pixel-slice mask.
   - Drop the per-step `get_features` concatenation of all SH coefficients
     and its backward copies: ~20 ms of copies.
   - Most of the remaining 23 ms of elementwise work belongs to the PyTorch
     SSIM.
3. **Backward kernel efficiency: ~2.9x per unit of work behind LiteGS.**
   - Latency-bound: 36% SM throughput, 50% occupancy from 62 registers,
     atomics resolving in L2, 37% uncoalesced loads.
   - Port LiteGS's warp-reduced backward or taming-3dgs's splat-parallel
     one.
   - Do this after item 1: at 7x fewer pairs, backward is ~20 ms, so the
     port saves ~13 ms instead of ~95.
4. **Sparse Adam: -40 ms per image at bsz 1, ~1% at bsz 16.** Only worth it
   for small batches per step.
5. **Not worth it now:** preprocess (2%), communication (2-3% on 1 node).

If items 1 and 2 reach the estimates, Grendel's frozen view drops from
~250 ms to ~35-40 ms, close to LiteGS on the same model (28 ms). The rest is
mostly the backward kernel's efficiency (item 3).

## Caveats

- **Different models:** resolved by the model swap. Grendel's model is the
  cheaper one; the extra work comes from Grendel's renderer.
- **Colour clamping differs.** Stock 3DGS clamps each Gaussian's colour at
  0; LiteGS doesn't. So a model doesn't render the same in the other code.
  This doesn't affect work or timing, but tighter bounds (item 1) must keep
  Grendel's clamp, or the trained models change.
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

## Fast backend (`--backend fast`, branch `fast`)

A rewrite of the multi-GPU render path on gsplat's rasterizer
(`gaussian_renderer/fast.py`, kernels in `submodules/grendel-fast`).
Per step and GPU:
- packed projection (visible camera-Gaussian pairs only), SH evaluated per
  pair from `features_dc`/`features_rest` in place (no concat);
- exact opacity-aware tile lists (ellipse at alpha = 1/255, AccuTile-style
  per-row x-ranges); the image equals rendering all tiles bit for bit
  (`profiling/test_fast_kernels.py`). 3-sigma radii cut high-opacity
  Gaussians short of that ellipse (3.33 sigma at opacity 1), so gsplat's own
  3-sigma image differs by up to 3e-3;
- image split from this step's per-row tile counts (`--balance pairs`) or
  equal rows (`--balance uniform`);
- one gather + one `all_to_all_single` for the pairs, band rendering, fused
  SSIM on the bands, fused Adam.

### Rubble, 31.9M, steady state (EXP 7 1-node checkpoint at 150k images)

| | ms per step | images/s | Peak memory per GPU | Job |
|---|---|---|---|---|
| 1 GPU, bsz 1 | 76.4 | 13.1 | 37 GB | 5077972 |
| 1 GPU, bsz 1, `--sparse_adam` | 56.9 | 17.6 | — | 5078374 |
| 1 GPU, bsz 16 | 702 | 22.8 | 63 GB | 5078101 |
| 4 GPUs, bsz 16 | 191.6-193.6 | 83 | ~20 GB | 5077972, 5078101 |
| 8 GPUs, bsz 16, uniform | 124.8 | 128 | — | 5078102 |
| 16 GPUs, bsz 16, uniform | 76.0 | 211 | 13-14 GB | 5078103 |
| *default, 1 GPU, bsz 1* | *303* | *3.3* | *50 GB* | *4989733* |
| *default, 4 GPUs, bsz 16* | *1032* | *15.5* | *57-60 GB* | *4989733* |
| *default, 16 GPUs, bsz 16* | *332 (timer-sampled)* | *48* | *18 GB* | *4950519* |
| *LiteGS, 1 GPU, bsz 1* | *48.3* | *20.7* | *67 GB* | *4990050* |

- Speedup at bsz 16 over 1 GPU: 3.6x on 4 GPUs, 5.6x on 8, 9.2x on 16.
- 1 GPU, bsz 1: 1.6x LiteGS. Fused Adam over all 32M Gaussians is 22 of
  72 ms of kernel time; LiteGS updates only visible chunks (3.5 ms). With
  `--sparse_adam` (rows with a tile this step; others keep parameters and
  moments, as in LiteGS and taming-3dgs): 56.9 ms, 1.18x LiteGS, test PSNR
  26.47 against 26.42 after the same 500 steps. Off by default: it changes
  the optimizer.
- Restarting from the bsz-16 checkpoint at bsz 1 needs `--fresh_optimizer`:
  its Adam moments (betas 0.9^16 / 0.999^16, batch-averaged gradients) made
  bsz-1 steps too large (26.4 → 24.0 dB in 500 steps, job 5078337). All
  bsz-1 numbers here start with empty Adam state, as the default backend's.
- 4 GPUs: 48 GPU-ms per image, as LiteGS on one GPU. ~20M Gaussian-tile pairs
  per image against 113M with 3-sigma bounds.
- Kernel time per step on rank 0 at 4 GPUs (179 ms): raster backward 71,
  raster forward 22, NCCL 12, SH backward 7, projection 5.5, sort 5, SSIM 8.
  Per image the raster kernels are ~2.5x LiteGS's on the same model (18 + 5.5
  against 7 + 1.8 ms): 16x16 tiles and pixels outside the ellipse within a
  covered tile.
- 8x8 raster tiles (`--raster_tile 8`): raster 11 ms faster, sort and emit of
  2x the pairs 15 ms slower; net +4% per step. Kept 16x16.
- `x[idx]` gathers cost 15 ms per step in their backward (sort-based
  `index_put`); `index_select` (backward `index_add`) removes it: 212 → 192 ms.
- Test PSNR of the frozen model rendered by the fast path: 26.42 (default
  renderer 26.63, gsplat path 26.31). Trained with the default renderer.

### Fast backend under ncu (job 5090608, 1 GPU, bsz 1, 2 training steps)

Setup: `profile_fast_ncu.sbatch`, `--set full`, steps 6-7 after loading the
checkpoint (fresh Adam). Report: `~/profiling_reports/grendel-fast/1gpu_bsz1_ncu_5090608.ncu-rep`,
table in `.../output/fast_ncu_5090608/summary.md`. Durations are longer than
under nsys (cache flushes between passes).

| Kernel | ms | Warp instr. (G) | IPC | SM % | Regs | L1 sectors / atomic | Top stall |
|---|---|---|---|---|---|---|---|
| raster backward | 23.7-26.5 | 15.9-17.0 | 3.3 | 85-88 | 48 | **1.0** | not_selected |
| raster forward | 6.9-8.0 | 4.7-5.2 | 3.3-3.4 | 80-84 | 40 | — | not_selected |
| SH backward | 1.7-2.5 | 0.04-0.09 | 0.13-0.18 | 11-12 | 40 | 23-31 | lg_throttle |
| SH forward | 0.3-0.6 | 0.03-0.05 | 0.5 | 11-12 | 40 | — | long_scoreboard |
| tile emit | 1.3-1.4 | 0.11-0.17 | 1.2-1.3 | 11-15 | 39 | — | long_scoreboard |
| projection fwd (2 per step) | 0.8-1.0 each | 0.43-0.47 | 2.7-3.0 | 67-74 | 40 | — | long_scoreboard |
| projection bwd | 0.6-1.0 | 0.09-0.17 | 0.9 | 59-64 | 80 | 26-27 | short_scoreboard |
| fused SSIM fwd / bwd | 1.1 / 1.6 | 0.6 / 0.7 | 3.0 / 2.3 | 74 / 60 | 32 | — | not_selected / mio_throttle |
| *default raster backward* | *160-169* | *28-34* | *0.9-1.0* | *36* | *62* | *~18* | *short_scoreboard* |
| *LiteGS raster backward* | *16.6-27* | *11-19* | *3.4* | *85* | *46* | *1* | *not_selected* |

- **The raster backward now behaves like LiteGS's.** IPC 3.3 against 0.9-1.0,
  one L1 sector per atomic against ~18, no memory stall in the top two. The
  atomic instruction count is about the same as the default's (533-561 M
  against 525-557 M): each now carries one value from lane 0, not 32.
- 48 registers cap theoretical occupancy at 62.5%, as LiteGS's 46.
- Backward / forward is 3.3x under ncu and nsys (18 / 5.4 ms), against 1.8x
  for gsplat with 3-sigma bounds (forward 19.1 → 5.4 ms, backward 34.1 → 18).
  The removed pairs cover no pixel above alpha 1/255. The forward still
  evaluated alpha for them per pixel; the backward already skipped them per
  warp (`warp.any(valid)`), so tight bounds cut the forward more. LiteGS: ~4x.
- **The only atomic-bound kernel left is the SH backward** (IPC 0.13-0.18,
  `lg_throttle`, 23-31 sectors per atomic). One thread per pair adds 48
  coefficients at a stride of 48 floats across lanes, so every lane hits its
  own sector: uncoalesced, not contended. 1.8 ms per image under nsys (3%).
  A thread per (pair, coefficient) would coalesce it.
- The packed projection reads all 32M Gaussians twice per step (count pass
  and fill pass, 1.27 GB each, ~78% of memory throughput): ~1 ms per pass.

### Image split: pairs against uniform

| GPUs | pairs, mean / median ms | uniform | render imbalance pairs / uniform |
|---|---|---|---|
| 4 | 193.6 / 193.8 | 198.1 / 197.8 | 1.04 / 1.12 |
| 8 | 136.6 / 123.9 | 124.8 / 125.4 | — |
| 16 | 87.9 / 77.0 | 76.0 / 76.3 | 1.11 / 1.32 |

- The pair split balances the render (backward 38.1 → 33.8 ms at 16 GPUs),
  but loses it elsewhere: at 8 and 16 GPUs with bsz 16, the uniform split
  hands each GPU whole images, while the pair split cuts images.
- Slow pair-split steps were host stalls, not compute (nsys, job 5078267,
  8 GPUs): the GPU ran its usual 100-118 ms of kernels, then idled while one
  `cudaMemcpyAsync` of a whole 47 MB ground-truth image took 140-170 ms
  (0.3 GB/s instead of ~390 GB/s). It hit only runs that also copied row
  ranges of the same pageable CPU images (cut images); the uniform split
  copies whole images only and never stalled. The allocator was not involved
  (no retries or frees). Fix: always copy whole images (0.1 ms each) and cut
  the band on the GPU (`loss_distribution.py`). The default backend's loader
  cuts images too and may have paid the same penalty (not measured).
- After the fix, 16 GPUs, first 600 views (job 5078297 against 5078169):

  | | mean / median ms | render imbalance | backward | all-to-all | load cameras |
  |---|---|---|---|---|---|
  | uniform | 74.1 / 74.2 | 1.30 | 39.0 | 12.3 | 3.1 |
  | pairs | **70.4 / 70.4** | **1.11** | **34.6** | 11.4 | 3.6 |

  5% faster with uniform as the strongest case for it (one whole image per
  GPU). Snapping to image borders (`--balance_snap 0.1`) changed nothing
  measurable before the fix and is off by default.
- Jobs 5078020-22 started from the PLY instead of the checkpoint: empty Adam
  state moved the model by about one LR per step and cut pairs 3x within
  200 steps. Discarded; splitting and merging checkpoints now keeps Adam's
  moments (`utils/general_utils.py`).

### Full training on Rubble (EXP 7 arguments, 1 node, 200k images)

| | Test PSNR | Gaussians | Training time | Job |
|---|---|---|---|---|
| default backend | 27.50 | 31,890,301 | 3h57m | 4950985 |
| fast, threshold rule | 27.56 | 32,276,311 | 44.8 min | 5078032 |
| fast, `--budget 32e6`, taming schedule | 27.21 | 32,000,000 | 45.0 min | 5078033 |
| fast, `--budget 32e6`, linear schedule | **27.74** | **32,000,000** | 42.2 min | 5078276 |
| *default backend, 4 nodes* | *27.71* | *31,985,136* | *76 min* | *4950519* |

- 5.3x faster than the default backend on the same node; faster than the
  default on 4 nodes.
- Taming's front-loaded schedule (Eq. 2) with the plain gradient score
  over-densifies early: 1.4x the threshold run's count at 7k images and
  1 dB lower PSNR, 0.35 dB lower at the end. Linear is now the default.
- Expect ±0.2-0.3 dB between runs on this 21-view test set (insights.md).

### Count limit on one node (job 5097667, `limit_fast.sbatch`)

Rubble, 4 GPUs (95.6 GiB each), bsz 16, sweep flags, `--budget 300e6`
(+10M per epoch). Grendel's guard stops densification once the peak reserved
memory on a GPU passes 90%. Table: `profiling/analyze_limit.py`.

| N | peak reserved (max rank) | median step | images/s |
|---|---|---|---|
| 8M (ep 1) | 11 GB | 137 ms | 87 |
| 49M (ep 5) | 28 GB | 156 ms | 55* |
| 99M (ep 10) | 53 GB | 280 ms | 28* |
| 156M (ep 16, guard) | 86 GB | 435 ms | 20* |
| 156M (ep 30, steady) | 82 GB | 365 ms | 44 |

\* includes densification at that count (mean step about 2x the median).

- Limit: **156.3M** at 0.9. Training, evaluation and saving then ran 14
  more epochs; no allocator retries, peak allocated 77 GB.
- Memory: about 0.49 GB per 1M Gaussians (peak reserved per GPU, total
  count); the healthy 32M run gives 0.42 (7.3 GB + 0.42 GB/M).
- Host: `free` counts HBM on GH200 (850 GiB per node). Used memory peaked at
  819 GB during the final evaluation and save, against ~500 GB while
  training. Little headroom for a larger save on one node.
- Quality is **invalid**: test PSNR 13.1 / 12.8 / 12.1 at epochs 10 / 20 / 30.
  Training loss rises from 0.18 to 0.23 over epochs 1-3, at 8-28M, where the
  32M run (+1M per epoch) falls from 0.17 to 0.15. Growth of +0.58M per step
  (+42% at the first step against +4% in the 32M run) outruns the
  optimization. The model also has ~3x the intersections per Gaussian of the
  32M run, so the memory and step times above are upper bounds.
- Open: a 156M sweep point grows at +5M per epoch, between the two rates.

### Ablation: what each part buys (jobs 5098517, 5112905; `ablate_fast.sbatch`)

Rubble, 31.9M (EXP 7 1-node checkpoint), 4 GPUs, bsz 16, first 600 views,
200 steps per run, mean ms per step without timer-sampled steps and the first
40. Each part can be switched back to its baseline with a flag
(`gaussian_renderer/fast.py`): `--fast_raster_bwd lane` (gsplat's backward
with per-lane atomics instead of the warp sum, as 3DGS; gradients equal
gsplat's to float rounding, `test_fast_kernels.py`), `--fast_bounds 3sigma`
(gsplat's square tiles, keys identical to `isect_tiles`), `--fast_ssim torch`,
`--fast_adam foreach`, `--balance uniform`.

Cumulative, from the default backend:

| Run | Adds | ms/step | Step | Total | backward | fwd render | loss | all-to-all | pairs sent / isects per step |
|---|---|---|---|---|---|---|---|---|---|
| default | | 1072 | | 1.00x | 748 | 151 | 71 | 29 | — |
| F0 | packed pairs, one gather + all-to-all (rest at baseline) | 862 | 1.24x | 1.24x | 625 | 121 | 72 | 11.4 | 54.9M / 1867M |
| F1 | warp-reduced backward (gsplat) | 486 | 1.77x | 2.21x | 251 | 121 | 72 | 11.5 | 54.9M / 1867M |
| F2 | opacity-aware tiles (Speedy-Splat) | 318 | 1.53x | 3.38x | 174 | 32 | 72 | 9.5 | 47.4M / 338M |
| F3 | fused SSIM | 196 | 1.62x | 5.46x | 116 | 32 | 7.9 | 9.6 | 47.4M / 338M |
| F4 | fused Adam | 188 | 1.04x | 5.70x | 114 | 32 | 7.9 | 9.5 | 47.4M / 338M |
| F5 | pair-count split (= fast) | 184 | 1.02x | **5.82x** | 111 | 33 | 7.9 | 9.2 | 47.5M / 338M |
| *gsplat backend* | | *921* | | *1.16x* | *622* | *132* | *73* | *37* | |

Stage columns: per-stage timers on rank 0 (sampled steps, synchronized).

Leave one out of F5:

| Removed | ms/step | Slowdown |
|---|---|---|
| warp reduction | 605 | 3.28x |
| opacity-aware tiles | 376 (median 353) | 2.04x |
| fused SSIM | 324 | 1.76x |
| fused Adam | 193 | 1.05x |
| pair-count split (F4) | 188 | 1.02x |

F4, F5 and the leave-one-out runs except fused Adam are from job 5112905. In
job 5098517 they ran with foreach Adam: `load_state_dict` restores the saved
param groups' `fused` flag, so a default-backend checkpoint turned fused Adam
off (fixed in `GaussianModel.restore`). All other steady-state numbers in this
file that start from that checkpoint without `--fresh_optimizer` (e.g. 4, 8
and 16 GPUs, jobs 5078101-5078297) also ran with foreach Adam, ~6 ms per step
slower at 4 GPUs. Full training runs start from scratch and are not affected.

- **Multi-GPU pipeline without gsplat's backward: 1.24x** (default → F0).
  Backward -122 ms, forward render -30, all-to-all -18. Upper bound for the
  routing alone: F0 also uses gsplat's forward, projection and sort kernels
  (on 1 GPU 1.13x and 1.29x faster than 3DGS's for forward and sort) and no
  `get_features` concat.
- **On top of gsplat's rasterizer: 1.90x** (gsplat backend → F1, 921 → 486).
  Backward -371 ms, the dense per-(rank, camera) gradients found with nsys
  (328 ms of add/fill, job 5070645); preprocess 24 → 9 ms, all-to-all
  37 → 12 ms. This repairs Grendel's gsplat integration; against Grendel's
  own sparse per-camera routing the gain is the 1.24x above.
- **Routing and warp reduction interact.** As a 2x2 (ms/step): Grendel's
  routing 1072 (lane atomics) / 921 (warp reduction); new routing 862 / 486.
  Warp reduction gains 1.16x with Grendel's routing and 1.77x with the new
  one.
- **Order matters for the backward.** Lane atomics cost about the same with
  either bounds (backward 625 ms at 1867M intersections, 527 at 338M): the
  removed pairs have no pixel above alpha 1/255 and are skipped per warp, so
  the atomics' cost follows the contributing (pair, pixel) count. Tight
  bounds save mostly forward (121 → 32 ms) and the warp-reduced backward
  (251 → 174).
- Tight bounds cut intersections 5.5x but pairs sent only 14% (54.9M →
  47.4M): most pairs that cross a band border have visible pixels.
- Fused Adam: optimizer step 12.4 → 6.6 ms per step at 8M Gaussians per
  GPU (1.04x end to end).
- Pair-count split: render imbalance 1.10 → 1.03, 2% per step at 4 GPUs
  (5% at 16 GPUs, jobs 5078169/5078297).
- Not ablated: the SH evaluation per pair instead of the concat (on 1 GPU
  10.7 ms of copies per image at 32M; ~2.7 ms per step at 8M per GPU,
  estimated), and Grendel's halo exchange for SSIM at band borders, which
  the fast backend drops (zero padding at band borders).

## Faster backend (branch `faster`)

Five changes on top of `--backend fast`, each with a flag back to the
previous version (`gaussian_renderer/fast.py`; kernels in
`submodules/grendel-fast/csrc`). Images and tile lists are bit-identical to
the `fast` branch's; gradients agree to float rounding.

1. **Warp-autonomous rasterizer** (`raster.cu`, `--fast_raster gsplat` to
   undo). Tile lists stay 16x16 (same sort), but each warp owns an 8x8 pixel
   rect (2 pixels per lane, rows y and y+4) and walks the tile's list on its
   own, 32 entries at a time:
   - each lane loads one entry and tests its alpha = 1/255 ellipse against
     the warp's rect (AccuTile's exact x-range, here per warp rect); one
     ballot gives the entries the warp evaluates. Culling at 8x8 without
     sorting 8x8 keys; no block barriers.
   - backward: gradients of two Gaussians (2 x 9 values) are summed over the
     warp with one reduce-scatter butterfly (20 shuffles instead of 90),
     after which 18 lanes hold one total each and issue their atomics in one
     instruction. gsplat (and DISTWAR's butterfly mode, Durvasula et al.
     2023) reduce each value separately to lane 0.
   - sigma is evaluated with explicit `__fmul_rn`/`__fmaf_rn` in gsplat's
     order: left to the compiler, unrolling over 2 pixels changed the FMA
     contraction, and 1-ulp differences flipped some pixels' `T <= 1e-4`
     termination (images differed by up to 3e-2 at a few pixels). Forward
     and backward must also agree on every alpha >= 1/255 decision.
2. **Depth-presorted tile lists** (`tiles.cu: isect_tiles_sorted`,
   `--fast_sort keys64`). Pairs are radix-sorted by depth once (32-bit keys,
   ~12M per GPU), intersections emitted in that order with 32-bit
   (camera, tile) keys and sorted stably (3 passes instead of 7 on 64-bit
   keys over ~85M). Both sorts are stable, so the order, ties included, is
   the 64-bit sort's.
3. **Fused routing** (`route.cu`, `--fast_route separate`): one kernel
   gathers the pairs to send straight into the all-to-all buffer (payload,
   depth, camera id), one all-to-all instead of two; the backward scatters
   the 9 gradient columns into the pair arrays' gradients. Destinations are
   the nonzeros of a [rank, pair] mask (replaces repeat_interleave, a stable
   argsort and bincount; same order; not flagged).
4. **Band L1 + SSIM** (`fused_ssim/band_loss.cu`, `--fast_ssim fused`): one
   kernel pair over all bands of the step, on the rasterizer's [C, H, W, 3]
   output and the uint8 ground truth. The forward accumulates the SSIM and
   L1 sums per band (no maps written), the backward takes their gradients
   and writes d loss / d render with the L1 term. Removes the per-band
   permute copies, x/255 and abs/sign kernels, and the zero-filled full-size
   gradient per band slice that autograd added up.
5. **Coalesced SH backward** (`sh.cu`, `--fast_sh_bwd pair`): 16 lanes per
   pair, one per coefficient, so a pair's 48 gradient atomics hit 192
   contiguous bytes.

Exactness: the per-warp cull and the tile lists use `det = ac - b^2` via
Kahan's FMA difference and inflate t = 2 ln(255 opacity) by 2e-6 per unit of
the conic's condition number `ac/det`. With the plain float `det`, thin
Gaussians lost boundary pixels (2e-3 image error on Rubble, job 5113369).

### Rasterizer on dumped Rubble inputs (`bench_raster.sbatch`)

Rank 0's inputs of two training steps (4 GPUs, bsz 16, 31.9M; 4-5 bands of
4591x3440, 82-85M intersections; job 5113309), 1 GPU, kernel times:

| | fwd ms | bwd ms | fwd+bwd vs gsplat |
|---|---|---|---|
| gsplat (`rasterize_to_pixels`) | 22.6-23.1 | 75.6-77.0 | 1.00x |
| warp, 1 px/lane, no cull | 20.6-21.2 | 43.1-44.2 | 1.53x |
| warp, 1 px/lane | 13.9-14.5 | 37.5-39.4 | 1.85-1.92x |
| warp, 2 px/lane (default) | 12.5-12.9 | 29.2-30.4 | **2.30-2.37x** |

Job 5113620; images equal gsplat's bit for bit, gradients to a relative L2
error of ~1e-5 (`profiling/bench_raster.py`).

ncu (`--set full`, first dump; jobs 5113442, 5113620):

| | instr. (G) | IPC | SM % | regs | occupancy (ach. / theor.) |
|---|---|---|---|---|---|
| gsplat bwd, per image (job 5090608) | 16-17 | 3.3 | 85-88 | 48 | 58 / 62.5 |
| warp bwd, 1 px/lane, 5 bands | 37.8 | 3.4 | 85 | 67 | 34 / 37.5 |
| warp bwd, 2 px/lane, 5 bands | 27.1 | 3.5 | 88 | 71 | 39 / 44 |
| warp fwd, 2 px/lane, 5 bands | 11.9 | 3.6 | 90 | 46 | 57 / 62.5 |

- Both kernels are issue-bound; gains come from fewer instructions.
- Culling: gsplat's backward evaluated alpha for 114.5M (warp, Gaussian)
  pairs per image of which 54% had a valid lane; after the per-warp cull
  98.4% of evaluated pairs have one (1 px/lane, 8x4 rects).
- In gsplat's backward the warp reduction and lane-0 atomics took 47% of
  stall samples; with the pair butterfly, shuffles are 4.6% of the
  instructions.
- Register caps (`__launch_bounds__` for 4 or 5 blocks per SM) did not help
  (job 5113442).

### Against Yang et al. 2026 (branch `yang-raster`)

Yang, Drettakis, Bernstein, "Warp-Level Culling for Efficient Blending in 3D
Gaussian Splatting", PACMCGIT 9(4), 2026, doi:10.1145/3820019, reimplemented
on the same tile lists (`csrc/raster_yang.cu`, `--fast_raster yang`):
block-shared batches of 192 entries with block barriers, one pixel per
thread, each warp an 8x4 sub-tile, one ballot per 32 entries on the entry's
bounding box (uint16, precomputed per pair by `yang_pack`), 128-bit packed
entries. The paper has no backward; this one keeps the same structure with
gsplat's per-value warp sums and lane-0 atomics. Switches: `--yang_cull
ellipse` (raster.cu's ellipse test), `--yang_reduce pair` (raster.cu's pair
butterfly), `--yang_batch`. Images equal gsplat's bit for bit for every
variant (unit tests, job 5215572; bench, jobs 5215573, 5215586).

Kernel times on the two Rubble dumps (1 GPU, as above; fwd includes
`yang_pack`, 0.28-0.35 ms; job 5215586, job 5215573 within 0.5%):

| | Batches + barriers | px/lane | Cull | Bwd reduction | fwd ms | bwd ms | fwd+bwd vs warp2 |
|---|---|---|---|---|---|---|---|
| gsplat | yes (256) | 1 | none | warp sums | 22.2-23.1 | 75.1-76.5 | 0.42-0.44x |
| **yang** (paper) | yes (192) | 1 | bbox 8x4 | warp sums | 15.0-15.7 | 53.3-56.8 | **0.59-0.60x** |
| yang ell | yes (192) | 1 | ellipse 8x4 | warp sums | 14.2-14.8 | 53.0-56.3 | 0.61x |
| yang pair | yes (192) | 1 | bbox 8x4 | pair | 15.2-15.7 | 37.7-39.4 | 0.78x |
| yang ell pair | yes (192) | 1 | ellipse 8x4 | pair | 14.1-14.7 | 37.1-38.8 | 0.80-0.81x |
| warp1 | no | 1 | ellipse 8x4 | pair | 13.9-14.5 | 37.1-39.2 | 0.80-0.81x |
| **warp2** (`faster`) | no | 2 | ellipse 8x8 | pair | 12.5-12.8 | 28.9-30.0 | 1.00x |

Batch size (yang, fwd+bwd): 32: 71.0-74.7, 64: 69.2-73.0, 128: 68.6-72.6,
192: 68.4-72.4, 256: 68.4-72.4 ms. Flat from 128 up; no distinct optimum at
192 on GH200.

ncu (`--set full`, first dump, job 5215573):

| | instr. (G) | IPC | regs | occupancy (ach. / theor.) | RED instr. | top stalls |
|---|---|---|---|---|---|---|
| warp1 fwd | 13.67 | 3.69 | 32 | 88 / 100 | — | not_selected 37%, wait 21% |
| yang fwd | 14.72 | 3.74 | 32 | 96 / 100 | — | not_selected 31%, **barrier 21%** |
| yang ell fwd | 13.69 | 3.70 | 32 | 96 / 100 | — | not_selected 30%, barrier 22% |
| warp2 fwd | 11.87 | 3.64 | 46 | 57 / 62.5 | — | not_selected 31%, wait 28% |
| warp1 bwd | 36.99 | 3.65 | 59 | 45 / 50 | 108M | not_selected 39%, wait 18% |
| yang bwd | 43.31 | **2.97** | 40 | 70 / 75 | **1936M** | not_selected 27%, barrier 23%, **mio_throttle 17%** |
| yang pair bwd | 37.05 | 3.63 | 54 | 46 / 50 | 108M | not_selected 36%, wait 18%, barrier 11% |
| yang ell pair bwd | 36.25 | 3.61 | 57 | 46 / 50 | 108M | not_selected 37%, wait 17%, barrier 11% |
| warp2 bwd | 27.15 | 3.52 | 71 | 39 / 44 | 63M | not_selected 39%, wait 19% |

Where the 1.69x between Yang's design and `faster` comes from (Rubble):
- **Backward reduction, 1.29-1.32x of fwd+bwd.** Nine warp sums and nine lane-0
  atomics per (warp, entry) issue 18x the RED instructions of the pair
  butterfly (1936M vs 108M: ~215M evaluated (warp, entry) pairs with a
  valid lane); the atomics queue (`mio_throttle`) and IPC drops to 2.97.
- **Block barriers: none measurable.** yang ell pair matches warp1 within
  1% in both kernels. Barrier stalls are 21-23% of the samples but are
  hidden: 32 registers give 96% achieved occupancy in the forward, so other
  blocks issue meanwhile. Yang et al. found barrier stalls in ncu's source
  view (RTX GPUs); their ablation does not isolate the barriers' cost.
- **Bbox instead of ellipse: 1.03x.** The box admits entries the
  ellipse rejects: +7.5% forward instructions (14.72 vs 13.69 G).
- **2 pixels per lane: 1.23-1.25x** (warp1 vs warp2), mostly the backward:
  37.0 vs 27.1 G instructions, 108M vs 63M atomics.

Forward only (the paper's scope): yang 1.42-1.53x gsplat's forward, warp2
1.73-1.85x, so warp2 1.20-1.22x yang. Yang et al. report 17% lower frame
time than Faster-GS (whole pipeline, RTX GPUs); not comparable directly.

Truck (T&T, rank 0 of 4 GPUs, bsz 4, `--budget 1.5e6`, training calls 7400
and 7401 of 7500: one 979x528-560 band, 0.44-0.46M pairs, 1.2-1.3M isects;
`truckdump` phase, job 5215573; bench job 5215586; ~1 ms kernels, 10 reps):

| | fwd+bwd ms | vs gsplat | vs warp2 (fwd, bwd) |
|---|---|---|---|
| warp2 | 1.16-1.26 | 1.71-1.75x | 1.00x |
| warp1 | 0.94-1.05 | **2.09-2.10x** | **1.20-1.23x** (1.47-1.57x, 1.04-1.05x) |
| yang (paper) | 1.35-1.45 | 1.46-1.52x | 0.85-0.87x |
| yang pair | 1.13-1.24 | 1.74-1.78x | 1.01-1.02x |
| yang ell pair | 1.12-1.23 | 1.76-1.79x | 1.02-1.03x |

- Yang's design is still slower than warp2 (0.85-0.87x), but 1 pixel per
  lane wins on this small image, in the forward (1.5x).

#### Why 1 pixel per lane wins on Truck

The cause is the tail of the launch, not the work. Copying the band k times
(`BENCH_COPIES`, same lists, k times the blocks; `truckprof` phase, job
5216348, 50 reps) moves warp1 from ahead to behind:

| copies (tiles per SM) | warp1 vs warp2, fwd+bwd | fwd | bwd |
|---|---|---|---|
| 1 (16) | 1.21-1.22x | 1.47-1.58x | 1.03-1.07x |
| 2 (33) | 1.03-1.09x | 1.24-1.29x | 0.93-0.98x |
| 4 (66) | 0.93-0.97x | 1.09-1.15x | 0.87-0.88x |
| 8 (132) | 0.90-0.92x | 1.01-1.04x | 0.85-0.87x |
| 16 (263) | 0.88-0.89x | 0.96-0.99x | 0.84-0.85x |

ncu (`--set full`, call 7400, 1 and 8 copies; SM active cycles min / mean /
max against elapsed cycles):

| | instr. (M) | elapsed (k cycles) | SM active, mean / max | IPC (elapsed) | achieved occ. |
|---|---|---|---|---|---|
| warp1 fwd, 1 copy | 161 | 619 | 408 / 618 (66%) | 1.98 | 69% |
| warp2 fwd, 1 copy | 152 | 1003 | 484 / 1003 (**48%**) | 1.15 | 36% |
| warp1 bwd, 1 copy | 409 | 1153 | 944 / 1159 (82%) | 2.67 | 38% |
| warp2 bwd, 1 copy | 331 | 1213 | 849 / 1186 (70%) | 2.12 | 32% |
| warp1 fwd, 8 copies | 1289 | 2919 | 2782 / 2884 (95%) | 3.40 | 82% |
| warp2 fwd, 8 copies | 1216 | 2925 | 2745 / 2903 (94%) | 3.19 | 52% |

- warp2 executes fewer instructions (fwd 152M vs 161M), but on one band the
  average SM is busy only 48% of the forward: the kernel ends when the
  last SM finishes its heaviest tiles. With 2 pixels per lane a tile is 4
  warps instead of 8, so each heavy tile's critical path is longer. With 8
  copies every SM stays busy (94-95%) and the instruction count decides.
- Not a shortage of resident warps at launch: warp2 fits 10 blocks per SM
  (1.64 waves of 2,170 tiles), warp1 8 (2.05 waves).

#### Pixels per lane by tile count (`--fast_raster_pix auto`, default)

The forward and backward share only per-pixel T and last contributor, so
each picks its own pixels per lane (`raster_pix` in
`gaussian_renderer/fast.py`; unit test: forward 1 + backward 2 equals 2 + 2).
1 pixel below 192 (forward) and 24 (backward) rendered tiles per SM, from the
table above. Rubble (~1,900 tiles per SM per step) keeps 2 + 2; Truck on 4
GPUs (16 per SM) gets 1 + 1.

Truck end to end (`e2e_raster_truck.sbatch` RUNS="warp2 warp" REPS=3,
alternating on one node, job 5216352; commit 84b8e37):

| | training s | test PSNR (30k) |
|---|---|---|
| `--fast_raster_pix 2` | 52.7 / 52.9 / 53.0 | 25.11 / 24.96 / 25.05 |
| auto (1 + 1) | 48.6 / 50.4 / 50.8 | 25.11 / 25.10 / 25.06 |

1.06x (52.9 vs 50.0 s mean; earlier estimate ≤3% from bench times was too
low: after densification the timed backward drops 2.0-2.1 to 1.8 ms and the
forward render 1.3-1.4 to 1.1-1.2 ms). Against gsplat's rasterizer (61.0 /
60.5 s, job 5186415) the warp rasterizer now gives 1.22x on Truck instead of
1.15x.

#### Batch size instead of copies (job 5236952)

Does a larger bsz fill the tail like band copies, so that 2 pixels per lane
win? Truck end to end, 4 GPUs, 30k images, `--budget 1.5e6`, 2 runs each
(`e2e_raster_truck.sbatch` RUNS="warp warp_b16 warp2_b16 warp_b32
warp2_b32" REPS=2, commit 79d38ca):

| bsz (images / GPU) | auto: s, test PSNR | 2 + 2: s, test PSNR | fwd render ms, auto / 2 + 2 |
|---|---|---|---|
| 4 (1) | 50.3 / 50.8, 24.99 / 24.95 | | 1.2 |
| 16 (4) | 22.1 / 22.2, 24.82 / 24.93 | 22.5 / 22.7, 24.86 / 24.90 | 2.1-2.2 / 2.3-2.4 |
| 32 (8) | 17.8 / 17.7, 24.49 / 24.54 | 18.1 / 18.0, 24.62 / 24.54 | 3.6 / 3.8 |

- At bsz 16 and 32 auto is 1 + 2, so only the forward differs. 1 pixel
  per lane still wins it, as in the copy table (crossover 12-16 copies).
  Always 2 is 1.02x slower end to end.
- bsz 16 is 2.3x faster, bsz 32 2.8x. Raster fwd + bwd per image (rank 0,
  after densification) drops only 0.75 to 0.41 to 0.35 ms: most of the gain
  is per-step cost (all-to-all, preprocess, Adam, strategies) spread over
  more images.
- Quality: bsz 16 -0.1 dB test (within Truck run-to-run spread), bsz 32
  -0.45 dB, with higher train PSNR (26.2-26.6 against 25.9-26.1). 30k
  images at bsz 32 are 938 optimizer steps; sqrt lr scaling does not
  compensate on this scene.

Per step, Rubble 31.9M, 4 GPUs, bsz 16 (`ablate_fast.sbatch`, job 5215575;
F10 with the rasterizer swapped):

| Run | ms/step | vs F10 | backward | fwd render |
|---|---|---|---|---|
| F10 (warp2) | 105.6 | | 49.5 | 20.1 |
| Yraster (yang, paper) | 134.0 | 1.27x slower | 74.9 | 22.7 |
| Yraster_pair | 117.3 | 1.11x slower | 58.9 | 22.6 |

### Per step on Rubble (`ablate_fast.sbatch`, job 5113619)

31.9M, 4 GPUs, bsz 16, first 600 views, 200 steps per run; cumulative:

| Run | Adds | ms/step | Step | backward | fwd render | all-to-all |
|---|---|---|---|---|---|---|
| F5 | fast backend (with the mask routing) | 180.2 | | 110.8 | 32.7 | 4.7 |
| F6 | + coalesced SH backward (job 5113550) | 182.1* | 1.02x* | | | |
| F7 | + warp rasterizer | 119.5 | 1.51x | 59.4 | 22.3 | 4.7 |
| F8 | + depth-presorted lists | 116.1 | 1.03x | 58.8 | 19.9 | 4.7 |
| F9 | + fused routing | 114.4 | 1.01x | 58.7 | 20.1 | 5.8 |
| F10 | + band L1 + SSIM | **105.4** | 1.09x | 49.6 | 20.1 | 5.7 |

\* job 5113550, before the mask routing: F5 185.5, F6 182.1, F7 123.2.

- **1.71x per step** over the `fast` branch in the same job (1.76x against
  its 185.5 ms with the old routing); 10.2x the default backend (1072).
- The mask routing alone: all-to-all stage 9.2 → 4.7 ms, 185.5 → 180.2.
- Peak memory per GPU unchanged (~22 GB).
- Left per step (F10, rank 0 timers): backward 50, forward render 20,
  preprocess 9, loss 8, optimizer 7, load cameras 6, all-to-all 6 ms.

Leave one out of F10 (job 5174777, same setup; `Lraster` = F10 with
`--fast_raster gsplat`):

| Run | ms/step | Slowdown | backward | fwd render | rest | pairs sent / isects per step |
|---|---|---|---|---|---|---|
| F10 | 105.4 | | 49.9 | 20.1 | 35.5 | 47.5M / 338M |
| Lraster | 164.8 | 1.56x | 99.2 | 30.8 | 35.9 | 47.5M / 338M |

- The warp rasterizer alone is worth 1.56x per step in the final pipeline,
  without the coalesced SH backward that F7's 1.51x includes. Backward 1.99x,
  forward render 1.53x; the other stages (preprocess, loss, optimizer, load
  cameras, all-to-all) and the work counts are unchanged.
- Kernel 2.3x (`bench_raster`) against 1.56x per step: the ~35 ms outside the
  rasterizer stay.
- F10 reproduces job 5113619 (105.4 ms).

### Full training and quality

Rubble, EXP 7 arguments, `--budget 32e6` linear, 1 node, 200k images
(`train_rubble_fast.sbatch`):

| | Test PSNR | Gaussians | Training time | Job |
|---|---|---|---|---|
| `fast` branch | 27.74 | 32,000,000 | 2532 s (42.2 min) | 5078276 |
| `faster`, 5c75fca | 27.61 | 32,000,000 | 1542 s (25.7 min) | 5113630 |
| `faster`, 7ab38d0 (cache kept) | 27.68 | 32,000,000 | **1325 s (22.1 min)** | 5113933 |

- 7ab38d0 (current): **1.91x end to end** over the `fast` branch, 10.7x
  over the default backend (3h57m, 27.50) on the same node, 3.4x faster
  than the default backend on 4 nodes (76 min, 27.71). Per step: 103 ms
  while densifying, 112 just after, 108 late (rank 0, timer-sampled).
- 5c75fca (cache released after each densification): 1.64x end to end. Test PSNR at 15k-150k images was higher
  than the `fast` run's at every evaluation (e.g. 26.82 against 26.73 at
  100k), the final 0.13 dB lower: within the ±0.2-0.3 dB run-to-run spread on
  this 21-view test set.
- Densification phase (first 50k images): 253 ms per step against 116 after.
  `densify_and_prune` took ~210 ms per call (495 calls), mostly
  `torch.cuda.empty_cache()`; the re-allocations it forces show up in the
  next steps' timers (loss 46 ms per step there, 8 after).
  Densification phase alone (ITERS=50000), with and without the release:
  315 s against 541 s, `densify_and_prune` 37 against 213 ms (jobs 5113748,
  5113749). The fast backend no longer releases the cache
  (`--densify_empty_cache` restores it).
- Runs are not deterministic (atomics; the count of the threshold rule
  differs). Truck, identical runs: 25.33 / 25.36; with every uninitialized
  allocation filled with NaN (`GRENDEL_FILL_UNINIT=1`, PyTorch's
  `fill_uninitialized_memory`): 25.36, so no kernel reads unwritten memory
  (job 5113874). The 50k runs' 24.06 / 24.91 at 50k images (shortly after
  an opacity reset) are this noise.
- Truck, 30k, 4 GPUs (job 5113618): 25.33 test PSNR, 2.45M Gaussians, 63.7 s
  (`fast` branch: 25.36, 93.5 s, job 5077852; default backend 25.40-25.43).
