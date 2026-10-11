# Grendel-GS on daint.alps: insights

Runs from 2026-09-26 to 10-02, GH200 nodes (4 GPUs each; 1 node unless noted), uenv `pytorch/v2.9.1:v2`, venv
`/capstor/scratch/cscs/scurdin/venvs/grendel`. Iterations in Grendel count
images, not optimizer steps (a batch of 4 advances the counter by 4).

## Results

| Run | Scene / resolution | Iters | Gaussians | PSNR | Train time |
|---|---|---|---|---|---|
| Grendel default, bsz 4 | truck, 979x546, `--eval` | 30k | 2,476,692 | 25.40 test / 26.47 train | 3.0 min |
| 3DGS-MCMC, `configs/truck.json` | truck, 979x546, `--eval` | 30k | 2,600,000 | 26.46 test / 28.49 train | 17.4 min (1 GPU) |
| Grendel default, bsz 4 | alameda, 2789x1586, all views | 30k | 702,850 | 22.65 train | 10.4 min |
| taming, `--budget 50M --mode final_count` | alameda, 2789x1586, all views | 30k | 1,216,190 | 22.70 train | 11.1 min (1 GPU) |
| Grendel dense, bsz 4 | alameda, 2789x1586, all views | 100k | 2,754,143 | 25.65 train | 33.5 min |
| Grendel EXP 7 thresholds, bsz 16, 1 node, position LR over 200k | Rubble, 4591x3436, `--eval --llffhold 80` | 200k | 9,623,012 | 22.33 test / 24.69 train | 3h52m |
| Grendel EXP 7 thresholds, bsz 16, 4 nodes, default position LR | Rubble, 4591x3436, `--eval --llffhold 80` | 200k | 20,218,822 | 26.99 test / 27.67 train | 1h18m |
| Grendel, **authors' EXP 7 args**, bsz 16, 4 nodes | Rubble, 4591x3436, `--eval --llffhold 83` | 200k | **31,985,136** | **27.71 test** / 28.26 train | 1h16m |
| Grendel, **authors' EXP 7 args**, bsz 16, 1 node | Rubble, 4591x3436, `--eval --llffhold 83` | 200k | **31,890,301** | **27.50 test** / 28.25 train | 3h57m |
| *paper, Table 4 EXP 7* | *Rubble, 16 A100* | *200k* | *30,474,202* | *27.06 test* | — |
| LiteGS, `target_primitives` 10M, 1 GPU, images streamed from CPU | Rubble, 4591x3436, Grendel's llffhold-83 split | 99k | 10,000,000 | 25.74 test / 27.40 train | 53 min |
| LiteGS, 20M, same setup | Rubble, as above | 99k | 20,000,000 | 26.07 test / 27.95 train | 64 min |
| LiteGS, 32M, same setup | Rubble, as above | 99k | 32,000,000 | 26.36 test / 28.14 train | 76 min |
| 3DGS-MCMC, 10M / 32M, 1 GPU | Rubble, as above | — | crashed | rasterizer tile-pair overflow (2^31) at iteration 4800 | — |

"Grendel dense" (alameda) = the paper's EXP 7 thresholds
`--densify_grad_threshold 0.0001 --percent_dense 0.002 --densify_until_iter 50000`,
plus `--position_lr_max_steps 100000`. "EXP 7 thresholds" (Rubble) = the same three
settings without the authors' unstated `--opacity_reset_interval 9000`. "Authors'
EXP 7 args" = their full script (see "Rubble: authors' EXP 7 arguments").

- Truck matches the README (25.35 test PSNR at 30k with bsz 8), so the port works.
- The alameda "train" PSNRs aren't the same measure: taming scores 5 fixed training
  views, Grendel about 216. Neither alameda run has a held-out test set.

## Alameda: Gaussian count

- **Default densification barely grows the count on alameda.** It goes from 347k
  starting points to 0.70M (2x). On truck the same settings grow 136k to 2.48M (18x).
  Per 700 iterations, alameda adds about 10k Gaussians per rank, against 60-70k for
  truck, and each opacity reset (every 3k) prunes most of that.
- **taming also stalls.** It reached 1.22M of a 50M budget (2.4%). So on full-resolution
  alameda, the budget isn't what limits the count; too few Gaussians pass the
  densification criteria.
- **The paper's dense settings help much less here than on Rubble.** They gave 2.75M
  Gaussians (3.9x the default), against 30.5M on Rubble. Most of the growth happened
  before 30k (2.52M at 30k, 2.75M at 50k). Densifying from 30k to 50k added only
  about 0.24M net, because of the opacity-reset pruning.
- **GPU memory isn't the limit.** The dense run peaked at 4.3 GB allocated per GPU
  (15 GB reserved) of 95 GB. Grendel's 90%-memory densification guard never triggered.
- Suspected causes (untested): full resolution (the gradient threshold is known to
  behave differently across resolutions), and few passes over the data (1734 images,
  so about 17 visits per image in 30k iterations, against about 137 for truck).

## Alameda: quality

- **Both 30k runs are undertrained.** They reach similar train PSNR (22.7) despite a 1.7x
  difference in Gaussians. taming's L1 loss is still falling at 30k: averaged over
  2k-iteration windows it goes 0.0654 (14-16k), 0.0532 (20-22k), 0.0503 (24-26k),
  0.0480 (28-30k). 0.72 SSIM and 0.44 LPIPS on its own training views means it
  can't even reproduce the images it trained on.
- **The dense run reaches +3 dB (25.65), but the cause isn't isolated.** It changed
  three things at once: more Gaussians (3.9x), 3.3x more iterations, and a position
  learning rate that decays over 100k instead of 30k. It was still improving
  (21.86 at 50k, then 25.65 at 100k).
- **Throughput:** Grendel on 4 GPUs runs alameda at about 45-50 images/s, roughly the
  same as taming on 1 GPU (45 it/s). On truck it runs at 168 images/s. At this
  resolution, keeping the 23 GB of images in host memory and broadcasting them from
  rank 0 is a likely bottleneck (not profiled).

## Rubble attempt 1: 1 node, stretched position LR

Setup (`train_rubble.sbatch`): the Grendel authors' COLMAP version of Rubble
(`HexuZhao/mega_nerf_rubble_colmap` on Hugging Face, 1678 images at 4591x3436),
the paper's EXP 7 densification settings (grad threshold 0.0001, percent_dense 0.002,
stop at 50k), 200k images (about 120 epochs), bsz 16 on 1 node (4 GPUs, so 4 images per
GPU per batch), sqrt LR scaling, `--position_lr_max_steps 200000`. Test split is
every 80th image (21 test / 1657 train). That matches the official split's counts,
not necessarily its images.

**Result: not reproduced.** 9.62M Gaussians (paper: 30.47M) and 22.33 test PSNR
(paper: 27.06). The count matches the paper's EXP 3 (default thresholds, stop at 50k:
9.17M), as if the lower thresholds did nothing.

- **The thresholds were applied.** `args.json` shows 0.0001 / 0.002 / 50000. Batching
  doesn't dilute the densification gradients either: Grendel sums the loss over the
  batch (it doesn't average), and it accumulates the stats per image.
- **The count stalls at about 9M from 15k on.** Each 3k cycle adds about 1.5-1.7M, and
  the next opacity reset prunes about as many again:

  | Iteration | Gaussians (sum of 4 ranks) |
  |---|---|
  | 600 | 1.41M |
  | 5k | 4.42M |
  | 10k | 6.23M |
  | 15k | 9.00M |
  | 21k | 7.84M |
  | 30k | 9.81M |
  | 45k | 8.58M |
  | 50k (final) | 9.62M |

- **Training diverges while densifying.** The mean per-image training loss (rank 0,
  all batches) rises through the whole densification phase. It falls only once
  densification and opacity resets stop at 50k:

  | Iterations | Rubble (bsz 16) | alameda dense (bsz 4) | truck (bsz 4) |
  |---|---|---|---|
  | 0-3k | 0.167 | 0.177 | 0.101 |
  | 6-9k | 0.173 | 0.152 | 0.060 |
  | 12-15k | 0.185 | 0.139 | 0.051 |
  | 25-30k | 0.197 | 0.119 | 0.039 |
  | 40-45k | 0.192 | 0.107 (40-50k) | — |
  | 50-60k | 0.157 | 0.083 (50-75k) | — |
  | 175-200k | 0.093 | — | — |

  PSNR follows the loss: test 18.18 (7k), 15.65 (15k), 13.58 (30k), 14.33 (50k),
  21.79 (100k), 21.34 (150k), 22.33 (200k). Rubble is the only run where the loss
  goes up, so the model spends the densification phase getting worse. It likely
  prunes/replaces rather than grows (a guess from the stalled count, not verified).
- **Cause (confirmed by the 4-node run below): the stretched position LR.** sqrt(16) =
  4x scaling plus a decay over 200k kept it high through all of densification (at
  25k about 7x vanilla's rate at 7k). With the default 30k decay the loss falls
  throughout. The count stall is a separate effect: opacity resets every 3000 images
  (= 187 steps at bsz 16) prune each cycle's growth. The authors use 9000.
- **Memory:** reserved peaked at 78.8 GB per GPU (83%), allocated at 43.6 GB at 9.6M;
  "stop densification" never fired. This run's ~3.4 GB per 1M slope does not carry
  over to healthy training (1.4 GB per 1M, see "Rubble: what uses GPU memory").
- **Throughput and time:** 14.3 images/s over the whole run (10.4 for the first 50k while the count grows).
  That's about 2x the paper's 4x A100 bsz 4 figure (7.28). Total job time was
  3h57m, including about 3 min of loading 79 GB of images.

### Rubble: what uses GPU memory

- **Ground-truth images aren't the cost; they already stream through host memory.**
  The decoded dataset (79 GB) is over the 10 GB preload threshold, so it stays in CPU
  RAM: host memory went from 140 to 220 GB while decoding. Each iteration, every GPU
  copies only the rows of the 16 batch images it renders (uint8, about 190 MB per GPU)
  and frees them afterwards (`load_camera_from_cpu_to_all_gpu` in
  `gaussian_renderer/loss_distribution.py`, and the end of the loop in
  `train_internal.py`). That's small and doesn't depend on the Gaussian count.
- **Measured per-stage memory at iteration 1** (1.41M Gaussians, about 350k per GPU;
  from the `check_gpu_memory[...]` lines, rank 0):

  | Stage | Allocated | What it holds |
  |---|---|---|
  | Parameters and optimizer state | 0.96 GB | the rank's Gaussian shard |
  | After preprocessing | +0.38 GB | 2D means, colours, conics, radii and depths of the rank's shard for all 16 cameras, kept for backward |
  | After the all-to-all | +0.03 GB | Gaussians received for this rank's pixel slices |
  | After rendering | +3.8 GB | buffers for about 4 x 15.8 MP of pixels per GPU |
  | Backward peak | **15.3 GB** | forward buffers kept for backward, plus gradients of the same size |

- **What grows with the count.** Measured peak allocated memory per GPU, per 1M total
  Gaussians, at bsz 16:

  | Run | Slope | Peak |
  |---|---|---|
  | 1 node, healthy (authors' EXP 7 args) | ~1.4 GB | 58.7 GB at 31.9M |
  | 4 nodes, healthy | ~0.55 GB | 18.0 GB at 32.0M |
  | 1 node, diverging (attempt 1) | ~3.4 GB | 43.6 GB at 9.6M |

  So the slope depends on the state of the model, not only on the setup. A plausible
  reason, not verified: the diverging run had larger or more overlapping Gaussians,
  which lengthens the Gaussian-to-tile lists per image. The components, inferred from
  the table above (not profiled):
  - parameters and optimizer state: 0.37 GB per 1M per GPU at 4 ranks (measured,
    steady-state memory between iterations);
  - per-camera preprocessing: about 67 bytes per Gaussian per camera for the rank's
    shard and all 16 cameras, about the same again for gradients;
  - the rest: rendering and its backward pass (sorted Gaussian-to-tile lists, buffers
    and gradients for all Gaussians received).

  The logged maximum is a running maximum, so it reflects the batch with the most
  visible Gaussians, not only the total count.
- **The 90% guard checks reserved memory, not allocated.** Without
  `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`, fragmentation is large (attempt 1:
  78.8 GB reserved against 43.6 GB allocated, ratio 1.81). With it, the ratio is
  1.05-1.07. Always set it.
- **Levers if memory gets tight:** expandable segments; fewer images per GPU per batch
  (more GPUs at the same bsz; 1 image per GPU cuts per-GPU memory about 3x). Grendel
  has no option to keep Gaussians or activations in CPU memory; only the images are
  streamed from it. In practice, 32M fits on one node at bsz 16 (65% of 95 GB).

## Rubble attempt 2: 4 nodes, default position LR

Setup (`train_rubble_4n.sbatch`, job 4942375): same data, bsz 16, 200k images,
densification settings and test split as the 1-node run. Three changes:
- 4 nodes / 16 GPUs, so 1 image per GPU per batch, as in the paper.
- The position LR schedule left at Grendel's default (`position_lr_max_steps` 30k)
  instead of stretched to 200k.
- `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`.

Multi-node launch (one `torch.distributed.run` per node, static rendezvous on the
first node, NCCL settings from the uenv) worked first time.

**Result:** 26.99 test PSNR (paper: 27.06) with 20.22M Gaussians (paper: 30.47M).
Train PSNR 27.67.

- **PSNR isn't comparable to the paper's.** This run used `--llffhold 80`, a
  different 21-image test split from the authors' 83. Test PSNR also moved 26.85,
  26.31, 26.99 at 100k, 150k and 200k, so about ±0.3-0.7 dB between evaluations.
- **The divergence is gone, and the LR schedule was the cause.** Training loss (rank 0,
  mean per image) now falls throughout densification:

  | Iterations | 1 node, LR over 200k | 4 nodes, default LR |
  |---|---|---|
  | 0-3k | 0.167 | 0.165 |
  | 6-9k | 0.173 | 0.146 |
  | 12-15k | 0.185 | 0.123 |
  | 25-30k | 0.197 | 0.089 |
  | 40-45k | 0.192 | 0.085 |
  | 50-60k | 0.157 | 0.074 |
  | 175-200k | 0.093 | 0.058 |

  Test PSNR: 19.83 (7k), 21.82 (15k), 23.09 (30k), 23.65 (50k), 26.85 (100k),
  26.31 (150k), 26.99 (200k).

  Of the three changes, only the LR schedule changes the optimisation. The GPU count
  doesn't: the batch is the same 16 images, and the loss is summed over it. The
  allocator setting doesn't either. So the stretched, sqrt(16)-scaled position LR
  was what made training diverge. Batch order and nondeterminism also differ between
  the runs, but can't explain a loss that rises for 30k iterations.
- **The count grows fast, then plateaus at about 20M from about 24k:**

  | Iteration | Gaussians (sum of 16 ranks) |
  |---|---|
  | 600 | 1.41M |
  | 3.6k | 2.95M |
  | 6.5k | 4.77M |
  | 9.5k | 6.99M |
  | 12.5k | 10.35M |
  | 15.5k | 14.02M |
  | 18.5k | 17.33M |
  | 21.5k | 19.09M |
  | 24.5k | 20.08M |
  | 30.5k | 20.15M |
  | 36.5k | 19.45M |
  | 42.5k | 19.02M |
  | 48.5k | 18.66M |
  | 50k (final) | 20.22M |

  Densification keeps running to 50k, but from about 24k each 3k cycle adds about as
  much as the next opacity reset prunes. The cause was the reset interval: with the
  authors' 9000 and the same LR schedule, the count grew to 32M (next section).
- **Memory is far from the limit.** Peak was 18.0 GB allocated / 19.2 GB reserved per
  GPU (20% of 95 GB) at 20M. "stop densification" never fired, and shards are
  balanced (1.20-1.31M per rank).
  - At iteration 1 the backward peak was 5.2 GB, against 15.3 GB with 4 images per GPU.
  - Peak memory grew about 0.68 GB per 1M total Gaussians, against 3.4 GB in the
    diverging 1-node run (1.4 GB in the healthy one). Each GPU renders 1 image
    instead of 4 and holds a quarter of the Gaussians.
  - Fragmentation is gone: reserved/allocated is 1.07, against 1.81 without
    `expandable_segments`.
- **Throughput:** 42.5 images/s over the run (27.9 for the first 50k), 3.0x the 1-node
  run on 4x the GPUs. Training took 78.5 min, and the whole job 1h23m. The queue wait
  for 4 nodes was about 14 hours, so the job's 2h30m limit (lowered from 4h) was
  still generous.

## Rubble: authors' EXP 7 arguments reproduce the paper

Setup: the arguments from the authors' own EXP 7 script (`neurips` branch,
`final_scripts/rub_16g_b.sh`), run on main:
- bsz 16, 200k iterations, `--eval --llffhold 83`;
- densification until 50k with 0.0001 / 0.002;
- **`--opacity_reset_interval 9000`**;
- sqrt LR scaling, other settings at their defaults (position LR decay over 30k);
- `expandable_segments`.

Adam betas are main's rule (β1 0.185, β2 0.984; `--adam_betas_mode linear` was
commented out, and the logs confirm `pow`). Two jobs:
- `train_rubble_paper_exp7.sbatch`: 4 nodes, job 4950519;
- `train_rubble_paper_exp7_1n.sbatch`: 1 node, job 4950985.

**Result: reproduced.**

| | Gaussians | Test PSNR | Train PSNR | Training time |
|---|---|---|---|---|
| paper EXP 7 | 30,474,202 | 27.06 | — | — |
| 4 nodes (16 GPUs) | 31,985,136 (+5.0%) | 27.71 | 28.26 | 76 min |
| 1 node (4 GPUs) | 31,890,301 (+4.6%) | 27.50 | 28.25 | 3h57m |

- **The unstated opacity reset interval was the missing input.** Against our previous
  4-node run, which had the same bsz, iterations, thresholds and LR schedule, the
  changes were only a 9000 reset interval and llffhold 83. The count went from
  20.2M to 32.0M. The final-window training loss went from 0.0577 to 0.0533.
  With resets every 9000 images instead of 3000, the count keeps growing through
  densification (dips only at the resets at 27k, 36k and 45k):

  | Iteration | Gaussians (4 nodes) |
  |---|---|
  | 600 | 1.41M |
  | 6.5k | 6.06M |
  | 12.5k | 12.24M |
  | 18.5k | 20.40M |
  | 24.5k | 28.64M |
  | 27.5k (after reset) | 26.62M |
  | 33.5k | 31.14M |
  | 42.5k | 32.33M |
  | 50k (final) | 31.99M |

  The reset in bsz-16 terms: every 9000 images = 562 optimizer steps (was 187).
- **The paper-era Adam-beta rule wasn't needed.** Both runs used main's β1 0.185 and
  still matched the count. Whether β1 0.5 changes PSNR is untested.
- **Test PSNR is 0.4-0.65 dB above the paper.** Possible reasons, not separated:
  - different COLMAP data (Hugging Face release against their
    `rubble-pixsfm-from-fred`);
  - a newer code version;
  - evaluation noise on 21 test views.
- **1 node and 4 nodes train the same model.** Mean training loss agrees to 3-4
  decimals in every window (e.g. 25-30k: 0.0888 against 0.0889; 175-200k: 0.0533
  against 0.0533), and the counts differ by 0.3%. That confirms that with the same
  bsz, the GPU count changes only speed and memory, not the optimisation.
  - The 0.21 dB test-PSNR gap between them (27.71 against 27.50) is therefore
    run-to-run noise from non-deterministic kernels and batch sampling. At 100k and
    150k the gap is 0.32 and 0.16 dB. Expect about ±0.2-0.3 dB between runs on this
    21-view test set.
- **Memory:** "stop densification" never fired, and shards are balanced (±2%).

  | | Peak allocated | Peak reserved | Of 95 GB | Slope per 1M |
  |---|---|---|---|---|
  | 4 nodes | 18.0 GB | 19.0 GB | 20% | ~0.55 GB |
  | 1 node | 58.7 GB | 61.4 GB | 65% | ~1.4 GB |

  So 32M fits on one node at bsz 16.
- **Throughput:**

  | | Overall | First 50k | Training time | Job time |
  |---|---|---|---|---|
  | 4 nodes | 43.7 images/s | 32.6 | 76 min | 1h21m |
  | 1 node | 14.1 images/s | 10.9 | 3h57m | 4h03m |

  That's 3.1x the speed for 4x the GPUs. On one node, a 4-5 h limit is enough;
  the 1-node job's 6h limit was about 2h too generous.

## Rubble on single GPUs: LiteGS and MCMC (`~/LiteGS/compare_rubble.sbatch`)

Setup (job 4965796): one run per GH200 on one node, all 4 GPUs.
- Runs: LiteGS 32M, MCMC 32M, LiteGS 10M, MCMC 10M.
- Matched to Grendel: the same data, Grendel's llffhold-83 split (21 test views),
  full resolution, densification until about 51k images, the default 30k position
  LR decay, and 60 epochs = 99k images (Grendel ran 200k; its 100k test PSNR is
  27.18 on 4 nodes and 26.86 on 1 node).
- Each method kept its own densification (LiteGS target ramp with opacity decay;
  MCMC 5% growth to `cap_max`, relocation, no reset).
- In-memory patches (`~/LiteGS/scripts/run_patched.py`, no repo edits):
  - LiteGS images streamed from CPU memory, since `device_preload` would put
    79 GB on the GPU and can't be switched off on the CLI;
  - MCMC images stored as uint8, bit-identical (float32 would be 318 GB of host
    memory per process);
  - MCMC split set via `llffhold`.

**Result: only LiteGS 10M completed.**

| Run | Outcome | Peak GPU | Max host RSS |
|---|---|---|---|
| LiteGS 32M | crashed at ~16.8M: `torch.multinomial` limit of 2^24 categories (`litegs/training/densify.py:307`) | 24 GB | 80 GB |
| MCMC 32M | GPU OOM at iteration 3.8k (~8M Gaussians, still growing) | 79 GB | 184 GB |
| LiteGS 10M | **completed**: 25.74 test PSNR, 0.765 SSIM, 0.383 LPIPS; 27.40 train | 44 GB | 111 GB |
| MCMC 10M | GPU OOM at iteration 3.4k (in SSIM, 182 MB with 27 GB "free") | 66 GB | 184 GB |

- **Host memory spilled into GPU memory, a job-design error.** A GH200 node has
  4 x ~120 GB of LPDDR (NUMA nodes 0-3). The 856 GB that `free` and Grendel's logs
  report also counts the GPUs' 4 x 96 GB of HBM, which Linux exposes as NUMA nodes
  4/12/20/28.
  - The four runs peaked at about 560 GB of host memory together. Each MCMC
    process kept all decoded PIL images alive (184 GB RSS) besides its uint8
    copies.
  - Pages beyond LPDDR land in HBM and compete with CUDA. That explains the MCMC
    OOMs with tens of GB reported free, and about 23 GB on each MCMC GPU
    belonging to neither process.
  - So both MCMC OOMs are at least partly an artefact of the layout. The rerun
    (below) shows the real cause is a rasterizer limit.

### Rerun (`~/LiteGS/compare_rubble_rerun.sbatch`, job 4970777)

Fixes:
- host memory: each run bound to its Grace with `numactl --cpunodebind=L
  --membind=0,1,2,3`, so nothing lands in HBM, and MCMC frees PIL images while
  loading;
- LiteGS: `torch.multinomial` above 2^24 replaced with Gumbel-top-k (same
  distribution; checked on a 20M draw);
- MCMC: `torch.load(weights_only=False)` so `--start_checkpoint` works.

Runs: LiteGS 32M, LiteGS 20M, MCMC 32M (10k-iteration memory probe), MCMC 10M.

| Run (60 epochs = 99k images) | Test PSNR / SSIM / LPIPS | Train PSNR | Peak GPU | Host RSS | Training |
|---|---|---|---|---|---|
| LiteGS 10M (first job) | 25.74 / 0.765 / 0.383 | 27.40 | 44 GB | 111 GB | 53 min |
| LiteGS 20M | 26.07 / 0.780 / 0.359 | 27.95 | 46 GB | 143 GB | 64 min |
| **LiteGS 32M** | **26.36 / 0.787 / 0.348** | 28.14 | **56 GB** | 182 GB | 76 min |
| MCMC 32M, MCMC 10M | crashed at iteration 4800 (both) | — | 89 / 92 GB | 81 GB | — |
| *Grendel EXP 7 args, 100k images* | *27.18 (4 nodes) / 26.86 (1 node)* | — | — | — | — |
| *Grendel EXP 7 args, 200k images* | *27.71 / 27.50* | — | — | — | — |

- **LiteGS fits Grendel's 32M count on one 95 GB GPU** (56 GB peak), with images
  streamed from host memory.
  - Gains about 0.3 dB per count step (10M to 20M to 32M).
  - At 32M / 99k images it's 0.8 dB below Grendel at 32M / 100k (27.18 on 4 nodes;
    0.5 dB below the 1-node 26.86). Same count, data and split; each method uses
    its own densification.
  - Fast: 76 min on one GPU for 99k images (Grendel: 76 min on 16 GPUs for 200k).
  - Host memory grows with the count too (111, 143, 182 GB RSS at 10M, 20M,
    32M), beyond the 79 GB of images.
- **MCMC (stock 3DGS rasterizer) can't train full-resolution Rubble on one GPU.**
  - The rasterizer counts Gaussian-tile pairs per view in a 32-bit `int`
    (`num_rendered`, `diff-gaussian-rasterization/cuda_rasterizer/rasterizer_impl.cu:281`).
    Past 2^31 (~2.1 billion pairs in one 4591x3436 view, 61.7k tiles) it overflows,
    and the binning buffer request becomes ~10^6 GiB.
  - The first run's 48.7 GB request was this list just under the limit (~2^31 x
    24 B).
  - Both runs crashed at iteration 4800, at ~10M Gaussians and 78-89 GB of GPU
    memory. Same seed means same view order, so it's deterministic, and a plain
    retry fails identically.
  - A 64-bit counter wouldn't help either: the binning at 2^31 pairs alone is
    ~48 GB.
  - LiteGS (cluster culling) and Grendel (each GPU renders a slice of the image)
    don't hit this.
  - Decision: MCMC is skipped at 4K Rubble. The options were rendering each view
    in strips through the wrapper, or half resolution (`-r 2`), which breaks
    matching with the 4K runs.
- **Host-memory fix confirmed:** MCMC RSS fell from 184 GB to 81 GB. With LiteGS 32M
  at 182 GB, the four runs together still reached about 487 GB, i.e. the whole
  LPDDR. Plan at most ~3 such runs per node.
- **For the CPU-streaming (TideGS) question:**
  - Images already stream fine (LiteGS, Grendel), and 32M Gaussians fit on one GPU
    with LiteGS. So storing images or Gaussians isn't the bottleneck at this scale.
  - What breaks is per-view rendering in the stock 3DGS rasterizer (tile-pair list
    over 2^31 / ~48 GB for one 4K view). CPU streaming helps only if it also bounds
    that, e.g. by rendering the view in tiles or slices.
  - Each GPU has only ~120 GB of LPDDR next to it, and LiteGS 32M already used
    182 GB of host RSS, so streaming more from CPU memory is tight on a full node.

## 3DGS-MCMC on truck (baseline comparison)

Setup: `~/3dgs-mcmc` (ubc-vision/3dgs-mcmc), its own venv
`/capstor/scratch/cscs/scurdin/venvs/mcmc` (the rasterizer fork adds a relocation
kernel, so it can't share the taming venv). Job 4814700, 1 GPU, the paper's
`configs/truck.json` (resolution 1, `cap_max` 2.6M), `--init_type sfm --eval`.
Images are stored at 979x546, the same as the Grendel truck run.

- **+1.06 dB test PSNR over Grendel with about the same count:** 26.46 against 25.40,
  with 2.60M Gaussians against 2.48M. Both use `--eval` with the default every-8th
  split. It's 1 GPU against 4 at bsz 4, so the comparison is "MCMC against default
  3DGS densification", not a like-for-like systems comparison.
- **It hits the cap exactly, and early.** Growth is `min(cap, 1.05 x current)` every
  100 iterations, with no pruning (dead Gaussians are relocated, not deleted). From
  136k SfM points, 2.6M takes 61 growth steps, so the cap is reached at about
  iteration 6.6k. The 7k checkpoint already has 2,600,000, and so does the final model.
- **Speed follows the count, then stays flat:** about 100 it/s at 1k, 65 it/s at 3k,
  40 it/s at 5k, then 25-27 it/s from about 6.7k to the end. So about 90% of the run
  happens at the full count. For budget-matched comparisons, MCMC's cost is
  "`cap_max` Gaussians for almost all iterations". Vanilla-style densification
  reaches its final count much later.
- **Still improving at 30k:** test PSNR went from 23.51 at 7k to 26.46 at 30k, and the
  loss kept falling to the end (about 0.07 at 7k, 0.05 at 10-15k, 0.035 at 25-30k).
  The train-test gap is 2.0 dB (28.49 train on 5 views).
- **Config quirk:** `train.py` applies the `--config` JSON after parsing the command
  line, so JSON keys (`resolution`, `cap_max`) override CLI flags. `--iterations` and
  `--densify_until_iter` aren't in the JSONs, so they can be set on the command line.

## Profiling: where Grendel's time goes (from the existing timer logs)

Source: the `--enable_timer` logs of the two authors'-EXP-7 Rubble runs (one
step sampled every 1000 images, each stage timed between `cuda.synchronize`
calls), by `profiling/analyze_timers.py`. Per optimizer step (bsz 16), rank 0,
32M Gaussians after densification:

| Stage | 4 nodes (16 GPUs) | 1 node (4 GPUs) |
|---|---|---|
| backward (render + preprocess backward) | 222 ms (67%) | 738 ms (70%) |
| forward render | 42 ms (13%) | 161 ms (15%) |
| forward all-to-all | 30 ms (9%) | 35 ms (3%) |
| loss (L1 + PyTorch SSIM) | 20 ms (6%) | 74 ms (7%) |
| optimizer, preprocess forward, camera loading | each under 2% | each under 2% |
| **sum / wall clock** | **332 / 324 ms** (49 images/s) | **1047 / 1025 ms** (15.6 images/s) |

- **The timers cover the whole step.** The stage sums are within 2-3% of the
  end2end wall time, so there's no hidden Python overhead between stages.
- **Backward is 5x the forward render.** In stock 3DGS it's usually 2-3x. So
  the backward rasterizer is the first target.
- **Load imbalance is small.** Backward max/mean over ranks is 1.01 (4 GPUs)
  and 1.04 (16 GPUs); forward render is 1.05 and 1.18. So the all-to-all time
  is mostly real communication, with some waiting on the slowest renderer at 16 GPUs.
- **GPU time per image:** about 256 GPU-ms on 1 node and 324 on 4 nodes. LiteGS
  averaged 46 GPU-ms over its whole 32M run (99k images on 1 GPU in 76 min,
  densification phase included), so it's at least 5.5x more GPU-efficient.
- **The densification phase (first 50k) is slower per step despite fewer
  Gaussians:** 1474 ms against 1025 ms on 1 node. Densification itself is
  about 170 ms per step (densify-and-prune runs on 16% of steps at bsz 16 and
  takes about 1 s each time). Every other stage is slower too: preprocess
  119 ms against 11, all-to-all 119 against 35, render 285 against 161. Not
  explained yet.
- **Sampling bias to know about:** densify-and-prune falls in half of the
  sampled densification-phase steps but runs on only 16% of all steps. A plain
  average over the samples overstates it about 3x; the script corrects for this.

Kernel-level profiles of Grendel and LiteGS (nsys and ncu) are in
`profiling.md`. Headline: LiteGS is 6.3x faster per image on one GPU. Most of
the gap is Grendel's render backward (8.6x), SSIM (12x) and dense Adam.

## Grendel behaviour to know about

- **Training schedule vs `--densify_until_iter`:**
  - Opacity resets follow it: `opacity_reset_until_iter` defaults to
    `densify_until_iter + bsz`.
  - SH degree does not; it still reaches 3 at 3k.
  - The position LR decays over `position_lr_max_steps` (fixed at 30k), not over
    `--iterations`. After that it sits at its final value, 100x lower. Don't stretch
    it with large batches: on Rubble at bsz 16, stretching it to 200k made training
    diverge during densification, and the default 30k reproduced the paper's PSNR.
- **All schedule intervals count images, not optimizer steps.** This covers
  densification, opacity reset, SH increase and the LR decay. Larger batches therefore
  mean fewer steps between events: at bsz 16, the default opacity reset (3000) happens
  every 187 steps. The authors' Rubble scripts use `--opacity_reset_interval 9000`
  (562 steps), and that setting decided the Rubble count (20M against 32M).
- **Runs aren't bit-reproducible.** Expect about ±0.5% in count and ±0.2-0.3 dB in test
  PSNR (21 views) between two runs, even on the same GPUs. Sources: `atomicAdd`
  summation order in the rasterizer backward, different pixel slicing and sharding
  across GPU counts (different float summation order), per-rank random draws for
  splits and random redistribution. Densification's yes/no threshold amplifies these.
  Same-bsz runs on 1 and 4 nodes matched in loss to 3-4 decimals.
- **The model is sharded.** Each rank saves `point_cloud_rk<N>_ws<world size>.ply` with its share of
  the Gaussians. The total is the sum over shards, and the log's "Now num of 3dgs" is
  per rank. Grendel's own loader (`distributed_load_ply`) concatenates the shards.
  External viewers need them merged.
- **Boolean flags can't be switched off from the command line.** They're `store_true`
  with the default as the value, so settings that default to `True` stay on,
  e.g. `distributed_save` (no single-file gather at save).
- **No downsampling option:** Grendel trains at the stored resolution; use `--images`
  to point at a downscaled folder. The zipnerf-undistorted `images_{2,4,8}` folders
  contain only one image each, so those would have to be generated.
- **Images are only preloaded to GPU if under 10 GB**
  (`--preload_dataset_to_gpu_threshold`). Alameda (23 GB) stays in host memory and is
  broadcast from rank 0; that path worked.

## Setup / cluster gotchas

- **Submodules:** they use SSH URLs, so clone with
  `git -c url."https://github.com/".insteadOf="git@github.com:" submodule update --init --recursive`.
- **Launcher:** use `python -m torch.distributed.run`, not `torchrun`. The `torchrun`
  on PATH is the uenv's, runs outside the venv, and can't import the built extensions.
- **gsplat:** it's imported at startup even though it isn't the default backend, so it
  must be built. It's installed with `--no-deps` to keep the uenv's torch.
- **Local patches** (uncommitted in `~/Grendel-GS`):
  - `train_internal.py`: crashed at the first evaluation without `--eval` (`len(None)`
    on the test cameras); a missing test set now counts as empty.
  - `utils/general_utils.py`: `weights_only=False` in the three checkpoint
    `torch.load` calls. Since PyTorch 2.6 the default refuses Grendel's checkpoints
    (they contain a numpy scalar), so every resume failed.
  - `arguments/__init__.py`, `scene/gaussian_model.py`: `--adam_betas_mode`
    (`pow`, default = main's `beta**bsz`; `linear` = the paper-era
    `max(0.5, 1 - (1 - beta) * bsz)`).
- **Multi-node:** one `python -m torch.distributed.run` per node (`srun` with 1 task
  per node), `--nnodes $SLURM_NNODES --node-rank $SLURM_NODEID` and a static
  rendezvous on the first node. The uenv already sets the NCCL/libfabric variables.
  Worked first time.
- **Reusing an output folder resumes the old run.** With `--auto_start_checkpoint`, a
  job pointed at a folder with `checkpoints/` continues from the latest one (that's
  how a `train_rubble_4n` rerun failed). Use a new `OUT` for a fresh run.
- **Host memory is ~4 x 120 GB, not 856 GB.** The rest of what `free` shows is GPU
  HBM exposed as NUMA nodes 4/12/20/28 (`numactl -H`). Host allocations beyond
  LPDDR spill into HBM and cause GPU OOMs. For several big-data runs on one node,
  bind each with `numactl --cpunodebind=<its GPU's node> --membind=0,1,2,3` and keep
  the summed RSS under ~480 GB. GPU *i* sits next to NUMA node *i*
  (`nvidia-smi topo -m`).
- **Queue:** 4-node jobs waited about 14 h (priority, mostly fair-share; only the
  `normal` QOS). Users can't raise priority; shorter time limits help backfill.
- **One-off crash:** a single CUDA illegal memory access at about iteration 24 on
  node nid005669. It didn't reproduce on 3 other nodes; exclude that node if it
  recurs.
- **Checkpoint-sort bug:** `sort -t_ -k2 -n` to find the newest `iteration_*` dir breaks
  on underscores in the output path and picked the 7k checkpoint. Use `sort -V`. Fixed
  in `train_truck.sbatch` and taming's `train_alameda.sbatch`; the 630,814 count
  logged by the taming alameda job is the 7k model, not the final one.

## Open questions / next runs

1. **Isolate the +3 dB:** default densification with 100k iterations and
   `--position_lr_max_steps 100000`. That shows how much comes from training longer
   alone.
2. **Test the resolution hypothesis:** generate a 4x-downscaled alameda (about 697x396)
   and compare Gaussian growth with the same settings.
3. **Push the alameda count further:** first a longer `--opacity_reset_interval`
   (9000, as in the authors' Rubble scripts; there too, each reset pruned most of the
   growth), then the paper's most aggressive row (`0.00008 / 0.0016`) or a lower
   `--densification_interval`. Memory leaves plenty of room.
4. **Add a held-out split (`--eval`)** so PSNR measures generalisation, not fit to the
   training views.
5. **Find why taming stays at 2.4% of its budget** on full-resolution alameda.
6. ~~Rubble divergence~~: done. It was the stretched position LR (see "Rubble
   attempt 2").
7. ~~`expandable_segments`~~: done. Reserved/allocated went from 1.81 to 1.07.
8. ~~Rubble count gap~~: done. The authors' EXP 7 arguments give 32.0M / 27.71 on
   4 nodes and 31.9M / 27.50 on 1 node (see "Rubble: authors' EXP 7 arguments").
   The missing input was `--opacity_reset_interval 9000`. Source: the repo's `neurips`
   branch, `final_scripts/rub_16g_*.sh` (one script per Table 4 row; EXP 7 =
   `rub_16g_b.sh`). Remaining small questions:
   - does `--adam_betas_mode linear` (the paper-era β1 0.5) change PSNR?
   - how much of the +0.4-0.65 dB is data or code version, as opposed to noise
     (repeat runs)?
   - re-evaluate on Mega-NeRF's official 21 test images to remove the split caveat.
9. **MCMC on full-resolution alameda** with a large `cap_max` (e.g. 5-10M). MCMC's
   growth doesn't depend on gradient thresholds or opacity-reset pruning. So if it
   reaches the cap and gains PSNR, that confirms the densification criteria (not
   capacity) are what stall Grendel and taming there (items 3 and 5).
10. ~~Single-GPU Rubble at Grendel's count~~: done (see "Rubble on single GPUs").
    LiteGS fits 32M in 56 GB and reaches 26.36, 0.8 dB below Grendel at 100k
    images. MCMC can't do 4K Rubble on one GPU (rasterizer tile-pair limit) and is
    skipped there. Follow-ups:
    - LiteGS to 200k images, to compare with Grendel's final 27.71 / 27.50;
    - if TideGS stays a candidate, check whether it bounds per-view rendering
      memory (where MCMC broke), not just image/Gaussian storage.


Ideally we have a non gradient based repo like MCMC or LiteGS
with scalability like grendel or splaxel
and cpu memory streaming like tidegs