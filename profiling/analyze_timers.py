"""Per-stage time breakdown from Grendel's --enable_timer logs.

    python analyze_timers.py <model_path> [<model_path> ...]

Reads python_time_ws=<W>_rk=<R>.log from each model path (one step sampled
every --log_interval images, timed with cuda.synchronize around each stage)
and prints, per training phase:
  - mean ms per optimizer step for each top-level stage, rank 0, with
    densify-and-prune and reset-opacity amortized at their true rate rather
    than their rate in the sample (see below);
  - the spread of each stage across ranks (min / max of the per-rank means);
  - per-step load imbalance: max / mean over ranks of render forward +
    backward, the time a rank's peers wait in the next collective.
Also compares the sum of the stage means with the end2end wall time, i.e. how
much of the step the timers don't cover.

Sampling bias: the sampled steps are those whose image window [it, it+bsz)
contains a multiple of log_interval (+1). Densification runs on steps whose
window contains a multiple of densification_interval, a fraction
bsz / densification_interval of all steps (0.16 at bsz 16, interval 100), but
it lands in half of the samples. So densify_and_prune is scaled to that true
rate instead of averaged over the samples. Opacity resets are rarer still
(every opacity_reset_interval images).
"""
import collections
import glob
import json
import os
import re
import sys

LINE = re.compile(r"iter (\d+), TimeFor '([^']+)': ([\d.]+) ms")
END2END = re.compile(r"end2end total_time: ([\d.]+) s, iterations: (\d+)")

# Stages timed inside another stage (excluded from the step sum)
NESTED = {
    "load_gt_image_to_gpu", "scatter_gt_image",  # in load_cameras
    "prepare_image_rect_and_mask", "prepare_gt_image", "local_loss_computation",  # in loss_computation
    "densification_update_stats", "densify_and_prune", "redistribute_gaussians", "reset_opacity",  # in densification
}
# Run on a known fraction of steps; amortized at that rate
PERIODIC = {"densify_and_prune", "reset_opacity"}


def load_rank(path):
    steps = collections.defaultdict(dict)
    with open(path) as f:
        for m in LINE.finditer(f.read()):
            steps[int(m[1])][m[2]] = float(m[3])
    return steps


def main(model_path):
    args = json.load(open(os.path.join(model_path, "args.json")))
    bsz = args["bsz"]
    files = glob.glob(os.path.join(model_path, "python_time_ws=*_rk=*.log"))
    ws = int(re.search(r"ws=(\d+)", files[0])[1])
    ranks = {int(re.search(r"rk=(\d+)", f)[1]): load_rank(f) for f in files}
    densify_from, densify_until = args["densify_from_iter"], args["densify_until_iter"]
    densify_rate = bsz / args["densification_interval"]
    reset_rate = bsz / args["opacity_reset_interval"]

    phases = [
        (f"densifying ({densify_from}-{densify_until})", densify_from, densify_until),
        (f"after densification ({densify_until}-100000)", densify_until, 100000),
        ("late (100000-end)", 100000, 10**12),
    ]
    print(f"\n=== {model_path}\n    ws={ws}, bsz={bsz}, {len(ranks[0])} sampled steps per rank")

    for name, lo, hi in phases:
        per_rank = {}  # rank -> stage -> mean ms per step
        for rk, steps in ranks.items():
            its = [it for it in steps if lo <= it < hi]
            if not its:
                continue
            sums = collections.Counter()
            for it in its:
                sums.update(steps[it])
            means = {k: v / len(its) for k, v in sums.items()}
            # periodic stages: mean cost when they run x true rate
            for k in PERIODIC:
                n = sum(k in steps[it] for it in its)
                if n:
                    rate = densify_rate if k == "densify_and_prune" else reset_rate
                    in_lo, in_hi = max(lo, densify_from), min(hi, densify_until)
                    frac = max(0, in_hi - in_lo) / (hi - lo) if hi < 10**12 else 0
                    corrected = sums[k] / n * rate * min(1, frac or 1)
                    means["densification"] += corrected - means[k]
                    means[k] = corrected
            per_rank[rk] = (means, len(its))
        if not per_rank:
            continue
        r0, n0 = per_rank[0]
        total = sum(v for k, v in r0.items() if k not in NESTED)
        print(f"\n  {name}: {n0} samples, {total:.0f} ms/step on rank 0"
              f" = {1000 * bsz / total:.1f} images/s")
        print(f"  {'stage':40s} {'rank 0':>9s} {'share':>6s}  {'min..max over ranks':>20s}")
        order = sorted(r0, key=lambda k: -r0[k])
        for k in order:
            if r0[k] < 0.5 and k not in PERIODIC:
                continue
            vals = [m.get(k, 0.0) for m, _ in per_rank.values()]
            tag = "  (in parent)" if k in NESTED else ""
            print(f"  {k:40s} {r0[k]:8.1f}ms {100 * r0[k] / total:5.1f}%"
                  f"  {min(vals):8.1f}..{max(vals):8.1f}{tag}")

        # per-step imbalance of the compute that precedes a collective
        if ws > 1:
            ratios = []
            common = set.intersection(*(
                {it for it in ranks[rk] if lo <= it < hi} for rk in ranks))
            for it in common:
                for stage in ("forward_render_gaussians", "backward"):
                    t = [ranks[rk][it].get(stage) for rk in ranks]
                    if None not in t and sum(t) > 0:
                        ratios.append((stage, max(t) / (sum(t) / len(t))))
            for stage in ("forward_render_gaussians", "backward"):
                r = sorted(x for s, x in ratios if s == stage)
                if r:
                    print(f"  imbalance {stage}: max/mean over ranks, median {r[len(r) // 2]:.2f},"
                          f" p90 {r[int(0.9 * (len(r) - 1))]:.2f}")

    # timer coverage: stage sums vs wall clock
    log = os.path.join(model_path, f"python_ws={ws}_rk=0.log")
    if os.path.exists(log):
        marks = [(int(m[2]), float(m[1])) for m in END2END.finditer(open(log).read())]
        prev_it, prev_t = 1, 0.0
        print("\n  wall clock (end2end, excludes eval/saving):")
        for it, t in marks:
            print(f"    images {prev_it:>6d}-{it:<6d}: {1000 * (t - prev_t) / ((it - prev_it) / bsz):7.0f} ms/step,"
                  f" {(it - prev_it) / (t - prev_t):5.1f} images/s")
            prev_it, prev_t = it, t


if __name__ == "__main__":
    for p in sys.argv[1:]:
        main(p.rstrip("/"))
