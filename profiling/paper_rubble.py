"""Grendel's Rubble scalability table (Zhao et al., ICLR 2025, Table 4) against
the faster backend: parse paper_rubble.sbatch runs, write a CSV with per-EXP
means and 95% confidence intervals, and plot test PSNR and training time over
the Gaussian count.

    python profiling/paper_rubble.py [OUTPUT_ROOT] [--out DIR]

Run dirs: OUTPUT_ROOT/rubble_fast_<threshold|budget...>_paper_exp<E>_s<S>_<job>.
CIs: Student t on each EXP's own runs, and on the standard deviation pooled
over all EXPs of a variant (run-to-run noise assumed independent of N).
"""

import argparse
import csv
import glob
import os
import re

import numpy as np

# two-sided 95% Student t quantiles (no scipy dependency); df > 30: 1.96-2.04
T975 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365,
        8: 2.306, 9: 2.262, 10: 2.228, 11: 2.201, 12: 2.179, 13: 2.160,
        14: 2.145, 15: 2.131, 16: 2.120, 17: 2.110, 18: 2.101, 19: 2.093,
        20: 2.086, 24: 2.064, 30: 2.042}


def t975(df):
    if df > 30:
        return 2.0
    return T975[min(k for k in T975 if k >= df)]  # next tabulated df: conservative

ROOT = "/capstor/scratch/cscs/scurdin/output"

# Table 4: EXP -> (Gaussians, test PSNR)
PAPER = {
    1: (2114045, 24.84), 2: (5793396, 25.85), 3: (9173931, 26.14),
    4: (11168630, 26.28), 5: (15754744, 26.61), 6: (21177774, 26.91),
    7: (30474202, 27.06), 8: (40397406, 27.28),
}
# References at EXP 7 (insights.md). In-training eval on 16 of 21 test views;
# with seed 0 every run drew the same 16, which excludes three of the four
# hardest views (+0.55-0.85 dB against all 21; eval_ply.sbatch, job 5303581)
GRENDEL_1N = (31890301, 27.50, 237.0)  # default backend, 1 node, job 4950985
GRENDEL_4N = (31985136, 27.71)         # default backend, 4 nodes, job 4950519
# the same 1-node run at 150k images (its last surviving checkpoint) re-scored
# on all 21 views (eval_ply.sbatch, job 5303996); in-training it reported 26.34
GRENDEL_1N_150K = (31890301, 26.15)
# (Table 10's 51 min on 4 A100 is Rubble downsampled 4x, Section 5.3: not comparable)
# Table 7: steady-state throughput (images/s) on a converged 35M model, A100;
# best batch size per GPU count. 200k images at that rate is an upper bound
# on a full run (densification runs at lower counts). No end-to-end 4K times.
PAPER_TABLE7_N = 35e6
PAPER_TABLE7 = [("4 GPUs, bsz 4", 7.28), ("16 GPUs, bsz 4", 25.18), ("32 GPUs, bsz 64", 38.03)]

RUN_RE = re.compile(r"rubble_fast_(threshold|budget\w*?)_paper_exp(\d)_s(\d+)_(\d+)$")


def parse_run(d):
    log = os.path.join(d, "python_ws=4_rk=0.log")
    if not os.path.exists(log):
        return None
    psnr = time_s = views = None
    with open(log) as f:
        for line in f:
            m = re.search(r"Evaluating test: L1 \S+ PSNR (\S+)(?: \((\d+) views\))?", line)
            if m:
                psnr, views = float(m.group(1)), m.group(2)
            m = re.search(r"end2end total_time: (\S+) s", line)
            if m:
                time_s = float(m.group(1))
    plys = sorted(glob.glob(os.path.join(d, "point_cloud", "iteration_*")),
                  key=lambda p: int(p.rsplit("_", 1)[1]))
    n = 0
    if plys:
        for ply in glob.glob(os.path.join(plys[-1], "point_cloud_rk*_ws4.ply")):
            with open(ply, "rb") as f:
                head = f.read(4096).decode("latin-1")
            n += int(re.search(r"element vertex (\d+)", head).group(1))
    if psnr is None or time_s is None or n == 0:
        return None
    return dict(n=n, psnr=psnr, time_min=time_s / 60, views=views)


def ci(x, sd=None, df=None):
    """Half-width of the 95% CI of the mean of x (own or pooled sd)."""
    x = np.asarray(x)
    if sd is None:
        if len(x) < 2:
            return float("nan")
        sd, df = x.std(ddof=1), len(x) - 1
    return t975(df) * sd / np.sqrt(len(x))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root", nargs="?", default=ROOT)
    ap.add_argument("--out", default="profiling/paper_rubble")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    runs = []
    for d in sorted(glob.glob(os.path.join(a.root, "rubble_fast_*_paper_exp*"))):
        m = RUN_RE.search(d)
        r = m and parse_run(d)
        if not r:
            print("skipped (incomplete):", d)
            continue
        variant = "threshold" if m.group(1) == "threshold" else "budget"
        runs.append(dict(variant=variant, exp=int(m.group(2)), seed=int(m.group(3)),
                         job=m.group(4), dir=d, **r))
    with open(os.path.join(a.out, "runs.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(runs[0]) if runs else ["dir"])
        w.writeheader()
        w.writerows(runs)

    summary = []
    for variant in sorted({r["variant"] for r in runs}):
        vr = [r for r in runs if r["variant"] == variant]
        exps = sorted({r["exp"] for r in vr})
        # pooled sd over EXPs with >= 2 runs
        pooled = {}
        for key in ("psnr", "time_min"):
            ss = df = 0
            for e in exps:
                x = np.array([r[key] for r in vr if r["exp"] == e])
                if len(x) > 1:
                    ss += ((x - x.mean()) ** 2).sum()
                    df += len(x) - 1
            pooled[key] = (np.sqrt(ss / df), df) if df else (float("nan"), 0)
        for e in exps:
            er = [r for r in vr if r["exp"] == e]
            row = dict(variant=variant, exp=e, runs=len(er),
                       paper_n=PAPER[e][0], paper_psnr=PAPER[e][1])
            for key in ("n", "psnr", "time_min"):
                x = [r[key] for r in er]
                row[key] = np.mean(x)
                row[key + "_ci"] = ci(x)
                if key in pooled:
                    row[key + "_ci_pooled"] = ci(x, *pooled[key]) if pooled[key][1] else float("nan")
            row["psnr_sd_pooled"], row["psnr_df_pooled"] = pooled["psnr"]
            summary.append(row)
    with open(os.path.join(a.out, "summary.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0]) if summary else ["exp"])
        w.writeheader()
        for row in summary:
            w.writerow({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()})
    for row in summary:
        print("{variant:9s} EXP {exp}  runs {runs}  N {n:12,.0f} (paper {paper_n:12,})  "
              "PSNR {psnr:.2f} ± {psnr_ci_pooled:.2f} (own ± {psnr_ci:.2f}; paper {paper_psnr:.2f})  "
              "time {time_min:.1f} ± {time_min_ci_pooled:.1f} min".format(**row))
    plot(summary, runs, a.out)


def plot(summary, runs, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.ticker

    # dataviz reference palette, categorical slots 1-3 (light mode)
    PAPER_C, OURS_C, BUDGET_C, REF_C = "#2a78d6", "#eb6834", "#1baf7a", "#52514e"
    INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"
    plt.rcParams.update({
        "font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
        "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False,
        "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
        "grid.linewidth": 0.6, "legend.frameon": False,
    })
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.5, 4.4), layout="constrained")

    px = np.array([v[0] for v in PAPER.values()]) / 1e6
    py = np.array([v[1] for v in PAPER.values()])
    ax1.plot(px, py, "-o", color=PAPER_C, lw=2, ms=6, label="Grendel paper (Table 4, 16 A100)")

    styles = {"threshold": (OURS_C, "-s", "faster, authors' thresholds"),
              "budget": (BUDGET_C, "-D", "faster, --budget = paper N")}
    for variant, (c, fmt, label) in styles.items():
        rows = [r for r in summary if r["variant"] == variant]
        if not rows:
            continue
        n = np.array([r["n"] for r in rows]) / 1e6
        nci = np.nan_to_num([r["n_ci"] for r in rows]) / 1e6
        y = np.array([r["psnr"] for r in rows])
        yci = np.nan_to_num([r["psnr_ci_pooled"] for r in rows])
        nruns = max(r["runs"] for r in rows)
        ax1.errorbar(n, y, yerr=yci, xerr=nci, fmt=fmt, color=c, lw=2, ms=6, capsize=3,
                     label=f"{label} (mean, 95% CI, {nruns} runs)")
        vr = [r for r in runs if r["variant"] == variant]
        ax1.scatter([r["n"] / 1e6 for r in vr], [r["psnr"] for r in vr], s=10,
                    color=c, alpha=0.35, linewidths=0, zorder=1)
        t = np.array([r["time_min"] for r in rows])
        tci = np.nan_to_num([r["time_min_ci_pooled"] for r in rows])
        ax2.errorbar(n, t, yerr=tci, fmt=fmt, color=c, lw=2, ms=6, capsize=3,
                     label=f"{label}, 1 node (4 GH200)")

    ax1.scatter([GRENDEL_1N[0] / 1e6, GRENDEL_4N[0] / 1e6], [GRENDEL_1N[1], GRENDEL_4N[1]],
                marker="^", s=40, facecolors="none", edgecolors=REF_C, linewidths=1.5,
                label="default Grendel, EXP 7 (biased 16-view eval)", zorder=3)
    ax1.scatter([GRENDEL_1N_150K[0] / 1e6], [GRENDEL_1N_150K[1]], marker="^", s=40, color=REF_C,
                label="default Grendel, EXP 7 at 150k images (all 21 views)", zorder=3)
    ax1.set_xlabel("Gaussians (millions)")
    ax1.set_ylabel("Test PSNR (dB)")
    ax1.set_title("Quality", loc="left", color=INK)
    ax1.legend(loc="lower right", fontsize=7.5)

    ax2.scatter([GRENDEL_1N[0] / 1e6], [GRENDEL_1N[2]], marker="^", s=40, facecolors="none",
                edgecolors=REF_C, linewidths=1.5, label="default Grendel, 1 node (4 GH200), EXP 7, measured")
    tx = [PAPER_TABLE7_N / 1e6] * len(PAPER_TABLE7)
    ty = [200e3 / rate / 60 for _, rate in PAPER_TABLE7]
    ax2.scatter(tx, ty, marker="o", s=40, facecolors="none", edgecolors=PAPER_C, linewidths=1.5,
                label="Grendel paper, A100: 200k images at Table 7 rate (35M)")
    for (cfg, _), y in zip(PAPER_TABLE7, ty):
        ax2.annotate(cfg, (tx[0], y), xytext=(-6, 0), textcoords="offset points",
                     ha="right", va="center", fontsize=7, color=MUTED)
    ax2.set_yscale("log")
    ax2.set_yticks([10, 20, 50, 100, 200, 500])
    ax2.yaxis.set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax2.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax2.set_xlabel("Gaussians (millions)")
    ax2.set_ylabel("Training time, 200k images (min, log)")
    ax2.set_title("Training time", loc="left", color=INK)
    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), fontsize=7.5)
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(out, f"paper_rubble.{ext}"), dpi=200)
    print("wrote", os.path.join(out, "paper_rubble.png"))


if __name__ == "__main__":
    main()
