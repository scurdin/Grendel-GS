"""Summary of profile_model_swap.sbatch: each renderer (Grendel, LiteGS) on
each 32M model (Grendel's, LiteGS's), frozen.

    python summarize_model_swap.py <out dir> <n_train>

Per run: time per view (forward + loss + backward, no optimizer step),
Gaussian-tile pairs per view, Grendel's Gaussian-pixel steps per view, test
PSNR of the loaded model, and GPU kernel time by category (nsys).
"""
import os
import re
import statistics as st
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from compare_kernels import CATEGORIES, load as load_kernels  # noqa: E402

RUNS = [
    ("G_on_G", "Grendel", "Grendel's"),
    ("G_on_L", "Grendel", "LiteGS's"),
    ("L_on_L", "LiteGS", "LiteGS's"),
    ("L_on_G", "LiteGS", "Grendel's"),
]
GRENDEL_SKIP, GRENDEL_NSYS_FROM, GRENDEL_NSYS_STEPS = 50, 300, 30
LITEGS_NSYS_STEPS = 40


def stem(name):
    return os.path.splitext(name)[0]


def grendel(run_dir):
    out = {}
    t = [float(l.split()[1]) for l in open(f"{run_dir}/step_times_ws=1_rk=0.log")]
    d = [t[i] - t[i - 1] for i in range(1, len(t) - 1)  # last step saves the model
         if i > GRENDEL_SKIP and not GRENDEL_NSYS_FROM <= i <= GRENDEL_NSYS_FROM + GRENDEL_NSYS_STEPS + 1]
    out["ms"] = 1000 * st.median(d)
    pairs, contrib = {}, {}
    for line in open(f"{run_dir}/render_work_ws=1_rk=0.log"):
        _, name, p, c = line.split()
        pairs[stem(name)] = int(p)
        if int(c) >= 0:  # -1: not logged (gsplat backend)
            contrib[stem(name)] = int(c)
    out["pairs"], out["contrib"] = pairs, contrib
    m = re.findall(r"Evaluating test: L1 \S+ PSNR (\S+)", open(f"{run_dir}/python_ws=1_rk=0.log").read())
    out["psnr"] = float(m[0]) if m else None
    return out


def litegs(run_dir, n):
    out = {}
    t = [float(l.split()[1]) for l in open(f"{run_dir}/step_times.log")]
    if len(t) > 2 * n:  # epoch 61 = views n..2n-1 (60 is warm-up)
        out["ms"] = 1000 * (t[2 * n] - t[n]) / n
    pairs = {}
    if os.path.exists(f"{run_dir}/pairs.log"):
        for line in open(f"{run_dir}/pairs.log"):
            name, p = line.split()
            if int(p) > 0:
                pairs[stem(name)] = int(p)
    out["pairs"] = pairs
    m = re.findall(r"Testset Evaluating: PSNR (?:tensor\()?([\d.]+)", open(f"{run_dir}/train.log").read())
    out["psnr"] = float(m[-1]) if m else None
    return out


def main(out_dir, n, runs=None):
    global RUNS
    if runs:
        RUNS = runs
    res = {}
    for key, renderer, model in RUNS:
        run_dir = os.path.join(out_dir, key)
        try:
            res[key] = grendel(run_dir) if renderer.startswith("Grendel") else litegs(run_dir, n)
        except FileNotFoundError as e:
            print(f"{key}: missing output ({e.filename})")
            continue
        rep = os.path.join(out_dir, f"{key}_cuda_gpu_kern_sum.csv")
        steps = GRENDEL_NSYS_STEPS if renderer.startswith("Grendel") else LITEGS_NSYS_STEPS
        res[key]["kernels"] = load_kernels(rep, steps) if os.path.exists(rep) else None

    print("| Renderer | Model | ms per view | pairs per view (mean) | Gaussian-pixel steps per view | test PSNR |")
    print("|---|---|---|---|---|---|")
    for key, renderer, model in RUNS:
        r = res.get(key)
        if not r:
            print(f"| {renderer} | {model} | failed | | | |")
            continue
        ms = f"{r['ms']:.1f}" if "ms" in r else "—"
        pairs = f"{st.mean(r['pairs'].values()) / 1e6:.0f}M" if r["pairs"] else "—"
        contrib = f"{st.mean(r['contrib'].values()) / 1e9:.2f}G" if r.get("contrib") else "—"
        psnr = f"{r['psnr']:.2f}" if r.get("psnr") else "—"
        print(f"| {renderer} | {model} | {ms} | {pairs} | {contrib} | {psnr} |")

    # pairs on the same views: model effect within one renderer
    print()
    for a, b, label in [("G_on_G", "G_on_L", "Grendel renderer"), ("L_on_G", "L_on_L", "LiteGS renderer")]:
        if a in res and b in res and res[a]["pairs"] and res[b]["pairs"]:
            common = res[a]["pairs"].keys() & res[b]["pairs"].keys()
            if common:
                ratio = st.median(res[a]["pairs"][v] / res[b]["pairs"][v] for v in common)
                print(f"{label}: Grendel's model / LiteGS's model, pairs per view, median over"
                      f" {len(common)} common views: {ratio:.2f}x")
    # renderer effect on one model: tiles differ (16x16 against 8x16), so
    # compare pairs x tile area = pixels each Gaussian is tested against
    for g, l, label in [("G_on_G", "L_on_G", "Grendel's model"), ("G_on_L", "L_on_L", "LiteGS's model")]:
        if g in res and l in res and res[g]["pairs"] and res[l]["pairs"]:
            common = res[g]["pairs"].keys() & res[l]["pairs"].keys()
            if common:
                ratio = st.median(res[g]["pairs"][v] * 256 / (res[l]["pairs"][v] * 128) for v in common)
                print(f"{label}: Grendel / LiteGS renderer, pairs x tile area per view, median over"
                      f" {len(common)} common views: {ratio:.2f}x")

    print("\nGPU kernel time per view by category (ms, nsys window):")
    print("| Category | " + " | ".join(k for k, _, _ in RUNS) + " |")
    print("|---|" + "---|" * len(RUNS))
    for cat, _ in CATEGORIES:
        cells = []
        for key, _, _ in RUNS:
            k = res.get(key, {}).get("kernels")
            cells.append(f"{k[cat]:.1f}" if k else "—")
        print(f"| {cat} | " + " | ".join(cells) + " |")
    cells = []
    for key, _, _ in RUNS:
        k = res.get(key, {}).get("kernels")
        cells.append(f"**{sum(k.values()):.1f}**" if k else "—")
    print("| **total** | " + " | ".join(cells) + " |")


if __name__ == "__main__":
    # optional runs as <key>=<renderer>=<model>, e.g. Gs_on_G="Grendel (gsplat)"="Grendel's"
    runs = [tuple(a.split("=", 2)) for a in sys.argv[3:]] or None
    main(sys.argv[1], int(sys.argv[2]), runs)
