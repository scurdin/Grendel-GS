"""Memory and throughput against Gaussian count, per epoch, for a fast-backend
run with --check_gpu_memory --log_step_times --log_render_work.

    python analyze_limit.py <model_path>

Per epoch: total count N (sum over ranks, from the densification logs), peak
reserved memory (max over ranks: render-work samples, and the cumulative
peak in the densification logs), allocator retries (cudaMalloc failed, cache
flushed, retried), intersections per rank and step, and step time (median,
and mean without steps over 10x the median, i.e. evaluation and saving).
Also reports where the memory guard (--densify_memory_limit_percentage)
stopped densification.
"""
import collections
import glob
import os
import re
import statistics
import sys

DENSIFY = re.compile(
    r"iteration\[(\d+),\d+\) (?:densify_and_prune\. )?Now num of 3dgs: (\d+)\. "
    r"Now Memory usage: [\d.]+ GB\. Max Memory usage: ([\d.]+) GB\. "
    r"Max Reserved Memory: ([\d.]+) GB"
)
WORK = re.compile(
    r"^(\d+) .*isects (\d+).*alloc_retries (-?\d+).*reserved_gb ([\d.]+)"
)


def main(path):
    logs = sorted(glob.glob(os.path.join(path, "python_ws=*_rk=*.log")))
    ws = len(logs)
    text0 = open(os.path.join(path, "python_ws={}_rk=0.log".format(ws))).read()
    n_train = int(re.search(r"Number of local training cameras: (\d+)", text0).group(1))
    bsz = int(re.search(r"^bsz: (\d+)", text0, re.M).group(1))

    # densification samples: iteration -> per-rank (count, max alloc, max reserved)
    dens = collections.defaultdict(dict)
    stop_it = None
    for rk, log in enumerate(logs):
        last = None
        for line in open(log):
            m = DENSIFY.search(line)
            if m:
                last = int(m.group(1))
                dens[last][rk] = (int(m.group(2)), float(m.group(3)), float(m.group(4)))
            elif "stop densification" in line and rk == 0:
                stop_it = last
    dens_its = sorted(it for it in dens if len(dens[it]) == ws)

    # per-step samples (render work, all ranks; step times, rank 0)
    work = collections.defaultdict(list)  # epoch -> (rank, it, isects, retries, reserved)
    for rk in range(ws):
        f = os.path.join(path, "render_work_ws={}_rk={}.log".format(ws, rk))
        if not os.path.exists(f):
            continue
        for line in open(f):
            m = WORK.match(line)
            if m:
                it = int(m.group(1))
                work[(it - 1) // n_train].append(
                    (rk, it, int(m.group(2)), int(m.group(3)), float(m.group(4)))
                )
    steps = collections.defaultdict(list)
    f = os.path.join(path, "step_times_ws={}_rk=0.log".format(ws))
    prev = None
    for line in open(f) if os.path.exists(f) else []:
        it, t = line.split()
        it, t = int(it), float(t)
        if prev is not None and it == prev[0] + bsz:
            steps[(it - 1) // n_train].append(1000 * (t - prev[1]))
        prev = (it, t)

    def count_at(it):
        n = None
        for d in dens_its:
            if d > it:
                break
            n = sum(v[0] for v in dens[d].values())
        return n

    print("{} ranks, 1 epoch = {} images, bsz {}".format(ws, n_train, bsz))
    if stop_it is not None:
        print(
            "memory guard stopped densification at image {} (epoch {:.2f}): N = {:,}".format(
                stop_it, stop_it / n_train, count_at(stop_it)
            )
        )
    else:
        print("memory guard not triggered")
    print(
        "\n{:>5} {:>8} {:>10} {:>10} {:>8} {:>11} {:>9} {:>9} {:>8}".format(
            "epoch", "N (M)", "res. GB", "dens. GB", "retries",
            "isects/rk", "med ms", "mean ms", "img/s",
        )
    )
    last_retries = {}
    for ep in sorted(set(work) | set(steps) | {(d - 1) // n_train for d in dens_its}):
        end = (ep + 1) * n_train
        n = count_at(end)
        rows = work.get(ep, [])
        res = max((r[4] for r in rows), default=float("nan"))
        dres = max(
            (max(v[2] for v in dens[d].values()) for d in dens_its
             if ep * n_train < d <= end),
            default=float("nan"),
        )
        retries = 0
        for rk in range(ws):
            mine = [r[3] for r in rows if r[0] == rk]
            if mine:
                retries += max(mine) - last_retries.get(rk, 0)
                last_retries[rk] = max(mine)
        isects = statistics.mean(r[2] for r in rows) if rows else float("nan")
        dt = steps.get(ep, [])
        med = statistics.median(dt) if dt else float("nan")
        kept = [d for d in dt if d < 10 * med]
        mean = statistics.mean(kept) if kept else float("nan")
        print(
            "{:>5} {:>8.1f} {:>10.1f} {:>10.1f} {:>8} {:>11.3g} {:>9.0f} {:>9.0f} {:>8.1f}".format(
                ep + 1, (n or 0) / 1e6, res, dres, retries, isects, med, mean,
                bsz * 1000 / mean if kept else float("nan"),
            )
        )

    print()
    for line in text0.splitlines():
        if "Evaluating" in line or "end2end total_time" in line or "Max Memory usage" in line[:20]:
            print(line.strip())


if __name__ == "__main__":
    main(sys.argv[1])
