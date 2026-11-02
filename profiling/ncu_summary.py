"""One line per profiled kernel from an ncu raw CSV (`ncu --import R.ncu-rep
--page raw --csv`), as used in profiling.md: launch, instructions, global
reductions (atomics), registers, occupancy, IPC, SM busy and top stalls.

    python profiling/ncu_summary.py RAW.csv [RAW.csv ...]

grid: (cameras or bands, tile rows, tile cols); SM busy: mean (min) over SMs of
active cycles against the kernel's elapsed cycles (gpc__cycles_elapsed.max);
stalls: share of PC samples. Reductions need
`--metrics sm__sass_inst_executed_op_global_red.sum` (not in --set full).
"""
import csv
import re
import sys


TO_US = {"ns": 1e-3, "nsecond": 1e-3, "us": 1.0, "usecond": 1.0, "ms": 1e3, "msecond": 1e3}


def num(row, hdr, key):
    try:
        return float(row[hdr.index(key)].replace(",", ""))
    except (ValueError, IndexError):
        return float("nan")


def kernel_tag(name):
    m = re.search(r"(\w+)_(fwd|bwd)_kernel<([^>]*)>", name)
    if not m:
        return name[:40]
    args = [a.strip() for a in m.group(3).split(",")]
    tag = f"{m.group(1)} {m.group(2)}"
    if m.group(1) != "raster":
        return f"{tag} <{','.join(args)}>"
    # <CULL, PIX, WIDTH> forward, <CULL, BG, PIX, WIDTH> backward; older reports
    # have no WIDTH (8)
    if len(args) == (3 if m.group(2) == "fwd" else 4):
        return f"{tag} {args[-2]} px {args[-1]} wide"
    return f"{tag} {args[-1]} px 8 wide"


def summary(path):
    rows = list(csv.reader(open(path)))
    hdr, units, data = rows[0], rows[1], rows[2:]
    us = TO_US.get(units[hdr.index("gpu__time_duration.sum")], float("nan"))
    stall_keys = [h for h in hdr if h.startswith("smsp__pcsamp_warps_issue_stalled_")
                  and not h.endswith("_not_issued")]
    print(f"{path}:")
    print("| kernel | grid | us | instr. (M) | RED (M) | regs | occ. ach. / theor. | "
          "IPC (elapsed) | SM busy mean (min) | top stalls |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for r in data:
        n = lambda k: num(r, hdr, k)  # noqa: E731
        el = n("gpc__cycles_elapsed.max")
        stalls = {k[len("smsp__pcsamp_warps_issue_stalled_"):]: n(k) for k in stall_keys}
        total = sum(v for v in stalls.values() if v == v)
        top = sorted(stalls.items(), key=lambda kv: -(kv[1] if kv[1] == kv[1] else 0))[:3]
        top_s = ", ".join(f"{k} {100 * v / total:.0f}%" for k, v in top) if total else ""
        red = n("sm__sass_inst_executed_op_global_red.sum") / 1e6
        print(f"| {kernel_tag(r[hdr.index('Kernel Name')])} | {r[hdr.index('Grid Size')]} "
              f"| {n('gpu__time_duration.sum') * us:.0f} "
              f"| {n('smsp__inst_executed.sum') / 1e6:.0f} "
              f"| {'—' if red != red else f'{red:.1f}'} "
              f"| {n('launch__registers_per_thread'):.0f} "
              f"| {n('sm__warps_active.avg.pct_of_peak_sustained_active'):.0f} / "
              f"{n('sm__maximum_warps_per_active_cycle_pct'):.0f}% "
              f"| {n('sm__inst_executed.avg.per_cycle_elapsed'):.2f} "
              f"| {100 * n('sm__cycles_active.avg') / el:.0f}% "
              f"({100 * n('sm__cycles_active.min') / el:.0f}%) | {top_s} |")


for p in sys.argv[1:]:
    summary(p)
