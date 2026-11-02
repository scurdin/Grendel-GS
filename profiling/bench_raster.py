"""Rasterizer kernels of the fast backend on dumped inputs (bench_raster.sbatch).

For each dump (rank 0's bands of one training step: payload, tile lists,
render gradient), checks the images and gradients of the warp rasterizer
(csrc/raster.cu) and of the Yang et al. 2026 rasterizer (csrc/raster_yang.cu)
against gsplat's rasterize_to_pixels and times the forward and backward
kernels. Warp variants: "warp<n>" with n = 1, 2, 4 pixels per thread,
"warp<n>w<m>" with a rect m = 4 or 16 pixels wide instead of 8. Yang variants: "yang" is the paper's design (bbox cull, batch 192)
with gsplat's gradient reduction; "b<n>" another batch size, "ell" raster.cu's
ellipse cull, "pair" raster.cu's two-Gaussian gradient reduction. Yang's
per-pair packing (yang_pack) is timed separately and counted in fwd+bwd.

Usage: python profiling/bench_raster.py DUMP.pt [DUMP.pt ...]
BENCH_ONLY="warp2,yang" (comma-separated) restricts the variants (gsplat always runs);
BENCH_REPS sets the timed repetitions (default 10); BENCH_ROUNDS > 1 repeats
the timing of all kernels in turn (interleaved, against drift) and reports the
mean with a 95% confidence interval over rounds, ratios per round; BENCH_NOTIME=1
runs each kernel once, untimed (for ncu); BENCH_COPIES="1,8" also runs each dump
with its bands copied k times (same work per band, k times the blocks per launch);
BENCH_BANDS=c keeps only each dump's first c bands (fewer blocks, same tiles).
"""

import functools
import os
import statistics
import sys

import torch
from gsplat.cuda._wrapper import _make_lazy_cuda_func

import grendel_fast

REPS = int(os.environ.get("BENCH_REPS", 10))
ROUNDS = int(os.environ.get("BENCH_ROUNDS", 1))
failures = []
# two-sided 95% Student t quantiles by degrees of freedom
T95 = {1: 12.71, 2: 4.30, 3: 3.18, 4: 2.78, 5: 2.57, 6: 2.45, 7: 2.36, 8: 2.31, 9: 2.26,
       10: 2.23, 14: 2.14, 19: 2.09, 29: 2.05}


def mean_ci(xs):
    """Mean and half-width of its 95% confidence interval (nan for one sample)."""
    m = statistics.mean(xs)
    if len(xs) < 2:
        return m, float("nan")
    df = len(xs) - 1
    t = T95.get(df) or T95[max(k for k in T95 if k <= df)]
    return m, t * statistics.stdev(xs) / len(xs) ** 0.5


def fmt(xs, unit=""):
    m, h = mean_ci(xs)
    return f"{m:.3f}{unit}" if h != h else f"{m:.3f} ± {h:.3f}{unit}"


def timed(fn, reps=REPS):
    if os.environ.get("BENCH_NOTIME"):
        return float("nan")
    for _ in range(2):
        fn()
    start, stop = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(reps):
        fn()
    stop.record()
    torch.cuda.synchronize()
    return start.elapsed_time(stop) / reps


def compare(name, a, b, tol):
    err = (a - b).abs().max().item()
    scale = b.abs().max().item() + 1e-30
    rel_l2 = ((a - b).norm() / (b.norm() + 1e-30)).item()
    ok = err <= tol * scale
    if a.dim() == 4:  # images: pixels that differ at all
        name += f" ({(a - b).abs().amax(-1).gt(0).sum().item()} pixels differ)"
    print(f"  {'ok  ' if ok else 'FAIL'} {name}: max abs err {err:.2e} (scale {scale:.2e}), "
          f"rel L2 {rel_l2:.2e}")
    if not ok:
        failures.append(name)


def copies(d, k):
    """The dump's bands repeated k times, as if one launch rendered k copies."""
    if k == 1:
        return d
    P, n, C = d["payload"].shape[0], d["flatten_ids"].numel(), d["offsets"].shape[0]
    r = dict(d)
    r["payload"] = d["payload"].repeat(k, 1)
    r["lcids"] = torch.cat([d["lcids"] + i * C for i in range(k)])
    r["flatten_ids"] = torch.cat([d["flatten_ids"] + i * P for i in range(k)])
    r["offsets"] = torch.cat([d["offsets"] + i * n for i in range(k)])
    for key in ("band_y0", "masks", "v_render", "render"):
        r[key] = d[key].repeat(k, *[1] * (d[key].dim() - 1))
    if d["bg"] is not None:
        r["bg"] = d["bg"].repeat(k, 1)
    return r


def first_bands(d, c):
    """The dump's first c bands only, as if one launch rendered fewer bands."""
    if c >= d["offsets"].shape[0]:
        return d
    r = dict(d)
    n = d["offsets"][c].flatten()[0].item()  # lists are ordered by band, then tile
    r["offsets"], r["flatten_ids"] = d["offsets"][:c].contiguous(), d["flatten_ids"][:n]
    # pairs of dropped bands stay in payload, unreferenced
    r["lcids"] = d["lcids"].clamp(max=c - 1)
    for key in ("band_y0", "masks", "v_render", "render"):
        r[key] = d[key][:c].contiguous()
    if d["bg"] is not None:
        r["bg"] = d["bg"][:c].contiguous()
    return r


def bench(d, path):
    payload, y0, lcids = d["payload"], d["band_y0"], d["lcids"]
    W, H, offsets, ids, bg = d["W"], d["H"], d["offsets"], d["flatten_ids"], d["bg"]
    masks = d["masks"].contiguous()
    v_render = d["v_render"].contiguous()
    C = offsets.shape[0]
    print(f"{path}: {C} bands, {W}x{H}, {payload.shape[0] / 1e6:.2f}M pairs, "
          f"{ids.numel() / 1e6:.1f}M isects")

    # gsplat on shifted means, as the fast backend's gsplat path
    m2, con, col, op = torch.split(payload[:, :9], [2, 3, 3, 1], 1)
    shift = torch.zeros_like(m2)
    shift[:, 1] = y0[lcids]
    m2 = (m2 - shift).contiguous()
    con, col, op = con.contiguous(), col.contiguous(), op.squeeze(1).contiguous()
    g_fwd = _make_lazy_cuda_func("rasterize_to_pixels_fwd")
    g_bwd = _make_lazy_cuda_func("rasterize_to_pixels_bwd")
    g_args = (m2, con, col, op, bg, masks, W, H, 16, offsets, ids)
    rgb_g, alpha_g, last_g = g_fwd(*g_args)
    v_alpha = torch.zeros_like(alpha_g)
    grads_g = g_bwd(*g_args, alpha_g, last_g, v_render, v_alpha, False)[1:]
    v_ref = torch.cat([grads_g[0], grads_g[1], grads_g[2], grads_g[3][:, None]], 1)
    compare("gsplat image vs dumped render", rgb_g, d["render"], 1e-6)

    fns = {
        "gsplat fwd": lambda: g_fwd(*g_args),
        "gsplat bwd": lambda: g_bwd(*g_args, alpha_g, last_g, v_render, v_alpha, False),
    }
    w_args = (payload, y0, bg, masks, W, H, offsets, ids)
    ld = payload.shape[1]
    packed = grendel_fast._C.yang_pack(payload)
    fns["yang pack"] = lambda: grendel_fast._C.yang_pack(payload)
    variants = {"warp1 nocull": ("warp", False, 1, 8)}
    for pix, rw in [(1, 4), (1, 8), (1, 16), (2, 4), (2, 8), (2, 16), (4, 8), (4, 16)]:
        variants[f"warp{pix}" if rw == 8 else f"warp{pix}w{rw}"] = ("warp", True, pix, rw)
    for b in (32, 64, 128, 192, 256):
        variants["yang" if b == 192 else f"yang b{b}"] = ("yang", False, False, b)
    variants.update({"yang ell": ("yang", True, False, 192),
                     "yang pair": ("yang", False, True, 192),
                     "yang ell pair": ("yang", True, True, 192)})
    only = os.environ.get("BENCH_ONLY", "").split(",") if os.environ.get("BENCH_ONLY") else None
    if only:
        variants = {k: v for k, v in variants.items() if k in only}
    for tag, cfg in variants.items():
        if cfg[0] == "warp":
            _, cull, pix, rw = cfg
            fwd = functools.partial(grendel_fast._C.warp_raster_fwd, *w_args, cull, pix, rw)
            rgb, T, last = fwd()
            bwd = functools.partial(grendel_fast._C.warp_raster_bwd, *w_args, T, last,
                                    v_render, cull, pix, rw)
        else:
            _, ell, pair, b = cfg
            y_args = (packed, y0, bg, masks, W, H, offsets, ids)
            fwd = functools.partial(grendel_fast._C.yang_raster_fwd, *y_args, ell, b)
            rgb, T, last = fwd()
            bwd = functools.partial(grendel_fast._C.yang_raster_bwd, packed, ld, *y_args[1:],
                                    T, last, v_render, ell, pair, b)
        v_pay = bwd()
        compare(f"{tag}: image vs gsplat", rgb, rgb_g, 1e-5)
        # gsplat leaves alphas of masked tiles unwritten
        pm = masks.repeat_interleave(16, 1).repeat_interleave(16, 2)[:, :H, :W]
        compare(f"{tag}: transmittance vs gsplat", T[pm], 1 - alpha_g[..., 0][pm], 1e-5)
        for k, (name, sl) in enumerate([("means2d", slice(0, 2)), ("conics", slice(2, 5)),
                                        ("colors", slice(5, 8)), ("opacities", slice(8, 9))]):
            compare(f"{tag}: grad {name} vs gsplat", v_pay[:, sl], v_ref[:, sl], 1e-3)
        fns[f"{tag} fwd"], fns[f"{tag} bwd"] = fwd, bwd
        del rgb, v_pay
    # rounds over all kernels in turn: slow drift (clocks, temperature) hits all alike
    times = {k: [] for k in fns}
    for _ in range(ROUNDS):
        for k, fn in fns.items():
            times[k].append(timed(fn))
    for k, v in times.items():
        print(f"  {k:18s} {fmt(v, ' ms')}")

    def fb(tag):  # fwd and bwd per round, Yang with its packing
        pack = times["yang pack"] if variants.get(tag, ("",))[0] == "yang" else [0] * ROUNDS
        f = [a + c for a, c in zip(times[f"{tag} fwd"], pack)]
        return f, times[f"{tag} bwd"], [a + c for a, c in zip(f, times[f"{tag} bwd"])]

    def ratio(a, b):  # per round, so the interval is of the ratio itself
        return fmt([x / y for x, y in zip(a, b)], "x")

    gf, gb, gt = fb("gsplat")
    ref = "warp2" if "warp2" in variants else None
    for tag in variants:
        f, b, t = fb(tag)
        line = (f"  {tag:13s} fwd+bwd {fmt(t, ' ms')}: {ratio(gt, t)} gsplat "
                f"(fwd {ratio(gf, f)}, bwd {ratio(gb, b)})")
        if ref and tag != ref:
            rf, rb, rt = fb(ref)
            line += f", {ratio(rt, t)} {ref} (fwd {ratio(rf, f)}, bwd {ratio(rb, b)})"
        print(line)

for p in sys.argv[1:]:
    dump = torch.load(p, map_location="cuda", weights_only=False)
    if os.environ.get("BENCH_BANDS"):
        dump = first_bands(dump, int(os.environ["BENCH_BANDS"]))
    for k in map(int, os.environ.get("BENCH_COPIES", "1").split(",")):
        bench(copies(dump, k), p if k == 1 else f"{p} x{k}")
    del dump
print("ALL OK" if not failures else f"FAILED: {failures}")
sys.exit(1 if failures else 0)
