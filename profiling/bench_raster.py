"""Rasterizer kernels of the fast backend on dumped inputs (bench_raster.sbatch).

For each dump (rank 0's bands of one training step: payload, tile lists,
render gradient), checks the warp rasterizer's image and gradients against
gsplat's rasterize_to_pixels and times the forward and backward kernels.

Usage: python profiling/bench_raster.py DUMP.pt [DUMP.pt ...]
"""

import sys

import torch
from gsplat.cuda._wrapper import _make_lazy_cuda_func

import grendel_fast

REPS = 10
failures = []


def timed(fn, reps=REPS):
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


def bench(path):
    d = torch.load(path, map_location="cuda", weights_only=False)
    payload, y0, lcids = d["payload"], d["band_y0"], d["lcids"]
    W, H, offsets, ids, bg = d["W"], d["H"], d["offsets"], d["flatten_ids"], d["bg"]
    masks = d["masks"].contiguous()
    v_render = d["v_render"].contiguous()
    C = offsets.shape[0]
    print(f"{path}: {C} bands, {W}x{H}, {payload.shape[0] / 1e6:.2f}M pairs, "
          f"{ids.numel() / 1e6:.1f}M isects")

    # gsplat on shifted means, as the fast backend's gsplat path
    m2, con, col, op = torch.split(payload, [2, 3, 3, 1], 1)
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

    times = {
        "gsplat fwd": timed(lambda: g_fwd(*g_args)),
        "gsplat bwd": timed(lambda: g_bwd(*g_args, alpha_g, last_g, v_render, v_alpha, False)),
    }
    for cull, pix in ((False, 1), (True, 1), (True, 2)):
        tag = f"warp{pix}" + ("" if cull else " nocull")
        w_args = (payload, y0, bg, masks, W, H, offsets, ids)
        rgb, T, last = grendel_fast._C.warp_raster_fwd(*w_args, cull, pix)
        v_pay = grendel_fast._C.warp_raster_bwd(*w_args, T, last, v_render, cull, pix)
        compare(f"{tag}: image vs gsplat", rgb, rgb_g, 1e-5)
        # gsplat leaves alphas of masked tiles unwritten
        pm = masks.repeat_interleave(16, 1).repeat_interleave(16, 2)[:, :H, :W]
        compare(f"{tag}: transmittance vs gsplat", T[pm], 1 - alpha_g[..., 0][pm], 1e-5)
        for k, (name, sl) in enumerate([("means2d", slice(0, 2)), ("conics", slice(2, 5)),
                                        ("colors", slice(5, 8)), ("opacities", slice(8, 9))]):
            compare(f"{tag}: grad {name} vs gsplat", v_pay[:, sl], v_ref[:, sl], 1e-3)
        times[f"{tag} fwd"] = timed(lambda: grendel_fast._C.warp_raster_fwd(*w_args, cull, pix))
        times[f"{tag} bwd"] = timed(
            lambda: grendel_fast._C.warp_raster_bwd(*w_args, T, last, v_render, cull, pix))
    base = times["gsplat fwd"] + times["gsplat bwd"]
    for k, v in times.items():
        print(f"  {k:18s} {v:7.2f} ms")
    for tag in ("warp1 nocull", "warp1", "warp2"):
        tot = times[f"{tag} fwd"] + times[f"{tag} bwd"]
        print(f"  {tag} fwd+bwd {tot:.2f} ms against gsplat {base:.2f} ms: {base / tot:.2f}x "
              f"(fwd {times['gsplat fwd'] / times[f'{tag} fwd']:.2f}x, "
              f"bwd {times['gsplat bwd'] / times[f'{tag} bwd']:.2f}x)")


for p in sys.argv[1:]:
    bench(p)
print("ALL OK" if not failures else f"FAILED: {failures}")
sys.exit(1 if failures else 0)
