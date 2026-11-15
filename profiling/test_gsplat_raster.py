"""Correctness of --gsplat_raster (gaussian_renderer/gsplat_raster.py) on the
gsplat backend's inputs: unpacked [C, N] tensors, gsplat's 3-sigma tile lists
(isect_tiles, packed=False), a band of tile rows as compute_locally gives it,
or no mask (1-GPU path). The warp and Yang rasterizers must render gsplat's
image bit for bit; gradients of means2d, conics, colors and opacities match
gsplat's to a relative L2 error of 1e-4 (gsplat recovers T_final from 1 - T,
which loses precision where T is small; profiling/test_fast_kernels.py on
branch faster). 1 GPU, < 1 min.
"""

import math
import sys
from types import SimpleNamespace

import torch
from gsplat import fully_fused_projection, isect_offset_encode, isect_tiles

sys.path.insert(0, ".")
from gaussian_renderer import gsplat_raster  # noqa: E402

torch.manual_seed(0)
dev = "cuda"
failures = []
C, N, W, H = 2, 200_000, 1000, 700

means = torch.randn(N, 3, device=dev) * torch.tensor([3.0, 2.0, 2.0], device=dev)
means[:, 2] += 8
quats = torch.nn.functional.normalize(torch.randn(N, 4, device=dev), dim=1)
scales = torch.exp(torch.randn(N, 3, device=dev) * 0.7 - 3.0)
viewmats = torch.eye(4, device=dev).repeat(C, 1, 1)
viewmats[1, 0, 3] = 0.3
f = 0.5 * W / math.tan(0.6)
Ks = torch.tensor([[f, 0, W / 2], [0, f, H / 2], [0, 0, 1]], device=dev).repeat(C, 1, 1)
radii, means2d, depths, conics, _ = fully_fused_projection(
    means, None, quats, scales, viewmats, Ks, W, H, packed=False)
opac = torch.sigmoid(torch.randn(N, device=dev) * 2).repeat(C, 1)
colors = torch.rand(C, N, 3, device=dev)
th, tw = math.ceil(H / 16), math.ceil(W / 16)
_, isect_ids, flatten_ids = isect_tiles(means2d, radii, depths, 16, tw, th, packed=False)
offsets = isect_offset_encode(isect_ids, C, tw, th)
leaves = [x.detach().requires_grad_(True) for x in (means2d, conics, colors, opac)]
v_img = torch.randn(C, H, W, 3, device=dev)
# rows [7, 31) of every camera, as one GPU's compute_locally
band = torch.zeros(C, th, tw, dtype=torch.bool, device=dev)
band[:, 7:31] = True
print(f"{flatten_ids.numel()} tile entries (3-sigma), {C} cameras of {W}x{H}")


def args(**kw):
    a = dict(gsplat_raster="gsplat", warp_cull="on", warp_pix="auto", yang_batch=192,
             yang_cull="bbox", yang_reduce="warp")
    a.update(kw)
    return SimpleNamespace(**a)


def run(a, masks, bg, tiles=None):
    img = gsplat_raster.rasterize(a, *leaves, W, H, offsets, flatten_ids,
                                  backgrounds=bg, masks=masks, tiles=tiles)
    return img, torch.autograd.grad((img * v_img).sum(), leaves)


variants = [("warp", dict(gsplat_raster="warp"))]
variants += [(f"warp cull off pix {p}", dict(gsplat_raster="warp", warp_cull="off", warp_pix=p))
             for p in ("1", "2")]
variants += [(f"warp pix {p}", dict(gsplat_raster="warp", warp_pix=p)) for p in ("1", "2", "4")]
variants += [("yang", dict(gsplat_raster="yang")),
             ("yang ellipse", dict(gsplat_raster="yang", yang_cull="ellipse")),
             ("yang pair", dict(gsplat_raster="yang", yang_reduce="pair"))]

for mtag, masks, bg in [("no mask", None, None),
                        ("band mask + bg", band, torch.rand(C, 3, device=dev))]:
    img_g, g_g = run(args(), masks, bg)
    for tag, kw in variants:
        img, g = run(args(**kw), masks, bg)
        err = (img - img_g).abs().max().item()
        ok = err == 0
        print(f"{'ok  ' if ok else 'FAIL'} {mtag}, {tag}: image max abs err {err:.3e}")
        if not ok:
            failures.append(f"{mtag}, {tag}: image")
        for name, a, b in zip(["means2d", "conics", "colors", "opacities"], g, g_g):
            rel = ((a - b).norm() / b.norm()).item()
            ok = rel < 1e-4
            print(f"{'ok  ' if ok else 'FAIL'} {mtag}, {tag}: grad {name} rel L2 {rel:.2e}")
            if not ok:
                failures.append(f"{mtag}, {tag}: grad {name}")

# auto pixels per thread from the tile count (thesis 3.3)
import warp_raster  # noqa: E402

sms = torch.cuda.get_device_properties(0).multi_processor_count
print(f"auto pix on {sms} SMs: {C * th * tw} tiles -> {warp_raster.raster_pix('auto', C * th * tw)}, "
      f"Rubble band of 1/4 image (61705 tiles / 4) -> {warp_raster.raster_pix('auto', 61705 // 4)}")

print("all passed" if not failures else f"{len(failures)} FAILED: {failures}")
sys.exit(1 if failures else 0)
