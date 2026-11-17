"""Correctness of --gsplat_raster (gaussian_renderer/gsplat_raster.py) on the
gsplat backend's inputs: unpacked [C, N] tensors, gsplat's 3-sigma tile lists
(isect_tiles, packed=False), a band of tile rows as compute_locally gives it,
or no mask (1-GPU path). Per mask setting:
1. Every warp and Yang variant renders gsplat's image bit for bit.
2. Their gradients of means2d, conics, colors and opacities agree with the
   warp rasterizer's to a relative L2 error of 1e-5 (summation order only).
3. gsplat keeps 1 - T and recovers T_final = 1 - alpha in its backward, which
   loses relative precision where T is small; the warp rasterizer keeps T.
   Fed gsplat's T_final, the warp backward must give gsplat's gradients to
   1e-4 of their max (as profiling/test_fast_kernels.py on branch faster).
   With its own T_final, the relative L2 gap to gsplat is printed and must
   stay below 1e-3 (job 5363407: 1.3-1.8e-4 on this scene, the same for all
   variants).
1 GPU, < 1 min.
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

import warp_raster  # noqa: E402
from gsplat.cuda._wrapper import _make_lazy_cuda_func  # noqa: E402

NAMES = ["means2d", "conics", "colors", "opacities"]


def report(name, ok, msg):
    print(f"{'ok  ' if ok else 'FAIL'} {name}: {msg}")
    if not ok:
        failures.append(name)


def rel_l2(a, b):
    return ((a - b).norm() / b.norm()).item()


for mtag, masks, bg in [("no mask", None, None),
                        ("band mask + bg", band, torch.rand(C, 3, device=dev))]:
    img_g, g_g = run(args(), masks, bg)
    img_w, g_w = run(args(gsplat_raster="warp"), masks, bg)
    # 1., 2.: every variant against gsplat's image and the warp gradients
    for tag, kw in variants:
        img, g = run(args(**kw), masks, bg)
        err = (img - img_g).abs().max().item()
        report(f"{mtag}, {tag}: image", err == 0, f"max abs err vs gsplat {err:.3e}")
        for name, a, b in zip(NAMES, g, g_w):
            r = rel_l2(a, b)
            report(f"{mtag}, {tag}: grad {name} vs warp", r < 1e-5, f"rel L2 {r:.2e}")
    # 3. the warp backward fed gsplat's T_final, against gsplat
    payload = torch.cat([x.detach() for x in (means2d, conics, colors, opac[..., None])],
                        -1).reshape(-1, 9).contiguous()
    y0s = torch.zeros(C, device=dev)
    _, alpha_g, _ = _make_lazy_cuda_func("rasterize_to_pixels_fwd")(
        *[x.detach().contiguous() for x in leaves], bg, masks, W, H, 16, offsets, flatten_ids)
    w_args = (payload, y0s, bg, masks, W, H, offsets, flatten_ids)
    _, T_w, last_w = warp_raster._C.warp_raster_fwd(*w_args, True, 2, 8)
    T_gs = torch.where(T_w == 1, T_w, 1 - alpha_g[..., 0]).contiguous()
    v_p = warp_raster._C.warp_raster_bwd(*w_args, T_gs, last_w, v_img.contiguous(), True, 2, 8)
    for name, sl, b in zip(NAMES, [slice(0, 2), slice(2, 5), slice(5, 8), slice(8, 9)], g_g):
        b = b.reshape(C * N, -1)
        err = (v_p[:, sl] - b).abs().max().item()
        scale = b.abs().max().item()
        report(f"{mtag}: warp bwd with gsplat's T_final: grad {name}", err <= 1e-4 * scale,
               f"max abs err {err:.3e} (scale {scale:.3e})")
        r = rel_l2(g_w[NAMES.index(name)], g_g[NAMES.index(name)])
        report(f"{mtag}: warp vs gsplat, own T_final: grad {name}", r < 1e-3,
               f"rel L2 {r:.2e}")

# auto pixels per thread from the tile count (thesis 3.3)

sms = torch.cuda.get_device_properties(0).multi_processor_count
print(f"auto pix on {sms} SMs: {C * th * tw} tiles -> {warp_raster.raster_pix('auto', C * th * tw)}, "
      f"Rubble band of 1/4 image (61705 tiles / 4) -> {warp_raster.raster_pix('auto', 61705 // 4)}")

print("all passed" if not failures else f"{len(failures)} FAILED: {failures}")
sys.exit(1 if failures else 0)
