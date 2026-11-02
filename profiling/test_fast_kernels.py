"""Correctness checks for the fast backend's kernels (1 GPU, ~1 min).

1. Packed SH colours and gradients against a PyTorch version of 3DGS's.
2. Opacity-aware tile lists: images and gradients equal gsplat's 3-sigma
   lists, and band rendering (shifted means, row limits) equals the full
   image's rows. The warp rasterizer's images equal gsplat's. Depth-presorted
   lists equal the 64-bit sort's.
3. Tile lists contain every tile with a pixel at alpha >= 1/255 (brute force).
4. Fused SSIM map and gradient against Grendel's PyTorch SSIM; the band L1 +
   SSIM kernels against fused SSIM and L1 per band.
5. Route gather / scatter against PyTorch indexing.
6. Sparse Adam against PyTorch's Adam.
"""

import math
import sys

import torch
from gsplat import fully_fused_projection, isect_offset_encode, isect_tiles, rasterize_to_pixels

import grendel_fast

sys.path.insert(0, ".")
from utils.loss_utils import pixelwise_ssim_with_mask  # noqa: E402

torch.manual_seed(0)
dev = "cuda"
failures = []


def check(name, a, b, tol):
    err = (a - b).abs().max().item()
    scale = b.abs().max().item() + 1e-12
    ok = err <= tol * scale
    print(f"{'ok  ' if ok else 'FAIL'} {name}: max abs err {err:.3e} (scale {scale:.3e})")
    if not ok:
        failures.append(name)


# --- 1. SH ---
SH_C0 = 0.28209479177387814
SH_C1 = 0.4886025119029199
SH_C2 = [1.0925484305920792, -1.0925484305920792, 0.31539156525252005, -1.0925484305920792, 0.5462742152960396]
SH_C3 = [-0.5900435899266435, 2.890611442640554, -0.4570457994644658, 0.3731763325901154,
         -0.4570457994644658, 1.445305721320277, -0.5900435899266435]


def sh_ref(deg, sh, d):
    x, y, z = d[:, 0:1], d[:, 1:2], d[:, 2:3]
    r = SH_C0 * sh[:, 0]
    if deg > 0:
        r = r - SH_C1 * y * sh[:, 1] + SH_C1 * z * sh[:, 2] - SH_C1 * x * sh[:, 3]
    if deg > 1:
        xx, yy, zz, xy, yz, xz = x * x, y * y, z * z, x * y, y * z, x * z
        r = (r + SH_C2[0] * xy * sh[:, 4] + SH_C2[1] * yz * sh[:, 5]
             + SH_C2[2] * (2 * zz - xx - yy) * sh[:, 6] + SH_C2[3] * xz * sh[:, 7]
             + SH_C2[4] * (xx - yy) * sh[:, 8])
    if deg > 2:
        r = (r + SH_C3[0] * y * (3 * xx - yy) * sh[:, 9] + SH_C3[1] * xy * z * sh[:, 10]
             + SH_C3[2] * y * (4 * zz - xx - yy) * sh[:, 11]
             + SH_C3[3] * z * (2 * zz - 3 * xx - 3 * yy) * sh[:, 12]
             + SH_C3[4] * x * (4 * zz - xx - yy) * sh[:, 13] + SH_C3[5] * z * (xx - yy) * sh[:, 14]
             + SH_C3[6] * x * (xx - 3 * yy) * sh[:, 15])
    return r + 0.5


N, C = 2000, 3
for deg in range(4):
    means = torch.randn(N, 3, device=dev, requires_grad=True)
    dc = torch.randn(N, 1, 3, device=dev, requires_grad=True)
    rest = torch.randn(N, 15, 3, device=dev, requires_grad=True)
    campos = torch.randn(C, 3, device=dev) * 5
    gids = torch.randint(0, N, (5000,), device=dev)
    cids = torch.randint(0, C, (5000,), device=dev)
    v = torch.randn(5000, 3, device=dev)

    out = grendel_fast.sh_colors(deg, gids, cids, means, campos, dc, rest)
    g = torch.autograd.grad((out * v).sum(), [means, dc, rest])
    o = means[gids] - campos[cids]
    ref = sh_ref(deg, torch.cat([dc, rest], 1)[gids], o / o.norm(dim=1, keepdim=True))
    gr = torch.autograd.grad((ref * v).sum(), [means, dc, rest], allow_unused=True)
    gr = [torch.zeros_like(x) if y is None else y for x, y in zip([means, dc, rest], gr)]
    check(f"sh deg {deg} colours", out, ref, 1e-5)
    for name, a, b in zip(["means", "dc", "rest"], g, gr):
        check(f"sh deg {deg} grad {name}", a, b, 1e-4)
    out = grendel_fast.sh_colors(deg, gids, cids, means, campos, dc, rest, per_pair_bwd=True)
    g1 = torch.autograd.grad((out * v).sum(), [means, dc, rest])
    for name, a, b in zip(["means", "dc", "rest"], g1, gr):
        check(f"sh deg {deg} grad {name}, a thread per pair", a, b, 1e-4)


# --- 2./3. tiles ---
H, W, C, N = 300, 420, 2, 30000
means = torch.randn(N, 3, device=dev) * torch.tensor([3.0, 2.0, 1.0], device=dev)
means[:, 2] += 8
quats = torch.nn.functional.normalize(torch.randn(N, 4, device=dev), dim=1)
scales = torch.exp(torch.randn(N, 3, device=dev) * 0.7 - 3.0)
opac_g = torch.sigmoid(torch.randn(N, device=dev) * 2)
viewmats = torch.eye(4, device=dev).repeat(C, 1, 1)
viewmats[1, 0, 3] = 0.3
f = 0.5 * W / math.tan(0.6)
Ks = torch.tensor([[f, 0, W / 2], [0, f, H / 2], [0, 0, 1]], device=dev).repeat(C, 1, 1)
cids, gids, radii, means2d, depths, conics, _ = fully_fused_projection(
    means, None, quats, scales, viewmats, Ks, W, H, packed=True)
opac = opac_g[gids]
colors = torch.rand(len(gids), 3, device=dev)
th, tw = math.ceil(H / 16), math.ceil(W / 16)


def render(m2d, con, col, op, ids_out, h_img, tiles_h, masks=None):
    offsets = isect_offset_encode(ids_out[1], C, tw, tiles_h)
    img, _ = rasterize_to_pixels(m2d, con, col, op, W, h_img, 16, offsets, ids_out[2],
                                 masks=masks, packed=True)
    return img


leaves = [x.detach().requires_grad_(True) for x in (means2d, conics, colors, opac)]
v_img = torch.randn(C, H, W, 3, device=dev)
# 3-sigma radii cut high-opacity Gaussians short of alpha = 1/255 (3.33 sigma
# at opacity 1), so the reference uses twice gsplat's radii: every tile a
# pair can reach, and the same image if no needed tile is dropped
ref_ids = isect_tiles(means2d, 2 * radii, depths, 16, tw, th, packed=True, n_cameras=C,
                      camera_ids=cids, gaussian_ids=gids)
sigma3_ids = isect_tiles(means2d, radii, depths, 16, tw, th, packed=True, n_cameras=C,
                         camera_ids=cids, gaussian_ids=gids)
ours_ids = grendel_fast.isect_tiles_accu(means2d, conics, opac, depths, cids, C, 16, tw, th)
img_ref = render(*leaves, ref_ids, H, th)
g_ref = torch.autograd.grad((img_ref * v_img).sum(), leaves)
img_ours = render(*leaves, ours_ids, H, th)
g_ours = torch.autograd.grad((img_ours * v_img).sum(), leaves)
img_3s = render(*leaves, sigma3_ids, H, th)
print(f"pairs: 3-sigma {sigma3_ids[2].numel()}, opacity-aware {ours_ids[2].numel()} "
      f"({sigma3_ids[2].numel() / max(1, ours_ids[2].numel()):.2f}x fewer); "
      f"3-sigma image differs from the full one by up to {(img_3s - img_ref).abs().max():.2e}")
check("image, opacity-aware vs all tiles", img_ours, img_ref, 1e-5)
for name, a, b in zip(["means2d", "conics", "colors", "opacities"], g_ours, g_ref):
    check(f"grad {name}, opacity-aware vs all tiles", a, b, 1e-4)

# 8x8 raster tiles (--raster_tile 8)
ids8 = grendel_fast.isect_tiles_accu(means2d, conics, opac, depths, cids, C, 8,
                                     math.ceil(W / 8), 2 * th)
offs8 = isect_offset_encode(ids8[1], C, math.ceil(W / 8), 2 * th)
img8, _ = rasterize_to_pixels(*leaves, W, H, 8, offs8, ids8[2], packed=True)
g8 = torch.autograd.grad((img8 * v_img).sum(), leaves)
print(f"pairs x pixels: 16x16 tiles {256 * ours_ids[2].numel()}, 8x8 tiles {64 * ids8[2].numel()}")
check("image, 8x8 vs 16x16 raster tiles", img8, img_ours, 1e-5)
check("grad means2d, 8x8 vs 16x16 raster tiles", g8[0], g_ours[0], 1e-4)

# depth-presorted lists: the same order and offsets as the 64-bit sort
for tag, kw in [("full", {}), ("3-sigma", {"radii": radii}),
                ("row limits", {"row_limits": torch.tensor([7, th], dtype=torch.int32,
                                                           device=dev)})]:
    ref = grendel_fast.isect_tiles_accu(means2d, conics, opac, depths, cids, C, 16, tw, th, **kw)
    ids_s, offs_s = grendel_fast.isect_tiles_sorted(means2d, conics, opac, depths, cids, C,
                                                    16, tw, th, **kw)
    check(f"presorted lists, {tag}: flatten ids", ids_s.double(), ref[2].double(), 0)
    check(f"presorted lists, {tag}: offsets", offs_s.double(),
          isect_offset_encode(ref[1], C, tw, th).double(), 0)

tiles, rows, hist = grendel_fast.tile_rows_and_hist(means2d, conics, opac, cids, C, 16, tw, th)
check("tiles per pair, count pass vs isect", tiles.double(), ours_ids[0].double(), 0)
check("row histogram total", hist.sum().double()[None], tiles.sum().double()[None], 0)

# band: rows [r0, r1) of camera 1 rendered on their own, as a GPU of the split would
r0, r1 = 5, 12
keep = (cids == 1) & (rows[:, 1] > r0) & (rows[:, 0] < r1)
k = keep.nonzero().squeeze(1)
shift = torch.tensor([0.0, r0 * 16.0], device=dev)
lc = torch.zeros(len(k), dtype=torch.int64, device=dev)
band_ids = grendel_fast.isect_tiles_accu(
    means2d[k] - shift, conics[k], opac[k], depths[k], lc, 1, 16, tw, r1 - r0,
    row_limits=torch.tensor([r1 - r0], dtype=torch.int32, device=dev))
offs = isect_offset_encode(band_ids[1], 1, tw, r1 - r0)
band, _ = rasterize_to_pixels(means2d[k] - shift, conics[k], colors[k], opac[k], W,
                              (r1 - r0) * 16, 16, offs, band_ids[2], packed=True)
check("band rows vs full image rows", band[0], img_ours[1, r0 * 16:r1 * 16], 1e-5)

# ablations: --fast_bounds 3sigma gives gsplat's tile lists; --fast_raster_bwd
# lane (and the same copy with warp reduction) gives gsplat's gradients
sq_ids = grendel_fast.isect_tiles_accu(means2d, conics, opac, depths, cids, C, 16, tw, th,
                                       radii=radii)
check("3-sigma squares vs gsplat, tiles per pair", sq_ids[0].double(),
      sigma3_ids[0].double(), 0)
check("3-sigma squares vs gsplat, sorted keys", sq_ids[1].double(), sigma3_ids[1].double(), 0)
sq_tiles, _, sq_hist = grendel_fast.tile_rows_and_hist(means2d, conics, opac, cids, C, 16,
                                                       tw, th, radii=radii)
check("3-sigma squares, count pass vs isect", sq_tiles.double(), sq_ids[0].double(), 0)
masks = torch.rand(C, th, tw, device=dev) < 0.8
offs = isect_offset_encode(ours_ids[1], C, tw, th)
img_g, _ = rasterize_to_pixels(*leaves, W, H, 16, offs, ours_ids[2], masks=masks, packed=True)
g_g = torch.autograd.grad((img_g * v_img).sum(), leaves)
for warp in (False, True):
    img_l, _ = grendel_fast.rasterize_packed(*leaves, W, H, 16, offs, ours_ids[2],
                                             masks=masks, warp_reduce=warp)
    g_l = torch.autograd.grad((img_l * v_img).sum(), leaves)
    tag = "warp" if warp else "lane"
    check(f"raster_bwd {tag}: image", img_l, img_g, 0)
    for name, a, b in zip(["means2d", "conics", "colors", "opacities"], g_l, g_g):
        check(f"raster_bwd {tag}: grad {name}", a, b, 1e-4)

# warp rasterizer (--fast_raster warp): payload [x, y, conic, rgb, opacity],
# unshifted means and per-camera row offsets; same image as gsplat, gradients
# to rounding. Full images with masks and a background, then a band.
bg = torch.rand(C, 3, device=dev)
payload = torch.cat([x.detach() for x in (means2d, conics, colors, opac[:, None])], 1)
payload.requires_grad_(True)
img_w, _ = grendel_fast.rasterize_warp(payload, torch.zeros(C, device=dev), W, H, offs,
                                       ours_ids[2], backgrounds=bg, masks=masks)
g_w = torch.autograd.grad((img_w * v_img).sum(), payload)[0]
img_g, _ = rasterize_to_pixels(*leaves, W, H, 16, offs, ours_ids[2], backgrounds=bg,
                               masks=masks, packed=True)
g_g = torch.cat([g[:, None] if g.dim() == 1 else g for g in
                 torch.autograd.grad((img_g * v_img).sum(), leaves)], 1)
check("warp raster: image", img_w, img_g, 0)
# gsplat keeps 1 - T and recovers T_final = 1 - alpha in its backward, which
# loses relative precision where T is small; this rasterizer keeps T. Fed
# gsplat's T_final, the backward must match gsplat to rounding; with its own,
# to a relative L2 error of 1e-4.
from gsplat.cuda._wrapper import _make_lazy_cuda_func  # noqa: E402
_, alpha_g, _ = _make_lazy_cuda_func("rasterize_to_pixels_fwd")(
    *[x.detach().contiguous() for x in leaves], bg, masks, W, H, 16, offs, ours_ids[2])
w_args = (payload.detach(), torch.zeros(C, device=dev), bg, masks, W, H, offs, ours_ids[2])
_, T_w, last_w = grendel_fast._C.warp_raster_fwd(*w_args, True, 2, 8)
T_gs = torch.where(T_w == 1, T_w, 1 - alpha_g[..., 0]).contiguous()
g_wgs = grendel_fast._C.warp_raster_bwd(*w_args, T_gs, last_w, v_img.contiguous(), True, 2, 8)
for name, sl in [("means2d", slice(0, 2)), ("conics", slice(2, 5)),
                 ("colors", slice(5, 8)), ("opacities", slice(8, 9))]:
    check(f"warp raster with gsplat's T_final: grad {name}", g_wgs[:, sl], g_g[:, sl], 1e-4)
    rel = ((g_w[:, sl] - g_g[:, sl]).norm() / g_g[:, sl].norm()).item()
    print(f"{'ok  ' if rel < 1e-4 else 'FAIL'} warp raster: grad {name}: rel L2 err {rel:.2e}")
    if rel >= 1e-4:
        failures.append(f"warp raster: grad {name}")
nocull, _ = grendel_fast.rasterize_warp(payload, torch.zeros(C, device=dev), W, H, offs,
                                        ours_ids[2], backgrounds=bg, masks=masks, cull=False)
check("warp raster: culled vs not", img_w, nocull, 0)
img_1, _ = grendel_fast.rasterize_warp(payload, torch.zeros(C, device=dev), W, H, offs,
                                       ours_ids[2], backgrounds=bg, masks=masks, pix=1)
g_1 = torch.autograd.grad((img_1 * v_img).sum(), payload)[0]
check("warp raster: 1 vs 2 pixels per thread, image", img_1, img_w, 0)
check("warp raster: 1 vs 2 pixels per thread, grads", g_1, g_w, 1e-4)
img_12, _ = grendel_fast.rasterize_warp(payload, torch.zeros(C, device=dev), W, H, offs,
                                        ours_ids[2], backgrounds=bg, masks=masks, pix=1,
                                        pix_bwd=2)
g_12 = torch.autograd.grad((img_12 * v_img).sum(), payload)[0]
check("warp raster: 1 pixel per thread forward, 2 backward, grads", g_12, g_w, 1e-5)
img_4, _ = grendel_fast.rasterize_warp(payload, torch.zeros(C, device=dev), W, H, offs,
                                       ours_ids[2], backgrounds=bg, masks=masks, pix=4)
g_4 = torch.autograd.grad((img_4 * v_img).sum(), payload)[0]
check("warp raster: 4 vs 2 pixels per thread, image", img_4, img_w, 0)
check("warp raster: 4 vs 2 pixels per thread, grads", g_4, g_w, 1e-4)
for pix, rw in [(1, 4), (1, 16), (2, 4), (2, 16), (4, 16)]:
    img_s, _ = grendel_fast.rasterize_warp(payload, torch.zeros(C, device=dev), W, H, offs,
                                           ours_ids[2], backgrounds=bg, masks=masks, pix=pix,
                                           rect_w=rw)
    g_s = torch.autograd.grad((img_s * v_img).sum(), payload)[0]
    check(f"warp raster: {pix} px, {rw} wide vs 2 px, 8 wide, image", img_s, img_w, 0)
    check(f"warp raster: {pix} px, {rw} wide vs 2 px, 8 wide, grads", g_s, g_w, 1e-4)
band_w, _ = grendel_fast.rasterize_warp(
    payload[k], torch.tensor([r0 * 16.0], device=dev), W, (r1 - r0) * 16,
    isect_offset_encode(band_ids[1], 1, tw, r1 - r0), band_ids[2])
check("warp raster: band rows vs full image rows", band_w[0], img_ours[1, r0 * 16:r1 * 16], 1e-5)

# Yang et al. rasterizer (--fast_raster yang): same image as the warp
# rasterizer, gradients to rounding, for each cull, reduction and batch size
for ell, pair, b in [(False, False, 192), (False, False, 32), (False, False, 256),
                     (True, False, 192), (False, True, 192), (True, True, 64)]:
    tag = f"yang ell={ell} pair={pair} batch={b}"
    img_y, _ = grendel_fast.rasterize_yang(payload, torch.zeros(C, device=dev), W, H, offs,
                                           ours_ids[2], backgrounds=bg, masks=masks,
                                           batch=b, ellipse=ell, pair=pair)
    g_y = torch.autograd.grad((img_y * v_img).sum(), payload)[0]
    check(f"{tag}: image", img_y, img_w, 0)
    check(f"{tag}: grads", g_y, g_w, 1e-4)
band_y, _ = grendel_fast.rasterize_yang(
    payload[k], torch.tensor([r0 * 16.0], device=dev), W, (r1 - r0) * 16,
    isect_offset_encode(band_ids[1], 1, tw, r1 - r0), band_ids[2])
check("yang raster: band rows vs warp raster", band_y, band_w, 0)

# brute force: tiles holding a pixel centre with alpha >= 1/255, for 500 pairs
sel = torch.randperm(len(gids), device=dev)[:500]
py, px = torch.meshgrid(torch.arange(H, device=dev) + 0.5, torch.arange(W, device=dev) + 0.5,
                        indexing="ij")
isect_tile = (ours_ids[1] >> 32) & ((1 << 32) - 1)
missing = 0
for p in sel.tolist():
    dx, dy = means2d[p, 0] - px, means2d[p, 1] - py
    a, b, c = conics[p]
    sigma = 0.5 * (a * dx * dx + c * dy * dy) + b * dx * dy
    alpha = torch.clamp(opac[p] * torch.exp(-sigma), max=0.999)
    need = ((alpha >= 1 / 255) & (sigma >= 0)).nonzero()
    need_tiles = set(((need[:, 0] // 16) * tw + need[:, 1] // 16).tolist())
    cam_bits = cids[p].item() << int(math.floor(math.log2(tw * th)) + 1)
    have = set((isect_tile[ours_ids[2] == p] - cam_bits).tolist())
    missing += len(need_tiles - have)
print(f"{'ok  ' if missing == 0 else 'FAIL'} brute force: {missing} needed tiles missing")
if missing:
    failures.append("brute force")


# --- 4. SSIM ---
a = torch.rand(1, 3, 120, 170, device=dev, requires_grad=True)
b = torch.rand(1, 3, 120, 170, device=dev)
v = torch.randn(1, 3, 120, 170, device=dev)
m1 = grendel_fast.ssim_map(a, b)
g1 = torch.autograd.grad((m1 * v).sum(), a)[0]
m2 = pixelwise_ssim_with_mask(a, b, torch.ones(120, 170, dtype=torch.bool, device=dev))
g2 = torch.autograd.grad((m2 * v).sum(), a)[0]
check("ssim map", m1, m2, 1e-4)
check("ssim grad", g1, g2, 1e-3)

# band L1 + SSIM (--fast_ssim band): renders [C, Hr, W, 3], uint8 GT, band
# heights; against fused SSIM and L1 on each band image
imgs = torch.rand(2, 40, 53, 3, device=dev, requires_grad=True)
gts = torch.randint(0, 256, (2, 3, 40, 53), dtype=torch.uint8, device=dev)
hts = torch.tensor([40, 27], dtype=torch.int32, device=dev)
wts = torch.tensor([[0.3, 0.7], [-0.2, 0.5]], device=dev)
sums = grendel_fast.band_l1_ssim(imgs, gts, hts)
g_band = torch.autograd.grad((sums * wts).sum(), imgs)[0]
ref = []
for i, h in enumerate(hts.tolist()):
    a, b = imgs[i, :h].permute(2, 0, 1), gts[i, :, :h] / 255.0
    ref.append(torch.stack([grendel_fast.ssim_map(a[None], b[None]).sum(), (a - b).abs().sum()]))
ref = torch.stack(ref)
g_ref = torch.autograd.grad((ref * wts).sum(), imgs)[0]
check("band L1+SSIM: sums", sums, ref, 1e-5)
check("band L1+SSIM: grad", g_band, g_ref, 1e-4)

# --- 5. route: gather into the send buffer, scatter of its gradient ---
P = 1000
src = [torch.randn(P, 2, device=dev), torch.randn(P, 3, device=dev),
       torch.randn(P, 3, device=dev), torch.rand(P, device=dev)]
src = [x.requires_grad_(True) for x in src]
dep, cam = torch.rand(P, device=dev), torch.randint(0, 5, (P,), device=dev)
idx = torch.randint(0, P, (1500,), device=dev)
buf = grendel_fast.gather_pairs(idx, *[x.detach() for x in src], dep, cam)
full = torch.cat([src[0], src[1], src[2], src[3][:, None]], 1)
check("route: gather", buf, torch.cat([full, dep[:, None], cam[:, None].float()], 1)[idx].detach(), 0)
g = torch.randn(1500, 9, device=dev)
for name, a, b in zip(["means2d", "conics", "colors", "opacities"],
                      grendel_fast.scatter_pairs_grad(idx, g, P),
                      torch.autograd.grad((full[idx] * g).sum(), src)):
    check(f"route: scatter grad {name}", a, b, 1e-5)

# --- 6. sparse Adam: all rows = torch Adam; other rows untouched ---
p1 = torch.randn(1000, 3, 16, device=dev, requires_grad=True)
p2 = p1.detach().clone().requires_grad_(True)
opt = torch.optim.Adam([p1], lr=0.01, betas=(0.8, 0.95), eps=1e-15)
m, v_ = torch.zeros_like(p2), torch.zeros_like(p2)
rows_all = torch.arange(1000, device=dev)
for step in range(1, 4):
    g = torch.randn_like(p1)
    p1.grad = g.clone()
    opt.step()
    grendel_fast.sparse_adam_step(p2.data, g, m, v_, rows_all, 0.01, 0.8, 0.95, 1e-15, step)
check("sparse Adam, all rows vs torch Adam", p2.detach(), p1.detach(), 1e-5)
before = p2.detach().clone()
grendel_fast.sparse_adam_step(p2.data, torch.randn_like(p2), m, v_, rows_all[:10], 0.01, 0.8, 0.95, 1e-15, 4)
check("sparse Adam, unselected rows unchanged", p2.detach()[10:], before[10:], 0)

print("ALL OK" if not failures else f"FAILED: {failures}")
sys.exit(1 if failures else 0)
