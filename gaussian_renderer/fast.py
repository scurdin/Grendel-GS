"""The "fast" backend: Grendel's image-space distribution on sparse pairs.

Per step, on each GPU:
1. Project the local Gaussian shard onto all B cameras of the batch as packed
   (camera, Gaussian) pairs. Memory and work scale with visible pairs, not
   with B x N.
2. Bound each pair by the ellipse where its alpha reaches 1/255 and count its
   tiles per tile row exactly. Pairs without tiles are dropped. The per-row
   counts of all GPUs, summed with one all-reduce, are the cost of every tile
   row in this step; the image split balances them (``--balance pairs``).
3. Send each pair to the GPUs owning its rows: one gather into the send
   buffer and one all_to_all_single (backward: one all_to_all_single and one
   scatter-add; csrc/route.cu).
4. Sort each band's tile lists (pairs by depth, then stable 32-bit tile keys),
   render the bands with the warp-autonomous rasterizer (csrc/raster.cu), and
   compute L1 + SSIM on all bands with one fused kernel pair
   (csrc/fused_ssim/band_loss.cu).

Ablation flags turn single parts back into their baseline: --fast_raster
gsplat (gsplat's warp-reduced rasterize_to_pixels) or yang (Yang et al.
2026's block-batched rasterizer with warp-level bbox culling, options
--yang_batch, --yang_cull, --yang_reduce), --fast_sort keys64 (one
sort of 64-bit camera/tile/depth keys), --fast_route separate (payload cat,
row gathers, two all-to-alls), --fast_sh_bwd pair (SH backward with a thread
per pair), --fast_bounds 3sigma (gsplat's square bounds), --fast_raster_bwd
lane (with --fast_raster gsplat: per-lane gradient atomics, as 3DGS),
--fast_ssim fused (per-band fused SSIM, PyTorch L1) or torch (Grendel's
PyTorch SSIM), --fast_adam foreach (PyTorch's default Adam), --balance
uniform, --fast_raster_pix 2 (2 pixels per thread on few tiles too),
--fast_raster_cull off (warp rasterizer without its per-warp cull).
"""

import math

import torch
import torch.distributed as dist
from gsplat import fully_fused_projection, isect_offset_encode, rasterize_to_pixels

import grendel_fast
import utils.general_utils as utils
from gaussian_renderer.workload_division import strategies_from_division_pos
from utils.loss_utils import pixelwise_ssim_with_mask

TILE = 16


class _AllToAll(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, send_counts, recv_counts):
        ctx.send_counts, ctx.recv_counts = send_counts, recv_counts
        out = x.new_empty((sum(recv_counts),) + x.shape[1:])
        dist.all_to_all_single(
            out, x.contiguous(), recv_counts, send_counts, group=utils.DEFAULT_GROUP
        )
        return out

    @staticmethod
    def backward(ctx, g):
        out = g.new_empty((sum(ctx.send_counts),) + g.shape[1:])
        dist.all_to_all_single(
            out, g.contiguous(), ctx.send_counts, ctx.recv_counts,
            group=utils.DEFAULT_GROUP,
        )
        return out, None, None


class _RoutePairs(torch.autograd.Function):
    """The gather of the pairs to send and the all-to-all, fused: rows of
    [means2d, conic, rgb, opacity, depth, camera id] gathered straight into
    the send buffer (csrc/route.cu). The backward sends back only the 9
    payload gradients and scatters them into the pair arrays' gradients."""

    @staticmethod
    def forward(ctx, means2d, conics, colors, opac, depths, cids, send_idx, send_counts,
                recv_counts):
        buf = grendel_fast.gather_pairs(send_idx, means2d, conics, colors, opac, depths, cids)
        out = buf.new_empty((sum(recv_counts), buf.shape[1]))
        dist.all_to_all_single(out, buf, recv_counts, send_counts, group=utils.DEFAULT_GROUP)
        ctx.save_for_backward(send_idx)
        ctx.counts, ctx.n_pairs = (send_counts, recv_counts), means2d.shape[0]
        return out

    @staticmethod
    def backward(ctx, g):
        (send_idx,) = ctx.saved_tensors
        send_counts, recv_counts = ctx.counts
        g = g[:, :9].contiguous()
        back = g.new_empty((sum(send_counts), 9))
        dist.all_to_all_single(back, g, send_counts, recv_counts, group=utils.DEFAULT_GROUP)
        grads = grendel_fast.scatter_pairs_grad(send_idx, back, ctx.n_pairs)
        return grads + (None,) * 5


# Below these many rendered tiles per SM, the warp rasterizer's forward
# (backward) runs 1 pixel per thread instead of 2. With 2, each 16x16 tile is
# 4 warps instead of 8, so its heaviest tiles take longer; on few tiles they
# finish last on a few SMs while the rest idle (Truck, one 979x560 band, 16
# tiles per SM: average SM busy 48% of the forward with 2, 66% with 1).
# Calibrated on GH200 (132 SMs) with Truck's bands copied 1-16 times
# (bench_raster.sbatch truckprof): 1 pixel wins the forward up to 132 tiles per
# SM, loses from 263; wins the backward at 16, loses from 33.
PIX1_TILES_PER_SM = (192, 24)


def raster_pix(mode, tiles):
    """Pixels per thread of the warp rasterizer's forward and backward."""
    if mode != "auto":
        return int(mode), int(mode)
    sms = torch.cuda.get_device_properties(torch.cuda.current_device()).multi_processor_count
    return tuple(1 if tiles < t * sms else 2 for t in PIX1_TILES_PER_SM)


def all_to_all(x, send_counts, recv_counts, differentiable):
    if differentiable:
        return _AllToAll.apply(x, send_counts, recv_counts)
    out = x.new_empty((sum(recv_counts),) + x.shape[1:])
    dist.all_to_all_single(
        out, x.contiguous(), recv_counts, send_counts, group=utils.DEFAULT_GROUP
    )
    return out


def camera_matrices(cameras):
    Ks, viewmats = [], []
    for cam in cameras:
        fx = cam.image_width / (2 * math.tan(cam.FoVx * 0.5))
        fy = cam.image_height / (2 * math.tan(cam.FoVy * 0.5))
        Ks.append(
            torch.tensor(
                [[fx, 0, cam.image_width / 2.0], [0, fy, cam.image_height / 2.0], [0, 0, 1]],
                device="cuda",
            )
        )
        viewmats.append(cam.world_view_transform.transpose(0, 1))
    campos = torch.stack([cam.camera_center for cam in cameras]).contiguous()
    return torch.stack(Ks), torch.stack(viewmats), campos


def preprocess(cameras, pc, mode="train"):
    """Steps 1-2 on the local shard. Returns the pairs that touch a tile."""
    timers = utils.get_timers()
    B = len(cameras)
    H, W = utils.IMG_H, utils.IMG_W
    Ks, viewmats, campos = camera_matrices(cameras)

    if timers is not None:
        timers.start("forward_preprocess_gaussians")
    means = pc.get_xyz
    cids, gids, radii, means2d, depths, conics, _ = fully_fused_projection(
        means, None, pc.get_rotation, pc.get_scaling, viewmats, Ks, W, H,
        packed=True,
    )
    # Gathers use index_select: its backward is an index_add, while x[idx]'s
    # (index_put with accumulate) sorts the indices first.
    opac_all = pc.get_opacity.squeeze(1)
    square = utils.get_args().fast_bounds == "3sigma"
    with torch.no_grad():
        n_tiles, rows, hist = grendel_fast.tile_rows_and_hist(
            means2d.detach(), conics.detach(), opac_all.detach()[gids], cids, B,
            TILE, utils.TILE_X, utils.TILE_Y, radii=radii if square else None,
        )
        keep = (n_tiles > 0).nonzero().squeeze(1)
    kept_gids = gids[keep]
    pkg = {
        "B": B,
        "visible_gids": gids,  # all pairs in the frustum, for densification
        "cids": cids[keep],
        "gids": kept_gids,
        "rows": rows[keep],
        "means2d": means2d.index_select(0, keep),
        "conics": conics.index_select(0, keep),
        "depths": depths[keep].detach(),
        "opacities": opac_all.index_select(0, kept_gids),
        "row_hist": hist,
        "radii": radii[keep] if square else None,
    }
    if mode == "train":
        pkg["means2d"].retain_grad()
    pkg["colors"] = torch.clamp_min(
        grendel_fast.sh_colors(
            pc.active_sh_degree, pkg["gids"], pkg["cids"], means, campos,
            pc._features_dc, pc._features_rest,
            per_pair_bwd=utils.get_args().fast_sh_bwd == "pair",
        ),
        0.0,
    )
    if timers is not None:
        timers.stop("forward_preprocess_gaussians")
    return pkg


def split_rows(cost, world_size, min_rows, snap=0.0):
    """Split points over the concatenated rows with equal cost per part, each
    part at least min_rows rows long. A point moves to the nearest image
    border if that shifts the cost by at most `snap` of a part's share:
    cutting an image costs an extra band (loading, rendering, loss) and
    pairs duplicated across the cut."""
    n = cost.numel()
    prefix = torch.cumsum(cost.double(), 0)
    share = prefix[-1] / world_size
    targets = torch.arange(1, world_size, device=cost.device) * share
    pos = [0] + torch.searchsorted(prefix, targets, right=True).cpu().tolist() + [n]
    borders = torch.arange(0, n + 1, utils.TILE_Y, device=cost.device)
    border_cost = torch.cat([prefix.new_zeros(1), prefix[borders[1:] - 1]])
    nearest = torch.argmin((border_cost[None, :] - targets[:, None]).abs(), dim=1)
    gap = (border_cost[nearest] - targets).abs() / share
    nearest, gap = borders[nearest].cpu().tolist(), gap.cpu().tolist()
    for i in range(1, world_size):
        r = pos[i] % utils.TILE_Y
        if gap[i - 1] <= snap:
            pos[i] = nearest[i - 1]
        # within one row of an image border: snap, as Grendel does
        elif r <= 1:
            pos[i] -= r
        elif r >= utils.TILE_Y - 1:
            pos[i] += utils.TILE_Y - r
    # then enforce the minimum part size from both ends
    for i in range(1, world_size):
        pos[i] = max(pos[i], pos[i - 1] + min_rows)
    for i in range(world_size - 1, 0, -1):
        pos[i] = min(pos[i], pos[i + 1] - min_rows)
    return pos


def division(cameras, pkg, balance=None):
    """Image split from the summed per-row tile counts of this step."""
    args = utils.get_args()
    balance = balance or args.balance
    world_size = utils.DEFAULT_GROUP.size()
    hist = pkg["row_hist"].to(torch.int64)
    if world_size > 1:
        dist.all_reduce(hist, op=dist.ReduceOp.SUM, group=utils.DEFAULT_GROUP)
    pkg["global_row_hist"] = hist
    if balance == "pairs":
        cost = hist.flatten().double() + args.balance_tile_cost * utils.TILE_X
    elif balance == "uniform":
        cost = torch.ones(hist.numel(), device="cuda", dtype=torch.float64)
    else:
        raise ValueError(f"unknown --balance {balance}")
    pos = (
        split_rows(cost, world_size, min_rows=2, snap=args.balance_snap)
        if world_size > 1
        else [0, hist.numel()]
    )
    pkg["division_pos"] = pos
    return strategies_from_division_pos(cameras, pos)


def all2all_and_render(pkg, gpuid2tasks, background):
    """Steps 3-4: route pairs to row owners and render the local bands.
    Returns a list of (camera index, first tile row, band image [3, h, W])."""
    timers = utils.get_timers()
    args = utils.get_args()
    world_size = utils.DEFAULT_GROUP.size()
    H, W = utils.IMG_H, utils.IMG_W
    # fused gather + all-to-all (no 3-sigma radii column)
    fused = world_size > 1 and args.fast_route == "fused" and pkg["radii"] is None
    if not fused:
        payload = torch.cat(
            [pkg["means2d"], pkg["conics"], pkg["colors"], pkg["opacities"][:, None]], 1
        )
        aux = [pkg["depths"], pkg["cids"].float()]
        if pkg["radii"] is not None:
            aux.append(pkg["radii"].float())
        aux = torch.stack(aux, 1)

    if world_size > 1:
        if timers is not None:
            timers.start("forward_all_to_all_communication")
        div = torch.tensor(pkg["division_pos"], device="cuda")
        first = pkg["cids"] * utils.TILE_Y + pkg["rows"][:, 0]
        last = pkg["cids"] * utils.TILE_Y + pkg["rows"][:, 1] - 1
        lo = torch.searchsorted(div, first, right=True) - 1
        hi = torch.searchsorted(div, last, right=True) - 1
        # pairs per destination rank, each rank's in pair order: the nonzeros
        # of the [rank, pair] mask in row-major order
        ranks = torch.arange(world_size, device="cuda")[:, None]
        to_rank = (lo[None, :] <= ranks) & (hi[None, :] >= ranks)
        send_counts = to_rank.sum(1)
        send_idx = to_rank.view(-1).nonzero().squeeze(1) % len(lo)
        recv_counts = torch.empty_like(send_counts)
        dist.all_to_all_single(recv_counts, send_counts, group=utils.DEFAULT_GROUP)
        send_counts, recv_counts = send_counts.tolist(), recv_counts.tolist()
        pkg["send_counts"] = send_counts
        if fused:
            # rows [R, 11]: the payload's 9 columns, depth, camera id
            payload = _RoutePairs.apply(
                pkg["means2d"], pkg["conics"], pkg["colors"], pkg["opacities"],
                pkg["depths"], pkg["cids"], send_idx, send_counts, recv_counts,
            )
            aux = payload[:, 9:]
        else:
            payload = all_to_all(
                payload.index_select(0, send_idx), send_counts, recv_counts, True
            )
            aux = all_to_all(aux[send_idx], send_counts, recv_counts, False)
        if timers is not None:
            timers.stop("forward_all_to_all_communication")

    # every GPU owns at least min_rows rows, so every GPU's loss depends on
    # the received pairs and all of them join the all-to-all's backward
    tasks = gpuid2tasks[utils.DEFAULT_GROUP.rank()]
    assert len(tasks) > 0, "each GPU must render at least one band"
    if timers is not None:
        timers.start("forward_render_gaussians")
    C = len(tasks)
    cam_map = torch.full((pkg["B"],), -1, dtype=torch.int64, device="cuda")
    cam_map[torch.tensor([t[0] for t in tasks], device="cuda")] = torch.arange(C, device="cuda")
    lcids = cam_map[aux[:, 1].long()]
    band_rows = torch.tensor([t[2] - t[1] for t in tasks], dtype=torch.int32, device="cuda")
    band_y0 = torch.tensor([t[1] * TILE for t in tasks], dtype=torch.float32, device="cuda")
    band_h = [min(t[2] * TILE, H) - t[1] * TILE for t in tasks]
    tiles_h = max(t[2] - t[1] for t in tasks)

    warp = args.fast_raster in ("warp", "yang")
    means2d, conics, colors, opac = torch.split(payload[:, :9], [2, 3, 3, 1], dim=1)
    shift = torch.zeros_like(means2d)
    shift[:, 1] = band_y0[lcids]
    # the warp and yang rasterizers shift by band_y0 themselves and take the
    # payload as is
    means2d = means2d.detach() - shift if warp else means2d - shift
    opac = opac.squeeze(1)
    # The split works on TILE-row granularity; the rasterizer may use smaller
    # tiles (--raster_tile), which test fewer pixels per Gaussian-tile pair.
    rt = args.raster_tile
    assert not warp or rt == TILE, f"--fast_raster {args.fast_raster} needs --raster_tile 16"
    f = TILE // rt
    rtiles_w, rtiles_h = (W + rt - 1) // rt, tiles_h * f
    rrows = band_rows * f
    radii = aux[:, 2].int() if aux.shape[1] > 2 else None
    isect_args = (
        means2d.detach(), conics.detach(), opac.detach(), aux[:, 0].contiguous(),
        lcids, C, rt, rtiles_w, rtiles_h,
    )
    if args.fast_sort == "presort":
        flatten_ids, offsets = grendel_fast.isect_tiles_sorted(
            *isect_args, row_limits=rrows, radii=radii
        )
    else:
        _, isect_ids, flatten_ids = grendel_fast.isect_tiles_accu(
            *isect_args, row_limits=rrows, radii=radii
        )
        offsets = isect_offset_encode(isect_ids, C, rtiles_w, rtiles_h)
    masks = (
        torch.arange(rtiles_h, device="cuda")[None, :, None] < rrows[:, None, None]
    ).expand(C, rtiles_h, rtiles_w)
    bg = None if background is None else background[None].repeat(C, 1)
    if args.fast_raster == "yang":
        render, _ = grendel_fast.rasterize_yang(
            payload, band_y0, W, tiles_h * TILE, offsets, flatten_ids, backgrounds=bg,
            masks=masks, batch=args.yang_batch, ellipse=args.yang_cull == "ellipse",
            pair=args.yang_reduce == "pair",
        )
    elif warp:
        pix, pix_bwd = raster_pix(args.fast_raster_pix, sum(t[2] - t[1] for t in tasks) * rtiles_w)
        render, _ = grendel_fast.rasterize_warp(
            payload, band_y0, W, tiles_h * TILE, offsets, flatten_ids, backgrounds=bg,
            masks=masks, pix=pix, pix_bwd=pix_bwd, cull=args.fast_raster_cull == "on",
        )
    elif args.fast_raster_bwd == "lane":
        render, _ = grendel_fast.rasterize_packed(
            means2d, conics, colors, opac, W, tiles_h * TILE, rt, offsets,
            flatten_ids, backgrounds=bg, masks=masks,
        )
    else:
        render, _ = rasterize_to_pixels(
            means2d, conics, colors, opac, W, tiles_h * TILE, rt, offsets,
            flatten_ids, backgrounds=bg, masks=masks, packed=True,
        )
    pkg["n_isects"] = flatten_ids.numel()
    pkg["render"], pkg["band_h"] = render, band_h
    _maybe_dump_raster(
        payload, band_y0, lcids, C, W, tiles_h, offsets, flatten_ids, masks, bg, render
    )
    bands = [
        (t[0], t[1], render[i, : band_h[i]].permute(2, 0, 1)) for i, t in enumerate(tasks)
    ]
    if timers is not None:
        timers.stop("forward_render_gaussians")
    return bands


_dump_calls = 0


def _maybe_dump_raster(payload, band_y0, lcids, C, W, tiles_h, offsets, flatten_ids,
                       masks, bg, render):
    """Profiling: with FAST_DUMP_DIR and FAST_DUMP_CALLS (e.g. "30,31") set,
    save rank 0's rasterizer inputs and the render's gradient of those
    training calls, for profiling/bench_raster.py."""
    import os

    global _dump_calls
    out_dir = os.environ.get("FAST_DUMP_DIR")
    if not out_dir or not render.requires_grad or utils.DEFAULT_GROUP.rank() != 0:
        return
    _dump_calls += 1
    if str(_dump_calls) not in os.environ.get("FAST_DUMP_CALLS", "").split(","):
        return
    d = {
        "payload": payload.detach().clone(), "band_y0": band_y0, "lcids": lcids,
        "C": C, "W": W, "H": tiles_h * TILE, "offsets": offsets,
        "flatten_ids": flatten_ids, "masks": masks, "bg": bg,
        "render": render.detach().clone(),
    }
    path = os.path.join(out_dir, f"raster_rk0_call{_dump_calls}.pt")

    def hook(g):
        d["v_render"] = g.detach().clone()
        torch.save(d, path)

    render.register_hook(hook)


def loss(bands, cameras, pkg=None):
    """Grendel's per-band L1 and SSIM sums over the full image's pixel count.
    Returns the summed loss and [Ll1, ssim] per camera (0 if not local).
    With --fast_ssim band (and pkg from all2all_and_render), one fused kernel
    pair over all bands (csrc/fused_ssim/band_loss.cu)."""
    args = utils.get_args()
    timers = utils.get_timers()
    if timers is not None:
        timers.start("loss_computation")
    norm = utils.get_num_pixels() * 3
    losses = [[0.0, 0.0] for _ in cameras]
    loss_sum = 0.0
    if args.fast_ssim == "band" and pkg is not None and bands:
        render, band_h = pkg["render"], pkg["band_h"]
        gt = torch.empty((render.shape[0], 3) + render.shape[1:3], dtype=torch.uint8,
                         device="cuda")
        for i, (k, _, img) in enumerate(bands):
            assert cameras[k].original_image.shape[1] == band_h[i]
            gt[i, :, : band_h[i]] = cameras[k].original_image
        heights = torch.tensor(band_h, dtype=torch.int32, device="cuda")
        sums = grendel_fast.band_l1_ssim(render, gt, heights) / norm  # [C, (ssim, l1)]
        loss_sum = (
            (1.0 - args.lambda_dssim) * sums[:, 1] + args.lambda_dssim * (1.0 - sums[:, 0])
        ).sum()
        for i, (k, _, _) in enumerate(bands):
            losses[k] = [sums[i, 1], sums[i, 0]]
        bands = []
    for k, _, img in bands:
        gt = torch.clamp(cameras[k].original_image / 255.0, 0.0, 1.0)
        Ll1 = torch.abs(img - gt).sum() / norm
        if args.fast_ssim == "torch":
            ones = torch.ones(img.shape[1:], dtype=torch.bool, device="cuda")
            ssim = pixelwise_ssim_with_mask(img, gt, ones).sum() / norm
        else:
            ssim = grendel_fast.ssim_map(img[None], gt[None]).sum() / norm
        loss_sum = loss_sum + (1.0 - args.lambda_dssim) * Ll1 + args.lambda_dssim * (1.0 - ssim)
        losses[k] = [Ll1, ssim]
    if not torch.is_tensor(loss_sum):  # no local bands
        loss_sum = torch.zeros((), device="cuda", requires_grad=True)
    if timers is not None:
        timers.stop("loss_computation")
    return loss_sum * args.lr_scale_loss, losses


@torch.no_grad()
def render_full_images(cameras, pc, background):
    """Full images on every GPU, for evaluation."""
    pkg = preprocess(cameras, pc, mode="test")
    _, gpuid2tasks = division(cameras, pkg)
    bands = all2all_and_render(pkg, gpuid2tasks, background)
    images = [
        torch.zeros((3, utils.IMG_H, utils.IMG_W), device="cuda") for _ in cameras
    ]
    for k, row0, img in bands:
        images[k][:, row0 * TILE : row0 * TILE + img.shape[1]] = img
    if utils.DEFAULT_GROUP.size() > 1:
        for img in images:
            dist.all_reduce(img, op=dist.ReduceOp.SUM, group=utils.DEFAULT_GROUP)
    return images


@torch.no_grad()
def add_densification_stats(gaussians, pkg):
    g = pkg["means2d"].grad
    if g is None:
        return
    scale = torch.tensor([utils.IMG_W * 0.5, utils.IMG_H * 0.5], device="cuda")
    norms = torch.norm(g * scale, dim=-1, keepdim=True)
    gaussians.xyz_gradient_accum.index_add_(0, pkg["gids"], norms)
    vis = pkg["visible_gids"]
    gaussians.denom.index_add_(0, vis, torch.ones((len(vis), 1), device="cuda"))
