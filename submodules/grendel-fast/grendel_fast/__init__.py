import torch
from torch import Tensor

from . import _C, _ssim


def _opt(x):
    return None if x is None else x.contiguous()


def tile_rows_and_hist(means2d, conics, opacities, camera_ids, C, tile_size, tile_w, tile_h,
                       radii=None):
    """Tiles per pair [nnz], tile-row range [nnz, 2] and tiles per row [C, tile_h].
    With radii [nnz] (int32), 3-sigma squares instead of the alpha ellipse."""
    return _C.tile_rows_and_hist(
        means2d.contiguous(), conics.contiguous(), opacities.contiguous(),
        camera_ids.contiguous(), _opt(radii), C, tile_size, tile_w, tile_h,
    )


def isect_tiles_accu(
    means2d, conics, opacities, depths, camera_ids, C, tile_size, tile_w, tile_h,
    row_limits=None, radii=None,
):
    """gsplat-compatible (tiles_per_gauss, isect_ids, flatten_ids), opacity-aware
    (or 3-sigma squares if radii is given)."""
    return _C.isect_tiles_accu(
        means2d.contiguous(), conics.contiguous(), opacities.contiguous(),
        depths.contiguous(), camera_ids.contiguous(), _opt(row_limits), _opt(radii),
        C, tile_size, tile_w, tile_h,
    )


def isect_tiles_sorted(
    means2d, conics, opacities, depths, camera_ids, C, tile_size, tile_w, tile_h,
    row_limits=None, radii=None,
):
    """isect_tiles_accu's sorted lists via a depth sort of the pairs and a
    32-bit tile sort: (flatten_ids, offsets [C, tile_h, tile_w])."""
    return _C.isect_tiles_sorted(
        means2d.contiguous(), conics.contiguous(), opacities.contiguous(),
        depths.contiguous(), camera_ids.contiguous(), _opt(row_limits), _opt(radii),
        C, tile_size, tile_w, tile_h,
    )


class _SHPacked(torch.autograd.Function):
    @staticmethod
    def forward(ctx, deg, gids, cids, means, campos, dc, rest, per_pair):
        ctx.deg, ctx.per_pair = deg, per_pair
        ctx.save_for_backward(gids, cids, means, campos, dc, rest)
        return _C.sh_packed_fwd(deg, gids, cids, means, campos, dc, rest)

    @staticmethod
    def backward(ctx, v_colors):
        gids, cids, means, campos, dc, rest = ctx.saved_tensors
        v_dc, v_rest, v_means = _C.sh_packed_bwd(
            ctx.deg, gids, cids, means, campos, dc, rest, v_colors.contiguous(),
            ctx.per_pair,
        )
        return None, None, None, v_means, None, v_dc, v_rest, None


def sh_colors(deg: int, gids: Tensor, cids: Tensor, means: Tensor, campos: Tensor,
              dc: Tensor, rest: Tensor, per_pair_bwd: bool = False) -> Tensor:
    """SH colour + 0.5 of Gaussian gids[p] seen from campos[cids[p]], [P, 3].
    The backward runs 16 threads per pair (coalesced atomics), or one with
    per_pair_bwd (the ablation baseline)."""
    return _SHPacked.apply(
        deg, gids.contiguous(), cids.contiguous(), means.contiguous(),
        campos.contiguous(), dc.contiguous(), rest.contiguous(), per_pair_bwd,
    )


class _RasterLane(torch.autograd.Function):
    """gsplat's packed rasterize_to_pixels forward; backward with per-lane
    atomics (3DGS-style) or the copy of gsplat's warp-reduced one."""

    @staticmethod
    def forward(ctx, means2d, conics, colors, opacities, backgrounds, masks, width,
                height, tile_size, offsets, flatten_ids, warp_reduce):
        from gsplat.cuda._wrapper import _make_lazy_cuda_func

        render_colors, render_alphas, last_ids = _make_lazy_cuda_func(
            "rasterize_to_pixels_fwd"
        )(means2d, conics, colors, opacities, backgrounds, masks, width, height,
          tile_size, offsets, flatten_ids)
        ctx.save_for_backward(means2d, conics, colors, opacities, backgrounds, masks,
                              offsets, flatten_ids, render_alphas, last_ids)
        ctx.dims = (width, height, tile_size, warp_reduce)
        return render_colors, render_alphas.float()

    @staticmethod
    def backward(ctx, v_colors, v_alphas):
        (means2d, conics, colors, opacities, backgrounds, masks, offsets, flatten_ids,
         render_alphas, last_ids) = ctx.saved_tensors
        width, height, tile_size, warp_reduce = ctx.dims
        v_means2d, v_conics, v_cols, v_opac = _C.raster_bwd(
            means2d, conics, colors, opacities, backgrounds, masks, width, height,
            tile_size, offsets, flatten_ids, render_alphas, last_ids,
            v_colors.contiguous(), v_alphas.contiguous(), warp_reduce,
        )
        v_bg = None
        if ctx.needs_input_grad[4]:
            v_bg = (v_colors * (1.0 - render_alphas).float()).sum(dim=(1, 2))
        return (v_means2d, v_conics, v_cols, v_opac, v_bg) + (None,) * 7


def rasterize_packed(means2d, conics, colors, opacities, width, height, tile_size,
                     offsets, flatten_ids, backgrounds=None, masks=None, warp_reduce=False):
    """Packed RGB rasterize_to_pixels with this extension's backward."""
    return _RasterLane.apply(
        means2d.contiguous(), conics.contiguous(), colors.contiguous(),
        opacities.contiguous(), _opt(backgrounds), _opt(masks), width, height,
        tile_size, offsets.contiguous(), flatten_ids.contiguous(), warp_reduce,
    )


class _RasterWarp(torch.autograd.Function):
    @staticmethod
    def forward(ctx, payload, y0s, backgrounds, masks, width, height, offsets,
                flatten_ids, cull, pix, pix_bwd, rect_w, rect_w_bwd):
        rgb, T, last = _C.warp_raster_fwd(payload, y0s, backgrounds, masks, width, height,
                                          offsets, flatten_ids, cull, pix, rect_w)
        ctx.save_for_backward(payload, y0s, backgrounds, masks, offsets, flatten_ids, T,
                              last)
        ctx.dims = (width, height, cull, pix_bwd, rect_w_bwd)
        ctx.mark_non_differentiable(T)
        return rgb, T

    @staticmethod
    def backward(ctx, v_rgb, v_T):
        payload, y0s, backgrounds, masks, offsets, flatten_ids, T, last = ctx.saved_tensors
        width, height, cull, pix, rect_w = ctx.dims
        v_payload = _C.warp_raster_bwd(payload, y0s, backgrounds, masks, width, height,
                                       offsets, flatten_ids, T, last, v_rgb.contiguous(),
                                       cull, pix, rect_w)
        return (v_payload,) + (None,) * 12


def rasterize_warp(payload, y0s, width, height, offsets, flatten_ids, backgrounds=None,
                   masks=None, cull=True, pix=2, pix_bwd=None, rect_w=8, rect_w_bwd=None):
    """Warp-autonomous rasterizer (csrc/raster.cu) on 16x16 tile lists.
    payload [P, >= 9] = means2d (2), conic (3), rgb (3), opacity per pair (other
    columns are ignored and get zero gradients), means in
    image coordinates; row i of camera c's band is image row i + y0s[c].
    Returns rgb [C, H, W, 3] and the final transmittance [C, H, W]; gradients
    flow to payload only. pix: pixels per thread (1, 2 or 4) of the forward, pix_bwd
    of the backward (default pix); rect_w, rect_w_bwd: width of a warp's pixel
    rect (4, 8 or 16; 4 not with 4 pixels per thread). The two passes share only
    per-pixel outputs, so any choice gives the same image and gradients."""
    return _RasterWarp.apply(
        payload.contiguous(), y0s.contiguous().float(), _opt(backgrounds), _opt(masks),
        width, height, offsets.contiguous(), flatten_ids.contiguous(), cull, pix,
        pix if pix_bwd is None else pix_bwd, rect_w,
        rect_w if rect_w_bwd is None else rect_w_bwd,
    )


class _RasterYang(torch.autograd.Function):
    @staticmethod
    def forward(ctx, payload, y0s, backgrounds, masks, width, height, offsets,
                flatten_ids, batch, ellipse, pair):
        packed = _C.yang_pack(payload)
        rgb, T, last = _C.yang_raster_fwd(packed, y0s, backgrounds, masks, width, height,
                                          offsets, flatten_ids, ellipse, batch)
        ctx.save_for_backward(packed, y0s, backgrounds, masks, offsets, flatten_ids, T,
                              last)
        ctx.dims = (payload.shape[1], width, height, batch, ellipse, pair)
        ctx.mark_non_differentiable(T)
        return rgb, T

    @staticmethod
    def backward(ctx, v_rgb, v_T):
        packed, y0s, backgrounds, masks, offsets, flatten_ids, T, last = ctx.saved_tensors
        ld, width, height, batch, ellipse, pair = ctx.dims
        v_payload = _C.yang_raster_bwd(packed, ld, y0s, backgrounds, masks, width, height,
                                       offsets, flatten_ids, T, last, v_rgb.contiguous(),
                                       ellipse, pair, batch)
        return (v_payload,) + (None,) * 10


def rasterize_yang(payload, y0s, width, height, offsets, flatten_ids, backgrounds=None,
                   masks=None, batch=192, ellipse=False, pair=False):
    """Block-batched rasterizer with warp-level bbox culling after Yang et al.
    2026 (csrc/raster_yang.cu); same inputs and outputs as rasterize_warp.
    batch: entries per shared-memory batch (multiple of 32, <= 256).
    ellipse: cull with raster.cu's ellipse test instead of the bbox.
    pair: backward with raster.cu's two-Gaussian reduce-scatter instead of
    gsplat's per-value warp sums."""
    return _RasterYang.apply(
        payload.contiguous(), y0s.contiguous().float(), _opt(backgrounds), _opt(masks),
        width, height, offsets.contiguous(), flatten_ids.contiguous(), batch, ellipse, pair,
    )


def gather_pairs(idx, means2d, conics, colors, opacities, depths, camera_ids):
    """Rows idx of [means2d, conic, rgb, opacity, depth, camera id] as one
    [len(idx), 11] float buffer (csrc/route.cu). No autograd."""
    return _C.gather_pairs(idx.contiguous(), means2d.contiguous(), conics.contiguous(),
                           colors.contiguous(), opacities.contiguous(),
                           depths.contiguous(), camera_ids.contiguous())


def scatter_pairs_grad(idx, grad, n_pairs):
    """Backward of gather_pairs' first 9 columns: grad [len(idx), 9] added
    into (means2d, conic, rgb, opacity) gradients of n_pairs rows."""
    return _C.scatter_pairs_grad(idx.contiguous(), grad.contiguous(), n_pairs)


_C1, _C2 = 0.01**2, 0.03**2


class _SSIMMap(torch.autograd.Function):
    @staticmethod
    def forward(ctx, img1, img2):
        ssim_map, dm_dmu1, dm_dsigma1_sq, dm_dsigma12 = _ssim.fusedssim(
            _C1, _C2, img1, img2, True
        )
        ctx.save_for_backward(img1, img2, dm_dmu1, dm_dsigma1_sq, dm_dsigma12)
        return ssim_map

    @staticmethod
    def backward(ctx, v_map):
        img1, img2, dm_dmu1, dm_dsigma1_sq, dm_dsigma12 = ctx.saved_tensors
        grad = _ssim.fusedssim_backward(
            _C1, _C2, img1, img2, v_map.contiguous(), dm_dmu1, dm_dsigma1_sq,
            dm_dsigma12,
        )
        return grad, None


def ssim_map(img1: Tensor, img2: Tensor) -> Tensor:
    """Per-pixel SSIM, 11x11 Gaussian window, zero padding; [B, 3, H, W]."""
    return _SSIMMap.apply(img1.contiguous(), img2.detach().contiguous())


class _BandL1SSIM(torch.autograd.Function):
    @staticmethod
    def forward(ctx, img, gt, heights):
        sums, dm0, dm1, dm2 = _ssim.band_l1_ssim(_C1, _C2, img, gt, heights)
        ctx.save_for_backward(img, gt, heights, dm0, dm1, dm2)
        return sums

    @staticmethod
    def backward(ctx, v_sums):
        img, gt, heights, dm0, dm1, dm2 = ctx.saved_tensors
        v_img = _ssim.band_l1_ssim_backward(_C1, _C2, img, gt, heights, dm0, dm1, dm2,
                                           v_sums.contiguous())
        return v_img, None, None


def band_l1_ssim(img: Tensor, gt: Tensor, heights: Tensor) -> Tensor:
    """Per band, the sums of the SSIM map (11x11 Gaussian window, zero padding
    at band borders) and of |img - gt|, [C, 2], over the first heights[c]
    rows of img [C, Hr, W, 3] (the rasterizer's layout) against uint8 gt
    [C, 3, Hr, W] / 255 (csrc/fused_ssim/band_loss.cu)."""
    return _BandL1SSIM.apply(img.contiguous(), gt.contiguous(),
                             heights.to(torch.int32).contiguous())


def sparse_adam_step(param, grad, exp_avg, exp_avg_sq, rows, lr, beta1, beta2, eps, step):
    """In-place Adam update of the given rows (dim 0) only."""
    _C.sparse_adam_step(param, grad, exp_avg, exp_avg_sq, rows.contiguous(),
                        lr, beta1, beta2, eps, step)
