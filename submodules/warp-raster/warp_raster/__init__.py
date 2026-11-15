"""Warp-culled rasterizers on gsplat's 16x16 tile lists (isect_offsets,
flatten_ids), ported unchanged from grendel_fast (branch yang-raster):
rasterize_warp (csrc/raster.cu) and rasterize_yang (csrc/raster_yang.cu,
after Yang et al. 2026). Both render the same image as gsplat's
rasterize_to_pixels bit for bit."""

import torch

from . import _C

# The warp rasterizer's forward / backward use one pixel per thread below
# this many rendered tiles per SM (thesis 3.3; fast.py on yang-raster)
PIX1_TILES_PER_SM = (192, 24)


def _opt(x):
    return None if x is None else x.contiguous()


def raster_pix(mode, tiles):
    """Pixels per thread of the warp rasterizer's forward and backward."""
    if mode != "auto":
        return int(mode), int(mode)
    sms = torch.cuda.get_device_properties(torch.cuda.current_device()).multi_processor_count
    return tuple(1 if tiles < t * sms else 2 for t in PIX1_TILES_PER_SM)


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
