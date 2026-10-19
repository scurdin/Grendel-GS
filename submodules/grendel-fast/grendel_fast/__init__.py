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


class _SHPacked(torch.autograd.Function):
    @staticmethod
    def forward(ctx, deg, gids, cids, means, campos, dc, rest):
        ctx.deg = deg
        ctx.save_for_backward(gids, cids, means, campos, dc, rest)
        return _C.sh_packed_fwd(deg, gids, cids, means, campos, dc, rest)

    @staticmethod
    def backward(ctx, v_colors):
        gids, cids, means, campos, dc, rest = ctx.saved_tensors
        v_dc, v_rest, v_means = _C.sh_packed_bwd(
            ctx.deg, gids, cids, means, campos, dc, rest, v_colors.contiguous()
        )
        return None, None, None, v_means, None, v_dc, v_rest


def sh_colors(deg: int, gids: Tensor, cids: Tensor, means: Tensor, campos: Tensor,
              dc: Tensor, rest: Tensor) -> Tensor:
    """SH colour + 0.5 of Gaussian gids[p] seen from campos[cids[p]], [P, 3]."""
    return _SHPacked.apply(
        deg, gids.contiguous(), cids.contiguous(), means.contiguous(),
        campos.contiguous(), dc.contiguous(), rest.contiguous(),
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


def sparse_adam_step(param, grad, exp_avg, exp_avg_sq, rows, lr, beta1, beta2, eps, step):
    """In-place Adam update of the given rows (dim 0) only."""
    _C.sparse_adam_step(param, grad, exp_avg, exp_avg_sq, rows.contiguous(),
                        lr, beta1, beta2, eps, step)
