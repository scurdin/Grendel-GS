import torch
from torch import Tensor

from . import _C, _ssim


def tile_rows_and_hist(means2d, conics, opacities, camera_ids, C, tile_size, tile_w, tile_h):
    """Tiles per pair [nnz], tile-row range [nnz, 2] and tiles per row [C, tile_h]."""
    return _C.tile_rows_and_hist(
        means2d.contiguous(), conics.contiguous(), opacities.contiguous(),
        camera_ids.contiguous(), C, tile_size, tile_w, tile_h,
    )


def isect_tiles_accu(
    means2d, conics, opacities, depths, camera_ids, C, tile_size, tile_w, tile_h,
    row_limits=None,
):
    """gsplat-compatible (tiles_per_gauss, isect_ids, flatten_ids), opacity-aware."""
    return _C.isect_tiles_accu(
        means2d.contiguous(), conics.contiguous(), opacities.contiguous(),
        depths.contiguous(), camera_ids.contiguous(),
        None if row_limits is None else row_limits.contiguous(),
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
