"""Rasterizer of the gsplat backend (--gsplat_raster): gsplat's
rasterize_to_pixels, or a warp-culled rasterizer from submodules/warp-raster
on the same tile lists (isect_offsets, flatten_ids) and tile masks.

  gsplat  gsplat's kernel (block-shared batches, warp sums in the backward)
  warp    warp-autonomous rasterizer of the fast backend (csrc/raster.cu):
          per-warp ellipse cull (--warp_cull), --warp_pix pixels per thread,
          two-Gaussian reduce-scatter in the backward
  yang    Yang et al. 2026's design (csrc/raster_yang.cu): block batches of
          --yang_batch entries, per-warp bbox (--yang_cull ellipse: raster.cu's
          test) cull; backward with gsplat's warp sums (--yang_reduce pair:
          raster.cu's reduce-scatter)

All three render the same image. The warp-culled kernels read one row of
[x, y, conic a, b, c, r, g, b, opacity] per entry, so the four inputs are
concatenated into that row first (one copy per call, split again in the
backward by autograd).
"""

import torch
from gsplat import rasterize_to_pixels

TILE = 16


def rasterize(args, means2d, conics, colors, opacities, width, height, isect_offsets,
              flatten_ids, backgrounds=None, masks=None, tiles=None):
    """means2d [C, N, 2], conics [C, N, 3], colors [C, N, 3], opacities [C, N];
    tile lists as gsplat's isect_tiles(packed=False) gives them; masks
    [C, tile_h, tile_w] or None. tiles: number of rendered tiles (for
    --warp_pix auto; default: all or the masked ones). Returns [C, H, W, 3]."""
    if args.gsplat_raster == "gsplat":
        image, _ = rasterize_to_pixels(
            means2d=means2d, conics=conics, colors=colors, opacities=opacities,
            image_width=width, image_height=height, tile_size=TILE,
            isect_offsets=isect_offsets, flatten_ids=flatten_ids,
            backgrounds=backgrounds, masks=masks,
        )
        return image

    import warp_raster

    C = means2d.shape[0]
    payload = torch.cat(
        [means2d, conics, colors, opacities.unsqueeze(-1)], dim=-1
    ).reshape(-1, 9)
    y0s = torch.zeros(C, dtype=torch.float32, device=means2d.device)
    if args.gsplat_raster == "warp":
        if tiles is None:
            tiles = int(masks.sum()) if masks is not None else isect_offsets.numel()
        pix, pix_bwd = warp_raster.raster_pix(args.warp_pix, tiles)
        image, _ = warp_raster.rasterize_warp(
            payload, y0s, width, height, isect_offsets, flatten_ids,
            backgrounds=backgrounds, masks=masks, cull=args.warp_cull == "on",
            pix=pix, pix_bwd=pix_bwd,
        )
    elif args.gsplat_raster == "yang":
        image, _ = warp_raster.rasterize_yang(
            payload, y0s, width, height, isect_offsets, flatten_ids,
            backgrounds=backgrounds, masks=masks, batch=args.yang_batch,
            ellipse=args.yang_cull == "ellipse", pair=args.yang_reduce == "pair",
        )
    else:
        raise ValueError(f"unknown --gsplat_raster {args.gsplat_raster}")
    return image
