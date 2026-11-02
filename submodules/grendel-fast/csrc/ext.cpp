#include <torch/extension.h>

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor>
tile_rows_and_hist(const torch::Tensor &means2d, const torch::Tensor &conics,
                   const torch::Tensor &opacities, const torch::Tensor &camera_ids,
                   const c10::optional<torch::Tensor> &radii, int64_t C,
                   int64_t tile_size, int64_t tile_w, int64_t tile_h);

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor>
isect_tiles_accu(const torch::Tensor &means2d, const torch::Tensor &conics,
                 const torch::Tensor &opacities, const torch::Tensor &depths,
                 const torch::Tensor &camera_ids,
                 const c10::optional<torch::Tensor> &row_limits,
                 const c10::optional<torch::Tensor> &radii, int64_t C,
                 int64_t tile_size, int64_t tile_w, int64_t tile_h);

std::tuple<torch::Tensor, torch::Tensor>
isect_tiles_sorted(const torch::Tensor &means2d, const torch::Tensor &conics,
                   const torch::Tensor &opacities, const torch::Tensor &depths,
                   const torch::Tensor &camera_ids,
                   const c10::optional<torch::Tensor> &row_limits,
                   const c10::optional<torch::Tensor> &radii, int64_t C,
                   int64_t tile_size, int64_t tile_w, int64_t tile_h);

torch::Tensor sh_packed_fwd(int64_t deg, const torch::Tensor &gids,
                            const torch::Tensor &cids, const torch::Tensor &means,
                            const torch::Tensor &campos, const torch::Tensor &dc,
                            const torch::Tensor &rest);

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor>
sh_packed_bwd(int64_t deg, const torch::Tensor &gids, const torch::Tensor &cids,
              const torch::Tensor &means, const torch::Tensor &campos,
              const torch::Tensor &dc, const torch::Tensor &rest,
              const torch::Tensor &v_colors, bool per_pair);

void sparse_adam_step(torch::Tensor &param, const torch::Tensor &grad,
                      torch::Tensor &exp_avg, torch::Tensor &exp_avg_sq,
                      const torch::Tensor &rows, double lr, double beta1,
                      double beta2, double eps, int64_t step);

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor>
raster_bwd(const torch::Tensor &means2d, const torch::Tensor &conics,
           const torch::Tensor &colors, const torch::Tensor &opacities,
           const c10::optional<torch::Tensor> &backgrounds,
           const c10::optional<torch::Tensor> &masks, int64_t image_width,
           int64_t image_height, int64_t tile_size, const torch::Tensor &tile_offsets,
           const torch::Tensor &flatten_ids, const torch::Tensor &render_alphas,
           const torch::Tensor &last_ids, const torch::Tensor &v_render_colors,
           const torch::Tensor &v_render_alphas, bool warp_reduce);

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor>
warp_raster_fwd(const torch::Tensor &payload, const torch::Tensor &y0s,
           const c10::optional<torch::Tensor> &bgs,
           const c10::optional<torch::Tensor> &masks, int64_t W, int64_t H,
           const torch::Tensor &offsets, const torch::Tensor &flatten_ids, bool cull,
           int64_t pix, int64_t rect_w);

torch::Tensor warp_raster_bwd(const torch::Tensor &payload, const torch::Tensor &y0s,
                         const c10::optional<torch::Tensor> &bgs,
                         const c10::optional<torch::Tensor> &masks, int64_t W,
                         int64_t H, const torch::Tensor &offsets,
                         const torch::Tensor &flatten_ids, const torch::Tensor &T,
                         const torch::Tensor &last, const torch::Tensor &v_rgb,
                         bool cull, int64_t pix, int64_t rect_w);

torch::Tensor yang_pack(const torch::Tensor &payload);

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor>
yang_raster_fwd(const torch::Tensor &packed, const torch::Tensor &y0s,
                const c10::optional<torch::Tensor> &bgs,
                const c10::optional<torch::Tensor> &masks, int64_t W, int64_t H,
                const torch::Tensor &offsets, const torch::Tensor &flatten_ids,
                bool ellipse, int64_t batch);

torch::Tensor yang_raster_bwd(const torch::Tensor &packed, int64_t ld,
                              const torch::Tensor &y0s,
                              const c10::optional<torch::Tensor> &bgs,
                              const c10::optional<torch::Tensor> &masks, int64_t W,
                              int64_t H, const torch::Tensor &offsets,
                              const torch::Tensor &flatten_ids, const torch::Tensor &T,
                              const torch::Tensor &last, const torch::Tensor &v_rgb,
                              bool ellipse, bool pair, int64_t batch);

torch::Tensor gather_pairs(const torch::Tensor &idx, const torch::Tensor &means2d,
                           const torch::Tensor &conics, const torch::Tensor &colors,
                           const torch::Tensor &opac, const torch::Tensor &depths,
                           const torch::Tensor &cids);

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor>
scatter_pairs_grad(const torch::Tensor &idx, const torch::Tensor &grad, int64_t P);

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("tile_rows_and_hist", &tile_rows_and_hist);
    m.def("isect_tiles_accu", &isect_tiles_accu);
    m.def("isect_tiles_sorted", &isect_tiles_sorted);
    m.def("sh_packed_fwd", &sh_packed_fwd);
    m.def("sh_packed_bwd", &sh_packed_bwd);
    m.def("sparse_adam_step", &sparse_adam_step);
    m.def("raster_bwd", &raster_bwd);
    m.def("warp_raster_fwd", &warp_raster_fwd);
    m.def("warp_raster_bwd", &warp_raster_bwd);
    m.def("yang_pack", &yang_pack);
    m.def("yang_raster_fwd", &yang_raster_fwd);
    m.def("yang_raster_bwd", &yang_raster_bwd);
    m.def("gather_pairs", &gather_pairs);
    m.def("scatter_pairs_grad", &scatter_pairs_grad);
}
