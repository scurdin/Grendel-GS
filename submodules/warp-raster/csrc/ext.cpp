// Bindings of the warp-culled rasterizers only (raster.cu, raster_yang.cu),
// ported unchanged from the fast backend's grendel_fast extension.
#include <torch/extension.h>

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

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("warp_raster_fwd", &warp_raster_fwd);
    m.def("warp_raster_bwd", &warp_raster_bwd);
    m.def("yang_pack", &yang_pack);
    m.def("yang_raster_fwd", &yang_raster_fwd);
    m.def("yang_raster_bwd", &yang_raster_bwd);
}
