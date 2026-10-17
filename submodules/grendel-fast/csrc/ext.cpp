#include <torch/extension.h>

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor>
tile_rows_and_hist(const torch::Tensor &means2d, const torch::Tensor &conics,
                   const torch::Tensor &opacities, const torch::Tensor &camera_ids,
                   int64_t C, int64_t tile_size, int64_t tile_w, int64_t tile_h);

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor>
isect_tiles_accu(const torch::Tensor &means2d, const torch::Tensor &conics,
                 const torch::Tensor &opacities, const torch::Tensor &depths,
                 const torch::Tensor &camera_ids,
                 const c10::optional<torch::Tensor> &row_limits, int64_t C,
                 int64_t tile_size, int64_t tile_w, int64_t tile_h);

torch::Tensor sh_packed_fwd(int64_t deg, const torch::Tensor &gids,
                            const torch::Tensor &cids, const torch::Tensor &means,
                            const torch::Tensor &campos, const torch::Tensor &dc,
                            const torch::Tensor &rest);

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor>
sh_packed_bwd(int64_t deg, const torch::Tensor &gids, const torch::Tensor &cids,
              const torch::Tensor &means, const torch::Tensor &campos,
              const torch::Tensor &dc, const torch::Tensor &rest,
              const torch::Tensor &v_colors);

void sparse_adam_step(torch::Tensor &param, const torch::Tensor &grad,
                      torch::Tensor &exp_avg, torch::Tensor &exp_avg_sq,
                      const torch::Tensor &rows, double lr, double beta1,
                      double beta2, double eps, int64_t step);

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("tile_rows_and_hist", &tile_rows_and_hist);
    m.def("isect_tiles_accu", &isect_tiles_accu);
    m.def("sh_packed_fwd", &sh_packed_fwd);
    m.def("sh_packed_bwd", &sh_packed_bwd);
    m.def("sparse_adam_step", &sparse_adam_step);
}
