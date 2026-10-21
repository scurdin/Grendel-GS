#include <torch/extension.h>
#include "ssim.h"

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor>
band_l1_ssim(double C1, double C2, const torch::Tensor &img, const torch::Tensor &gt,
             const torch::Tensor &heights);
torch::Tensor band_l1_ssim_backward(double C1, double C2, const torch::Tensor &img,
                                    const torch::Tensor &gt, const torch::Tensor &heights,
                                    const torch::Tensor &dm0, const torch::Tensor &dm1,
                                    const torch::Tensor &dm2, const torch::Tensor &v_sums);

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("fusedssim", &fusedssim);
  m.def("fusedssim_backward", &fusedssim_backward);
  m.def("fusedl1ssim_loss", &fusedl1ssim_loss);
  m.def("fusedl1ssim_loss_backward", &fusedl1ssim_loss_backward);
  m.def("band_l1_ssim", &band_l1_ssim);
  m.def("band_l1_ssim_backward", &band_l1_ssim_backward);
}
