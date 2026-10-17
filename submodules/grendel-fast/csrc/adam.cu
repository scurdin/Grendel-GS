// Adam on selected rows only (Gaussians that received a gradient this step).
// Same update as torch.optim.Adam (no weight decay, no amsgrad); rows not
// listed keep their parameters and moments unchanged.

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/extension.h>

namespace {

__global__ void sparse_adam_kernel(int64_t n, int64_t D,
                                   const int64_t *__restrict__ rows,
                                   float *__restrict__ p, const float *__restrict__ g,
                                   float *__restrict__ m, float *__restrict__ v,
                                   float lr, float b1, float b2, float eps,
                                   float bc1, float bc2_sqrt) {
    int64_t i = blockIdx.x * (int64_t)blockDim.x + threadIdx.x;
    if (i >= n * D)
        return;
    int64_t off = rows[i / D] * D + i % D;
    float gi = g[off];
    float mi = b1 * m[off] + (1.f - b1) * gi;
    float vi = b2 * v[off] + (1.f - b2) * gi * gi;
    m[off] = mi;
    v[off] = vi;
    p[off] -= (lr / bc1) * mi / (sqrtf(vi) / bc2_sqrt + eps);
}

} // namespace

void sparse_adam_step(torch::Tensor &param, const torch::Tensor &grad,
                      torch::Tensor &exp_avg, torch::Tensor &exp_avg_sq,
                      const torch::Tensor &rows, double lr, double beta1,
                      double beta2, double eps, int64_t step) {
    TORCH_CHECK(param.is_contiguous() && grad.is_contiguous() &&
                    exp_avg.is_contiguous() && exp_avg_sq.is_contiguous() &&
                    rows.is_contiguous(),
                "sparse_adam_step needs contiguous tensors");
    const at::cuda::OptionalCUDAGuard guard(device_of(param));
    int64_t n = rows.numel();
    int64_t D = param.numel() / param.size(0);
    if (n == 0)
        return;
    float bc1 = 1.0 - std::pow(beta1, (double)step);
    float bc2_sqrt = std::sqrt(1.0 - std::pow(beta2, (double)step));
    int threads = 256;
    int64_t blocks = (n * D + threads - 1) / threads;
    sparse_adam_kernel<<<blocks, threads, 0, at::cuda::getCurrentCUDAStream()>>>(
        n, D, rows.data_ptr<int64_t>(), param.data_ptr<float>(),
        grad.data_ptr<float>(), exp_avg.data_ptr<float>(),
        exp_avg_sq.data_ptr<float>(), lr, beta1, beta2, eps, bc1, bc2_sqrt);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}
