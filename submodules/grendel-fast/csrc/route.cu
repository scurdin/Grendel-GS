// Pairs sent in the fast backend's all-to-all: one gather from the pair
// arrays straight into the send buffer, and its backward, one scatter of the
// received gradients into the pair arrays' gradients. Replaces a cat of the
// payload, a row gather of it and of the depth / camera columns, and in the
// backward an index_add into a zero buffer plus the cat's split.
//
// Send buffer row: means2d (2), conic (3), rgb (3), opacity, depth, camera id
// (as float); the first 9 columns are the rasterizer's payload.

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/extension.h>

#define CHECK_INPUT(x)                                                         \
    TORCH_CHECK(x.is_cuda() && x.is_contiguous(), #x " must be contiguous CUDA")

namespace {

constexpr int N_THREADS = 256;
constexpr int COLS = 11, GRAD_COLS = 9;

__global__ void gather_kernel(int64_t S, const int64_t *__restrict__ idx,
                              const float *__restrict__ means2d,
                              const float *__restrict__ conics,
                              const float *__restrict__ colors,
                              const float *__restrict__ opac,
                              const float *__restrict__ depths,
                              const int64_t *__restrict__ cids, float *__restrict__ out) {
    const int64_t e = blockIdx.x * (int64_t)blockDim.x + threadIdx.x;
    if (e >= S * COLS)
        return;
    const int64_t s = e / COLS;
    const int c = (int)(e - s * COLS);
    const int64_t p = idx[s];
    float v;
    if (c < 2)
        v = means2d[2 * p + c];
    else if (c < 5)
        v = conics[3 * p + c - 2];
    else if (c < 8)
        v = colors[3 * p + c - 5];
    else if (c == 8)
        v = opac[p];
    else if (c == 9)
        v = depths[p];
    else
        v = (float)cids[p];
    out[e] = v;
}

__global__ void scatter_kernel(int64_t S, const int64_t *__restrict__ idx,
                               const float *__restrict__ grad, float *__restrict__ v_means2d,
                               float *__restrict__ v_conics, float *__restrict__ v_colors,
                               float *__restrict__ v_opac) {
    const int64_t e = blockIdx.x * (int64_t)blockDim.x + threadIdx.x;
    if (e >= S * GRAD_COLS)
        return;
    const float g = grad[e];
    if (g == 0.f)
        return;
    const int64_t s = e / GRAD_COLS;
    const int c = (int)(e - s * GRAD_COLS);
    const int64_t p = idx[s];
    float *t = c < 2 ? v_means2d + 2 * p + c
             : c < 5 ? v_conics + 3 * p + c - 2
             : c < 8 ? v_colors + 3 * p + c - 5
                     : v_opac + p;
    atomicAdd(t, g);
}

} // namespace

torch::Tensor gather_pairs(const torch::Tensor &idx, const torch::Tensor &means2d,
                           const torch::Tensor &conics, const torch::Tensor &colors,
                           const torch::Tensor &opac, const torch::Tensor &depths,
                           const torch::Tensor &cids) {
    for (auto *t : {&idx, &means2d, &conics, &colors, &opac, &depths, &cids})
        CHECK_INPUT((*t));
    const at::cuda::OptionalCUDAGuard guard(device_of(means2d));
    const int64_t S = idx.size(0);
    auto out = torch::empty({S, COLS}, means2d.options());
    if (S)
        gather_kernel<<<(S * COLS + N_THREADS - 1) / N_THREADS, N_THREADS, 0,
                        at::cuda::getCurrentCUDAStream()>>>(
            S, idx.data_ptr<int64_t>(), means2d.data_ptr<float>(), conics.data_ptr<float>(),
            colors.data_ptr<float>(), opac.data_ptr<float>(), depths.data_ptr<float>(),
            cids.data_ptr<int64_t>(), out.data_ptr<float>());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor>
scatter_pairs_grad(const torch::Tensor &idx, const torch::Tensor &grad, int64_t P) {
    CHECK_INPUT(idx);
    CHECK_INPUT(grad);
    TORCH_CHECK(grad.dim() == 2 && grad.size(1) == GRAD_COLS, "grad must be [S, 9]");
    const at::cuda::OptionalCUDAGuard guard(device_of(grad));
    auto opts = grad.options();
    auto v_means2d = torch::zeros({P, 2}, opts), v_conics = torch::zeros({P, 3}, opts);
    auto v_colors = torch::zeros({P, 3}, opts), v_opac = torch::zeros({P}, opts);
    const int64_t S = idx.size(0);
    if (S)
        scatter_kernel<<<(S * GRAD_COLS + N_THREADS - 1) / N_THREADS, N_THREADS, 0,
                         at::cuda::getCurrentCUDAStream()>>>(
            S, idx.data_ptr<int64_t>(), grad.data_ptr<float>(), v_means2d.data_ptr<float>(),
            v_conics.data_ptr<float>(), v_colors.data_ptr<float>(), v_opac.data_ptr<float>());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {v_means2d, v_conics, v_colors, v_opac};
}
