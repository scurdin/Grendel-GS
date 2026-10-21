// L1 + SSIM loss of all bands a GPU renders in a step, fused: one forward and
// one backward kernel over the rasterizer's output [C, Hr, W, 3] as it is,
// against uint8 ground truth [C, 3, Hr, W]. Band c has h[c] valid rows; SSIM
// zero-pads at band borders, as Grendel's per-band loss does.
//
// The forward accumulates per band the sums of the SSIM map and of |x - y|
// (the loss is a weighted sum of both), so neither map is written; it writes
// the SSIM map's partial derivatives for the backward. The backward takes
// d loss / d (sums) per band and writes d loss / d render, the L1 term
// included, in the render's layout. Same arithmetic as fused-ssim (Rahul
// Goel, MIT, ssim.cu); the ground truth is converted as x / 255 in float.

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cooperative_groups.h>
#include <torch/extension.h>

namespace cg = cooperative_groups;

namespace {

__constant__ float cG[11] = {
    0.001028380123898387f, 0.0075987582094967365f, 0.036000773310661316f,
    0.10936068743467331f,  0.21300552785396576f,   0.26601171493530273f,
    0.21300552785396576f,  0.10936068743467331f,   0.036000773310661316f,
    0.0075987582094967365f, 0.001028380123898387f};

constexpr int BX = 16, BY = 16, HALO = 5;
constexpr int SX = BX + 2 * HALO, SY = BY + 2 * HALO;

struct Band {
    const float *img; // [Hr, W, 3] of this band
    const uint8_t *gt; // [3, Hr, W]
    int h, Hr, W;

    __device__ __forceinline__ bool inside(int y, int x) const {
        return x >= 0 && x < W && y >= 0 && y < h;
    }
    __device__ __forceinline__ float x_at(int c, int y, int x) const {
        return inside(y, x) ? img[((int64_t)y * W + x) * 3 + c] : 0.f;
    }
    __device__ __forceinline__ float y_at(int c, int y, int x) const {
        return inside(y, x) ? __fdiv_rn((float)gt[((int64_t)c * Hr + y) * W + x], 255.f)
                            : 0.f;
    }
};

__device__ __forceinline__ Band band_of(const float *img, const uint8_t *gt,
                                        const int32_t *heights, int Hr, int W) {
    const int b = blockIdx.z;
    return {img + (int64_t)b * Hr * W * 3, gt + (int64_t)b * 3 * Hr * W, heights[b], Hr, W};
}

__global__ void __launch_bounds__(BX * BY)
    band_loss_fwd_kernel(float C1, float C2, int Hr, int W, const float *__restrict__ img,
                         const uint8_t *__restrict__ gt, const int32_t *__restrict__ heights,
                         float *__restrict__ sums, float *__restrict__ dm_dmu1,
                         float *__restrict__ dm_dsigma1_sq, float *__restrict__ dm_dsigma12) {
    auto block = cg::this_thread_block();
    const Band bd = band_of(img, gt, heights, Hr, W);
    const int y0 = blockIdx.y * BY, x0 = blockIdx.x * BX;
    if (y0 >= bd.h)
        return; // whole block below the band
    const int py = y0 + threadIdx.y, px = x0 + threadIdx.x;
    __shared__ float tile[SY][SX][2];
    __shared__ float xconv[SY][BX][5];
    float ssim_sum = 0.f, l1_sum = 0.f;

    for (int c = 0; c < 3; ++c) {
        for (int t = block.thread_rank(); t < SY * SX; t += BX * BY) {
            const int ly = t / SX, lx = t % SX;
            tile[ly][lx][0] = bd.x_at(c, y0 + ly - HALO, x0 + lx - HALO);
            tile[ly][lx][1] = bd.y_at(c, y0 + ly - HALO, x0 + lx - HALO);
        }
        block.sync();
        // horizontal 11-tap pass, rows of the tile with halo
        for (int ly = threadIdx.y; ly < SY; ly += BY) {
            const int lx = threadIdx.x + HALO;
            float sX = 0.f, sX2 = 0.f, sY = 0.f, sY2 = 0.f, sXY = 0.f;
#pragma unroll
            for (int d = 1; d <= HALO; ++d) {
                const float w = cG[HALO - d];
                const float Xl = tile[ly][lx - d][0], Yl = tile[ly][lx - d][1];
                const float Xr = tile[ly][lx + d][0], Yr = tile[ly][lx + d][1];
                sX += (Xl + Xr) * w;
                sX2 += ((Xl * Xl) + (Xr * Xr)) * w;
                sY += (Yl + Yr) * w;
                sY2 += ((Yl * Yl) + (Yr * Yr)) * w;
                sXY += ((Xl * Yl) + (Xr * Yr)) * w;
            }
            const float Xc = tile[ly][lx][0], Yc = tile[ly][lx][1], wc = cG[HALO];
            sX += Xc * wc;
            sX2 += (Xc * Xc) * wc;
            sY += Yc * wc;
            sY2 += (Yc * Yc) * wc;
            sXY += (Xc * Yc) * wc;
            xconv[ly][threadIdx.x][0] = sX;
            xconv[ly][threadIdx.x][1] = sX2;
            xconv[ly][threadIdx.x][2] = sY;
            xconv[ly][threadIdx.x][3] = sY2;
            xconv[ly][threadIdx.x][4] = sXY;
        }
        block.sync();
        if (bd.inside(py, px)) {
            const int ly = threadIdx.y + HALO, lx = threadIdx.x;
            float o[5] = {0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
            for (int d = 1; d <= HALO; ++d) {
                const float w = cG[HALO - d];
#pragma unroll
                for (int k = 0; k < 5; ++k)
                    o[k] += (xconv[ly - d][lx][k] + xconv[ly + d][lx][k]) * w;
            }
#pragma unroll
            for (int k = 0; k < 5; ++k)
                o[k] += xconv[ly][lx][k] * cG[HALO];
            const float mu1 = o[0], mu2 = o[2];
            const float mu1_sq = mu1 * mu1, mu2_sq = mu2 * mu2;
            const float sigma1_sq = o[1] - mu1_sq, sigma2_sq = o[3] - mu2_sq;
            const float sigma12 = o[4] - mu1 * mu2;
            const float A = mu1_sq + mu2_sq + C1, B = sigma1_sq + sigma2_sq + C2;
            const float C_ = 2.f * mu1 * mu2 + C1, D_ = 2.f * sigma12 + C2;
            ssim_sum += (C_ * D_) / (A * B);
            l1_sum += fabsf(tile[ly][lx + HALO][0] - tile[ly][lx + HALO][1]);
            const int64_t i = (((int64_t)blockIdx.z * 3 + c) * Hr + py) * W + px;
            dm_dmu1[i] = (mu2 * 2.f * D_) / (A * B) - (mu2 * 2.f * C_) / (A * B) -
                         (mu1 * 2.f * C_ * D_) / (A * A * B) +
                         (mu1 * 2.f * C_ * D_) / (A * B * B);
            dm_dsigma1_sq[i] = (-C_ * D_) / (A * B * B);
            dm_dsigma12[i] = (2.f * C_) / (A * B);
        }
        block.sync();
    }
    // block sums, one atomic each
    auto warp = cg::tiled_partition<32>(block);
    for (int o = 16; o > 0; o /= 2) {
        ssim_sum += warp.shfl_down(ssim_sum, o);
        l1_sum += warp.shfl_down(l1_sum, o);
    }
    if (warp.thread_rank() == 0) {
        atomicAdd(&sums[2 * blockIdx.z], ssim_sum);
        atomicAdd(&sums[2 * blockIdx.z + 1], l1_sum);
    }
}

__global__ void __launch_bounds__(BX * BY)
    band_loss_bwd_kernel(float C1, float C2, int Hr, int W, const float *__restrict__ img,
                         const uint8_t *__restrict__ gt, const int32_t *__restrict__ heights,
                         const float *__restrict__ dm_dmu1,
                         const float *__restrict__ dm_dsigma1_sq,
                         const float *__restrict__ dm_dsigma12,
                         const float *__restrict__ v_sums, float *__restrict__ v_img) {
    auto block = cg::this_thread_block();
    const Band bd = band_of(img, gt, heights, Hr, W);
    const int y0 = blockIdx.y * BY, x0 = blockIdx.x * BX;
    const int py = y0 + threadIdx.y, px = x0 + threadIdx.x;
    float *out = v_img + (int64_t)blockIdx.z * Hr * W * 3;
    if (y0 >= bd.h) { // rows outside the band get zero gradients
        if (py < Hr && px < W)
            for (int c = 0; c < 3; ++c)
                out[((int64_t)py * W + px) * 3 + c] = 0.f;
        return;
    }
    const float v_ssim = v_sums[2 * blockIdx.z], v_l1 = v_sums[2 * blockIdx.z + 1];
    __shared__ float data[3][SY][SX];
    __shared__ float scratch[SY][BX][3];
    const int64_t plane = (int64_t)Hr * W;
    const int64_t base = (int64_t)blockIdx.z * 3 * plane;

    for (int c = 0; c < 3; ++c) {
        const float *m0 = dm_dmu1 + base + c * plane, *m1 = dm_dsigma1_sq + base + c * plane,
                    *m2 = dm_dsigma12 + base + c * plane;
        for (int t = block.thread_rank(); t < SY * SX; t += BX * BY) {
            const int ly = t / SX, lx = t % SX;
            const int gy = y0 + ly - HALO, gx = x0 + lx - HALO;
            const bool in = bd.inside(gy, gx);
            const int64_t i = (int64_t)gy * W + gx;
            data[0][ly][lx] = in ? m0[i] * v_ssim : 0.f;
            data[1][ly][lx] = in ? m1[i] * v_ssim : 0.f;
            data[2][ly][lx] = in ? m2[i] * v_ssim : 0.f;
        }
        block.sync();
        for (int ly = threadIdx.y; ly < SY; ly += BY) {
            const int lx = threadIdx.x + HALO;
            float a0 = 0.f, a1 = 0.f, a2 = 0.f;
#pragma unroll
            for (int d = 0; d <= 2 * HALO; ++d) {
                const float w = cG[d];
                a0 += data[0][ly][lx + d - HALO] * w;
                a1 += data[1][ly][lx + d - HALO] * w;
                a2 += data[2][ly][lx + d - HALO] * w;
            }
            scratch[ly][threadIdx.x][0] = a0;
            scratch[ly][threadIdx.x][1] = a1;
            scratch[ly][threadIdx.x][2] = a2;
        }
        block.sync();
        if (py < Hr && px < W) {
            float g = 0.f;
            if (bd.inside(py, px)) {
                const int ly = threadIdx.y + HALO, lx = threadIdx.x;
                float s0 = 0.f, s1 = 0.f, s2 = 0.f;
#pragma unroll
                for (int d = 0; d <= 2 * HALO; ++d) {
                    const float w = cG[d];
                    s0 += scratch[ly + d - HALO][lx][0] * w;
                    s1 += scratch[ly + d - HALO][lx][1] * w;
                    s2 += scratch[ly + d - HALO][lx][2] * w;
                }
                const float p1 = bd.x_at(c, py, px), p2 = bd.y_at(c, py, px);
                g = s0 + (2.f * p1) * s1 + p2 * s2 +
                    (p1 == p2 ? 0.f : copysignf(v_l1, p1 - p2));
            }
            out[((int64_t)py * W + px) * 3 + c] = g;
        }
        block.sync();
    }
}

void check(const torch::Tensor &img, const torch::Tensor &gt, const torch::Tensor &heights) {
    TORCH_CHECK(img.is_cuda() && img.is_contiguous() && img.dim() == 4 && img.size(3) == 3,
                "img must be contiguous [C, Hr, W, 3]");
    TORCH_CHECK(gt.is_cuda() && gt.is_contiguous() && gt.scalar_type() == torch::kUInt8 &&
                    gt.dim() == 4 && gt.size(0) == img.size(0) && gt.size(1) == 3 &&
                    gt.size(2) == img.size(1) && gt.size(3) == img.size(2),
                "gt must be contiguous uint8 [C, 3, Hr, W]");
    TORCH_CHECK(heights.is_cuda() && heights.scalar_type() == torch::kInt32 &&
                    heights.numel() == img.size(0),
                "heights must be int32 [C]");
}

} // namespace

// Returns sums [C, 2] = (sum of the SSIM map, sum of |x - y|) per band and
// the three derivative maps [C, 3, Hr, W] for the backward.
std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor>
band_l1_ssim(double C1, double C2, const torch::Tensor &img, const torch::Tensor &gt,
             const torch::Tensor &heights) {
    check(img, gt, heights);
    const at::cuda::OptionalCUDAGuard guard(device_of(img));
    const int C = img.size(0), Hr = img.size(1), W = img.size(2);
    auto sums = torch::zeros({C, 2}, img.options());
    auto dm0 = torch::empty({C, 3, Hr, W}, img.options());
    auto dm1 = torch::empty_like(dm0), dm2 = torch::empty_like(dm0);
    if (C == 0 || Hr == 0 || W == 0)
        return {sums, dm0, dm1, dm2};
    dim3 grid((W + BX - 1) / BX, (Hr + BY - 1) / BY, C);
    band_loss_fwd_kernel<<<grid, dim3(BX, BY), 0, at::cuda::getCurrentCUDAStream()>>>(
        (float)C1, (float)C2, Hr, W, img.data_ptr<float>(), gt.data_ptr<uint8_t>(),
        heights.contiguous().data_ptr<int32_t>(), sums.data_ptr<float>(),
        dm0.data_ptr<float>(), dm1.data_ptr<float>(), dm2.data_ptr<float>());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {sums, dm0, dm1, dm2};
}

// d loss / d img [C, Hr, W, 3] from v_sums [C, 2] = d loss / d sums.
torch::Tensor band_l1_ssim_backward(double C1, double C2, const torch::Tensor &img,
                                    const torch::Tensor &gt, const torch::Tensor &heights,
                                    const torch::Tensor &dm0, const torch::Tensor &dm1,
                                    const torch::Tensor &dm2, const torch::Tensor &v_sums) {
    check(img, gt, heights);
    TORCH_CHECK(v_sums.is_contiguous() && v_sums.numel() == 2 * img.size(0),
                "v_sums must be contiguous [C, 2]");
    const at::cuda::OptionalCUDAGuard guard(device_of(img));
    const int C = img.size(0), Hr = img.size(1), W = img.size(2);
    auto v_img = torch::empty_like(img);
    if (C == 0 || Hr == 0 || W == 0)
        return v_img;
    dim3 grid((W + BX - 1) / BX, (Hr + BY - 1) / BY, C);
    band_loss_bwd_kernel<<<grid, dim3(BX, BY), 0, at::cuda::getCurrentCUDAStream()>>>(
        (float)C1, (float)C2, Hr, W, img.data_ptr<float>(), gt.data_ptr<uint8_t>(),
        heights.contiguous().data_ptr<int32_t>(), dm0.data_ptr<float>(), dm1.data_ptr<float>(),
        dm2.data_ptr<float>(), v_sums.data_ptr<float>(), v_img.data_ptr<float>());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return v_img;
}
