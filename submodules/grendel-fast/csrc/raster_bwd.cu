// Ablation copy of gsplat's rasterize_to_pixels backward (Apache-2.0,
// gsplat/cuda/csrc/rasterize_to_pixels_bwd.cu), packed RGB only. With
// warp_reduce = false, every lane adds its own gradients with atomics, as the
// original 3DGS backward does (diff-gaussian-rasterization, backward.cu); with
// true, it matches gsplat (sum over the warp, one atomic per value from lane
// 0). The fast backend uses gsplat's kernel itself unless
// --fast_raster_bwd lane.

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cooperative_groups.h>
#include <cooperative_groups/reduce.h>
#include <torch/extension.h>

#define CHECK_INPUT(x)                                                         \
    TORCH_CHECK(x.is_cuda() && x.is_contiguous(), #x " must be contiguous CUDA")

namespace cg = cooperative_groups;

namespace {

constexpr int CDIM = 3;

__device__ inline float wsum(float v, const cg::thread_block_tile<32> &warp) {
    return cg::reduce(warp, v, cg::plus<float>());
}

template <bool WARP>
__global__ void raster_bwd_kernel(
    const uint32_t C, const uint32_t n_isects, const float2 *__restrict__ means2d,
    const float3 *__restrict__ conics, const float *__restrict__ colors,
    const float *__restrict__ opacities, const float *__restrict__ backgrounds,
    const bool *__restrict__ masks, const uint32_t image_width,
    const uint32_t image_height, const uint32_t tile_size,
    const uint32_t tile_width, const uint32_t tile_height,
    const int32_t *__restrict__ tile_offsets, const int32_t *__restrict__ flatten_ids,
    const float *__restrict__ render_alphas, const int32_t *__restrict__ last_ids,
    const float *__restrict__ v_render_colors,
    const float *__restrict__ v_render_alphas, float *__restrict__ v_means2d,
    float *__restrict__ v_conics, float *__restrict__ v_colors,
    float *__restrict__ v_opacities) {
    auto block = cg::this_thread_block();
    uint32_t camera_id = block.group_index().x;
    uint32_t tile_id = block.group_index().y * tile_width + block.group_index().z;
    uint32_t i = block.group_index().y * tile_size + block.thread_index().y;
    uint32_t j = block.group_index().z * tile_size + block.thread_index().x;

    tile_offsets += camera_id * tile_height * tile_width;
    render_alphas += camera_id * image_height * image_width;
    last_ids += camera_id * image_height * image_width;
    v_render_colors += camera_id * image_height * image_width * CDIM;
    v_render_alphas += camera_id * image_height * image_width;
    if (backgrounds != nullptr)
        backgrounds += camera_id * CDIM;
    if (masks != nullptr) {
        masks += camera_id * tile_height * tile_width;
        if (!masks[tile_id])
            return;
    }

    const float px = (float)j + 0.5f;
    const float py = (float)i + 0.5f;
    const int32_t pix_id = min(i * image_width + j, image_width * image_height - 1);
    bool inside = (i < image_height && j < image_width);

    int32_t range_start = tile_offsets[tile_id];
    int32_t range_end = (camera_id == C - 1) && (tile_id == tile_width * tile_height - 1)
                            ? n_isects
                            : tile_offsets[tile_id + 1];
    const uint32_t block_size = block.size();
    const uint32_t num_batches = (range_end - range_start + block_size - 1) / block_size;

    extern __shared__ int s[];
    int32_t *id_batch = (int32_t *)s;
    float3 *xy_opacity_batch = reinterpret_cast<float3 *>(&id_batch[block_size]);
    float3 *conic_batch = reinterpret_cast<float3 *>(&xy_opacity_batch[block_size]);
    float *rgbs_batch = (float *)&conic_batch[block_size];

    float T_final = 1.0f - render_alphas[pix_id];
    float T = T_final;
    float buffer[CDIM] = {0.f};
    const int32_t bin_final = inside ? last_ids[pix_id] : 0;

    float v_render_c[CDIM];
#pragma unroll
    for (int k = 0; k < CDIM; ++k)
        v_render_c[k] = v_render_colors[pix_id * CDIM + k];
    const float v_render_a = v_render_alphas[pix_id];

    const uint32_t tr = block.thread_rank();
    cg::thread_block_tile<32> warp = cg::tiled_partition<32>(block);
    const int32_t warp_bin_final = cg::reduce(warp, bin_final, cg::greater<int>());
    for (uint32_t b = 0; b < num_batches; ++b) {
        block.sync();
        const int32_t batch_end = range_end - 1 - block_size * b;
        const int32_t batch_size = min(block_size, batch_end + 1 - range_start);
        const int32_t idx = batch_end - tr;
        if (idx >= range_start) {
            int32_t g = flatten_ids[idx];
            id_batch[tr] = g;
            const float2 xy = means2d[g];
            xy_opacity_batch[tr] = {xy.x, xy.y, opacities[g]};
            conic_batch[tr] = conics[g];
#pragma unroll
            for (int k = 0; k < CDIM; ++k)
                rgbs_batch[tr * CDIM + k] = colors[g * CDIM + k];
        }
        block.sync();
        for (uint32_t t = max(0, batch_end - warp_bin_final); t < batch_size; ++t) {
            bool valid = inside;
            if (batch_end - t > bin_final)
                valid = 0;
            float alpha, opac, vis;
            float2 delta;
            float3 conic;
            if (valid) {
                conic = conic_batch[t];
                float3 xy_opac = xy_opacity_batch[t];
                opac = xy_opac.z;
                delta = {xy_opac.x - px, xy_opac.y - py};
                float sigma =
                    0.5f * (conic.x * delta.x * delta.x + conic.z * delta.y * delta.y) +
                    conic.y * delta.x * delta.y;
                vis = __expf(-sigma);
                alpha = min(0.999f, opac * vis);
                if (sigma < 0.f || alpha < 1.f / 255.f)
                    valid = false;
            }
            if (!warp.any(valid))
                continue;
            float v_rgb[CDIM] = {0.f};
            float3 v_conic = {0.f, 0.f, 0.f};
            float2 v_xy = {0.f, 0.f};
            float v_opac = 0.f;
            if (valid) {
                float ra = 1.0f / (1.0f - alpha);
                T *= ra;
                const float fac = alpha * T;
#pragma unroll
                for (int k = 0; k < CDIM; ++k)
                    v_rgb[k] = fac * v_render_c[k];
                float v_alpha = 0.f;
                for (int k = 0; k < CDIM; ++k)
                    v_alpha += (rgbs_batch[t * CDIM + k] * T - buffer[k] * ra) *
                               v_render_c[k];
                v_alpha += T_final * ra * v_render_a;
                if (backgrounds != nullptr) {
                    float accum = 0.f;
#pragma unroll
                    for (int k = 0; k < CDIM; ++k)
                        accum += backgrounds[k] * v_render_c[k];
                    v_alpha += -T_final * ra * accum;
                }
                if (opac * vis <= 0.999f) {
                    const float v_sigma = -opac * vis * v_alpha;
                    v_conic = {0.5f * v_sigma * delta.x * delta.x,
                               v_sigma * delta.x * delta.y,
                               0.5f * v_sigma * delta.y * delta.y};
                    v_xy = {v_sigma * (conic.x * delta.x + conic.y * delta.y),
                            v_sigma * (conic.y * delta.x + conic.z * delta.y)};
                    v_opac = vis * v_alpha;
                }
#pragma unroll
                for (int k = 0; k < CDIM; ++k)
                    buffer[k] += rgbs_batch[t * CDIM + k] * fac;
            }
            if (WARP) {
#pragma unroll
                for (int k = 0; k < CDIM; ++k)
                    v_rgb[k] = wsum(v_rgb[k], warp);
                v_conic = {wsum(v_conic.x, warp), wsum(v_conic.y, warp),
                           wsum(v_conic.z, warp)};
                v_xy = {wsum(v_xy.x, warp), wsum(v_xy.y, warp)};
                v_opac = wsum(v_opac, warp);
            }
            if (WARP ? warp.thread_rank() == 0 : valid) {
                int32_t g = id_batch[t];
#pragma unroll
                for (int k = 0; k < CDIM; ++k)
                    atomicAdd(v_colors + CDIM * g + k, v_rgb[k]);
                atomicAdd(v_conics + 3 * g, v_conic.x);
                atomicAdd(v_conics + 3 * g + 1, v_conic.y);
                atomicAdd(v_conics + 3 * g + 2, v_conic.z);
                atomicAdd(v_means2d + 2 * g, v_xy.x);
                atomicAdd(v_means2d + 2 * g + 1, v_xy.y);
                atomicAdd(v_opacities + g, v_opac);
            }
        }
    }
}

} // namespace

// Gradients (v_means2d, v_conics, v_colors, v_opacities) of packed pairs.
std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor>
raster_bwd(const torch::Tensor &means2d, const torch::Tensor &conics,
           const torch::Tensor &colors, const torch::Tensor &opacities,
           const c10::optional<torch::Tensor> &backgrounds,
           const c10::optional<torch::Tensor> &masks, int64_t image_width,
           int64_t image_height, int64_t tile_size, const torch::Tensor &tile_offsets,
           const torch::Tensor &flatten_ids, const torch::Tensor &render_alphas,
           const torch::Tensor &last_ids, const torch::Tensor &v_render_colors,
           const torch::Tensor &v_render_alphas, bool warp_reduce) {
    for (auto *x : {&means2d, &conics, &colors, &opacities, &tile_offsets, &flatten_ids,
                    &render_alphas, &last_ids, &v_render_colors, &v_render_alphas})
        CHECK_INPUT((*x));
    TORCH_CHECK(means2d.dim() == 2 && colors.size(-1) == CDIM, "packed RGB only");
    if (backgrounds.has_value())
        CHECK_INPUT(backgrounds.value());
    if (masks.has_value())
        CHECK_INPUT(masks.value());
    const at::cuda::OptionalCUDAGuard guard(device_of(means2d));

    uint32_t C = tile_offsets.size(0);
    uint32_t n_isects = flatten_ids.size(0);
    uint32_t tile_height = tile_offsets.size(1);
    uint32_t tile_width = tile_offsets.size(2);
    auto v_means2d = torch::zeros_like(means2d);
    auto v_conics = torch::zeros_like(conics);
    auto v_colors = torch::zeros_like(colors);
    auto v_opacities = torch::zeros_like(opacities);
    if (n_isects == 0)
        return {v_means2d, v_conics, v_colors, v_opacities};

    dim3 threads = {(uint32_t)tile_size, (uint32_t)tile_size, 1};
    dim3 blocks = {C, tile_height, tile_width};
    const uint32_t smem = tile_size * tile_size *
                          (sizeof(int32_t) + 2 * sizeof(float3) + sizeof(float) * CDIM);
    auto kernel = warp_reduce ? raster_bwd_kernel<true> : raster_bwd_kernel<false>;
    TORCH_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                     smem) == cudaSuccess,
                "shared memory");
    kernel<<<blocks, threads, smem, at::cuda::getCurrentCUDAStream()>>>(
        C, n_isects, reinterpret_cast<const float2 *>(means2d.data_ptr<float>()),
        reinterpret_cast<const float3 *>(conics.data_ptr<float>()),
        colors.data_ptr<float>(), opacities.data_ptr<float>(),
        backgrounds.has_value() ? backgrounds.value().data_ptr<float>() : nullptr,
        masks.has_value() ? masks.value().data_ptr<bool>() : nullptr,
        (uint32_t)image_width, (uint32_t)image_height, (uint32_t)tile_size, tile_width,
        tile_height, tile_offsets.data_ptr<int32_t>(), flatten_ids.data_ptr<int32_t>(),
        render_alphas.data_ptr<float>(), last_ids.data_ptr<int32_t>(),
        v_render_colors.data_ptr<float>(), v_render_alphas.data_ptr<float>(),
        v_means2d.data_ptr<float>(), v_conics.data_ptr<float>(),
        v_colors.data_ptr<float>(), v_opacities.data_ptr<float>());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {v_means2d, v_conics, v_colors, v_opacities};
}
