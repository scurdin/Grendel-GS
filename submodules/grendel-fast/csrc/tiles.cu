// Opacity-aware, exact Gaussian-tile intersection for packed (camera, Gaussian)
// pairs. A pair covers the ellipse where its alpha reaches 1/255, i.e.
// d^T Q d <= t with t = 2 ln(255 opacity) and Q the 2D conic. The rasterizer
// skips alpha < 1/255, so dropping tiles outside this ellipse leaves the
// image unchanged. Tiles are found per tile row from the ellipse's exact
// x-range over the row (Speedy-Splat's AccuTile, Hanson et al., CVPR 2025).
//
// Output format matches gsplat's isect_tiles, so its rasterizer is reused:
// isect_id = camera | tile | depth bits, flatten_id = pair index.
//
// Ablation: with per-pair radii (gsplat's 3-sigma radius of the projection),
// a pair covers the square of that radius around its mean instead, with
// gsplat's isect_tiles rounding (the baseline bounds of 3DGS and gsplat).

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cub/cub.cuh>
#include <torch/extension.h>

#define CHECK_INPUT(x)                                                         \
    TORCH_CHECK(x.is_cuda() && x.is_contiguous(), #x " must be contiguous CUDA")

namespace {

constexpr int N_THREADS = 256;
// margins on t: absolute against rounding in the rasterizer's exp, relative
// per unit of the conic's condition number a c / det against rounding in its
// sigma, whose terms grow as t a c / det for thin Gaussians
constexpr float T_MARGIN = 1e-3f, T_REL_COND = 2e-6f;

struct Ellipse {
    float px, py, a, b, c, t, det, hx, hy;
    bool square; // 3-sigma square of half-width hx = hy
};

__device__ inline bool make_square(const float *mean2d, int32_t radius, Ellipse &e) {
    e.px = mean2d[0];
    e.py = mean2d[1];
    e.hx = e.hy = (float)radius;
    e.square = true;
    return radius > 0;
}

__device__ inline bool make_ellipse(const float *mean2d, const float *conic,
                                    float opac, Ellipse &e) {
    if (!(opac * 255.f > 1.f))
        return false;
    e.square = false;
    e.px = mean2d[0];
    e.py = mean2d[1];
    e.a = conic[0];
    e.b = conic[1];
    e.c = conic[2];
    // a c - b^2 to about one ulp (Kahan's difference of products): thin
    // Gaussians have b^2 close to a c
    const float w = e.b * e.b;
    e.det = fmaf(e.a, e.c, -w) + fmaf(-e.b, e.b, w);
    if (!(e.a > 0.f && e.c > 0.f && e.det > 0.f))
        return false;
    e.t = (2.f * logf(255.f * opac) + T_MARGIN) * (1.f + T_REL_COND * (e.a * e.c / e.det));
    e.hx = sqrtf(e.t * e.c / e.det);
    e.hy = sqrtf(e.t * e.a / e.det);
    return isfinite(e.hx) && isfinite(e.hy);
}

__device__ inline bool make_bounds(const float *mean2d, const float *conic, float opac,
                                   const int32_t *radii, int64_t idx, Ellipse &e) {
    return radii ? make_square(mean2d, radii[idx], e) : make_ellipse(mean2d, conic, opac, e);
}

// Rows of tiles the ellipse touches, [ty0, ty1), clamped to [0, tile_h).
__device__ inline void tile_rows(const Ellipse &e, int tile_size, int tile_h,
                                 int &ty0, int &ty1) {
    if (e.square) {
        ty0 = max(0, (int)floorf((e.py - e.hy) / tile_size));
        ty1 = min(tile_h, (int)ceilf((e.py + e.hy) / tile_size));
        return;
    }
    ty0 = max(0, (int)floorf((e.py - e.hy) / tile_size));
    ty1 = min(tile_h, (int)floorf((e.py + e.hy) / tile_size) + 1);
}

// Columns of tiles the ellipse touches within tile row ty, [tx0, tx1).
__device__ inline void tile_cols(const Ellipse &e, int ty, int tile_size,
                                 int tile_w, int &tx0, int &tx1) {
    if (e.square) {
        tx0 = max(0, (int)floorf((e.px - e.hx) / tile_size));
        tx1 = min(tile_w, (int)ceilf((e.px + e.hx) / tile_size));
        return;
    }
    float dy0 = fmaxf(ty * tile_size - e.py, -e.hy);
    float dy1 = fminf((ty + 1) * tile_size - e.py, e.hy);
    // x-range at height dy: (-b dy -+ sqrt(a t - det dy^2)) / a. The lower
    // bound is convex in dy and the upper concave, so over [dy0, dy1] their
    // extremes are at the ends unless the ellipse's leftmost (rightmost)
    // point lies inside the slab.
    float s0 = sqrtf(fmaxf(e.a * e.t - e.det * dy0 * dy0, 0.f));
    float s1 = sqrtf(fmaxf(e.a * e.t - e.det * dy1 * dy1, 0.f));
    float dy_left = e.b * e.hx / e.c;
    float dy_right = -dy_left;
    float xmin = (dy0 <= dy_left && dy_left <= dy1)
                     ? -e.hx
                     : fminf(-e.b * dy0 - s0, -e.b * dy1 - s1) / e.a;
    float xmax = (dy0 <= dy_right && dy_right <= dy1)
                     ? e.hx
                     : fmaxf(-e.b * dy0 + s0, -e.b * dy1 + s1) / e.a;
    tx0 = max(0, (int)floorf((e.px + xmin) / tile_size));
    tx1 = min(tile_w, (int)floorf((e.px + xmax) / tile_size) + 1);
}

// Pass 1: tiles per pair, its tile-row range, and optionally a per-camera
// histogram of tiles per tile row (the load balancer's cost estimate).
// Grid-stride so each block flushes its shared histogram only once.
__global__ void count_kernel(int64_t nnz, const float *__restrict__ means2d,
                             const float *__restrict__ conics,
                             const float *__restrict__ opacities,
                             const int32_t *__restrict__ radii,
                             const int64_t *__restrict__ camera_ids,
                             const int32_t *__restrict__ row_limits, int C,
                             int tile_size, int tile_w, int tile_h,
                             int32_t *__restrict__ tiles_per_pair,
                             int32_t *__restrict__ rows,  // [nnz, 2] or null
                             int32_t *__restrict__ hist,  // [C, tile_h] or null
                             bool shared_hist) {
    extern __shared__ int32_t s_hist[];
    const int n_bins = C * tile_h;
    if (shared_hist) {
        for (int i = threadIdx.x; i < n_bins; i += blockDim.x)
            s_hist[i] = 0;
        __syncthreads();
    }
    for (int64_t idx = blockIdx.x * (int64_t)blockDim.x + threadIdx.x; idx < nnz;
         idx += (int64_t)gridDim.x * blockDim.x) {
        Ellipse e;
        int count = 0, ty0 = 0, ty1 = 0;
        int cid = camera_ids[idx];
        if (make_bounds(means2d + 2 * idx, conics + 3 * idx, opacities[idx], radii, idx, e)) {
            int lim = row_limits ? row_limits[cid] : tile_h;
            tile_rows(e, tile_size, lim, ty0, ty1);
            for (int ty = ty0; ty < ty1; ++ty) {
                int tx0, tx1;
                tile_cols(e, ty, tile_size, tile_w, tx0, tx1);
                int n = max(0, tx1 - tx0);
                count += n;
                if (hist != nullptr && n > 0) {
                    if (shared_hist)
                        atomicAdd(&s_hist[cid * tile_h + ty], n);
                    else
                        atomicAdd(&hist[cid * tile_h + ty], n);
                }
            }
        }
        tiles_per_pair[idx] = count;
        if (rows != nullptr) {
            rows[2 * idx] = count > 0 ? ty0 : 0;
            rows[2 * idx + 1] = count > 0 ? ty1 : 0;
        }
    }
    if (shared_hist) {
        __syncthreads();
        for (int i = threadIdx.x; i < n_bins; i += blockDim.x)
            if (s_hist[i])
                atomicAdd(&hist[i], s_hist[i]);
    }
}

// Pass 2: write gsplat-format intersection keys.
__global__ void emit_kernel(int64_t nnz, const float *__restrict__ means2d,
                            const float *__restrict__ conics,
                            const float *__restrict__ opacities,
                            const int32_t *__restrict__ radii,
                            const float *__restrict__ depths,
                            const int64_t *__restrict__ camera_ids,
                            const int32_t *__restrict__ row_limits, int tile_size,
                            int tile_w, int tile_h, int tile_n_bits,
                            const int64_t *__restrict__ cum_tiles,
                            int64_t *__restrict__ isect_ids,
                            int32_t *__restrict__ flatten_ids) {
    int64_t idx = blockIdx.x * (int64_t)blockDim.x + threadIdx.x;
    if (idx >= nnz)
        return;
    int64_t cur = idx == 0 ? 0 : cum_tiles[idx - 1];
    if (cum_tiles[idx] == cur)
        return;
    Ellipse e;
    if (!make_bounds(means2d + 2 * idx, conics + 3 * idx, opacities[idx], radii, idx, e))
        return;
    int64_t cid = camera_ids[idx];
    int lim = row_limits ? row_limits[cid] : tile_h;
    int64_t cid_enc = cid << (32 + tile_n_bits);
    int64_t depth_enc = (int64_t) * (const int32_t *)&depths[idx];
    int ty0, ty1;
    tile_rows(e, tile_size, lim, ty0, ty1);
    for (int ty = ty0; ty < ty1; ++ty) {
        int tx0, tx1;
        tile_cols(e, ty, tile_size, tile_w, tx0, tx1);
        for (int tx = tx0; tx < tx1; ++tx) {
            int64_t tile_id = (int64_t)ty * tile_w + tx;
            isect_ids[cur] = cid_enc | (tile_id << 32) | depth_enc;
            flatten_ids[cur] = (int32_t)idx;
            ++cur;
        }
    }
}

// Pass 2 with the pairs in depth order (order[s] = pair index): 32-bit keys
// camera << tile_n_bits | tile, so a stable sort by key alone leaves each
// tile's entries in depth order.
__global__ void emit_sorted_kernel(int64_t nnz, const int32_t *__restrict__ order,
                                   const float *__restrict__ means2d,
                                   const float *__restrict__ conics,
                                   const float *__restrict__ opacities,
                                   const int32_t *__restrict__ radii,
                                   const int64_t *__restrict__ camera_ids,
                                   const int32_t *__restrict__ row_limits, int tile_size,
                                   int tile_w, int tile_h, int tile_n_bits,
                                   const int64_t *__restrict__ cum_tiles,
                                   int32_t *__restrict__ keys,
                                   int32_t *__restrict__ flatten_ids) {
    int64_t s = blockIdx.x * (int64_t)blockDim.x + threadIdx.x;
    if (s >= nnz)
        return;
    int64_t cur = s == 0 ? 0 : cum_tiles[s - 1];
    if (cum_tiles[s] == cur)
        return;
    const int64_t idx = order[s];
    Ellipse e;
    if (!make_bounds(means2d + 2 * idx, conics + 3 * idx, opacities[idx], radii, idx, e))
        return;
    const int cid = (int)camera_ids[idx];
    const int lim = row_limits ? row_limits[cid] : tile_h;
    const int32_t cid_enc = cid << tile_n_bits;
    int ty0, ty1;
    tile_rows(e, tile_size, lim, ty0, ty1);
    for (int ty = ty0; ty < ty1; ++ty) {
        int tx0, tx1;
        tile_cols(e, ty, tile_size, tile_w, tx0, tx1);
        for (int tx = tx0; tx < tx1; ++tx) {
            keys[cur] = cid_enc | (ty * tile_w + tx);
            flatten_ids[cur] = (int32_t)idx;
            ++cur;
        }
    }
}

// offsets[k] = first entry of tile k (k = camera * tile_h * tile_w + tile) in
// the sorted keys; empty tiles get the next tile's start, as gsplat's
// isect_offset_encode.
__global__ void offsets_kernel(int64_t n, const int32_t *__restrict__ keys,
                               int tile_n_bits, int tiles_per_cam, int n_tiles,
                               int32_t *__restrict__ offsets) {
    int64_t i = blockIdx.x * (int64_t)blockDim.x + threadIdx.x;
    if (i >= n)
        return;
    const uint32_t mask = (1u << tile_n_bits) - 1;
    auto flat = [&](int32_t key) {
        return (int)((uint32_t)key >> tile_n_bits) * tiles_per_cam + (int)(key & mask);
    };
    const int cur = flat(keys[i]);
    const int prev = i == 0 ? -1 : flat(keys[i - 1]);
    for (int k = prev + 1; k <= cur; ++k)
        offsets[k] = (int32_t)i;
    if (i == n - 1)
        for (int k = cur + 1; k < n_tiles; ++k)
            offsets[k] = (int32_t)n;
}

int bit_width(uint32_t x) { return (int)floor(log2((double)x)) + 1; }

template <typename K, typename V>
void radix_sort(K *keys, K *keys_alt, V *vals, V *vals_alt, int64_t n, int end_bit,
                const torch::TensorOptions &opts, cudaStream_t stream, bool &swapped) {
    cub::DoubleBuffer<K> d_keys(keys, keys_alt);
    cub::DoubleBuffer<V> d_vals(vals, vals_alt);
    size_t temp_bytes = 0;
    cub::DeviceRadixSort::SortPairs(nullptr, temp_bytes, d_keys, d_vals, (int)n, 0,
                                    end_bit, stream);
    auto temp = torch::empty({(int64_t)temp_bytes}, opts.dtype(torch::kUInt8));
    cub::DeviceRadixSort::SortPairs(temp.data_ptr(), temp_bytes, d_keys, d_vals, (int)n,
                                    0, end_bit, stream);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    swapped = d_keys.selector != 0;
}

} // namespace

// Tiles per pair, tile-row range [nnz, 2] and per-camera row histogram
// [C, tile_h]. Used before the all-to-all to drop empty pairs, to route pairs
// to the GPUs owning their rows, and to balance the image split.
std::tuple<torch::Tensor, torch::Tensor, torch::Tensor>
tile_rows_and_hist(const torch::Tensor &means2d, const torch::Tensor &conics,
                   const torch::Tensor &opacities, const torch::Tensor &camera_ids,
                   const c10::optional<torch::Tensor> &radii,
                   int64_t C, int64_t tile_size, int64_t tile_w, int64_t tile_h) {
    CHECK_INPUT(means2d);
    CHECK_INPUT(conics);
    CHECK_INPUT(opacities);
    CHECK_INPUT(camera_ids);
    const int32_t *rad = nullptr;
    if (radii.has_value()) {
        CHECK_INPUT(radii.value());
        rad = radii.value().data_ptr<int32_t>();
    }
    const at::cuda::OptionalCUDAGuard guard(device_of(means2d));
    int64_t nnz = means2d.size(0);
    auto iopt = means2d.options().dtype(torch::kInt32);
    auto tiles = torch::empty({nnz}, iopt);
    auto rows = torch::empty({nnz, 2}, iopt);
    auto hist = torch::zeros({C, tile_h}, iopt);
    if (nnz == 0)
        return {tiles, rows, hist};
    auto stream = at::cuda::getCurrentCUDAStream();
    int n_bins = C * tile_h;
    size_t smem = (size_t)n_bins * sizeof(int32_t);
    bool shared_hist = smem <= 48 * 1024;
    int sms = at::cuda::getCurrentDeviceProperties()->multiProcessorCount;
    int64_t blocks = std::min<int64_t>((nnz + N_THREADS - 1) / N_THREADS, 8 * sms);
    count_kernel<<<blocks, N_THREADS, shared_hist ? smem : 0, stream>>>(
        nnz, means2d.data_ptr<float>(), conics.data_ptr<float>(),
        opacities.data_ptr<float>(), rad, camera_ids.data_ptr<int64_t>(), nullptr, C,
        tile_size, tile_w, tile_h, tiles.data_ptr<int32_t>(),
        rows.data_ptr<int32_t>(), hist.data_ptr<int32_t>(), shared_hist);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {tiles, rows, hist};
}

// Sorted intersections for rasterize_to_pixels. row_limits [C] (optional)
// caps each camera's tile rows, for GPUs that render a band of the image.
std::tuple<torch::Tensor, torch::Tensor, torch::Tensor>
isect_tiles_accu(const torch::Tensor &means2d, const torch::Tensor &conics,
                 const torch::Tensor &opacities, const torch::Tensor &depths,
                 const torch::Tensor &camera_ids,
                 const c10::optional<torch::Tensor> &row_limits,
                 const c10::optional<torch::Tensor> &radii, int64_t C,
                 int64_t tile_size, int64_t tile_w, int64_t tile_h) {
    CHECK_INPUT(means2d);
    CHECK_INPUT(conics);
    CHECK_INPUT(opacities);
    CHECK_INPUT(depths);
    CHECK_INPUT(camera_ids);
    const int32_t *lim = nullptr;
    if (row_limits.has_value()) {
        CHECK_INPUT(row_limits.value());
        lim = row_limits.value().data_ptr<int32_t>();
    }
    const int32_t *rad = nullptr;
    if (radii.has_value()) {
        CHECK_INPUT(radii.value());
        rad = radii.value().data_ptr<int32_t>();
    }
    const at::cuda::OptionalCUDAGuard guard(device_of(means2d));
    auto stream = at::cuda::getCurrentCUDAStream();
    int64_t nnz = means2d.size(0);
    auto iopt = means2d.options().dtype(torch::kInt32);
    auto tiles = torch::empty({nnz}, iopt);

    int tile_n_bits = bit_width(tile_w * tile_h);
    int cam_n_bits = bit_width(C);
    TORCH_CHECK(tile_n_bits + cam_n_bits <= 32, "too many cameras or tiles");

    int64_t n_isects = 0;
    torch::Tensor cum;
    if (nnz) {
        int sms = at::cuda::getCurrentDeviceProperties()->multiProcessorCount;
        int64_t blocks =
            std::min<int64_t>((nnz + N_THREADS - 1) / N_THREADS, 8 * sms);
        count_kernel<<<blocks, N_THREADS, 0, stream>>>(
            nnz, means2d.data_ptr<float>(), conics.data_ptr<float>(),
            opacities.data_ptr<float>(), rad, camera_ids.data_ptr<int64_t>(), lim, C,
            tile_size, tile_w, tile_h, tiles.data_ptr<int32_t>(), nullptr,
            nullptr, false);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        cum = torch::cumsum(tiles, 0, torch::kInt64);
        n_isects = cum[-1].item<int64_t>();
    }
    TORCH_CHECK(n_isects < (1ll << 31), "too many intersections: ", n_isects);
    auto isect_ids = torch::empty({n_isects}, means2d.options().dtype(torch::kInt64));
    auto flatten_ids = torch::empty({n_isects}, iopt);
    if (n_isects == 0)
        return {tiles, isect_ids, flatten_ids};

    emit_kernel<<<(nnz + N_THREADS - 1) / N_THREADS, N_THREADS, 0, stream>>>(
        nnz, means2d.data_ptr<float>(), conics.data_ptr<float>(),
        opacities.data_ptr<float>(), rad, depths.data_ptr<float>(),
        camera_ids.data_ptr<int64_t>(), lim, tile_size, tile_w, tile_h,
        tile_n_bits, cum.data_ptr<int64_t>(), isect_ids.data_ptr<int64_t>(),
        flatten_ids.data_ptr<int32_t>());
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    // radix sort by (camera, tile, depth), as gsplat
    auto keys_alt = torch::empty_like(isect_ids);
    auto vals_alt = torch::empty_like(flatten_ids);
    cub::DoubleBuffer<int64_t> d_keys(isect_ids.data_ptr<int64_t>(),
                                      keys_alt.data_ptr<int64_t>());
    cub::DoubleBuffer<int32_t> d_vals(flatten_ids.data_ptr<int32_t>(),
                                      vals_alt.data_ptr<int32_t>());
    int end_bit = 32 + tile_n_bits + cam_n_bits;
    size_t temp_bytes = 0;
    cub::DeviceRadixSort::SortPairs(nullptr, temp_bytes, d_keys, d_vals,
                                    (int)n_isects, 0, end_bit, stream);
    auto temp = torch::empty({(int64_t)temp_bytes},
                             means2d.options().dtype(torch::kUInt8));
    cub::DeviceRadixSort::SortPairs(temp.data_ptr(), temp_bytes, d_keys, d_vals,
                                    (int)n_isects, 0, end_bit, stream);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {tiles, d_keys.selector ? keys_alt : isect_ids,
            d_vals.selector ? vals_alt : flatten_ids};
}

// isect_tiles_accu's tile lists without its 64-bit (camera, tile, depth) sort:
// the pairs are sorted by depth once (32-bit keys, 4 radix passes over the
// pairs instead of the intersections), their intersections emitted in that
// order with 32-bit (camera, tile) keys, and those sorted stably (3 passes
// for up to 2^24 tiles and cameras instead of 7 on 64-bit keys). Both sorts
// are stable, so the order, ties included, is isect_tiles_accu's.
// Returns flatten_ids [n_isects] and the tile offsets [C, tile_h, tile_w].
std::tuple<torch::Tensor, torch::Tensor>
isect_tiles_sorted(const torch::Tensor &means2d, const torch::Tensor &conics,
                   const torch::Tensor &opacities, const torch::Tensor &depths,
                   const torch::Tensor &camera_ids,
                   const c10::optional<torch::Tensor> &row_limits,
                   const c10::optional<torch::Tensor> &radii, int64_t C,
                   int64_t tile_size, int64_t tile_w, int64_t tile_h) {
    CHECK_INPUT(means2d);
    CHECK_INPUT(conics);
    CHECK_INPUT(opacities);
    CHECK_INPUT(depths);
    CHECK_INPUT(camera_ids);
    const int32_t *lim = nullptr;
    if (row_limits.has_value()) {
        CHECK_INPUT(row_limits.value());
        lim = row_limits.value().data_ptr<int32_t>();
    }
    const int32_t *rad = nullptr;
    if (radii.has_value()) {
        CHECK_INPUT(radii.value());
        rad = radii.value().data_ptr<int32_t>();
    }
    const at::cuda::OptionalCUDAGuard guard(device_of(means2d));
    auto stream = at::cuda::getCurrentCUDAStream();
    const int64_t nnz = means2d.size(0);
    auto iopt = means2d.options().dtype(torch::kInt32);
    const int tile_n_bits = bit_width(tile_w * tile_h);
    const int cam_n_bits = bit_width(C);
    TORCH_CHECK(tile_n_bits + cam_n_bits <= 31, "too many cameras or tiles");
    const int n_tiles = C * tile_h * tile_w;
    auto offsets = torch::zeros({C, tile_h, tile_w}, iopt);
    if (nnz == 0)
        return {torch::empty({0}, iopt), offsets};

    // tiles per pair
    auto tiles = torch::empty({nnz}, iopt);
    const int sms = at::cuda::getCurrentDeviceProperties()->multiProcessorCount;
    const int64_t blocks = std::min<int64_t>((nnz + N_THREADS - 1) / N_THREADS, 8 * sms);
    count_kernel<<<blocks, N_THREADS, 0, stream>>>(
        nnz, means2d.data_ptr<float>(), conics.data_ptr<float>(),
        opacities.data_ptr<float>(), rad, camera_ids.data_ptr<int64_t>(), lim, C,
        tile_size, tile_w, tile_h, tiles.data_ptr<int32_t>(), nullptr, nullptr, false);
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    // pairs by depth (positive floats sort as their bit patterns)
    auto dkeys = depths.view(torch::kInt32).clone();
    auto dkeys_alt = torch::empty_like(dkeys);
    auto order = torch::arange(nnz, iopt);
    auto order_alt = torch::empty_like(order);
    bool swapped;
    radix_sort<int32_t, int32_t>(dkeys.data_ptr<int32_t>(), dkeys_alt.data_ptr<int32_t>(),
                                 order.data_ptr<int32_t>(), order_alt.data_ptr<int32_t>(),
                                 nnz, 32, means2d.options(), stream, swapped);
    if (swapped)
        order = order_alt;
    auto cum = torch::cumsum(tiles.index_select(0, order), 0, torch::kInt64);
    const int64_t n_isects = cum[-1].item<int64_t>();
    TORCH_CHECK(n_isects < (1ll << 31), "too many intersections: ", n_isects);
    auto keys = torch::empty({n_isects}, iopt);
    auto flatten_ids = torch::empty({n_isects}, iopt);
    if (n_isects == 0)
        return {flatten_ids, offsets};
    emit_sorted_kernel<<<(nnz + N_THREADS - 1) / N_THREADS, N_THREADS, 0, stream>>>(
        nnz, order.data_ptr<int32_t>(), means2d.data_ptr<float>(),
        conics.data_ptr<float>(), opacities.data_ptr<float>(), rad,
        camera_ids.data_ptr<int64_t>(), lim, tile_size, tile_w, tile_h, tile_n_bits,
        cum.data_ptr<int64_t>(), keys.data_ptr<int32_t>(), flatten_ids.data_ptr<int32_t>());
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    auto keys_alt = torch::empty_like(keys);
    auto ids_alt = torch::empty_like(flatten_ids);
    radix_sort<int32_t, int32_t>(keys.data_ptr<int32_t>(), keys_alt.data_ptr<int32_t>(),
                                 flatten_ids.data_ptr<int32_t>(), ids_alt.data_ptr<int32_t>(),
                                 n_isects, tile_n_bits + cam_n_bits, means2d.options(),
                                 stream, swapped);
    if (swapped) {
        keys = keys_alt;
        flatten_ids = ids_alt;
    }
    offsets_kernel<<<(n_isects + N_THREADS - 1) / N_THREADS, N_THREADS, 0, stream>>>(
        n_isects, keys.data_ptr<int32_t>(), tile_n_bits, (int)(tile_h * tile_w), n_tiles,
        offsets.data_ptr<int32_t>());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {flatten_ids, offsets};
}
