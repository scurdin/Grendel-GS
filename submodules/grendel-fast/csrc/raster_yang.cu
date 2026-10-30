// Block-batched rasterizer with warp-level culling after Yang, Drettakis and
// Bernstein, "Warp-Level Culling for Efficient Blending in 3D Gaussian
// Splatting" (Proc. ACM CGIT 9(4), 2026), for comparison with the
// warp-autonomous rasterizer of raster.cu on the same 16x16 tile lists.
//
// As in the paper (Sec. 4.2), on top of the standard gsplat / 3DGS kernel:
// 1. One thread per pixel; each warp owns an 8x4 sub-tile. The block fetches
//    `batch` list entries into shared memory (block barrier), then each warp
//    walks them 32 at a time: lane l tests entry l's bounding box against the
//    warp's sub-tile, one ballot gives the entries the warp evaluates.
// 2. Batch size is a runtime argument (paper: 192 on RTX 4090 / 3090, 256 on
//    RTX 2070 Super, out of 32..256).
// 3. Per pair, three 128-bit vectors: {x, y, bbox x, bbox y} with the bbox as
//    uint16 pixel ranges, {conic a, b, c, opacity}, {r, g, b, pad}
//    (yang_pack, once per pair before the forward; the pad slot carries the
//    pair index in shared memory).
//
// The paper covers the forward only. The backward here keeps the same
// structure (batches back to front, same per-warp cull) with gsplat's
// gradient reduction (each value summed over the warp, lane 0 adds) or, with
// pair = true, raster.cu's two-Gaussian reduce-scatter.
//
// Ablation switches: ellipse = true replaces the bbox test by raster.cu's
// exact ellipse-rect test. Per-pixel arithmetic is raster.cu's, so images
// equal gsplat's bit for bit.

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/extension.h>

#include "raster_common.cuh"

#define CHECK_INPUT(x)                                                         \
    TORCH_CHECK(x.is_cuda() && x.is_contiguous(), #x " must be contiguous CUDA")

namespace {

constexpr int BLOCK = 256;
// extra pixels on the bbox against rounding of the half-axes: the exact
// ellipse-rect test (touches_rect) must imply the bbox test
constexpr float BOX_MARGIN = 5e-2f;

// [lo, end) pixel indices whose centre j + 0.5 lies within [c - h, c + h]
// (plus margins), clamped to [0, 65535], as lo | end << 16
__device__ __forceinline__ uint32_t pixel_range(float c, float h) {
    const float m = PX_MARGIN + BOX_MARGIN;
    const float lo = fminf(fmaxf(ceilf(c - h - m - 0.5f), 0.f), 65535.f);
    const float end = fminf(fmaxf(floorf(c + h + m - 0.5f) + 1.f, 0.f), 65535.f);
    return (uint32_t)lo | (uint32_t)end << 16;
}

// payload rows [x, y, conic a, b, c, r, g, b, opacity] -> 3 float4 per pair
__global__ void yang_pack_kernel(int P, const float *__restrict__ payload, int ld,
                                 float4 *__restrict__ packed) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= P)
        return;
    const float *q = payload + (int64_t)i * ld;
    const float gx = q[0], gy = q[1], a = q[2], b = q[3], c = q[4], op = q[8];
    // bbox of the alpha = 1/255 ellipse, margins as touches_rect
    uint32_t bx = 0, by = 0; // empty
    float t = 2.f * __logf(255.f * op) + T_MARGIN;
    if (t > 0.f) {
        const float det = conic_det(a, b, c);
        if (!(det > 0.f && a > 0.f && c > 0.f)) {
            bx = by = 65535u << 16; // degenerate: everything
        } else {
            t *= 1.f + T_REL_COND * (a * c / det);
            bx = pixel_range(gx, sqrtf(t * c / det));
            by = pixel_range(gy, sqrtf(t * a / det));
        }
    }
    packed[3 * (int64_t)i] = make_float4(gx, gy, __uint_as_float(bx), __uint_as_float(by));
    packed[3 * (int64_t)i + 1] = make_float4(a, b, c, op);
    packed[3 * (int64_t)i + 2] = make_float4(q[5], q[6], q[7], 0.f);
}

__device__ __forceinline__ bool box_meets(uint32_t r, int lo, int hi) {
    return (int)(r & 0xffffu) <= hi && (int)(r >> 16) > lo;
}

// Does entry (mb, co) concern the warp's 8x4 sub-tile? Image rows of the
// sub-tile are iy0 .. iy0 + 3.
template <bool ELLIPSE>
__device__ __forceinline__ bool warp_sees(const float4 &mb, const float4 &co,
                                          const Warp<1> &s, int iy0) {
    if (ELLIPSE)
        return touches_rect(mb.x, mb.y, co.x, co.y, co.z, co.w, s.rx0, s.rx1, s.ry0,
                            s.ry1);
    return box_meets(__float_as_uint(mb.z), s.x0, s.x0 + 7) &&
           box_meets(__float_as_uint(mb.w), iy0, iy0 + 3);
}

// Entry e of the shared batch: mb = {x, y, bbox}, co = {conic, opacity},
// col = {r, g, b, pair index}.
__device__ __forceinline__ void fetch(int e, int idx, const int32_t *flatten_ids,
                                      const float4 *packed, float4 *s_mb, float4 *s_co,
                                      float4 *s_col) {
    const int32_t g = flatten_ids[idx];
    const float4 *q = packed + 3 * (int64_t)g;
    s_mb[e] = q[0];
    s_co[e] = q[1];
    float4 col = q[2];
    col.w = __int_as_float(g);
    s_col[e] = col;
}

template <bool ELLIPSE>
__global__ void __launch_bounds__(BLOCK)
    yang_fwd_kernel(int C, int n_isects, const float4 *__restrict__ packed,
                    const float *__restrict__ y0s, const float *__restrict__ bgs,
                    const bool *__restrict__ masks, int W, int H, int tile_w, int tile_h,
                    const int32_t *__restrict__ offsets,
                    const int32_t *__restrict__ flatten_ids, int batch,
                    float *__restrict__ out_rgb, float *__restrict__ out_T,
                    int32_t *__restrict__ out_last) {
    extern __shared__ float4 smem[];
    float4 *s_mb = smem, *s_co = smem + batch, *s_col = smem + 2 * batch;
    const Warp<1> s(C, n_isects, y0s, masks, tile_w, tile_h, offsets);
    const int tid = threadIdx.x;
    const int i = s.row(0), j = s.x0 + (s.lane & 7);
    const int iy0 = s.yb + (int)s.y0;
    const float py = i + 0.5f + s.y0;

    float T = 1.f, r = 0.f, g = 0.f, b = 0.f;
    int last = -1;
    bool done = !s.active || i >= H || j >= W;
    for (int base = s.start; base < s.end; base += batch) {
        // also the barrier before the batch is overwritten
        if (__syncthreads_count(done) == BLOCK)
            break;
        if (tid < batch && base + tid < s.end)
            fetch(tid, base + tid, flatten_ids, packed, s_mb, s_co, s_col);
        __syncthreads();
        const int n = min(batch, s.end - base);
        for (int k = 0; k < n; k += 32) {
            if (__all_sync(FULL, done))
                break;
            const int e = k + s.lane;
            const bool rel = e < n && warp_sees<ELLIPSE>(s_mb[e], s_co[e], s, iy0);
            unsigned m = __ballot_sync(FULL, rel);
            while (m) {
                if (__all_sync(FULL, done))
                    break;
                const int t = k + __ffs(m) - 1;
                m &= m - 1;
                if (done)
                    continue;
                const float4 mb = s_mb[t], co = s_co[t];
                const float sigma = sigma_of(co.x, co.y, co.z, mb.x - s.px, mb.y - py);
                const float alpha = fminf(0.999f, co.w * __expf(-sigma));
                if (sigma < 0.f || alpha < 1.f / 255.f)
                    continue;
                const float next_T = T * (1.f - alpha);
                if (next_T <= 1e-4f) { // exclusive, as gsplat
                    done = true;
                    continue;
                }
                const float4 col = s_col[t];
                const float vis = alpha * T;
                r += col.x * vis;
                g += col.y * vis;
                b += col.z * vis;
                last = base + t;
                T = next_T;
            }
        }
    }
    if (i >= H || j >= W)
        return;
    const int64_t pix = ((int64_t)s.cam * H + i) * W + j;
    if (!s.active) { // not this GPU's rows: zeros, as gsplat
        r = g = b = 0.f;
    } else if (bgs != nullptr) {
        r += T * bgs[3 * s.cam];
        g += T * bgs[3 * s.cam + 1];
        b += T * bgs[3 * s.cam + 2];
    }
    out_rgb[3 * pix] = r;
    out_rgb[3 * pix + 1] = g;
    out_rgb[3 * pix + 2] = b;
    out_T[pix] = T;
    out_last[pix] = last;
}

template <bool ELLIPSE, bool PAIR, bool BG>
__global__ void __launch_bounds__(BLOCK)
    yang_bwd_kernel(int C, int n_isects, const float4 *__restrict__ packed,
                    const float *__restrict__ y0s, const float *__restrict__ bgs,
                    const bool *__restrict__ masks, int W, int H, int tile_w, int tile_h,
                    const int32_t *__restrict__ offsets,
                    const int32_t *__restrict__ flatten_ids, int batch,
                    const float *__restrict__ in_T, const int32_t *__restrict__ in_last,
                    const float *__restrict__ v_rgb, int ld,
                    float *__restrict__ v_payload) {
    extern __shared__ float4 smem[];
    float4 *s_mb = smem, *s_co = smem + batch, *s_col = smem + 2 * batch;
    __shared__ int s_last;
    const Warp<1> s(C, n_isects, y0s, masks, tile_w, tile_h, offsets);
    if (!s.active) // whole block
        return;
    const int tid = threadIdx.x;
    const int i = s.row(0), j = s.x0 + (s.lane & 7);
    const int iy0 = s.yb + (int)s.y0;
    const float py = i + 0.5f + s.y0;

    const bool inside = i < H && j < W;
    const int64_t pix = inside ? ((int64_t)s.cam * H + i) * W + j : 0;
    const float T_final = inside ? in_T[pix] : 1.f;
    const int bin_final = inside ? in_last[pix] : -1;
    const float vr = inside ? v_rgb[3 * pix] : 0.f;
    const float vg = inside ? v_rgb[3 * pix + 1] : 0.f;
    const float vb = inside ? v_rgb[3 * pix + 2] : 0.f;
    const float bg_dot =
        BG ? bgs[3 * s.cam] * vr + bgs[3 * s.cam + 1] * vg + bgs[3 * s.cam + 2] * vb
           : 0.f;
    float T = T_final, buf_r = 0.f, buf_g = 0.f, buf_b = 0.f;
    const int warp_last = __reduce_max_sync(FULL, bin_final);
    if (tid == 0)
        s_last = -1;
    __syncthreads();
    if (s.lane == 0)
        atomicMax(&s_last, warp_last);
    __syncthreads();

    float pend[NP];
    int pend_g = -1;
    bool has_pend = false;
    // back to front from the block's last contributor; entry e of a batch is
    // list index top - e
    for (int top = min(s_last, s.end - 1); top >= s.start; top -= batch) {
        __syncthreads();
        if (tid < batch && top - tid >= s.start)
            fetch(tid, top - tid, flatten_ids, packed, s_mb, s_co, s_col);
        __syncthreads();
        const int n = min(batch, top - s.start + 1);
        for (int k = max(0, top - warp_last); k < n; k += 32) {
            const int e = k + s.lane;
            const bool rel = e < n && warp_sees<ELLIPSE>(s_mb[e], s_co[e], s, iy0);
            unsigned m = __ballot_sync(FULL, rel);
            while (m) {
                const int t = k + __ffs(m) - 1;
                m &= m - 1;
                const float4 mb = s_mb[t], co = s_co[t];
                const float dx = mb.x - s.px, dy = mb.y - py;
                const float sigma = sigma_of(co.x, co.y, co.z, dx, dy);
                const float vis = __expf(-sigma);
                const float alpha = fminf(0.999f, co.w * vis);
                const bool valid =
                    top - t <= bin_final && sigma >= 0.f && alpha >= 1.f / 255.f;
                if (!__any_sync(FULL, valid))
                    continue;
                const float4 col = s_col[t];
                float v[NP];
#pragma unroll
                for (int q = 0; q < NP; ++q)
                    v[q] = 0.f;
                if (valid) {
                    const float ra = 1.f / (1.f - alpha);
                    T *= ra;
                    const float fac = alpha * T;
                    v[5] = fac * vr;
                    v[6] = fac * vg;
                    v[7] = fac * vb;
                    float v_alpha = (col.x * T - buf_r * ra) * vr +
                                    (col.y * T - buf_g * ra) * vg +
                                    (col.z * T - buf_b * ra) * vb;
                    if (BG)
                        v_alpha += -T_final * ra * bg_dot;
                    if (co.w * vis <= 0.999f) {
                        const float v_sigma = -co.w * vis * v_alpha;
                        v[0] = v_sigma * (co.x * dx + co.y * dy);
                        v[1] = v_sigma * (co.y * dx + co.z * dy);
                        v[2] = 0.5f * v_sigma * dx * dx;
                        v[3] = v_sigma * dx * dy;
                        v[4] = 0.5f * v_sigma * dy * dy;
                        v[8] = vis * v_alpha;
                    }
                    buf_r += col.x * fac;
                    buf_g += col.y * fac;
                    buf_b += col.z * fac;
                }
                const int gi = __float_as_int(col.w);
                if (PAIR) {
                    if (has_pend) {
                        pair_reduce_add(pend, v, pend_g, gi, s.lane, ld, v_payload);
                        has_pend = false;
                    } else {
#pragma unroll
                        for (int q = 0; q < NP; ++q)
                            pend[q] = v[q];
                        pend_g = gi;
                        has_pend = true;
                    }
                } else {
#pragma unroll
                    for (int q = 0; q < NP; ++q)
#pragma unroll
                        for (int bit = 16; bit > 0; bit >>= 1)
                            v[q] += __shfl_xor_sync(FULL, v[q], bit);
                    if (s.lane == 0) {
                        float *out = v_payload + (int64_t)gi * ld;
#pragma unroll
                        for (int q = 0; q < NP; ++q)
                            atomicAdd(out + q, v[q]);
                    }
                }
            }
        }
    }
    if (PAIR && has_pend) {
        float zero[NP];
#pragma unroll
        for (int q = 0; q < NP; ++q)
            zero[q] = 0.f;
        pair_reduce_add(pend, zero, pend_g, -1, s.lane, ld, v_payload);
    }
}

struct Dims {
    int C, tile_h, tile_w, n_isects;
};

Dims check_inputs(const torch::Tensor &packed, const torch::Tensor &y0s,
                  const c10::optional<torch::Tensor> &bgs,
                  const c10::optional<torch::Tensor> &masks,
                  const torch::Tensor &offsets, const torch::Tensor &flatten_ids,
                  int64_t batch) {
    CHECK_INPUT(packed);
    CHECK_INPUT(y0s);
    CHECK_INPUT(offsets);
    CHECK_INPUT(flatten_ids);
    TORCH_CHECK(packed.dim() == 2 && packed.size(1) == 12, "packed must be [P, 12]");
    TORCH_CHECK(offsets.dim() == 3, "offsets must be [C, tile_h, tile_w]");
    TORCH_CHECK(batch >= 32 && batch <= BLOCK && batch % 32 == 0,
                "batch must be a multiple of 32 in [32, 256]");
    if (bgs.has_value())
        CHECK_INPUT(bgs.value());
    if (masks.has_value())
        CHECK_INPUT(masks.value());
    return {(int)offsets.size(0), (int)offsets.size(1), (int)offsets.size(2),
            (int)flatten_ids.size(0)};
}

} // namespace

torch::Tensor yang_pack(const torch::Tensor &payload) {
    CHECK_INPUT(payload);
    TORCH_CHECK(payload.dim() == 2 && payload.size(1) >= NP, "payload must be [P, >= 9]");
    const at::cuda::OptionalCUDAGuard guard(device_of(payload));
    const int P = payload.size(0);
    auto packed = torch::empty({P, 12}, payload.options());
    if (P > 0) {
        yang_pack_kernel<<<(P + 255) / 256, 256, 0, at::cuda::getCurrentCUDAStream()>>>(
            P, payload.data_ptr<float>(), (int)payload.size(1),
            reinterpret_cast<float4 *>(packed.data_ptr<float>()));
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    return packed;
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor>
yang_raster_fwd(const torch::Tensor &packed, const torch::Tensor &y0s,
                const c10::optional<torch::Tensor> &bgs,
                const c10::optional<torch::Tensor> &masks, int64_t W, int64_t H,
                const torch::Tensor &offsets, const torch::Tensor &flatten_ids,
                bool ellipse, int64_t batch) {
    const Dims d = check_inputs(packed, y0s, bgs, masks, offsets, flatten_ids, batch);
    TORCH_CHECK(d.tile_h * TILE >= H && d.tile_w * TILE >= W, "tiles must cover the image");
    const at::cuda::OptionalCUDAGuard guard(device_of(packed));
    auto opts = packed.options();
    auto rgb = torch::empty({d.C, H, W, 3}, opts);
    auto T = torch::empty({d.C, H, W}, opts);
    auto last = torch::empty({d.C, H, W}, opts.dtype(torch::kInt32));
    if (d.C == 0)
        return {rgb, T, last};
    dim3 grid(d.C, d.tile_h, d.tile_w);
    auto kernel = ellipse ? yang_fwd_kernel<true> : yang_fwd_kernel<false>;
    kernel<<<grid, BLOCK, 3 * batch * sizeof(float4), at::cuda::getCurrentCUDAStream()>>>(
        d.C, d.n_isects, reinterpret_cast<const float4 *>(packed.data_ptr<float>()),
        y0s.data_ptr<float>(), bgs.has_value() ? bgs.value().data_ptr<float>() : nullptr,
        masks.has_value() ? masks.value().data_ptr<bool>() : nullptr, W, H, d.tile_w,
        d.tile_h, offsets.data_ptr<int32_t>(), flatten_ids.data_ptr<int32_t>(), batch,
        rgb.data_ptr<float>(), T.data_ptr<float>(), last.data_ptr<int32_t>());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {rgb, T, last};
}

torch::Tensor yang_raster_bwd(const torch::Tensor &packed, int64_t ld,
                              const torch::Tensor &y0s,
                              const c10::optional<torch::Tensor> &bgs,
                              const c10::optional<torch::Tensor> &masks, int64_t W,
                              int64_t H, const torch::Tensor &offsets,
                              const torch::Tensor &flatten_ids, const torch::Tensor &T,
                              const torch::Tensor &last, const torch::Tensor &v_rgb,
                              bool ellipse, bool pair, int64_t batch) {
    const Dims d = check_inputs(packed, y0s, bgs, masks, offsets, flatten_ids, batch);
    CHECK_INPUT(T);
    CHECK_INPUT(last);
    CHECK_INPUT(v_rgb);
    TORCH_CHECK(ld >= NP, "ld must be >= 9");
    const at::cuda::OptionalCUDAGuard guard(device_of(packed));
    auto v_payload = torch::zeros({packed.size(0), ld}, packed.options());
    if (d.C == 0 || d.n_isects == 0)
        return v_payload;
    dim3 grid(d.C, d.tile_h, d.tile_w);
    const bool bg = bgs.has_value();
#define BWD_KERNEL(E, P)                                                       \
    (bg ? yang_bwd_kernel<E, P, true> : yang_bwd_kernel<E, P, false>)
    auto kernel = ellipse ? (pair ? BWD_KERNEL(true, true) : BWD_KERNEL(true, false))
                          : (pair ? BWD_KERNEL(false, true) : BWD_KERNEL(false, false));
#undef BWD_KERNEL
    kernel<<<grid, BLOCK, 3 * batch * sizeof(float4), at::cuda::getCurrentCUDAStream()>>>(
        d.C, d.n_isects, reinterpret_cast<const float4 *>(packed.data_ptr<float>()),
        y0s.data_ptr<float>(), bg ? bgs.value().data_ptr<float>() : nullptr,
        masks.has_value() ? masks.value().data_ptr<bool>() : nullptr, W, H, d.tile_w,
        d.tile_h, offsets.data_ptr<int32_t>(), flatten_ids.data_ptr<int32_t>(), batch,
        T.data_ptr<float>(), last.data_ptr<int32_t>(), v_rgb.data_ptr<float>(), (int)ld,
        v_payload.data_ptr<float>());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return v_payload;
}
