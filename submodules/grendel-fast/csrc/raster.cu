// Warp-autonomous rasterizer of the fast backend, forward and backward.
//
// Same tile lists (16x16 tiles, sorted by depth), same per-pixel arithmetic
// and so the same image as gsplat's rasterize_to_pixels; the work is
// organised differently:
//
// 1. Each warp of a tile owns an 8x(4 PIX) pixel rect, PIX pixels per lane
//    (rows y and y + 4), and walks the tile's list on its own, 32 entries at a
//    time: every lane loads one entry and tests its alpha = 1/255 ellipse
//    against the warp's rect (exact x-range over the rect's rows, as tiles.cu
//    does for tiles). One ballot gives the entries the warp has to look at;
//    the others are skipped without evaluating a pixel. This is per-warp
//    culling below the tile size without sorting more keys. There are no
//    block-wide barriers: warps of a tile never wait for each other.
// 2. The backward sums each Gaussian's 9 gradient values over the warp (and a
//    lane's PIX pixels) before one atomic per value, as gsplat does, but two
//    Gaussians at a time with a transposed (reduce-scatter) butterfly: 20
//    shuffles for 18 values instead of 5 per value, after which 18 lanes hold
//    one total each and issue their atomics together.
//
// Per pair the payload is [x, y, conic a, b, c, r, g, b, opacity] (9 floats),
// the layout the fast backend sends in its all-to-all, in rows of ld >= 9
// floats; gradients come back in the same layout (other columns zero). Means are in image coordinates; row i of a camera's band
// is image row i + y0[camera].

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/extension.h>

#define CHECK_INPUT(x)                                                         \
    TORCH_CHECK(x.is_cuda() && x.is_contiguous(), #x " must be contiguous CUDA")

namespace {

constexpr int TILE = 16;
constexpr int NP = 9; // payload floats per pair
constexpr unsigned FULL = 0xffffffffu;
// margins on t = 2 ln(255 opacity), as tiles.cu: absolute against rounding
// in __expf, relative per unit of the conic's condition number against
// rounding in the rasterizer's sigma (its terms grow as t a c / det), and in
// pixels against rounding of the x-range
constexpr float T_MARGIN = 1e-3f, T_REL_COND = 2e-6f, PX_MARGIN = 1e-2f;

// a c - b^2 to about one ulp of the result (Kahan's difference of products)
__device__ __forceinline__ float conic_det(float a, float b, float c) {
    const float w = b * b;
    return fmaf(a, c, -w) + fmaf(-b, b, w);
}

// Does the ellipse where the pair's alpha reaches 1/255 meet the rect of
// pixel centres [rx0, rx1] x [ry0, ry1]? Conservative.
__device__ __forceinline__ bool touches_rect(float gx, float gy, float a, float b,
                                             float c, float opac, float rx0,
                                             float rx1, float ry0, float ry1) {
    float t = 2.f * __logf(255.f * opac) + T_MARGIN;
    if (!(t > 0.f))
        return false;
    const float det = conic_det(a, b, c);
    if (!(det > 0.f && a > 0.f && c > 0.f))
        return true; // degenerate: leave it to the per-pixel test
    t *= 1.f + T_REL_COND * (a * c / det);
    const float hx = sqrtf(t * c / det), hy = sqrtf(t * a / det);
    const float dy0 = fmaxf(ry0 - gy, -hy), dy1 = fminf(ry1 - gy, hy);
    if (dy0 > dy1)
        return false;
    // x-range over [dy0, dy1]: (-b dy -+ sqrt(a t - det dy^2)) / a, extreme at
    // the ends unless the ellipse's leftmost (rightmost) point is inside
    const float s0 = sqrtf(fmaxf(a * t - det * dy0 * dy0, 0.f));
    const float s1 = sqrtf(fmaxf(a * t - det * dy1 * dy1, 0.f));
    const float dy_left = b * hx / c;
    const float xmin = (dy0 <= dy_left && dy_left <= dy1)
                           ? -hx
                           : fminf(-b * dy0 - s0, -b * dy1 - s1) / a;
    const float xmax = (dy0 <= -dy_left && -dy_left <= dy1)
                           ? hx
                           : fmaxf(-b * dy0 + s0, -b * dy1 + s1) / a;
    return gx + xmin <= rx1 + PX_MARGIN && gx + xmax >= rx0 - PX_MARGIN;
}

// A warp's place in its tile and the tile's list range. Lane l has pixels
// (x0 + l % 8, yb + l / 8 + 4 p), p < PIX.
template <int PIX> struct Warp {
    static constexpr int WARPS = 8 / PIX;
    int cam, lane, w, start, end, x0, yb;
    bool active;
    float y0, px, rx0, rx1, ry0, ry1;

    __device__ __forceinline__ Warp(int C, int n_isects, const float *y0s,
                                    const bool *masks, int tile_w, int tile_h,
                                    const int32_t *offsets) {
        cam = blockIdx.x;
        const int tile = (cam * tile_h + blockIdx.y) * tile_w + blockIdx.z;
        lane = threadIdx.x & 31;
        w = threadIdx.x >> 5;
        x0 = blockIdx.z * TILE + (w & 1) * 8;
        yb = blockIdx.y * TILE + (w >> 1) * 4 * PIX;
        active = masks == nullptr || masks[tile];
        y0 = y0s[cam];
        px = x0 + (lane & 7) + 0.5f;
        rx0 = x0 + 0.5f;
        rx1 = x0 + 7.5f;
        ry0 = yb + 0.5f + y0;
        ry1 = yb + 4 * PIX - 0.5f + y0;
        start = offsets[tile];
        end = tile == C * tile_h * tile_w - 1 ? n_isects : offsets[tile + 1];
    }
    __device__ __forceinline__ int row(int p) const { return yb + (lane >> 3) + 4 * p; }
};

// Per-warp slots of the current 32 list entries: a = {x, y, opacity, conic
// a}, b = {conic b, conic c, r, g}, c = blue, g = pair index.
template <int WARPS> struct Slots {
    float4 a[WARPS][32], b[WARPS][32];
    float c[WARPS][32];
    int32_t g[WARPS][32];
};

// Lane loads list entry idx into its slot; returns whether the warp's rect
// may see it.
template <bool CULL, int PIX, int WARPS>
__device__ __forceinline__ bool load_entry(const Warp<PIX> &s, int idx,
                                           const int32_t *flatten_ids,
                                           const float *payload, int ld,
                                           Slots<WARPS> &sl) {
    const int32_t g = flatten_ids[idx];
    const float *q = payload + (int64_t)g * ld;
    const float gx = q[0], gy = q[1], ca = q[2], cb = q[3], cc = q[4], op = q[8];
    sl.a[s.w][s.lane] = make_float4(gx, gy, op, ca);
    sl.b[s.w][s.lane] = make_float4(cb, cc, q[5], q[6]);
    sl.c[s.w][s.lane] = q[7];
    sl.g[s.w][s.lane] = g;
    return CULL ? touches_rect(gx, gy, ca, cb, cc, op, s.rx0, s.rx1, s.ry0, s.ry1)
                : true;
}

// 0.5 (a dx^2 + c dy^2) + b dx dy with the roundings of gsplat's compiled
// expression, fixed with intrinsics: left to the compiler, the contraction
// into FMAs changes with unrolling over pixels, and a 1-ulp change can flip a
// pixel's alpha >= 1/255 or T <= 1e-4 decision (and the backward must make
// the forward's decisions).
__device__ __forceinline__ float sigma_of(const float4 &A, const float4 &B, float dx,
                                          float dy) {
    const float q = __fmaf_rn(dx, __fmul_rn(A.w, dx), __fmul_rn(dy, __fmul_rn(B.y, dy)));
    return __fmaf_rn(dy, __fmul_rn(B.x, dx), __fmul_rn(0.5f, q));
}

template <bool CULL, int PIX>
__global__ void __launch_bounds__(256 / PIX)
    raster_fwd_kernel(int C, int n_isects, const float *__restrict__ payload, int ld,
                      const float *__restrict__ y0s, const float *__restrict__ bgs,
                      const bool *__restrict__ masks, int W, int H, int tile_w,
                      int tile_h, const int32_t *__restrict__ offsets,
                      const int32_t *__restrict__ flatten_ids,
                      float *__restrict__ out_rgb, float *__restrict__ out_T,
                      int32_t *__restrict__ out_last) {
    constexpr int WARPS = Warp<PIX>::WARPS;
    __shared__ Slots<WARPS> sl;
    const Warp<PIX> s(C, n_isects, y0s, masks, tile_w, tile_h, offsets);
    const int w = s.w;

    float T[PIX], r[PIX], g[PIX], b[PIX], py[PIX];
    int last[PIX];
    bool done[PIX];
#pragma unroll
    for (int p = 0; p < PIX; ++p) {
        T[p] = 1.f;
        r[p] = g[p] = b[p] = 0.f;
        last[p] = -1;
        py[p] = s.row(p) + 0.5f + s.y0;
        done[p] = !s.active || s.row(p) >= H || s.x0 + (s.lane & 7) >= W;
    }
    auto all_done = [&]() {
        bool d = true;
#pragma unroll
        for (int p = 0; p < PIX; ++p)
            d = d && done[p];
        return d;
    };
    for (int base = s.start; base < s.end; base += 32) {
        if (__all_sync(FULL, all_done()))
            break;
        const int idx = base + s.lane;
        const bool rel =
            idx < s.end && load_entry<CULL>(s, idx, flatten_ids, payload, ld, sl);
        unsigned m = __ballot_sync(FULL, rel);
        __syncwarp();
        while (m) {
            const bool lane_done = all_done();
            if (__all_sync(FULL, lane_done))
                break;
            const int t = __ffs(m) - 1;
            m &= m - 1;
            if (lane_done)
                continue;
            const float4 A = sl.a[w][t], B = sl.b[w][t];
            const float dx = A.x - s.px;
#pragma unroll
            for (int p = 0; p < PIX; ++p) {
                if (done[p])
                    continue;
                const float sigma = sigma_of(A, B, dx, A.y - py[p]);
                const float alpha = fminf(0.999f, A.z * __expf(-sigma));
                if (sigma < 0.f || alpha < 1.f / 255.f)
                    continue;
                const float next_T = T[p] * (1.f - alpha);
                if (next_T <= 1e-4f) { // exclusive, as gsplat
                    done[p] = true;
                    continue;
                }
                const float vis = alpha * T[p];
                r[p] += B.z * vis;
                g[p] += B.w * vis;
                b[p] += sl.c[w][t] * vis;
                last[p] = base + t;
                T[p] = next_T;
            }
        }
        __syncwarp();
    }
    const int j = s.x0 + (s.lane & 7);
#pragma unroll
    for (int p = 0; p < PIX; ++p) {
        const int i = s.row(p);
        if (i >= H || j >= W)
            continue;
        const int64_t pix = ((int64_t)s.cam * H + i) * W + j;
        if (!s.active) { // not this GPU's rows: zeros, as gsplat
            r[p] = g[p] = b[p] = 0.f;
        } else if (bgs != nullptr) {
            r[p] += T[p] * bgs[3 * s.cam];
            g[p] += T[p] * bgs[3 * s.cam + 1];
            b[p] += T[p] * bgs[3 * s.cam + 2];
        }
        out_rgb[3 * pix] = r[p];
        out_rgb[3 * pix + 1] = g[p];
        out_rgb[3 * pix + 2] = b[p];
        out_T[pix] = T[p];
        out_last[pix] = last[p];
    }
}

// a + partner's a for lanes with the bit clear, b + partner's b for the others
__device__ __forceinline__ float exchange(float lo, float hi, bool upper, int bit) {
    const float send = upper ? lo : hi;
    const float keep = upper ? hi : lo;
    return keep + __shfl_xor_sync(FULL, send, bit);
}

// Component (0-8) lane l holds after pair_reduce_add, 15 for none, at bits
// 4 (l % 16) .. +3: bit 4 of l picks the Gaussian, bits 3..0 split the 9
// components 5/4, then 3/2, 2/1, 1/1.
constexpr uint64_t LANE_COMPONENT = 0xfff8f765ff43f210ull;

// Sums a (Gaussian ga) and b (Gaussian gb) over the warp and adds the totals
// to out[g * ld + component]; g < 0 skips.
__device__ __forceinline__ void pair_reduce_add(const float (&a)[NP],
                                                const float (&b)[NP], int ga, int gb,
                                                int lane, int ld, float *__restrict__ out) {
    float s1[9], s2[5], s3[3], s4[2];
#pragma unroll
    for (int q = 0; q < 9; ++q)
        s1[q] = exchange(a[q], b[q], lane & 16, 16);
#pragma unroll
    for (int q = 0; q < 5; ++q)
        s2[q] = exchange(s1[q], q + 5 < 9 ? s1[q + 5] : 0.f, lane & 8, 8);
#pragma unroll
    for (int q = 0; q < 3; ++q)
        s3[q] = exchange(s2[q], q + 3 < 5 ? s2[q + 3] : 0.f, lane & 4, 4);
#pragma unroll
    for (int q = 0; q < 2; ++q)
        s4[q] = exchange(s3[q], q + 2 < 3 ? s3[q + 2] : 0.f, lane & 2, 2);
    const float total = exchange(s4[0], s4[1], lane & 1, 1);
    const int g = (lane & 16) ? gb : ga;
    const int comp = (LANE_COMPONENT >> (4 * (lane & 15))) & 15;
    if (comp < NP && g >= 0)
        atomicAdd(out + (int64_t)g * ld + comp, total);
}

template <bool CULL, bool BG, int PIX>
__global__ void __launch_bounds__(256 / PIX)
    raster_bwd_kernel(int C, int n_isects, const float *__restrict__ payload, int ld,
                      const float *__restrict__ y0s, const float *__restrict__ bgs,
                      const bool *__restrict__ masks, int W, int H, int tile_w,
                      int tile_h, const int32_t *__restrict__ offsets,
                      const int32_t *__restrict__ flatten_ids,
                      const float *__restrict__ in_T,
                      const int32_t *__restrict__ in_last,
                      const float *__restrict__ v_rgb,
                      float *__restrict__ v_payload) {
    constexpr int WARPS = Warp<PIX>::WARPS;
    __shared__ Slots<WARPS> sl;
    const Warp<PIX> s(C, n_isects, y0s, masks, tile_w, tile_h, offsets);
    if (!s.active)
        return;
    const int w = s.w;

    // per pixel: final transmittance, last contributor, d loss / d colour,
    // and the back-to-front state (transmittance, colour behind)
    float T_final[PIX], T[PIX], py[PIX], vr[PIX], vg[PIX], vb[PIX], bg_dot[PIX];
    float buf_r[PIX], buf_g[PIX], buf_b[PIX];
    int bin_final[PIX];
    int warp_last = -1;
    const int j = s.x0 + (s.lane & 7);
#pragma unroll
    for (int p = 0; p < PIX; ++p) {
        const int i = s.row(p);
        const bool inside = i < H && j < W;
        const int64_t pix = inside ? ((int64_t)s.cam * H + i) * W + j : 0;
        T_final[p] = inside ? in_T[pix] : 1.f;
        bin_final[p] = inside ? in_last[pix] : -1;
        vr[p] = inside ? v_rgb[3 * pix] : 0.f;
        vg[p] = inside ? v_rgb[3 * pix + 1] : 0.f;
        vb[p] = inside ? v_rgb[3 * pix + 2] : 0.f;
        bg_dot[p] = BG ? bgs[3 * s.cam] * vr[p] + bgs[3 * s.cam + 1] * vg[p] +
                             bgs[3 * s.cam + 2] * vb[p]
                       : 0.f;
        py[p] = i + 0.5f + s.y0;
        T[p] = T_final[p];
        buf_r[p] = buf_g[p] = buf_b[p] = 0.f;
        warp_last = max(warp_last, bin_final[p]);
    }
    warp_last = __reduce_max_sync(FULL, warp_last);

    float pend[NP];
    int pend_g = -1;
    bool has_pend = false;
    // back to front from the warp's last contributor
    for (int top = min(warp_last, s.end - 1); top >= s.start; top -= 32) {
        const int idx = top - s.lane;
        const bool rel =
            idx >= s.start && load_entry<CULL>(s, idx, flatten_ids, payload, ld, sl);
        unsigned m = __ballot_sync(FULL, rel);
        __syncwarp();
        while (m) {
            const int t = __ffs(m) - 1;
            m &= m - 1;
            const float4 A = sl.a[w][t], B = sl.b[w][t];
            const float dx = A.x - s.px;
            float dy[PIX], vis[PIX], alpha[PIX];
            bool valid[PIX], any = false;
#pragma unroll
            for (int p = 0; p < PIX; ++p) {
                dy[p] = A.y - py[p];
                const float sigma = sigma_of(A, B, dx, dy[p]);
                vis[p] = __expf(-sigma);
                alpha[p] = fminf(0.999f, A.z * vis[p]);
                valid[p] = top - t <= bin_final[p] && sigma >= 0.f &&
                           alpha[p] >= 1.f / 255.f;
                any = any || valid[p];
            }
            if (!__any_sync(FULL, any))
                continue;
            float v[NP];
#pragma unroll
            for (int q = 0; q < NP; ++q)
                v[q] = 0.f;
            const float cb = sl.c[w][t];
#pragma unroll
            for (int p = 0; p < PIX; ++p) {
                if (!valid[p])
                    continue;
                const float ra = 1.f / (1.f - alpha[p]);
                T[p] *= ra;
                const float fac = alpha[p] * T[p];
                v[5] += fac * vr[p];
                v[6] += fac * vg[p];
                v[7] += fac * vb[p];
                float v_alpha = (B.z * T[p] - buf_r[p] * ra) * vr[p] +
                                (B.w * T[p] - buf_g[p] * ra) * vg[p] +
                                (cb * T[p] - buf_b[p] * ra) * vb[p];
                if (BG)
                    v_alpha += -T_final[p] * ra * bg_dot[p];
                if (A.z * vis[p] <= 0.999f) {
                    const float v_sigma = -A.z * vis[p] * v_alpha;
                    v[0] += v_sigma * (A.w * dx + B.x * dy[p]);
                    v[1] += v_sigma * (B.x * dx + B.y * dy[p]);
                    v[2] += 0.5f * v_sigma * dx * dx;
                    v[3] += v_sigma * dx * dy[p];
                    v[4] += 0.5f * v_sigma * dy[p] * dy[p];
                    v[8] += vis[p] * v_alpha;
                }
                buf_r[p] += B.z * fac;
                buf_g[p] += B.w * fac;
                buf_b[p] += cb * fac;
            }
            const int g = sl.g[w][t];
            if (has_pend) {
                pair_reduce_add(pend, v, pend_g, g, s.lane, ld, v_payload);
                has_pend = false;
            } else {
#pragma unroll
                for (int q = 0; q < NP; ++q)
                    pend[q] = v[q];
                pend_g = g;
                has_pend = true;
            }
        }
        __syncwarp();
    }
    if (has_pend) {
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

Dims check_inputs(const torch::Tensor &payload, const torch::Tensor &y0s,
                  const c10::optional<torch::Tensor> &bgs,
                  const c10::optional<torch::Tensor> &masks,
                  const torch::Tensor &offsets, const torch::Tensor &flatten_ids,
                  int64_t pix) {
    CHECK_INPUT(payload);
    CHECK_INPUT(y0s);
    CHECK_INPUT(offsets);
    CHECK_INPUT(flatten_ids);
    TORCH_CHECK(payload.dim() == 2 && payload.size(1) >= NP, "payload must be [P, >= 9]");
    TORCH_CHECK(offsets.dim() == 3, "offsets must be [C, tile_h, tile_w]");
    TORCH_CHECK(pix == 1 || pix == 2, "pixels per thread must be 1 or 2");
    if (bgs.has_value())
        CHECK_INPUT(bgs.value());
    if (masks.has_value())
        CHECK_INPUT(masks.value());
    return {(int)offsets.size(0), (int)offsets.size(1), (int)offsets.size(2),
            (int)flatten_ids.size(0)};
}

} // namespace

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor>
warp_raster_fwd(const torch::Tensor &payload, const torch::Tensor &y0s,
                const c10::optional<torch::Tensor> &bgs,
                const c10::optional<torch::Tensor> &masks, int64_t W, int64_t H,
                const torch::Tensor &offsets, const torch::Tensor &flatten_ids,
                bool cull, int64_t pix) {
    const Dims d = check_inputs(payload, y0s, bgs, masks, offsets, flatten_ids, pix);
    TORCH_CHECK(d.tile_h * TILE >= H && d.tile_w * TILE >= W, "tiles must cover the image");
    const at::cuda::OptionalCUDAGuard guard(device_of(payload));
    auto opts = payload.options();
    auto rgb = torch::empty({d.C, H, W, 3}, opts);
    auto T = torch::empty({d.C, H, W}, opts);
    auto last = torch::empty({d.C, H, W}, opts.dtype(torch::kInt32));
    if (d.C == 0)
        return {rgb, T, last};
    dim3 grid(d.C, d.tile_h, d.tile_w);
    auto kernel = pix == 2 ? (cull ? raster_fwd_kernel<true, 2> : raster_fwd_kernel<false, 2>)
                           : (cull ? raster_fwd_kernel<true, 1> : raster_fwd_kernel<false, 1>);
    kernel<<<grid, 256 / pix, 0, at::cuda::getCurrentCUDAStream()>>>(
        d.C, d.n_isects, payload.data_ptr<float>(), (int)payload.size(1),
        y0s.data_ptr<float>(),
        bgs.has_value() ? bgs.value().data_ptr<float>() : nullptr,
        masks.has_value() ? masks.value().data_ptr<bool>() : nullptr, W, H, d.tile_w,
        d.tile_h, offsets.data_ptr<int32_t>(), flatten_ids.data_ptr<int32_t>(),
        rgb.data_ptr<float>(), T.data_ptr<float>(), last.data_ptr<int32_t>());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {rgb, T, last};
}

torch::Tensor warp_raster_bwd(const torch::Tensor &payload, const torch::Tensor &y0s,
                              const c10::optional<torch::Tensor> &bgs,
                              const c10::optional<torch::Tensor> &masks, int64_t W,
                              int64_t H, const torch::Tensor &offsets,
                              const torch::Tensor &flatten_ids, const torch::Tensor &T,
                              const torch::Tensor &last, const torch::Tensor &v_rgb,
                              bool cull, int64_t pix) {
    const Dims d = check_inputs(payload, y0s, bgs, masks, offsets, flatten_ids, pix);
    CHECK_INPUT(T);
    CHECK_INPUT(last);
    CHECK_INPUT(v_rgb);
    const at::cuda::OptionalCUDAGuard guard(device_of(payload));
    auto v_payload = torch::zeros_like(payload);
    if (d.C == 0 || d.n_isects == 0)
        return v_payload;
    dim3 grid(d.C, d.tile_h, d.tile_w);
    const bool bg = bgs.has_value();
#define BWD_KERNEL(P)                                                          \
    (cull ? (bg ? raster_bwd_kernel<true, true, P> : raster_bwd_kernel<true, false, P>)  \
          : (bg ? raster_bwd_kernel<false, true, P> : raster_bwd_kernel<false, false, P>))
    auto kernel = pix == 2 ? BWD_KERNEL(2) : BWD_KERNEL(1);
#undef BWD_KERNEL
    kernel<<<grid, 256 / pix, 0, at::cuda::getCurrentCUDAStream()>>>(
        d.C, d.n_isects, payload.data_ptr<float>(), (int)payload.size(1),
        y0s.data_ptr<float>(),
        bg ? bgs.value().data_ptr<float>() : nullptr,
        masks.has_value() ? masks.value().data_ptr<bool>() : nullptr, W, H, d.tile_w,
        d.tile_h, offsets.data_ptr<int32_t>(), flatten_ids.data_ptr<int32_t>(),
        T.data_ptr<float>(), last.data_ptr<int32_t>(), v_rgb.data_ptr<float>(),
        v_payload.data_ptr<float>());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return v_payload;
}
