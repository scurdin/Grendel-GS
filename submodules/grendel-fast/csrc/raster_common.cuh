// Device helpers shared by the rasterizers of the fast backend (raster.cu,
// raster_yang.cu): the per-rect ellipse cull, a warp's pixel rect,
// the per-pixel sigma with pinned roundings, and the two-Gaussian
// reduce-scatter of gradients.

#pragma once

#include <cstdint>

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

// A warp's place in its tile and the tile's list range. The warp owns a
// WIDTH x (32 PIX / WIDTH) pixel rect; lane l has pixels
// (x0 + l % WIDTH, yb + l / WIDTH + (32 / WIDTH) p), p < PIX. The tile's
// 8 / PIX warps fill it TILE / WIDTH across, then down.
template <int PIX, int WIDTH = 8> struct Warp {
    static constexpr int WARPS = 8 / PIX;
    static constexpr int ROWS = 32 / WIDTH; // rows per pixel step
    static constexpr int ACROSS = TILE / WIDTH;
    static_assert(TILE % WIDTH == 0 && WARPS % ACROSS == 0, "rects must tile the tile");
    // unsigned: powers of two become masks and shifts, as signed % and / don't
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
        x0 = blockIdx.z * TILE + ((unsigned)w % ACROSS) * WIDTH;
        yb = blockIdx.y * TILE + ((unsigned)w / ACROSS) * ROWS * PIX;
        active = masks == nullptr || masks[tile];
        y0 = y0s[cam];
        px = col() + 0.5f;
        rx0 = x0 + 0.5f;
        rx1 = x0 + (WIDTH - 0.5f); // one float add, as x0 + 7.5f: 32 not 40 registers
        ry0 = yb + 0.5f + y0;
        ry1 = yb + ROWS * PIX - 0.5f + y0;
        start = offsets[tile];
        end = tile == C * tile_h * tile_w - 1 ? n_isects : offsets[tile + 1];
    }
    __device__ __forceinline__ int col() const { return x0 + (unsigned)lane % WIDTH; }
    __device__ __forceinline__ int row(int p) const {
        return yb + (unsigned)lane / WIDTH + ROWS * p;
    }
};

// 0.5 (a dx^2 + c dy^2) + b dx dy with the roundings of gsplat's compiled
// expression, fixed with intrinsics: left to the compiler, the contraction
// into FMAs changes with unrolling over pixels, and a 1-ulp change can flip a
// pixel's alpha >= 1/255 or T <= 1e-4 decision (and the backward must make
// the forward's decisions).
__device__ __forceinline__ float sigma_of(float a, float b, float c, float dx,
                                          float dy) {
    const float q = __fmaf_rn(dx, __fmul_rn(a, dx), __fmul_rn(dy, __fmul_rn(c, dy)));
    return __fmaf_rn(dy, __fmul_rn(b, dx), __fmul_rn(0.5f, q));
}
// with A = {x, y, opacity, conic a}, B = {conic b, conic c, r, g}
__device__ __forceinline__ float sigma_of(const float4 &A, const float4 &B, float dx,
                                          float dy) {
    return sigma_of(A.w, B.x, B.y, dx, dy);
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

} // namespace
