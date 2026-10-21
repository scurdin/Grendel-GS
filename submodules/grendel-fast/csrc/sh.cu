// View-dependent colour for packed (camera, Gaussian) pairs, reading the DC
// and rest SH coefficients in place (no per-step concatenation of all
// Gaussians' features). Same basis and constants as 3DGS's
// computeColorFromSH; the +0.5 offset is applied, the clamp is left to the
// caller. The backward scatters into per-Gaussian gradients with atomics
// and includes the view-direction term into the means.

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/extension.h>

#define CHECK_INPUT(x)                                                         \
    TORCH_CHECK(x.is_cuda() && x.is_contiguous(), #x " must be contiguous CUDA")

namespace {

constexpr int N_THREADS = 256;
constexpr int N_REST = 15;

__device__ const float SH_C0 = 0.28209479177387814f;
__device__ const float SH_C1 = 0.4886025119029199f;
__device__ const float SH_C2[] = {1.0925484305920792f, -1.0925484305920792f,
                                  0.31539156525252005f, -1.0925484305920792f,
                                  0.5462742152960396f};
__device__ const float SH_C3[] = {-0.5900435899266435f, 2.890611442640554f,
                                  -0.4570457994644658f, 0.3731763325901154f,
                                  -0.4570457994644658f, 1.445305721320277f,
                                  -0.5900435899266435f};

// basis values for coefficients 0..15 at unit direction (x, y, z)
__device__ inline void sh_basis(int deg, float x, float y, float z, float *B) {
    B[0] = SH_C0;
    if (deg < 1)
        return;
    B[1] = -SH_C1 * y;
    B[2] = SH_C1 * z;
    B[3] = -SH_C1 * x;
    if (deg < 2)
        return;
    float xx = x * x, yy = y * y, zz = z * z, xy = x * y, yz = y * z, xz = x * z;
    B[4] = SH_C2[0] * xy;
    B[5] = SH_C2[1] * yz;
    B[6] = SH_C2[2] * (2.f * zz - xx - yy);
    B[7] = SH_C2[3] * xz;
    B[8] = SH_C2[4] * (xx - yy);
    if (deg < 3)
        return;
    B[9] = SH_C3[0] * y * (3.f * xx - yy);
    B[10] = SH_C3[1] * xy * z;
    B[11] = SH_C3[2] * y * (4.f * zz - xx - yy);
    B[12] = SH_C3[3] * z * (2.f * zz - 3.f * xx - 3.f * yy);
    B[13] = SH_C3[4] * x * (4.f * zz - xx - yy);
    B[14] = SH_C3[5] * z * (xx - yy);
    B[15] = SH_C3[6] * x * (xx - 3.f * yy);
}

__device__ inline const float *coeff(const float *dc, const float *rest,
                                     int64_t g, int k) {
    return k == 0 ? dc + 3 * g : rest + (g * N_REST + k - 1) * 3;
}

__global__ void sh_fwd_kernel(int64_t P, int deg,
                              const int64_t *__restrict__ gids,
                              const int64_t *__restrict__ cids,
                              const float *__restrict__ means,
                              const float *__restrict__ campos,
                              const float *__restrict__ dc,
                              const float *__restrict__ rest,
                              float *__restrict__ colors) {
    int64_t p = blockIdx.x * (int64_t)blockDim.x + threadIdx.x;
    if (p >= P)
        return;
    int64_t g = gids[p], c = cids[p];
    float dx = means[3 * g] - campos[3 * c];
    float dy = means[3 * g + 1] - campos[3 * c + 1];
    float dz = means[3 * g + 2] - campos[3 * c + 2];
    float inv = rsqrtf(dx * dx + dy * dy + dz * dz);
    float B[16];
    sh_basis(deg, dx * inv, dy * inv, dz * inv, B);
    int K = (deg + 1) * (deg + 1);
    float r = 0.f, gr = 0.f, b = 0.f;
    for (int k = 0; k < K; ++k) {
        const float *s = coeff(dc, rest, g, k);
        r += B[k] * s[0];
        gr += B[k] * s[1];
        b += B[k] * s[2];
    }
    colors[3 * p] = r + 0.5f;
    colors[3 * p + 1] = gr + 0.5f;
    colors[3 * p + 2] = b + 0.5f;
}

// 16 lanes per pair, lane k for coefficient k: the 48 gradient atomics of a
// pair go to 192 contiguous bytes in 3 instructions (a thread per pair, as
// before, hit a separate sector with each of its 48). The view-direction term
// needs every coefficient's dot product with v_colors, gathered by shuffles.
__global__ void sh_bwd_kernel(int64_t P, int deg,
                              const int64_t *__restrict__ gids,
                              const int64_t *__restrict__ cids,
                              const float *__restrict__ means,
                              const float *__restrict__ campos,
                              const float *__restrict__ dc,
                              const float *__restrict__ rest,
                              const float *__restrict__ v_colors,
                              float *__restrict__ v_dc, float *__restrict__ v_rest,
                              float *__restrict__ v_means) {
    const int64_t p = (blockIdx.x * (int64_t)blockDim.x + threadIdx.x) >> 4;
    const int k = threadIdx.x & 15;
    const unsigned group = 0xffffu << (threadIdx.x & 16);
    if (p >= P)
        return;
    const float vr = v_colors[3 * p], vg = v_colors[3 * p + 1], vb = v_colors[3 * p + 2];
    if (vr == 0.f && vg == 0.f && vb == 0.f) // the same for all 16 lanes
        return;
    const int64_t g = gids[p], c = cids[p];
    const float ox = means[3 * g] - campos[3 * c];
    const float oy = means[3 * g + 1] - campos[3 * c + 1];
    const float oz = means[3 * g + 2] - campos[3 * c + 2];
    const float inv = rsqrtf(ox * ox + oy * oy + oz * oz);
    const float x = ox * inv, y = oy * inv, z = oz * inv;
    float B[16];
    sh_basis(deg, x, y, z, B);
    const int K = (deg + 1) * (deg + 1);
    float s = 0.f;
    if (k < K) {
        float Bk = B[0];
#pragma unroll
        for (int q = 1; q < 16; ++q)
            if (q == k)
                Bk = B[q];
        float *t = k == 0 ? v_dc + 3 * g : v_rest + (g * N_REST + k - 1) * 3;
        atomicAdd(t, Bk * vr);
        atomicAdd(t + 1, Bk * vg);
        atomicAdd(t + 2, Bk * vb);
        const float *cf = coeff(dc, rest, g, k);
        s = cf[0] * vr + cf[1] * vg + cf[2] * vb;
    }
    if (deg < 1)
        return;
    // d colour / d dir, contracted with v_colors: S[q] = dot(coefficient q, v)
    float S[16];
#pragma unroll
    for (int q = 1; q < 16; ++q)
        S[q] = __shfl_sync(group, s, q, 16);
    if (k != 0)
        return;
    float gx = -SH_C1 * S[3], gy = -SH_C1 * S[1], gz = SH_C1 * S[2];
    if (deg > 1) {
        gx += SH_C2[0] * y * S[4] + SH_C2[2] * 2.f * -x * S[6] + SH_C2[3] * z * S[7] +
              SH_C2[4] * 2.f * x * S[8];
        gy += SH_C2[0] * x * S[4] + SH_C2[1] * z * S[5] + SH_C2[2] * 2.f * -y * S[6] +
              SH_C2[4] * 2.f * -y * S[8];
        gz += SH_C2[1] * y * S[5] + SH_C2[2] * 2.f * 2.f * z * S[6] + SH_C2[3] * x * S[7];
        if (deg > 2) {
            const float xx = x * x, yy = y * y, zz = z * z;
            const float xy = x * y, yz = y * z, xz = x * z;
            gx += SH_C3[0] * S[9] * 3.f * 2.f * xy + SH_C3[1] * S[10] * yz +
                  SH_C3[2] * S[11] * -2.f * xy + SH_C3[3] * S[12] * -3.f * 2.f * xz +
                  SH_C3[4] * S[13] * (-3.f * xx + 4.f * zz - yy) +
                  SH_C3[5] * S[14] * 2.f * xz + SH_C3[6] * S[15] * 3.f * (xx - yy);
            gy += SH_C3[0] * S[9] * 3.f * (xx - yy) + SH_C3[1] * S[10] * xz +
                  SH_C3[2] * S[11] * (-3.f * yy + 4.f * zz - xx) +
                  SH_C3[3] * S[12] * -3.f * 2.f * yz + SH_C3[4] * S[13] * -2.f * xy +
                  SH_C3[5] * S[14] * -2.f * yz + SH_C3[6] * S[15] * -3.f * 2.f * xy;
            gz += SH_C3[1] * S[10] * xy + SH_C3[2] * S[11] * 4.f * 2.f * yz +
                  SH_C3[3] * S[12] * 3.f * (2.f * zz - xx - yy) +
                  SH_C3[4] * S[13] * 4.f * 2.f * xz + SH_C3[5] * S[14] * (xx - yy);
        }
    }
    // through the normalisation dir = o / |o|
    const float sq = ox * ox + oy * oy + oz * oz;
    const float inv32 = inv * inv * inv;
    const float od = ox * gx + oy * gy + oz * gz;
    atomicAdd(v_means + 3 * g, (sq * gx - ox * od) * inv32);
    atomicAdd(v_means + 3 * g + 1, (sq * gy - oy * od) * inv32);
    atomicAdd(v_means + 3 * g + 2, (sq * gz - oz * od) * inv32);
}

// Ablation (--fast_sh_bwd pair): a thread per pair, every atomic in its own
// sector.
__global__ void sh_bwd_pair_kernel(int64_t P, int deg,
                              const int64_t *__restrict__ gids,
                              const int64_t *__restrict__ cids,
                              const float *__restrict__ means,
                              const float *__restrict__ campos,
                              const float *__restrict__ dc,
                              const float *__restrict__ rest,
                              const float *__restrict__ v_colors,
                              float *__restrict__ v_dc, float *__restrict__ v_rest,
                              float *__restrict__ v_means) {
    int64_t p = blockIdx.x * (int64_t)blockDim.x + threadIdx.x;
    if (p >= P)
        return;
    float vr = v_colors[3 * p], vg = v_colors[3 * p + 1], vb = v_colors[3 * p + 2];
    if (vr == 0.f && vg == 0.f && vb == 0.f)
        return;
    int64_t g = gids[p], c = cids[p];
    float ox = means[3 * g] - campos[3 * c];
    float oy = means[3 * g + 1] - campos[3 * c + 1];
    float oz = means[3 * g + 2] - campos[3 * c + 2];
    float inv = rsqrtf(ox * ox + oy * oy + oz * oz);
    float x = ox * inv, y = oy * inv, z = oz * inv;
    float B[16];
    sh_basis(deg, x, y, z, B);
    int K = (deg + 1) * (deg + 1);
    for (int k = 0; k < K; ++k) {
        float *t = k == 0 ? v_dc + 3 * g : v_rest + (g * N_REST + k - 1) * 3;
        atomicAdd(t, B[k] * vr);
        atomicAdd(t + 1, B[k] * vg);
        atomicAdd(t + 2, B[k] * vb);
    }
    if (deg < 1)
        return;

    // d colour / d dir, contracted with v_colors: dot(dRGBd*, v) per axis
    auto dot = [&](int k) {
        const float *s = coeff(dc, rest, g, k);
        return s[0] * vr + s[1] * vg + s[2] * vb;
    };
    float s1 = dot(1), s2 = dot(2), s3 = dot(3);
    float gx = -SH_C1 * s3, gy = -SH_C1 * s1, gz = SH_C1 * s2;
    if (deg > 1) {
        float s4 = dot(4), s5 = dot(5), s6 = dot(6), s7 = dot(7), s8 = dot(8);
        gx += SH_C2[0] * y * s4 + SH_C2[2] * 2.f * -x * s6 + SH_C2[3] * z * s7 +
              SH_C2[4] * 2.f * x * s8;
        gy += SH_C2[0] * x * s4 + SH_C2[1] * z * s5 + SH_C2[2] * 2.f * -y * s6 +
              SH_C2[4] * 2.f * -y * s8;
        gz += SH_C2[1] * y * s5 + SH_C2[2] * 2.f * 2.f * z * s6 + SH_C2[3] * x * s7;
        if (deg > 2) {
            float xx = x * x, yy = y * y, zz = z * z;
            float xy = x * y, yz = y * z, xz = x * z;
            float s9 = dot(9), s10 = dot(10), s11 = dot(11), s12 = dot(12);
            float s13 = dot(13), s14 = dot(14), s15 = dot(15);
            gx += SH_C3[0] * s9 * 3.f * 2.f * xy + SH_C3[1] * s10 * yz +
                  SH_C3[2] * s11 * -2.f * xy + SH_C3[3] * s12 * -3.f * 2.f * xz +
                  SH_C3[4] * s13 * (-3.f * xx + 4.f * zz - yy) +
                  SH_C3[5] * s14 * 2.f * xz + SH_C3[6] * s15 * 3.f * (xx - yy);
            gy += SH_C3[0] * s9 * 3.f * (xx - yy) + SH_C3[1] * s10 * xz +
                  SH_C3[2] * s11 * (-3.f * yy + 4.f * zz - xx) +
                  SH_C3[3] * s12 * -3.f * 2.f * yz + SH_C3[4] * s13 * -2.f * xy +
                  SH_C3[5] * s14 * -2.f * yz + SH_C3[6] * s15 * -3.f * 2.f * xy;
            gz += SH_C3[1] * s10 * xy + SH_C3[2] * s11 * 4.f * 2.f * yz +
                  SH_C3[3] * s12 * 3.f * (2.f * zz - xx - yy) +
                  SH_C3[4] * s13 * 4.f * 2.f * xz + SH_C3[5] * s14 * (xx - yy);
        }
    }
    // through the normalisation dir = o / |o|
    float s = ox * ox + oy * oy + oz * oz;
    float inv32 = inv * inv * inv;
    float od = ox * gx + oy * gy + oz * gz;
    atomicAdd(v_means + 3 * g, (s * gx - ox * od) * inv32);
    atomicAdd(v_means + 3 * g + 1, (s * gy - oy * od) * inv32);
    atomicAdd(v_means + 3 * g + 2, (s * gz - oz * od) * inv32);
}

} // namespace

torch::Tensor sh_packed_fwd(int64_t deg, const torch::Tensor &gids,
                            const torch::Tensor &cids, const torch::Tensor &means,
                            const torch::Tensor &campos, const torch::Tensor &dc,
                            const torch::Tensor &rest) {
    CHECK_INPUT(gids);
    CHECK_INPUT(cids);
    CHECK_INPUT(means);
    CHECK_INPUT(campos);
    CHECK_INPUT(dc);
    CHECK_INPUT(rest);
    TORCH_CHECK(rest.size(1) == N_REST, "expected 15 rest coefficients");
    const at::cuda::OptionalCUDAGuard guard(device_of(means));
    int64_t P = gids.size(0);
    auto colors = torch::empty({P, 3}, means.options());
    if (P)
        sh_fwd_kernel<<<(P + N_THREADS - 1) / N_THREADS, N_THREADS, 0,
                        at::cuda::getCurrentCUDAStream()>>>(
            P, deg, gids.data_ptr<int64_t>(), cids.data_ptr<int64_t>(),
            means.data_ptr<float>(), campos.data_ptr<float>(),
            dc.data_ptr<float>(), rest.data_ptr<float>(),
            colors.data_ptr<float>());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return colors;
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor>
sh_packed_bwd(int64_t deg, const torch::Tensor &gids, const torch::Tensor &cids,
              const torch::Tensor &means, const torch::Tensor &campos,
              const torch::Tensor &dc, const torch::Tensor &rest,
              const torch::Tensor &v_colors, bool per_pair) {
    CHECK_INPUT(v_colors);
    const at::cuda::OptionalCUDAGuard guard(device_of(means));
    int64_t P = gids.size(0);
    auto v_dc = torch::zeros_like(dc);
    auto v_rest = torch::zeros_like(rest);
    auto v_means = torch::zeros_like(means);
    if (P && per_pair)
        sh_bwd_pair_kernel<<<(P + N_THREADS - 1) / N_THREADS, N_THREADS, 0,
                             at::cuda::getCurrentCUDAStream()>>>(
            P, deg, gids.data_ptr<int64_t>(), cids.data_ptr<int64_t>(),
            means.data_ptr<float>(), campos.data_ptr<float>(),
            dc.data_ptr<float>(), rest.data_ptr<float>(),
            v_colors.data_ptr<float>(), v_dc.data_ptr<float>(),
            v_rest.data_ptr<float>(), v_means.data_ptr<float>());
    else if (P)
        sh_bwd_kernel<<<(16 * P + N_THREADS - 1) / N_THREADS, N_THREADS, 0,
                        at::cuda::getCurrentCUDAStream()>>>(
            P, deg, gids.data_ptr<int64_t>(), cids.data_ptr<int64_t>(),
            means.data_ptr<float>(), campos.data_ptr<float>(),
            dc.data_ptr<float>(), rest.data_ptr<float>(),
            v_colors.data_ptr<float>(), v_dc.data_ptr<float>(),
            v_rest.data_ptr<float>(), v_means.data_ptr<float>());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {v_dc, v_rest, v_means};
}
