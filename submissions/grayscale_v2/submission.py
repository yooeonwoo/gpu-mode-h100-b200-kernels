#!POPCORN leaderboard grayscale_v2
#!POPCORN gpu B200
import torch
from task import input_t, output_t

_EXT = None
_GRAY_FN = None

_CUDA_SRC = r"""
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace {

constexpr int THREADS = 256;       // 8 warps/CTA
constexpr int TILE_PIXELS = 2048;  // 1 step/CTA (131,072 exact CTAs -> ZERO loop, ZERO 2nd syncwarp!)

struct alignas(32) u32x8 {
    uint32_t v[8];
};

__device__ __forceinline__ u32x8 load_256b_nc(const void* __restrict__ ptr) {
    u32x8 out;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
    asm(
        "ld.global.nc.v8.b32 {%0, %1, %2, %3, %4, %5, %6, %7}, [%8];"
        : "=r"(out.v[0]), "=r"(out.v[1]), "=r"(out.v[2]), "=r"(out.v[3]),
          "=r"(out.v[4]), "=r"(out.v[5]), "=r"(out.v[6]), "=r"(out.v[7])
        : "l"(ptr)
    );
#else
    const uint4* p4 = reinterpret_cast<const uint4*>(ptr);
    uint4 a = __ldg(p4);
    uint4 b = __ldg(p4 + 1);
    out.v[0] = a.x; out.v[1] = a.y; out.v[2] = a.z; out.v[3] = a.w;
    out.v[4] = b.x; out.v[5] = b.y; out.v[6] = b.z; out.v[7] = b.w;
#endif
    return out;
}

__device__ __forceinline__ void store_256b_wb(void* __restrict__ ptr, const u32x8& val) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
    asm volatile(
        "st.global.v8.b32 [%0], {%1, %2, %3, %4, %5, %6, %7, %8};"
        :: "l"(ptr),
           "r"(val.v[0]), "r"(val.v[1]), "r"(val.v[2]), "r"(val.v[3]),
           "r"(val.v[4]), "r"(val.v[5]), "r"(val.v[6]), "r"(val.v[7])
    );
#else
    uint4* p4 = reinterpret_cast<uint4*>(ptr);
    p4[0] = make_uint4(val.v[0], val.v[1], val.v[2], val.v[3]);
    p4[1] = make_uint4(val.v[4], val.v[5], val.v[6], val.v[7]);
#endif
}

__device__ __forceinline__ uint32_t swz(uint32_t i) {
    return i ^ ((i >> 3) & 1u);
}

// V26-V8-COALESCED-NC-1STEP: 1-step 100%-coalesced 256-bit ld.global.nc.v8.b32 + st.global.v8.b32,
// 0-bank-conflict XOR-swizzled warp-SMEM, 0-spill 4-CTA/SM, ZERO CTA barriers, ZERO loops!
__global__ __launch_bounds__(THREADS, 4)
void rgb_to_gray_b200_v26_v8nc1_kernel(
    const float* __restrict__ rgb,
    float* __restrict__ out,
    const uint64_t total_pixels
) {
    __shared__ float4 s_rgb4[8][192];

    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint64_t cta_px = static_cast<uint64_t>(blockIdx.x) * TILE_PIXELS;

    constexpr float WR = 0.2989f;
    constexpr float WG = 0.5870f;
    constexpr float WB = 0.1140f;

    if (__builtin_expect(cta_px + TILE_PIXELS <= total_pixels, 1)) {
        const u32x8* __restrict__ in8 = reinterpret_cast<const u32x8*>(rgb);
        u32x8* __restrict__ out8 = reinterpret_cast<u32x8*>(out);
        float4* __restrict__ w_smem = s_rgb4[warp];

        const uint64_t warp_out8 = (cta_px >> 3) + static_cast<uint64_t>(warp * 32u);
        const u32x8* __restrict__ w_in8 = in8 + warp_out8 * 3ULL;

        const u32x8 q0 = load_256b_nc(w_in8 + 0u + lane);
        const u32x8 q1 = load_256b_nc(w_in8 + 32u + lane);
        const u32x8 q2 = load_256b_nc(w_in8 + 64u + lane);

        w_smem[swz((lane << 1) + 0u)] = make_float4(__uint_as_float(q0.v[0]), __uint_as_float(q0.v[1]),
                                                    __uint_as_float(q0.v[2]), __uint_as_float(q0.v[3]));
        w_smem[swz((lane << 1) + 1u)] = make_float4(__uint_as_float(q0.v[4]), __uint_as_float(q0.v[5]),
                                                    __uint_as_float(q0.v[6]), __uint_as_float(q0.v[7]));
        w_smem[swz(64u + (lane << 1) + 0u)] = make_float4(__uint_as_float(q1.v[0]), __uint_as_float(q1.v[1]),
                                                          __uint_as_float(q1.v[2]), __uint_as_float(q1.v[3]));
        w_smem[swz(64u + (lane << 1) + 1u)] = make_float4(__uint_as_float(q1.v[4]), __uint_as_float(q1.v[5]),
                                                          __uint_as_float(q1.v[6]), __uint_as_float(q1.v[7]));
        w_smem[swz(128u + (lane << 1) + 0u)] = make_float4(__uint_as_float(q2.v[0]), __uint_as_float(q2.v[1]),
                                                           __uint_as_float(q2.v[2]), __uint_as_float(q2.v[3]));
        w_smem[swz(128u + (lane << 1) + 1u)] = make_float4(__uint_as_float(q2.v[4]), __uint_as_float(q2.v[5]),
                                                           __uint_as_float(q2.v[6]), __uint_as_float(q2.v[7]));

        __syncwarp();

        const uint32_t base4 = lane * 6u;
        const float4 a0 = w_smem[swz(base4 + 0u)];
        const float4 a1 = w_smem[swz(base4 + 1u)];
        const float4 a2 = w_smem[swz(base4 + 2u)];
        const float4 a3 = w_smem[swz(base4 + 3u)];
        const float4 a4 = w_smem[swz(base4 + 4u)];
        const float4 a5 = w_smem[swz(base4 + 5u)];

        u32x8 y;
        y.v[0] = __float_as_uint(fmaf(WR, a0.x, fmaf(WG, a0.y, WB * a0.z)));
        y.v[1] = __float_as_uint(fmaf(WR, a0.w, fmaf(WG, a1.x, WB * a1.y)));
        y.v[2] = __float_as_uint(fmaf(WR, a1.z, fmaf(WG, a1.w, WB * a2.x)));
        y.v[3] = __float_as_uint(fmaf(WR, a2.y, fmaf(WG, a2.z, WB * a2.w)));
        y.v[4] = __float_as_uint(fmaf(WR, a3.x, fmaf(WG, a3.y, WB * a3.z)));
        y.v[5] = __float_as_uint(fmaf(WR, a3.w, fmaf(WG, a4.x, WB * a4.y)));
        y.v[6] = __float_as_uint(fmaf(WR, a4.z, fmaf(WG, a4.w, WB * a5.x)));
        y.v[7] = __float_as_uint(fmaf(WR, a5.y, fmaf(WG, a5.z, WB * a5.w)));

        store_256b_wb(out8 + warp_out8 + lane, y);
    } else {
        for (uint64_t p = cta_px + tid; p < total_pixels && p < cta_px + TILE_PIXELS; p += THREADS) {
            const uint64_t off = p * 3ULL;
            out[p] = fmaf(WR, __ldg(rgb + off), fmaf(WG, __ldg(rgb + off + 1ULL), WB * __ldg(rgb + off + 2ULL)));
        }
    }
}

void grayscale_cuda(torch::Tensor rgb, torch::Tensor out) {
    const uint64_t pixels = static_cast<uint64_t>(out.numel());
    if (pixels == 0) return;
    const uint64_t grid_u64 = (pixels + TILE_PIXELS - 1ULL) / TILE_PIXELS;
    rgb_to_gray_b200_v26_v8nc1_kernel<<<static_cast<int>(grid_u64), THREADS>>>(
        rgb.data_ptr<float>(),
        out.data_ptr<float>(),
        pixels
    );
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("grayscale_cuda", &grayscale_cuda, "B200 V26 1-step ld.global.nc.v8.b32 + XOR-swizzle warp-SMEM grayscale");
}
"""


def _init_ext():
    global _EXT, _GRAY_FN
    if _GRAY_FN is None:
        from torch.utils.cpp_extension import load_inline
        _EXT = load_inline(
            name="gray_b200_ext_v26_v8nc1",
            cpp_sources="",
            cuda_sources=_CUDA_SRC,
            extra_cuda_cflags=["-O3"],
            with_cuda=True,
        )
        _GRAY_FN = _EXT.grayscale_cuda
    return _GRAY_FN


if torch.cuda.is_available():
    _init_ext()


def custom_kernel(data: input_t) -> output_t:
    x, out = data
    if x.is_cuda:
        _GRAY_FN(x, out)
        return out
    torch.mul(x[..., 0], 0.2989, out=out)
    return out.add_(x[..., 1], alpha=0.5870).add_(x[..., 2], alpha=0.1140)
