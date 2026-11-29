#!POPCORN leaderboard histogram_v2
#!POPCORN gpu H100
import torch
from task import input_t, output_t

_EXT = None
_HIST_FN = None

_CUDA_SRC = r"""
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace {

constexpr int THREADS = 1024;
constexpr int MAX_CTAS = 128;
constexpr int PACKED32_STRIDE = 32;  // 128B L2 cache-line stride per bin
constexpr int PACKED64_STRIDE = 16;  // 128B L2 cache-line stride per bin

unsigned int* g_packed32 = nullptr;
unsigned long long* g_packed64 = nullptr;

inline void ensure_workspace() {
    if (__builtin_expect(g_packed32 == nullptr, 0)) {
        cudaMalloc(&g_packed32, 256 * PACKED32_STRIDE * sizeof(unsigned int));
        cudaMemset(g_packed32, 0, 256 * PACKED32_STRIDE * sizeof(unsigned int));
        cudaMalloc(&g_packed64, 256 * PACKED64_STRIDE * sizeof(unsigned long long));
        cudaMemset(g_packed64, 0, 256 * PACKED64_STRIDE * sizeof(unsigned long long));
    }
}

__device__ __forceinline__ void accum_u32_r32(unsigned int* __restrict__ smem_lane, unsigned int w) {
    atomicAdd_block(smem_lane + ((w & 0xFFu) << 5), 1u);
    atomicAdd_block(smem_lane + (((w >> 8) & 0xFFu) << 5), 1u);
    atomicAdd_block(smem_lane + (((w >> 16) & 0xFFu) << 5), 1u);
    atomicAdd_block(smem_lane + ((w >> 24) << 5), 1u);
}

__device__ __forceinline__ void accum_u4_r32(unsigned int* __restrict__ smem_lane, uint4 v) {
    accum_u32_r32(smem_lane, v.x);
    accum_u32_r32(smem_lane, v.y);
    accum_u32_r32(smem_lane, v.z);
    accum_u32_r32(smem_lane, v.w);
}

// V36-EXACT128-DISTPREF: Dedicated zero-preamble, zero-branch, zero-loop exact 128-CTA kernel
// for any exact multiple of 2 MiB (128 CTAs x 1024 threads x 16B = 2,097,152B), K in [3..8]:
//   1) ZERO 64-bit tile math & ZERO branches before Cycle-0 __ldg(v0, v1, v2)!
//   2) Eliminates V33's block-0 256-prefetch straggler bottleneck by distributing 2 L2 prefetches/CTA
//      across all 128 SMs mid-loop (zero LSU queue interference with v0..v4)!
//   3) Pipelined v3 -> accum(v0) -> v4 -> accum(v1..v4) (reduces live prefetch registers!)
//   4) Tree-summed 8x rotated LDS.128 + compile-time 127u block-rotated 128B U32 epilogue!
template <int K>
__global__ __launch_bounds__(THREADS, 1)
void hist_h100_v36_exact128_kernel(
    const uint4* __restrict__ in4,
    int64_t* __restrict__ out,
    unsigned int* __restrict__ packed32
) {
    alignas(128) __shared__ unsigned int smem[256 * 32];

    const uint32_t idx = threadIdx.x;
    const uint32_t bid = blockIdx.x;
    const uint4* __restrict__ cta_in4 = in4 + (static_cast<uint64_t>(bid) * (K * THREADS)) + idx;

    // Cycle-0 pre-zero HBM3 prefetch (0 branches, 0 64-bit tile division!)
    const uint4 v0 = __ldg(cta_in4);
    const uint4 v1 = __ldg(cta_in4 + THREADS);
    const uint4 v2 = __ldg(cta_in4 + 2 * THREADS);

    uint4* smem4 = reinterpret_cast<uint4*>(smem);
    const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);
    smem4[idx] = zero4;
    smem4[idx + THREADS] = zero4;
    __syncthreads();

    unsigned int* const smem_lane = smem + (idx & 31u);

    if constexpr (K == 5) {
        const uint4 v3 = __ldg(cta_in4 + 3 * THREADS);
        accum_u4_r32(smem_lane, v0);
        const uint4 v4 = __ldg(cta_in4 + 4 * THREADS);
        accum_u4_r32(smem_lane, v1);

        // Distributed L2 prefetch: ONLY 2 cache lines per CTA across all 128 SMs (zero straggler SM!)
        if (idx < 2u) {
            asm volatile("prefetch.global.L2 [%0];" :: "l"(packed32 + (((bid << 1) | idx) << 5)));
        } else if (idx == 2u && bid < 16u) {
            asm volatile("prefetch.global.L2 [%0];" :: "l"(out + (bid << 4)));
        }

        accum_u4_r32(smem_lane, v2);
        accum_u4_r32(smem_lane, v3);
        accum_u4_r32(smem_lane, v4);
    } else {
        accum_u4_r32(smem_lane, v0);
        accum_u4_r32(smem_lane, v1);
        accum_u4_r32(smem_lane, v2);
        if (idx < 2u) {
            asm volatile("prefetch.global.L2 [%0];" :: "l"(packed32 + (((bid << 1) | idx) << 5)));
        } else if (idx == 2u && bid < 16u) {
            asm volatile("prefetch.global.L2 [%0];" :: "l"(out + (bid << 4)));
        }
        #pragma unroll
        for (int k = 3; k < K; ++k) {
            uint4 vk = __ldg(cta_in4 + k * THREADS);
            accum_u4_r32(smem_lane, vk);
        }
    }

    __syncthreads();

    if (idx >= 256u) {
        return;
    }

    // Block-rotated bin order spreads L2 partition traffic 8-way across all 128 CTAs!
    const unsigned int bin = (idx + ((bid & 7u) << 5)) & 255u;
    const uint4* row4 = smem4 + (bin << 3);

    unsigned int s0 = 0u;
    unsigned int s1 = 0u;
    #pragma unroll
    for (unsigned int k = 0; k < 8; k += 2) {
        const uint4 a = row4[(bin + k) & 7u];
        const uint4 b = row4[(bin + k + 1u) & 7u];
        s0 += (a.x + a.y) + (a.z + a.w);
        s1 += (b.x + b.y) + (b.z + b.w);
    }
    const unsigned int bin_sum = s0 + s1;

    unsigned int* slot = packed32 + (bin << 5);
    const unsigned int delta = (1u << 24) | bin_sum;
    const unsigned int prev = atomicAdd(slot, delta);
    if ((prev >> 24) == 127u) {
        const unsigned int total = (prev & 0xFFFFFFu) + bin_sum;
        out[bin] = static_cast<int64_t>(total);
        const unsigned int zero32 = 0u;
        asm volatile("st.global.cg.u32 [%0], %1;" :: "l"(slot), "r"(zero32) : "memory");
    }
}

// General fallback for all arbitrary sizes
template <int MODE>
__global__ __launch_bounds__(THREADS, 1)
void hist_h100_v36_general_kernel(
    const uint8_t* __restrict__ data,
    int64_t* __restrict__ out,
    unsigned int* __restrict__ packed32,
    unsigned long long* __restrict__ packed64,
    const uint64_t n,
    const uint64_t n4,
    const uint64_t tiles_per_cta,
    const uint64_t rem_tiles
) {
    alignas(128) __shared__ unsigned int smem[256 * 32];
    const uint32_t idx = threadIdx.x;
    const uint64_t b = static_cast<uint64_t>(blockIdx.x);
    const uint64_t tile_start = b * tiles_per_cta + (b < rem_tiles ? b : rem_tiles);
    const uint64_t tile_count = tiles_per_cta + (b < rem_tiles ? 1ULL : 0ULL);
    uint64_t start4 = tile_start << 5;
    uint64_t end4 = start4 + (tile_count << 5);
    if (start4 > n4) start4 = n4;
    if (end4 > n4) end4 = n4;

    const uint4* __restrict__ cta_in4 = reinterpret_cast<const uint4*>(data) + start4;
    const uint32_t len4 = static_cast<uint32_t>(end4 - start4);

    uint4* smem4 = reinterpret_cast<uint4*>(smem);
    const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);
    smem4[idx] = zero4;
    smem4[idx + THREADS] = zero4;
    __syncthreads();

    unsigned int* const smem_lane = smem + (idx & 31u);
    for (uint32_t cur = idx; cur < len4; cur += THREADS) {
        uint4 vn = __ldg(cta_in4 + cur);
        accum_u4_r32(smem_lane, vn);
    }

    if (__builtin_expect(((n & 15ULL) != 0ULL) && (blockIdx.x == 0), 0)) {
        uint64_t tail_start = n4 << 4;
        for (uint64_t i = tail_start + idx; i < n; i += THREADS) {
            unsigned int val = static_cast<unsigned int>(__ldg(data + i));
            atomicAdd_block(smem_lane + (val << 5), 1u);
        }
    }

    __syncthreads();

    if (idx >= 256u) {
        return;
    }

    const unsigned int bin = (idx + ((static_cast<unsigned int>(blockIdx.x) & 7u) << 5)) & 255u;
    const uint4* row4 = smem4 + (bin << 3);
    unsigned int bin_sum = 0u;
    #pragma unroll
    for (unsigned int k = 0; k < 8; ++k) {
        uint4 v = row4[(bin + k) & 7u];
        bin_sum += (v.x + v.y) + (v.z + v.w);
    }

    if (gridDim.x == 1) {
        out[bin] = static_cast<int64_t>(bin_sum);
        return;
    }

    if constexpr (MODE == 0) {
        unsigned int* slot = packed32 + (bin << 5);
        const unsigned int delta = (1u << 24) | bin_sum;
        const unsigned int prev = atomicAdd(slot, delta);
        if ((prev >> 24) == static_cast<unsigned int>(gridDim.x - 1u)) {
            const unsigned int total = (prev & 0xFFFFFFu) + bin_sum;
            out[bin] = static_cast<int64_t>(total);
            const unsigned int zero32 = 0u;
            asm volatile("st.global.cg.u32 [%0], %1;" :: "l"(slot), "r"(zero32) : "memory");
        }
    } else if constexpr (MODE == 1) {
        unsigned long long* slot = packed64 + (bin << 4);
        const unsigned long long delta = (1ULL << 32) | static_cast<unsigned long long>(bin_sum);
        const unsigned long long prev = atomicAdd(slot, delta);
        if (static_cast<unsigned int>(prev >> 32) == static_cast<unsigned int>(gridDim.x - 1u)) {
            const unsigned int total = static_cast<unsigned int>(prev) + bin_sum;
            out[bin] = static_cast<int64_t>(total);
            const unsigned long long zero64 = 0ULL;
            asm volatile("st.global.cg.u64 [%0], %1;" :: "l"(slot), "l"(zero64) : "memory");
        }
    } else {
        if (bin_sum != 0u) {
            atomicAdd(reinterpret_cast<unsigned long long*>(out + bin),
                      static_cast<unsigned long long>(bin_sum));
        }
    }
}

void histogram_cuda(torch::Tensor data, torch::Tensor out) {
    ensure_workspace();
    const uint64_t n = static_cast<uint64_t>(data.numel());
    int64_t* out_ptr = out.data_ptr<int64_t>();
    const uint8_t* data_ptr = data.data_ptr<uint8_t>();

    // Zero-preamble fast path for any exact multiple of 2 MiB (128 CTAs x 1024 threads x 16B) up to 16 MiB
    constexpr uint64_t BLOCK2M = 128ULL * 1024ULL * 16ULL;
    if (__builtin_expect((n & (BLOCK2M - 1ULL)) == 0ULL && n <= 0xFFFFFFULL, 1)) {
        const uint64_t k = n >> 21;
        const uint4* in4 = reinterpret_cast<const uint4*>(data_ptr);
        if (k == 5ULL) {
            hist_h100_v36_exact128_kernel<5><<<128, THREADS>>>(in4, out_ptr, g_packed32);
            return;
        } else if (k == 3ULL) {
            hist_h100_v36_exact128_kernel<3><<<128, THREADS>>>(in4, out_ptr, g_packed32);
            return;
        } else if (k == 4ULL) {
            hist_h100_v36_exact128_kernel<4><<<128, THREADS>>>(in4, out_ptr, g_packed32);
            return;
        } else if (k == 6ULL) {
            hist_h100_v36_exact128_kernel<6><<<128, THREADS>>>(in4, out_ptr, g_packed32);
            return;
        } else if (k == 7ULL) {
            hist_h100_v36_exact128_kernel<7><<<128, THREADS>>>(in4, out_ptr, g_packed32);
            return;
        }
    }

    const uint64_t n4 = n >> 4;
    int grid = 1;
    if (n4 > THREADS) {
        uint64_t needed = (n4 + THREADS - 1) / THREADS;
        grid = static_cast<int>(needed < static_cast<uint64_t>(MAX_CTAS) ? needed : static_cast<uint64_t>(MAX_CTAS));
    }
    const uint64_t total_tiles = (n4 + 31ULL) >> 5;
    const uint64_t g = static_cast<uint64_t>(grid);
    const uint64_t tiles_per_cta = total_tiles / g;
    const uint64_t rem_tiles = total_tiles - tiles_per_cta * g;

    if (n <= 0xFFFFFFULL && grid <= 256) {
        hist_h100_v36_general_kernel<0><<<grid, THREADS>>>(
            data_ptr, out_ptr, g_packed32, g_packed64, n, n4, tiles_per_cta, rem_tiles
        );
    } else if (n <= 0xFFFFFFFFULL) {
        hist_h100_v36_general_kernel<1><<<grid, THREADS>>>(
            data_ptr, out_ptr, g_packed32, g_packed64, n, n4, tiles_per_cta, rem_tiles
        );
    } else {
        if (grid > 1) {
            cudaMemsetAsync(out_ptr, 0, 256 * sizeof(int64_t));
        }
        hist_h100_v36_general_kernel<2><<<grid, THREADS>>>(
            data_ptr, out_ptr, g_packed32, g_packed64, n, n4, tiles_per_cta, rem_tiles
        );
    }
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("histogram_cuda", &histogram_cuda, "H100 V36 zero-preamble exact-128 + distributed L2 prefetch + rotated U32 histogram");
}
"""


def _init_ext():
    global _EXT, _HIST_FN
    if _HIST_FN is None:
        from torch.utils.cpp_extension import load_inline
        _EXT = load_inline(
            name="hist_h100_ext_v36_exact128_dp",
            cpp_sources="",
            cuda_sources=_CUDA_SRC,
            extra_cuda_cflags=["-O3", "--use_fast_math"],
            with_cuda=True,
        )
        _HIST_FN = _EXT.histogram_cuda
    return _HIST_FN


if torch.cuda.is_available():
    _init_ext()


def custom_kernel(data: input_t) -> output_t:
    x, out = data
    if x.is_cuda:
        _HIST_FN(x, out)
        return out
    return out.copy_(torch.bincount(x.long(), minlength=256))
