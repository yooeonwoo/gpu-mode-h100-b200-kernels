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

constexpr int FAST_THREADS = 512;
constexpr int GEN_THREADS = 1024;
constexpr int MAX_CTAS = 128;
constexpr int PACKED32_STRIDE = 32;  // 128B L2 cache-line stride per bin
constexpr int PACKED64_STRIDE = 16;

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

__device__ __forceinline__ uint4 ld_cs_u4(const uint4* __restrict__ ptr) {
    uint4 v;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    asm(
        "ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
        : "l"(ptr)
    );
#else
    v = __ldg(ptr);
#endif
    return v;
}

__device__ __forceinline__ void accum_u32_r32_red(uint32_t s_base, unsigned int w) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    const uint32_t a0 = s_base + ((w & 0xFFu) << 7);
    const uint32_t a1 = s_base + ((w >> 1) & 0x7F80u);
    const uint32_t a2 = s_base + ((w >> 9) & 0x7F80u);
    const uint32_t a3 = s_base + ((w >> 17) & 0x7F80u);
    asm volatile("red.shared.cta.add.u32 [%0], 1;" :: "r"(a0) : "memory");
    asm volatile("red.shared.cta.add.u32 [%0], 1;" :: "r"(a1) : "memory");
    asm volatile("red.shared.cta.add.u32 [%0], 1;" :: "r"(a2) : "memory");
    asm volatile("red.shared.cta.add.u32 [%0], 1;" :: "r"(a3) : "memory");
#else
    unsigned int* smem_lane = reinterpret_cast<unsigned int*>(static_cast<uintptr_t>(s_base));
    atomicAdd_block(smem_lane + ((w & 0xFFu) << 5), 1u);
    atomicAdd_block(smem_lane + (((w >> 8) & 0xFFu) << 5), 1u);
    atomicAdd_block(smem_lane + (((w >> 16) & 0xFFu) << 5), 1u);
    atomicAdd_block(smem_lane + ((w >> 24) << 5), 1u);
#endif
}

__device__ __forceinline__ void accum_u32_r32_std(unsigned int* __restrict__ smem_lane, unsigned int w) {
    atomicAdd_block(smem_lane + ((w & 0xFFu) << 5), 1u);
    atomicAdd_block(smem_lane + (((w >> 8) & 0xFFu) << 5), 1u);
    atomicAdd_block(smem_lane + (((w >> 16) & 0xFFu) << 5), 1u);
    atomicAdd_block(smem_lane + ((w >> 24) << 5), 1u);
}

// V49-H10-128x512-PRE2-RED-CL1:
//   - 128 CTAs x 512 threads, zero cluster-launch overhead (cl(1)), 63 regs, 0 spill!
//   - PRE_K=2 cycle-0 prefetch pipeline (2 MiB in flight before SMEM zeroing!)
//   - Direct SMEM byte-offset red.shared.cta.add.u32 (fire-and-forget, 0 bank conflicts even on 100% all-zero!)
//   - 0-bank-conflict 512T cooperative epilogue (2 threads/bin + __shfl_xor_sync + 128-way rotation)
template <int K, int PRE_K>
__global__ __launch_bounds__(FAST_THREADS, 1)
void hist_h100_v49_exact128_kernel(
    const uint4* __restrict__ in4,
    int64_t* __restrict__ out,
    unsigned int* __restrict__ packed32
) {
    alignas(128) __shared__ unsigned int smem[256 * 32];

    const uint32_t idx = threadIdx.x;
    const uint32_t bid = blockIdx.x;
    const uint4* __restrict__ cta_in4 = in4 + (static_cast<uint64_t>(bid) * (K * FAST_THREADS)) + idx;

    uint4 pre[PRE_K];
    #pragma unroll
    for (int p = 0; p < PRE_K; ++p) {
        pre[p] = ld_cs_u4(cta_in4 + p * FAST_THREADS);
    }

    uint4* smem4 = reinterpret_cast<uint4*>(smem);
    const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);
    smem4[idx] = zero4;
    smem4[idx + 512] = zero4;
    smem4[idx + 1024] = zero4;
    smem4[idx + 1536] = zero4;
    __syncthreads();

    unsigned int* const smem_lane = smem + (idx & 31u);
    const uint32_t s_base = static_cast<uint32_t>(__cvta_generic_to_shared(smem_lane));

    #pragma unroll
    for (int k = 0; k < K; ++k) {
        const uint4 cur = pre[k % PRE_K];
        if (k + PRE_K < K) {
            pre[k % PRE_K] = ld_cs_u4(cta_in4 + (k + PRE_K) * FAST_THREADS);
        }
        accum_u32_r32_red(s_base, cur.x);
        accum_u32_r32_red(s_base, cur.y);
        accum_u32_r32_red(s_base, cur.z);
        accum_u32_r32_red(s_base, cur.w);
    }
    __syncthreads();

    // 512-thread 0-bank-conflict cooperative reduction (2 threads per bin)
    const unsigned int rot = ((bid & 7u) << 5) | ((bid >> 3) << 1);
    const unsigned int bin_local = idx >> 1;
    const unsigned int g_id = idx & 1u;
    const unsigned int bin = (bin_local + rot) & 255u;
    const uint4* row4 = smem4 + (bin << 3);
    const unsigned int bank_shift = (bin_local & 3u) << 1;

    unsigned int acc = 0u;
    #pragma unroll
    for (unsigned int k = 0u; k < 8u; k += 2u) {
        const uint4 v = row4[(k + g_id + bank_shift) & 7u];
        acc += (v.x + v.y) + (v.z + v.w);
    }
    acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 1);

    if (g_id == 0u) {
        unsigned int* slot = packed32 + (bin << 5);
        const unsigned int prev = atomicAdd(slot, (1u << 24) | acc);
        if ((prev >> 24) == 127u) {
            out[bin] = static_cast<int64_t>((prev & 0xFFFFFFu) + acc);
            const unsigned int zero32 = 0u;
            asm volatile("st.global.cg.u32 [%0], %1;" :: "l"(slot), "r"(zero32) : "memory");
        }
    }
}

template <int MODE>
__global__ __launch_bounds__(GEN_THREADS, 1)
void hist_h100_v48_general_kernel(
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
    smem4[idx + GEN_THREADS] = zero4;
    __syncthreads();

    unsigned int* const smem_lane = smem + (idx & 31u);
    for (uint32_t cur = idx; cur < len4; cur += GEN_THREADS) {
        const uint4 v = ld_cs_u4(cta_in4 + cur);
        accum_u32_r32_std(smem_lane, v.x);
        accum_u32_r32_std(smem_lane, v.y);
        accum_u32_r32_std(smem_lane, v.z);
        accum_u32_r32_std(smem_lane, v.w);
    }

    if (__builtin_expect(((n & 15ULL) != 0ULL) && (blockIdx.x == 0), 0)) {
        uint64_t tail_start = n4 << 4;
        for (uint64_t i = tail_start + idx; i < n; i += GEN_THREADS) {
            unsigned int val = static_cast<unsigned int>(__ldg(data + i));
            atomicAdd_block(smem_lane + (val << 5), 1u);
        }
    }

    __syncthreads();
    if (idx >= 256u) return;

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
        const unsigned int prev = atomicAdd(slot, (1u << 24) | bin_sum);
        if ((prev >> 24) == static_cast<unsigned int>(gridDim.x - 1u)) {
            out[bin] = static_cast<int64_t>((prev & 0xFFFFFFu) + bin_sum);
            const unsigned int zero32 = 0u;
            asm volatile("st.global.cg.u32 [%0], %1;" :: "l"(slot), "r"(zero32) : "memory");
        }
    } else if constexpr (MODE == 1) {
        unsigned long long* slot = packed64 + (bin << 4);
        const unsigned long long prev = atomicAdd(slot, (1ULL << 32) | static_cast<unsigned long long>(bin_sum));
        if (static_cast<unsigned int>(prev >> 32) == static_cast<unsigned int>(gridDim.x - 1u)) {
            out[bin] = static_cast<int64_t>(static_cast<unsigned int>(prev) + bin_sum);
            const unsigned long long zero64 = 0ULL;
            asm volatile("st.global.cg.u64 [%0], %1;" :: "l"(slot), "l"(zero64) : "memory");
        }
    } else if (bin_sum != 0u) {
        atomicAdd(reinterpret_cast<unsigned long long*>(out + bin), static_cast<unsigned long long>(bin_sum));
    }
}

void histogram_cuda(torch::Tensor data, torch::Tensor out) {
    ensure_workspace();
    const uint64_t n = static_cast<uint64_t>(data.numel());
    int64_t* out_ptr = out.data_ptr<int64_t>();
    const uint8_t* data_ptr = data.data_ptr<uint8_t>();

    constexpr uint64_t BLOCK1M = 128ULL * 512ULL * 16ULL;  // 1 MiB
    if (__builtin_expect((n & (BLOCK1M - 1ULL)) == 0ULL && n > 0ULL && n <= 0xFFFFFFULL, 1)) {
        const uint64_t k = n >> 20;
        const uint4* in4 = reinterpret_cast<const uint4*>(data_ptr);
        if (k == 10ULL) {
            hist_h100_v49_exact128_kernel<10, 2><<<128, FAST_THREADS>>>(in4, out_ptr, g_packed32);
            return;
        } else if (k == 8ULL) {
            hist_h100_v49_exact128_kernel<8, 2><<<128, FAST_THREADS>>>(in4, out_ptr, g_packed32);
            return;
        } else if (k == 6ULL) {
            hist_h100_v49_exact128_kernel<6, 2><<<128, FAST_THREADS>>>(in4, out_ptr, g_packed32);
            return;
        } else if (k == 12ULL) {
            hist_h100_v49_exact128_kernel<12, 2><<<128, FAST_THREADS>>>(in4, out_ptr, g_packed32);
            return;
        } else if (k == 4ULL) {
            hist_h100_v49_exact128_kernel<4, 2><<<128, FAST_THREADS>>>(in4, out_ptr, g_packed32);
            return;
        }
    }

    const uint64_t n4 = n >> 4;
    int grid = 1;
    if (n4 > GEN_THREADS) {
        uint64_t needed = (n4 + GEN_THREADS - 1) / GEN_THREADS;
        grid = static_cast<int>(needed < static_cast<uint64_t>(MAX_CTAS) ? needed : static_cast<uint64_t>(MAX_CTAS));
    }
    const uint64_t total_tiles = (n4 + 31ULL) >> 5;
    const uint64_t g = static_cast<uint64_t>(grid);
    const uint64_t tiles_per_cta = total_tiles / g;
    const uint64_t rem_tiles = total_tiles - tiles_per_cta * g;

    if (n <= 0xFFFFFFULL && grid <= 256) {
        hist_h100_v48_general_kernel<0><<<grid, GEN_THREADS>>>(data_ptr, out_ptr, g_packed32, g_packed64, n, n4, tiles_per_cta, rem_tiles);
    } else if (n <= 0xFFFFFFFFULL) {
        hist_h100_v48_general_kernel<1><<<grid, GEN_THREADS>>>(data_ptr, out_ptr, g_packed32, g_packed64, n, n4, tiles_per_cta, rem_tiles);
    } else {
        if (grid > 1) cudaMemsetAsync(out_ptr, 0, 256 * sizeof(int64_t));
        hist_h100_v48_general_kernel<2><<<grid, GEN_THREADS>>>(data_ptr, out_ptr, g_packed32, g_packed64, n, n4, tiles_per_cta, rem_tiles);
    }
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("histogram_cuda", &histogram_cuda, "H100 V49 128x512 PRE=2 FAST-RED 0-conflict cl(1) histogram");
}
"""


def _init_ext():
    global _EXT, _HIST_FN
    if _HIST_FN is None:
        from torch.utils.cpp_extension import load_inline
        _EXT = load_inline(
            name="hist_h100_ext_v49_128x512_pre2_cl1",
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
