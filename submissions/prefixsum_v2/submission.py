#!POPCORN leaderboard prefixsum_v2
#!POPCORN gpu H100
import torch
from task import input_t, output_t

_EXT = None
_SCAN_FN = None

_CUDA_SRC = r"""
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace {

constexpr int DATA_WARPS = 31;                         // 992 data threads (warps 0..30)
constexpr int LOOKBACK_WARP = 31;                      // 1 dedicated lookback warp (warp 31, ZERO r0..r7 regs!)
constexpr int THREADS = 1024;                          // 32 warps/CTA -> 64-reg cap -> ~44 data regs = ZERO SPILL!
constexpr int VEC4_PER_THREAD = 8;                     // 32 floats/thread
constexpr int WARP_FLOATS = 32 * 4 * VEC4_PER_THREAD;  // 1024 floats/warp
constexpr int TILE_SIZE = DATA_WARPS * WARP_FLOATS;    // 31,744 floats/CTA -> 8,457 tiles (66 KiB g_state in L2!)

unsigned long long* g_state = nullptr;
size_t g_state_cap = 0;
unsigned long long g_epoch = 0;

inline void ensure_workspace(size_t num_tiles) {
    if (__builtin_expect(num_tiles > g_state_cap, 0)) {
        if (g_state != nullptr) {
            cudaFree(g_state);
        }
        size_t alloc_tiles = num_tiles < 16384 ? 16384 : num_tiles;
        cudaMalloc(&g_state, alloc_tiles * sizeof(unsigned long long));
        cudaMemset(g_state, 0, alloc_tiles * sizeof(unsigned long long));
        g_state_cap = alloc_tiles;
    }
}

__device__ __forceinline__ unsigned long long pack_state(
    unsigned long long epoch,
    unsigned int flag,
    float val
) {
    return (epoch << 34)
         | (static_cast<unsigned long long>(flag) << 32)
         | static_cast<unsigned long long>(__float_as_uint(val));
}

__device__ __forceinline__ unsigned long long ld_acquire_u64(const unsigned long long* ptr) {
    unsigned long long v;
    asm volatile("ld.acquire.gpu.global.u64 %0, [%1];" : "=l"(v) : "l"(ptr) : "memory");
    return v;
}

__device__ __forceinline__ void st_release_u64(unsigned long long* ptr, unsigned long long v) {
    asm volatile("st.release.gpu.global.u64 [%0], %1;" :: "l"(ptr), "l"(v) : "memory");
}

__device__ __forceinline__ float sum4(float4 v) {
    return (v.x + v.y) + (v.z + v.w);
}

__device__ __forceinline__ void warp_scan_chunk(
    float4& v,
    float& warp_running,
    const uint32_t lane
) {
    v.y += v.x;
    v.z += v.y;
    v.w += v.z;
    float s = v.w;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const float up = __shfl_up_sync(0xFFFFFFFFu, s, off);
        if (lane >= static_cast<uint32_t>(off)) {
            s += up;
        }
    }
    const float lane_excl = s - v.w;
    const float prefix = warp_running + lane_excl;
    v.x += prefix;
    v.y += prefix;
    v.z += prefix;
    v.w = warp_running + s;
    warp_running += __shfl_sync(0xFFFFFFFFu, s, 31);
}

// V28-31PLUS1-32K-NOSPILL:
//   Exact V10 (858.31us) upgraded with Warp-31 Dedicated Lookback:
//   - Disjoint register live ranges: Data warps 0..30 (~44 regs << 64 cap -> ZERO spill!)
//   - ZERO post-barrier Warp-0 scan (all 31 data warps store immediately after Bar2!)
//   - Cycle-0 L2 prefetch of predecessor state window by Warp 31!
__global__ __launch_bounds__(THREADS, 1)
void scan_h100_v28_31plus1_32k_kernel(
    const float* __restrict__ x,
    float* __restrict__ out,
    unsigned long long* __restrict__ state,
    const uint64_t n,
    const unsigned int num_tiles,
    const unsigned long long epoch
) {
    __shared__ float s_warp_vals[DATA_WARPS];
    __shared__ float s_tile_prefix;

    const unsigned int tile_id = blockIdx.x;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t warp_id = threadIdx.x >> 5;

    if (warp_id == LOOKBACK_WARP) {
        if (tile_id > 0u) {
            const int p0 = static_cast<int>(tile_id) - 1 - static_cast<int>(lane);
            if (p0 >= 0 && ((lane & 15u) == 0u)) {
                asm volatile("prefetch.global.L2 [%0];" :: "l"(state + p0));
            }
        }
        asm volatile("bar.sync 0;" ::: "memory");

        float wt = (lane < DATA_WARPS) ? s_warp_vals[lane] : 0.0f;
        #pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const float up = __shfl_up_sync(0xFFFFFFFFu, wt, off);
            if (lane >= static_cast<uint32_t>(off)) {
                wt += up;
            }
        }
        const float wt_up1 = __shfl_up_sync(0xFFFFFFFFu, wt, 1);
        if (lane < DATA_WARPS) {
            s_warp_vals[lane] = (lane == 0u) ? 0.0f : wt_up1;
        }
        const float tile_sum = __shfl_sync(0xFFFFFFFFu, wt, DATA_WARPS - 1);

        if (num_tiles == 1u) {
            if (lane == 0u) s_tile_prefix = 0.0f;
        } else if (tile_id == 0u) {
            if (lane == 0u) {
                st_release_u64(state + 0, pack_state(epoch, 2u, tile_sum));
                s_tile_prefix = 0.0f;
            }
        } else {
            if (lane == 0u) {
                st_release_u64(state + tile_id, pack_state(epoch, 1u, tile_sum));
            }
            float running_prefix = 0.0f;
            int look_base = static_cast<int>(tile_id) - 1;
            while (look_base >= 0) {
                const int p = look_base - static_cast<int>(lane);
                unsigned int flag = 0u;
                float val = 0.0f;
                int spins = 0;
                while (true) {
                    if (p >= 0 && flag == 0u) {
                        const unsigned long long w = ld_acquire_u64(state + p);
                        if ((w >> 34) == epoch) {
                            flag = static_cast<unsigned int>((w >> 32) & 3ULL);
                            val = __uint_as_float(static_cast<unsigned int>(w & 0xFFFFFFFFULL));
                        }
                    }
                    const unsigned int inc_mask = __ballot_sync(0xFFFFFFFFu, flag == 2u);
                    const unsigned int ready_mask = __ballot_sync(0xFFFFFFFFu, (p < 0) || (flag != 0u));
                    if (inc_mask != 0u) {
                        const int first_inc = __ffs(static_cast<int>(inc_mask)) - 1;
                        const unsigned int need_mask =
                            (first_inc == 31) ? 0xFFFFFFFFu : ((1u << (first_inc + 1)) - 1u);
                        if ((ready_mask & need_mask) == need_mask) {
                            float contrib = (static_cast<int>(lane) <= first_inc) ? val : 0.0f;
                            #pragma unroll
                            for (int off = 16; off > 0; off >>= 1) {
                                contrib += __shfl_down_sync(0xFFFFFFFFu, contrib, off);
                            }
                            if (lane == 0u) running_prefix += contrib;
                            look_base = -1;
                            break;
                        }
                    } else if (ready_mask == 0xFFFFFFFFu) {
                        float contrib = (p >= 0) ? val : 0.0f;
                        #pragma unroll
                        for (int off = 16; off > 0; off >>= 1) {
                            contrib += __shfl_down_sync(0xFFFFFFFFu, contrib, off);
                        }
                        if (lane == 0u) running_prefix += contrib;
                        look_base -= 32;
                        break;
                    }
                    if (++spins >= 3) {
                        asm volatile("nanosleep.u32 32;");
                    }
                }
            }
            if (lane == 0u) {
                st_release_u64(state + tile_id, pack_state(epoch, 2u, running_prefix + tile_sum));
                s_tile_prefix = running_prefix;
            }
        }
        asm volatile("bar.sync 0;" ::: "memory");
        return;
    }

    const uint64_t tile_base = static_cast<uint64_t>(tile_id) * TILE_SIZE;
    const uint64_t warp_base = tile_base + static_cast<uint64_t>(warp_id) * WARP_FLOATS;
    const bool is_full = (tile_base + TILE_SIZE <= n);

    float4 r0, r1, r2, r3, r4, r5, r6, r7;
    if (__builtin_expect(is_full, 1)) {
        const float4* __restrict__ in4 = reinterpret_cast<const float4*>(x + warp_base) + lane;
        r0 = __ldg(in4 + (0u * 32u));
        r1 = __ldg(in4 + (1u * 32u));
        r2 = __ldg(in4 + (2u * 32u));
        r3 = __ldg(in4 + (3u * 32u));
        r4 = __ldg(in4 + (4u * 32u));
        r5 = __ldg(in4 + (5u * 32u));
        r6 = __ldg(in4 + (6u * 32u));
        r7 = __ldg(in4 + (7u * 32u));
    } else {
        auto load4_safe = [&](uint64_t off) -> float4 {
            const uint64_t i0 = warp_base + off;
            return make_float4(
                (i0 + 0ULL < n) ? __ldg(x + i0 + 0ULL) : 0.0f,
                (i0 + 1ULL < n) ? __ldg(x + i0 + 1ULL) : 0.0f,
                (i0 + 2ULL < n) ? __ldg(x + i0 + 2ULL) : 0.0f,
                (i0 + 3ULL < n) ? __ldg(x + i0 + 3ULL) : 0.0f
            );
        };
        const uint64_t loff = static_cast<uint64_t>(lane) * 4ULL;
        r0 = load4_safe(0ULL * 128ULL + loff);
        r1 = load4_safe(1ULL * 128ULL + loff);
        r2 = load4_safe(2ULL * 128ULL + loff);
        r3 = load4_safe(3ULL * 128ULL + loff);
        r4 = load4_safe(4ULL * 128ULL + loff);
        r5 = load4_safe(5ULL * 128ULL + loff);
        r6 = load4_safe(6ULL * 128ULL + loff);
        r7 = load4_safe(7ULL * 128ULL + loff);
    }

    float wsum =
        ((sum4(r0) + sum4(r1)) + (sum4(r2) + sum4(r3)))
      + ((sum4(r4) + sum4(r5)) + (sum4(r6) + sum4(r7)));
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        wsum += __shfl_down_sync(0xFFFFFFFFu, wsum, off);
    }
    if (lane == 0u) {
        s_warp_vals[warp_id] = wsum;
    }
    asm volatile("bar.sync 0;" ::: "memory");

    float ws = 0.0f;
    warp_scan_chunk(r0, ws, lane);
    warp_scan_chunk(r1, ws, lane);
    warp_scan_chunk(r2, ws, lane);
    warp_scan_chunk(r3, ws, lane);
    warp_scan_chunk(r4, ws, lane);
    warp_scan_chunk(r5, ws, lane);
    warp_scan_chunk(r6, ws, lane);
    warp_scan_chunk(r7, ws, lane);

    asm volatile("bar.sync 0;" ::: "memory");

    const float offset = s_tile_prefix + s_warp_vals[warp_id];
    r0.x += offset; r0.y += offset; r0.z += offset; r0.w += offset;
    r1.x += offset; r1.y += offset; r1.z += offset; r1.w += offset;
    r2.x += offset; r2.y += offset; r2.z += offset; r2.w += offset;
    r3.x += offset; r3.y += offset; r3.z += offset; r3.w += offset;
    r4.x += offset; r4.y += offset; r4.z += offset; r4.w += offset;
    r5.x += offset; r5.y += offset; r5.z += offset; r5.w += offset;
    r6.x += offset; r6.y += offset; r6.z += offset; r6.w += offset;
    r7.x += offset; r7.y += offset; r7.z += offset; r7.w += offset;

    if (__builtin_expect(is_full, 1)) {
        float4* __restrict__ out4 = reinterpret_cast<float4*>(out + warp_base) + lane;
        out4[0u * 32u] = r0;
        out4[1u * 32u] = r1;
        out4[2u * 32u] = r2;
        out4[3u * 32u] = r3;
        out4[4u * 32u] = r4;
        out4[5u * 32u] = r5;
        out4[6u * 32u] = r6;
        out4[7u * 32u] = r7;
    } else {
        auto store4_safe = [&](uint64_t off, float4 v) {
            const uint64_t i0 = warp_base + off;
            if (i0 + 0ULL < n) out[i0 + 0ULL] = v.x;
            if (i0 + 1ULL < n) out[i0 + 1ULL] = v.y;
            if (i0 + 2ULL < n) out[i0 + 2ULL] = v.z;
            if (i0 + 3ULL < n) out[i0 + 3ULL] = v.w;
        };
        const uint64_t loff = static_cast<uint64_t>(lane) * 4ULL;
        store4_safe(0ULL * 128ULL + loff, r0);
        store4_safe(1ULL * 128ULL + loff, r1);
        store4_safe(2ULL * 128ULL + loff, r2);
        store4_safe(3ULL * 128ULL + loff, r3);
        store4_safe(4ULL * 128ULL + loff, r4);
        store4_safe(5ULL * 128ULL + loff, r5);
        store4_safe(6ULL * 128ULL + loff, r6);
        store4_safe(7ULL * 128ULL + loff, r7);
    }
}

void prefixsum_cuda(torch::Tensor x, torch::Tensor out) {
    const uint64_t n = static_cast<uint64_t>(x.numel());
    if (n == 0) return;
    const unsigned int num_tiles = static_cast<unsigned int>((n + TILE_SIZE - 1ULL) / TILE_SIZE);
    ensure_workspace(num_tiles);
    const unsigned long long epoch = ++g_epoch;
    scan_h100_v28_31plus1_32k_kernel<<<num_tiles, THREADS>>>(
        x.data_ptr<float>(),
        out.data_ptr<float>(),
        g_state,
        n,
        num_tiles,
        epoch
    );
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("prefixsum_cuda", &prefixsum_cuda, "H100 V28 31+1 warp-specialized 32K zero-spill scan");
}
"""


def _init_ext():
    global _EXT, _SCAN_FN
    if _SCAN_FN is None:
        from torch.utils.cpp_extension import load_inline
        _EXT = load_inline(
            name="prefixsum_h100_ext_v28_31plus1_32k",
            cpp_sources="",
            cuda_sources=_CUDA_SRC,
            extra_cuda_cflags=["-O3"],
            with_cuda=True,
        )
        _SCAN_FN = _EXT.prefixsum_cuda
    return _SCAN_FN


if torch.cuda.is_available():
    _init_ext()


def custom_kernel(data: input_t) -> output_t:
    x, out = data
    if x.is_cuda:
        _SCAN_FN(x, out)
        return out
    return out.copy_(torch.cumsum(x, dim=0, dtype=torch.float64))
