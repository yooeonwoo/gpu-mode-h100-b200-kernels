#!POPCORN leaderboard prefixsum_v2
#!POPCORN gpu H100
import torch
from task import input_t, output_t

_EXT = None
_SCAN_FN = None

_CUDA_SRC = r"""
#include <cuda_runtime.h>
#include <cstdint>
#include <stdexcept>
#ifndef H100_SCAN_BENCH
#include <torch/extension.h>
#endif
namespace h100_prefix {
constexpr int DATA_WARPS = 16;
constexpr int TOTAL_WARPS = DATA_WARPS + 1;
constexpr int THREADS = TOTAL_WARPS * 32;
constexpr int S_VEC4 = 13;
constexpr int R_VEC4 = 3;
constexpr int SUB0_U4 = DATA_WARPS * S_VEC4 * 32;
constexpr int SUB1_U4 = DATA_WARPS * R_VEC4 * 32;
constexpr int TILE_U4 = SUB0_U4 + SUB1_U4;
constexpr int TILE_FLOATS = TILE_U4 * 4;
constexpr int SMEM_BYTES = SUB0_U4 * 16;
constexpr uint32_t STATE_STRIDE = 16u;

__device__ __forceinline__ uint64_t pack_state(uint32_t tag, uint32_t flag, float val) {
    return (static_cast<uint64_t>((tag << 2) | flag) << 32) | static_cast<uint64_t>(__float_as_uint(val));
}

__device__ __forceinline__ void store_tile_state(uint64_t *ptr, uint64_t val) {
    // A single aligned store publishes the sum and epoch together.
    asm volatile("st.relaxed.gpu.global.u64 [%0], %1;" ::"l"(ptr), "l"(val) : "memory");
}

__device__ __forceinline__ uint64_t load_tile_state(const uint64_t *ptr) {
    uint64_t v;
    asm volatile("ld.relaxed.gpu.global.u64 %0, [%1];" : "=l"(v) : "l"(ptr) : "memory");
    return v;
}

__device__ __forceinline__ void cp_async_cg_16(void *smem_dst, const void *gmem_src) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint32_t s = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(s), "l"(gmem_src) : "memory");
#else
    *reinterpret_cast<float4 *>(smem_dst) = *reinterpret_cast<const float4 *>(gmem_src);
#endif
}

__device__ __forceinline__ void cp_async_cg_16_chint(void *smem_dst, const void *gmem_src, uint64_t pol) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint32_t s = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
    asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2;" ::"r"(s), "l"(gmem_src),
                 "l"(pol)
                 : "memory");
#else
    *reinterpret_cast<float4 *>(smem_dst) = *reinterpret_cast<const float4 *>(gmem_src);
#endif
}

__device__ __forceinline__ float4 ld_f4_nc_chint(const float4 *__restrict__ ptr, uint64_t pol) {
    float4 v;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm("ld.global.nc.L2::cache_hint.v4.f32 {%0, %1, %2, %3}, [%4], %5;"
        : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
        : "l"(ptr), "l"(pol));
#else
    v = __ldg(ptr);
#endif
    return v;
}

__device__ __forceinline__ void st_f4_chint(float4 *__restrict__ ptr, float4 v, uint64_t pol) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("st.global.L2::cache_hint.v4.f32 [%0], {%1, %2, %3, %4}, %5;" ::"l"(ptr), "f"(v.x),
                 "f"(v.y), "f"(v.z), "f"(v.w), "l"(pol)
                 : "memory");
#else
    *ptr = v;
#endif
}

__device__ __forceinline__ float warp_scan_incl(float x, uint32_t lane) {
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        float y = __shfl_up_sync(0xFFFFFFFFu, x, off);
        if (lane >= static_cast<uint32_t>(off))
            x += y;
    }
    return x;
}

__device__ __forceinline__ float warp_reduce_sum(float x) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        x += __shfl_xor_sync(0xFFFFFFFFu, x, off);
    }
    return x;
}

__global__ __launch_bounds__(256, 1) void scan_h100_tail_kernel(const float *__restrict__ in,
                                                                float *__restrict__ out,
                                                                const uint64_t *__restrict__ prev_state,
                                                                const uint64_t rem) {
    __shared__ float s_wsum[8];
    __shared__ float s_carry;
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    if (tid == 0u) {
        if (prev_state != nullptr) {
            uint64_t raw = *prev_state;
            s_carry = __uint_as_float(static_cast<uint32_t>(raw));
        } else {
            s_carry = 0.0f;
        }
    }
    __syncthreads();
    float carry = s_carry;
    for (uint64_t base = 0; base < rem; base += 256ULL) {
        uint64_t idx = base + tid;
        float v = (idx < rem) ? __ldg(in + idx) : 0.0f;
        float ws = warp_scan_incl(v, lane);
        if (lane == 31u)
            s_wsum[warp] = ws;
        __syncthreads();
        if (warp == 0u) {
            float wt = (lane < 8u) ? s_wsum[lane] : 0.0f;
            float wi = warp_scan_incl(wt, lane);
            if (lane < 8u)
                s_wsum[lane] = wi - wt;
        }
        __syncthreads();
        float res = carry + s_wsum[warp] + ws;
        if (idx < rem)
            out[idx] = res;
        if (tid == 255u)
            s_carry = res;
        __syncthreads();
        carry = s_carry;
    }
}

__global__ __launch_bounds__(THREADS, 2) void scan_tiles(const float *__restrict__ in,
                                                         float *__restrict__ out,
                                                         uint64_t *__restrict__ states, const uint32_t tag,
                                                         const uint32_t tail_start) {
    extern __shared__ __align__(128) float4 s_buf[];
    __shared__ float s_wsum0[DATA_WARPS];
    __shared__ float s_wsum1[DATA_WARPS];
    __shared__ float s_wexcl0[DATA_WARPS];
    __shared__ float s_wexcl1[DATA_WARPS];
    __shared__ float s_lp[DATA_WARPS * 32];
    __shared__ float s_bprefix;

    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t tile_id = blockIdx.x ^ 1u;
    const uint64_t base_u4 = static_cast<uint64_t>(tile_id) * TILE_U4;
    const float4 *__restrict__ in4 = reinterpret_cast<const float4 *>(in);
    float4 *__restrict__ out4 = reinterpret_cast<float4 *>(out);

    // Sixteen warps scan independent regions. The last warp resolves the tile prefix.
    if (warp < DATA_WARPS) {
        const bool is_tail = (tile_id >= tail_start);
        const uint32_t w_off0 = warp * (S_VEC4 * 32u);
        const float4 *__restrict__ w_in0 =
            in4 + base_u4 + (warp / 8u * (8u * (R_VEC4 + S_VEC4)) + warp % 8u * S_VEC4) * 32u;
        float4 *__restrict__ w_smem = s_buf + w_off0;
        const float4 *__restrict__ w_in1 =
            in4 + base_u4 + (warp / 8u * (8u * (R_VEC4 + S_VEC4)) + warp % 8u * R_VEC4 + 8u * S_VEC4) * 32u;
        float4 r[R_VEC4];

        if (is_tail) {
            uint64_t pol_ef = 0ULL;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
            asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol_ef));
#endif
#pragma unroll
            for (int k = 0; k < S_VEC4; ++k) {
                cp_async_cg_16_chint(&w_smem[k * 32 + lane], w_in0 + k * 32 + lane, pol_ef);
            }
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
            asm volatile("cp.async.commit_group;" ::: "memory");
#endif
#pragma unroll
            for (int k = 0; k < R_VEC4; ++k) {
                r[k] = ld_f4_nc_chint(w_in1 + k * 32 + lane, pol_ef);
            }
        } else {
#pragma unroll
            for (int k = 0; k < S_VEC4; ++k) {
                cp_async_cg_16(&w_smem[k * 32 + lane], w_in0 + k * 32 + lane);
            }
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
            asm volatile("cp.async.commit_group;" ::: "memory");
#endif
#pragma unroll
            for (int k = 0; k < R_VEC4; ++k) {
                r[k] = __ldg(w_in1 + k * 32 + lane);
            }
        }

        float run1 = 0.0f;
#pragma unroll
        for (int k = 0; k < R_VEC4; ++k) {
            float4 v = r[k];
            float a = v.x, b = a + v.y, c = b + v.z, d = c + v.w;
            float wi = warp_scan_incl(d, lane);
            float base = run1 + (wi - d);
            r[k] = make_float4(base + a, base + b, base + c, base + d);
            run1 += __shfl_sync(0xFFFFFFFFu, wi, 31);
        }

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
        asm volatile("cp.async.wait_group 0;" ::: "memory");
#endif

        // Each lane scans a consecutive run after its warp finishes the coalesced copy.
        __syncwarp();
        float lane_sum = 0.0f;
#pragma unroll
        for (int k = 0; k < S_VEC4; k++) {
            const unsigned j = lane * S_VEC4 + k;
            float4 v = w_smem[j];
            float a = lane_sum + v.x, b = a + v.y, c = b + v.z, e = c + v.w;
            w_smem[j] = make_float4(a, b, c, e);
            lane_sum = e;
        }
        float wi = warp_scan_incl(lane_sum, lane);
        float ws0 = __shfl_sync(~0u, wi, 31);
        if (lane == 0u) {
            s_wsum0[warp] = ws0;
            s_wsum1[warp] = run1;
        }
        asm volatile("bar.arrive 1, %0;" ::"n"(THREADS) : "memory");
        float pre = __shfl_up_sync(~0u, wi, 1);
        if (!lane)
            pre = 0;
        s_lp[warp * 32 + lane] = pre;
        asm volatile("bar.sync 2, %0;" ::"n"(THREADS) : "memory");

        const float bpref = s_bprefix;

        const float add1 = bpref + s_wexcl1[warp];
        float4 *__restrict__ w_out1 =
            out4 + base_u4 +
            (warp / 8u * (8u * (R_VEC4 + S_VEC4)) + warp % 8u * R_VEC4 + 8u * S_VEC4) * 32u;
        const float add0 = bpref + s_wexcl0[warp];
        float4 *__restrict__ w_out0 =
            out4 + base_u4 + (warp / 8u * (8u * (R_VEC4 + S_VEC4)) + warp % 8u * S_VEC4) * 32u;

        if (is_tail) {
            uint64_t pol_el = 0ULL;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
            asm("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(pol_el));
#endif
#pragma unroll
            for (int k = 0; k < R_VEC4; ++k) {
                float4 v = r[k];
                st_f4_chint(w_out1 + k * 32 + lane,
                            make_float4(v.x + add1, v.y + add1, v.z + add1, v.w + add1), pol_el);
            }
#pragma unroll
            for (int k = 0; k < S_VEC4; ++k) {
                float4 v = w_smem[k * 32 + lane];
                const float finaloff = add0 + s_lp[warp * 32 + (k * 32 + lane) / S_VEC4];
                st_f4_chint(w_out0 + k * 32 + lane,
                            make_float4(v.x + finaloff, v.y + finaloff, v.z + finaloff, v.w + finaloff),
                            pol_el);
            }
        } else {
#pragma unroll
            for (int k = 0; k < R_VEC4; ++k) {
                float4 v = r[k];
                w_out1[k * 32 + lane] = make_float4(v.x + add1, v.y + add1, v.z + add1, v.w + add1);
            }
#pragma unroll
            for (int k = 0; k < S_VEC4; ++k) {
                float4 v = w_smem[k * 32 + lane];
                const float finaloff = add0 + s_lp[warp * 32 + (k * 32 + lane) / S_VEC4];
                w_out0[k * 32 + lane] =
                    make_float4(v.x + finaloff, v.y + finaloff, v.z + finaloff, v.w + finaloff);
            }
        }
    } else {
        float excl = 0.0f;
        int64_t look = static_cast<int64_t>(tile_id) - 1;
        bool done = (tile_id == 0u);
        if (!done) {
#pragma unroll 1
            for (int iter = 0; iter < 2 && !done; ++iter) {
                uint32_t st_flag = 2u;
                float val = 0.0f;
                int64_t idx = look - static_cast<int64_t>(lane);
                if (lane >= 4u)
                    st_flag = 0u;
                else if (idx >= 0) {
                    uint64_t raw = load_tile_state(states + static_cast<uint64_t>(idx) * STATE_STRIDE);
                    uint32_t hi = static_cast<uint32_t>(raw >> 32);
                    if ((hi >> 2) == tag) {
                        st_flag = hi & 3u;
                        val = __uint_as_float(static_cast<uint32_t>(raw));
                    } else {
                        st_flag = 0u;
                    }
                }
                uint32_t not_ready = __ballot_sync(0xFFFFFFFFu, st_flag == 0u);
                uint32_t incl_mask = __ballot_sync(0xFFFFFFFFu, st_flag == 2u);
                int first_stop = (not_ready != 0u) ? (__ffs(static_cast<int>(not_ready)) - 1) : 32;
                int first_incl = (incl_mask != 0u) ? (__ffs(static_cast<int>(incl_mask)) - 1) : 32;
                if (first_incl < first_stop) {
                    excl += warp_reduce_sum((static_cast<int>(lane) <= first_incl) ? val : 0.0f);
                    done = true;
                } else if (first_stop > 0) {
                    excl += warp_reduce_sum((static_cast<int>(lane) < first_stop) ? val : 0.0f);
                    look -= first_stop;
                } else {
                    break;
                }
            }
        }

        asm volatile("bar.sync 1, %0;" ::"n"(THREADS) : "memory");
        float v0 = lane < DATA_WARPS ? s_wsum0[lane] : 0.0f;
        float v1 = lane < DATA_WARPS ? s_wsum1[lane] : 0.0f;
        float sum = v0 + v1;
        float inc = warp_scan_incl(sum, lane);
        float tot_all = __shfl_sync(~0u, inc, DATA_WARPS - 1);
        constexpr int G = 8;
        const unsigned sub = lane % G, group = lane / G;
        float prefix = __shfl_sync(~0u, inc, (group * G + 31) % 32);
        if (!group)
            prefix = 0.f;
        float a = v0, b = v1;
#pragma unroll
        for (int off = 1; off < G; off *= 2) {
            float aa = __shfl_up_sync(~0u, a, off, G), bb = __shfl_up_sync(~0u, b, off, G);
            if (sub >= off) {
                a += aa;
                b += bb;
            }
        }
        float group_s = __shfl_sync(~0u, a, G - 1, G);
        if (lane < DATA_WARPS) {
            s_wexcl0[lane] = prefix + (a - v0);
            s_wexcl1[lane] = (prefix + group_s) + (b - v1);
        }
        if (done) {
            if (lane == 0u) {
                store_tile_state(states + static_cast<uint64_t>(tile_id) * STATE_STRIDE,
                                 pack_state(tag, 2u, excl + tot_all));
                s_bprefix = excl;
            }
        } else {
            if (lane == 0u) {
                store_tile_state(states + static_cast<uint64_t>(tile_id) * STATE_STRIDE,
                                 pack_state(tag, 1u, tot_all));
            }
            while (true) {
                uint32_t st_flag = 2u;
                float val = 0.0f;
                int64_t idx = look - static_cast<int64_t>(lane);
                if (lane >= 4u)
                    st_flag = 0u;
                else if (idx >= 0) {
                    uint64_t raw = load_tile_state(states + static_cast<uint64_t>(idx) * STATE_STRIDE);
                    uint32_t hi = static_cast<uint32_t>(raw >> 32);
                    if ((hi >> 2) == tag) {
                        st_flag = hi & 3u;
                        val = __uint_as_float(static_cast<uint32_t>(raw));
                    } else {
                        st_flag = 0u;
                    }
                }
                uint32_t not_ready = __ballot_sync(0xFFFFFFFFu, st_flag == 0u);
                uint32_t incl_mask = __ballot_sync(0xFFFFFFFFu, st_flag == 2u);
                int first_stop = (not_ready != 0u) ? (__ffs(static_cast<int>(not_ready)) - 1) : 32;
                int first_incl = (incl_mask != 0u) ? (__ffs(static_cast<int>(incl_mask)) - 1) : 32;
                if (first_incl < first_stop) {
                    excl += warp_reduce_sum((static_cast<int>(lane) <= first_incl) ? val : 0.0f);
                    break;
                }
                if (first_stop > 0) {
                    excl += warp_reduce_sum((static_cast<int>(lane) < first_stop) ? val : 0.0f);
                    look -= first_stop;
                } else {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
                    __nanosleep(128);
#endif
                }
            }
            if (lane == 0u) {
                store_tile_state(states + static_cast<uint64_t>(tile_id) * STATE_STRIDE,
                                 pack_state(tag, 2u, excl + tot_all));
                s_bprefix = excl;
            }
        }
        asm volatile("bar.arrive 2, %0;" ::"n"(THREADS) : "memory");
    }
}

inline void check_cuda(cudaError_t status) {
    if (status != cudaSuccess)
        throw std::runtime_error(cudaGetErrorString(status));
}
struct Workspace {
    uint64_t *states = nullptr;
    size_t capacity = 0;
    uint32_t epoch = 0;
    bool configured = false;
    void reserve(size_t tiles) {
        if (tiles > capacity) {
            const size_t n = tiles < 16384 ? 16384 : tiles;
            uint64_t *fresh = nullptr;
            check_cuda(cudaMalloc(&fresh, n * STATE_STRIDE * sizeof(uint64_t)));
            auto rc = cudaMemset(fresh, 0, n * STATE_STRIDE * sizeof(uint64_t));
            if (rc != cudaSuccess) {
                cudaFree(fresh);
                check_cuda(rc);
            }
            if (states)
                check_cuda(cudaFree(states));
            states = fresh;
            capacity = n;
            epoch = 0;
        }
        if (epoch >= 0x3ffffff0u) {
            check_cuda(cudaMemset(states, 0, capacity * STATE_STRIDE * sizeof(uint64_t)));
            epoch = 0;
        }
    }
    ~Workspace() {
        if (states)
            cudaFree(states);
    }
};
void dispatch(const float *in, float *out, uint64_t n) {
    if (!n)
        return;
    constexpr unsigned cluster = 2;
    const uint64_t tiles = (n / TILE_FLOATS) / cluster * cluster;
    if (!tiles) {
        scan_h100_tail_kernel<<<1, 256>>>(in, out, nullptr, n);
        return;
    }
    // Per-host-thread scratch suits the single-device H100 benchmark.
    static thread_local Workspace work;
    if (!work.configured) {
        check_cuda(
            cudaFuncSetAttribute(scan_tiles, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_BYTES));
        work.configured = true;
    }
    work.reserve(tiles);
    const uint32_t tag = ++work.epoch, grid = uint32_t(tiles);
    const uint32_t tail = grid > 352u ? grid - 352u : 0u;
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(grid);
    cfg.blockDim = dim3(THREADS);
    cfg.dynamicSmemBytes = SMEM_BYTES;
    cudaLaunchAttribute attrs[2] = {};
    attrs[0].id = cudaLaunchAttributeClusterDimension;
    attrs[0].val.clusterDim = {cluster, 1, 1};
    attrs[1].id = cudaLaunchAttributeClusterSchedulingPolicyPreference;
    attrs[1].val.clusterSchedulingPolicyPreference = cudaClusterSchedulingPolicyLoadBalancing;
    cfg.attrs = attrs;
    cfg.numAttrs = 2;
    check_cuda(cudaLaunchKernelEx(&cfg, scan_tiles, in, out, work.states, tag, tail));
    check_cuda(cudaCtxResetPersistingL2Cache());
    const uint64_t offset = tiles * TILE_FLOATS;
    if (offset < n)
        scan_h100_tail_kernel<<<1, 256>>>(in + offset, out + offset,
                                          work.states + (tiles - 1) * STATE_STRIDE, n - offset);
}
} // namespace h100_prefix
#ifndef H100_SCAN_BENCH
void prefixsum_cuda(torch::Tensor x, torch::Tensor out) {
    h100_prefix::dispatch(x.data_ptr<float>(), out.data_ptr<float>(), static_cast<uint64_t>(x.numel()));
}
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) { m.def("prefixsum_cuda", &prefixsum_cuda); }
#endif

"""


def _init_ext():
    global _EXT, _SCAN_FN
    if _SCAN_FN is None:
        from torch.utils.cpp_extension import load_inline
        _EXT = load_inline(
            name="prefixsum_h100_ext_v48_world1",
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
