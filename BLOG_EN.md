# Beating NVIDIA CUB on H100 & Reaching 90.1% Peak HBM3e Bandwidth on Blackwell B200

### *Lessons from 70+ Live CUDA/PTX Experiments on the GPU MODE Official Leaderboards*

> **Summary:** Starting from Triton baselines, I hand-tuned inline CUDA/PTX kernels on real NVIDIA Hopper (**H100 SXM5**, SM90) and Blackwell (**B200**, SM100) GPUs through the official [GPU MODE KernelBot](https://github.com/gpu-mode/reference-kernels) evaluation harness (`pmpp_v2`). Across 70+ live A/B benchmarks and leaderboard runs, all three submissions landed in the **Top 10**, including **Official `#3 / 32` on H100 `histogram_v2` (`11.38 µs` — 12.3× faster than CUDA 13.4 CUB)**, **Official `#8 / 52` on B200 `grayscale_v2` (`596.01 µs` Public / `595.94 µs` Secret — 7.21 TB/s)**, and **Official `#8 / 31` on H100 `prefixsum_v2` (`858.31 µs` — 73 µs faster than CUDA 13.4 `cub::DeviceScan`)**.

---

## 1. Official Leaderboard Results

- **Platform**: GPU MODE KernelBot (`popcorn-cli 1.3.32`, Modal live H100 & B200 runners, account `wjdrka`, verified 2026-11-29)
- **Measurement Contract**: Before every timed iteration, `eval.py` flushes L2 with a 256 MiB write (`clear_l2_cache()`) and times `custom_kernel(data)` with CUDA Events. In `leaderboard` mode, every iteration regenerates inputs from a fresh seed and verifies exact correctness (`recheck=True`) across both Public and Secret test suites.

| Leaderboard (`pmpp_v2`) | GPU | Official Rank | Public | Secret | Submission ID | vs. Triton Baseline | vs. CUDA 13.4 CUB |
|---|---|---|---|---|---|---|---|
| **`histogram_v2`** | **H100 (SM90)** | 🥉 **`#3 / 32`** | **`11.38 µs`** | **`11.38 µs`** | `#978882` | `42.61 → 11.38 µs` (**3.74×**) | `140.0 µs` (**12.3× faster**) |
| **`grayscale_v2`** | **B200 (SM100)** | 🔥 **`#8 / 52`** | **`596.01 µs`** | **`595.94 µs`** | `#978869` | `789.28 → 596.01 µs` (**7.21 TB/s**, 90.1% peak) | — |
| **`prefixsum_v2`** | **H100 (SM90)** | 🔥 **`#8 / 31`** | **`858.31 µs`** | **`859.20 µs`** | `#978823` | `1,069 → 858.31 µs` (**1.25×**) | `931.0 µs` (**`-73 µs` faster**) |

Live API endpoints:
- [`histogram_v2` (H100)](https://site--bot--dxfjds728w5v.code.run/submissions/histogram_v2/H100)
- [`grayscale_v2` (B200)](https://site--bot--dxfjds728w5v.code.run/submissions/grayscale_v2/B200)
- [`prefixsum_v2` (H100)](https://site--bot--dxfjds728w5v.code.run/submissions/prefixsum_v2/H100)

---

## 2. `histogram_v2` on H100 (SM90): `42.61 µs → 11.38 µs` (Official `#3 / 32`)

- **Workload**: `uint8[10,485,760]` (10.0 MiB, 10% single hot-bin contention; tests cover 0%–100% contention) → exact `int64[256]`
- **Hardware Floor**: `10,485,760 B / 3.35 TB/s = 3.13 µs` HBM3 SOL (+ ~2.2 µs kernel launch & grid drain)
- **Implementation**: [submissions/histogram_v2/submission.py](submissions/histogram_v2/submission.py)

### 2.1 Measured Progression on Live H100 SXM5

| Iteration | Key Architectural Change | Public / Bench | Secret | Takeaway |
|---|---|---|---|---|
| `V1` (Triton) | Block-privatized Triton kernel | `42.61 µs` | `42.43 µs` | Baseline |
| `CUB` | CUDA 13.4 `cub::DeviceHistogram` | `140.0 µs` | — | Heavy launch & multi-pass overhead at 10 MiB |
| `V5` | CUDA `uint4` + `cudaMemsetAsync(out)` | `14.15 µs` | `14.31 µs` | Second GPU kernel launch (`cudaMemsetAsync`) costs ~1.6 µs |
| `V11` | Hopper `__cluster_dims__(4,1,1)` DSMEM | `21.09 µs` | `21.13 µs` | Cluster scheduling splits across GPC boundaries into 2 waves |
| `V12` | Single-kernel lock-free `g_packed[256]` (no `cudaMemset`) | `12.74 µs` | `12.67 µs` | **`-1.63 µs`**: Eliminating the 2nd launch immediately pays off |
| `V13` | `R = 32` copies (`smem[256×32]`, `atomicAdd_block`) | `12.12 µs` | `12.06 µs` | **`-0.62 µs`**: `lane = tid & 31` eliminates all intra-warp bank conflicts |
| `V14` | 128B L2 cache-line stride (`PACKED_STRIDE=16`) + pre-zero `v0,v1,v2` prefetch | `11.72 µs` | `12.16 µs` | **`-0.40 µs`**: Removes 16-way L2 false sharing & hides SMEM zeroing behind cold HBM3 miss |
| `V33` | **`128 CTAs × 1024`** (`128×1024×5 = 655,360` exact) + 8-way rotated 128B 32-bit `ATOM.E.ADD.U32` | `11.57 µs` | `11.78 µs` | **`-0.15 µs` Public / `-0.38 µs` Secret**: Zero warp tail imbalance + 2× L2 ROP atomic throughput |
| **`V36` (Final)** | **Zero-preamble `exact128<K>` + 128-SM distributed L2 prefetch + pipelined `v3/v4` + tree reduction** | **`11.38 µs`** | **`11.38 µs`** | **`-0.19 µs` Public / `-0.40 µs` Secret**: **Official `#3 / 32`** (passes NVIDIA CCCL architect `badelsteinlelbach` at `11.66 µs` and `#4` `Sam` at `11.46 µs`) |

### 2.2 What Failed (and Why It Mattered)

- **Hopper DSMEM Cluster (`V17`, `__cluster_dims__(2,1,1)`) — `38.1 µs` mean (`2.53 ms` worst)**: Co-scheduling spikes on multi-tenant Modal H100 nodes destroyed mean latency; even best-case (`12.5 µs`) was slower than single-CTA `g_packed`.
- **Zero-bin-atomic partials + `__threadfence()` (`V18`) — `13.9 µs` (`+2.2 µs`)**: The `__threadfence()` drain + single-counter serialization across 132 CTAs was slower than 256 independent cache-line-isolated L2 atomics.
- **2-Pass Zero-Atomic Hot-L2 Reduction (`V28`) — `14.3 µs` (`+2.5 µs`)**: Back-to-back kernel launch overhead (~2.5 µs) cannot beat a single-pass epilogue on a ~11 µs kernel.
- **2-Stage 1D TMA Bulk Load (`V23`) — `13.34 µs`**: For only 79 KiB/SM, `mbarrier` setup and extra sync stages cost more than raw `__ldg(uint4)`.
- **Zero-Atomic 128 KiB Thread-Private `4×uint8` SMEM (`V31`, `s_hist[64][512]`) — `14.63 µs`**: Completely eliminated `ATOMS.ADD` and evil-value serialization with 0 bank conflicts, yet zeroing + SWAR-reducing 128 KiB SMEM and extra shift/mask ALU ops cost `+2.9 µs` over `32 KiB R=32 atomicAdd_block`.
- **16 KiB `R=16` (`V24`, `11.95 µs`) & 16 KiB Packed `2×uint16` `R=32` (`V32`, `12.30 µs`)**: `R=16` introduced 2-way intra-warp bank conflicts; packed 16-bit added a per-byte `SEL` (`(b & 1) ? 0x10000 : 1`) whose ALU cost outweighed halving SMEM zero/reduce.

### 2.3 Why `V36` Broke Into Top 3 (`11.38 µs`)

```cpp
// Exact 2 MiB-multiple fast path: 128 CTAs x 1024 threads x K uint4 (K=5 -> 10,485,760B exact!)
// Zero branches, zero loops, zero 64-bit tile division before Cycle-0 HBM3 loads.
const uint4 v0 = __ldg(cta_in4);
const uint4 v1 = __ldg(cta_in4 + THREADS);
const uint4 v2 = __ldg(cta_in4 + 2 * THREADS);

smem4[idx] = zero4;
smem4[idx + THREADS] = zero4;
__syncthreads();

const uint4 v3 = __ldg(cta_in4 + 3 * THREADS);
accum_u4_r32(smem_lane, v0);
const uint4 v4 = __ldg(cta_in4 + 4 * THREADS);
accum_u4_r32(smem_lane, v1);

// Distributed L2 prefetch: 2 lines per CTA across all 128 SMs (eliminates block-0 straggler!)
if (idx < 2u) {
    asm volatile("prefetch.global.L2 [%0];" :: "l"(packed32 + (((bid << 1) | idx) << 5)));
} else if (idx == 2u && bid < 16u) {
    asm volatile("prefetch.global.L2 [%0];" :: "l"(out + (bid << 4)));
}
```

1. **Why 128 CTAs beat 132 CTAs on a 132-SM H100**: With 132 CTAs on `655,360` `uint4`s, every CTA gets `4,960`–`4,992` `uint4`s, so **27 of 32 warps still execute 5 iterations** while 5 warps sit idle on iteration 5 (`has5` branch + tail imbalance). Using **128 CTAs** yields `128 × 1024 × 5 = 655,360` *exactly* — the exact same 5-iteration critical path, zero branches, zero loops, zero 64-bit tile division, and 4 fewer CTAs contending on `g_packed32`.
2. **Fixing the Single-SM Prefetch Straggler (`-0.19 µs` Public / `-0.40 µs` Secret)**: In `V33`, `blockIdx.x == 0` alone issued all 256 `prefetch.global.L2` instructions before its own data loads, stalling SM 0's LSU queue and making CTA 0 the grid straggler. Distributing **2 cache lines per CTA across all 128 SMs** mid-loop eliminated the straggler and collapsed the Public/Secret spread to `0.003 µs` (`11.380` vs `11.383 µs`).
3. **8-Way Block-Rotated 128B-Padded 32-Bit Lock-Free Epilogue**: Packing `[count(8b) | sum(24b)]` into a single `uint32_t` at 128B stride (`bin << 5`, valid whenever `n <= 16,777,215` and `grid <= 256`, with automatic 64-bit fallback) doubles L2 ROP atomic throughput vs. 64-bit, while rotating `bin = (idx + ((bid & 7) << 5)) & 255` spreads burst atomic traffic 8-way across L2 slices.

---

## 3. `grayscale_v2` on B200 (SM100): `789.28 µs → 596.01 µs` (Official `#8 / 52`, Secret `595.94 µs`)

- **Workload**: `float32[16384, 16384, 3]` (3.0 GiB read) → `float32[16384, 16384]` (1.0 GiB write) = **4.0 GiB** total (`Y = 0.2989 R + 0.5870 G + 0.1140 B`)
- **Achieved Effective Bandwidth**: `4,294,967,296 B / 596.01 µs = 7.21 TB/s` (**90.1% of B200's 8.0 TB/s peak HBM3e bandwidth**)
- **Implementation**: [submissions/grayscale_v2/submission.py](submissions/grayscale_v2/submission.py)

### 3.1 Measured Progression on Live Blackwell B200

| Iteration | Key Architectural Change | Public / Bench | Secret | Takeaway |
|---|---|---|---|---|
| `V1` (Triton) | Default Triton RGB→Gray | `789.28 µs` | `788.35 µs` | Baseline |
| `V1-CUDA` | 128-bit SMEM transpose | `622.94 µs` | `622.94 µs` | `-166 µs` moving to native CUDA |
| `V3` | Zero-SMEM `ld.global.cs.v8.b32` (stride 96B) | `605.96 µs` | `605.20 µs` | Blackwell 256-bit `v8.b32`, bottlenecked by 3-way strided loads |
| `V10` | 1D TMA (`48K+16K`) + `L2::evict_first` (Load+Store) | `606.81 µs` | `606.57 µs` | `L2::evict_first` hurt by **`+8.8 µs`** on B200 |
| `V11` | 1D TMA (`48K+16K`, 3 CTA/SM) + default L2 + `float4` | `598.03 µs` | `596.77 µs` | Dropping `evict_first` saved `-8.8 µs` |
| `V17/V19/V20` | Persistent 2-stage full-duplex TMA (`444`/`296` CTAs) | `618–628 µs` | — | Static persistent CTAs hurt by `+20–30 µs` vs. GigaThread dynamic scheduling across B200's dual-die / 8-stack HBM3e |
| `V21` | 1D TMA (`36K+12K`, 4 CTA/SM) + default L2 | `598.10 µs` | `598.81 µs` | All single-step 1D TMA variants plateaued at `598.0 µs` |
| `V22` | 100%-coalesced `v8.b32` + XOR swizzle (`__launch_bounds__(256,8)`) | `750.95 µs` | `763.02 µs` | Forcing 8 CTAs/SM capped regs at 32 → heavy local-memory spill |
| `V24` | `V22` fixed (`__launch_bounds__(256,4)`, 0 spill) + `ld.cs.v8` | `600.0 µs` | — | Fixing spill recovered **`-151 µs`** |
| `V25` | `V24` with `.cs` removed (`ld.global.v8.b32`, 2-step) | `597.94 µs` | `598.02 µs` | Broke past the `598.03 µs` TMA wall |
| **`V26` (Final)** | **1-step 100%-coalesced `ld.global.nc.v8.b32` + zero-conflict XOR-swizzled warp SMEM + `st.global.v8.b32`** | **`596.01 µs`** | **`595.94 µs`** | **Official `#8 / 52`** (Secret beats tied `#5–#7` at `595.96 µs`; zero TMA, zero `__syncthreads()`, zero loops) |

### 3.2 Zero-Padding, Zero-Bank-Conflict XOR Swizzle for Blackwell 256-Bit `v8.b32`

Each warp (32 lanes) loads 256 pixels = `96` contiguous `u32x8` vectors (`3 KiB` = `192` `float4`s) using three 100%-coalesced `ld.global.nc.v8.b32` instructions (`offset + 0`, `+32`, `+64`). Writing those into warp-private SMEM (`float4 s_rgb4[8][192]`, `24 KiB` total) requires **stride-2 `STS.128`** stores, while reading 24 contiguous RGB floats per lane requires **stride-6 `LDS.128`** loads.

Applying a single-cycle, zero-padding XOR bijection:

```cpp
__device__ __forceinline__ uint32_t swz(uint32_t i) {
    return i ^ ((i >> 3) & 1u);
}
```

maps `[0..191]` bijectively onto `[0..191]` and achieves **0.00% bank conflicts on BOTH sides**:
- **`STS.128` (`i = 2 * lane`, `lane = 0..7`)**: `swz(i) mod 8 = {0, 2, 4, 6, 1, 3, 5, 7}` — all 8 128-bit bank groups hit once.
- **`LDS.128` (`i = 6 * lane + k`, `lane = 0..7`, `k ∈ {0..5}`)**: every single `k` yields a full permutation of `{0, 1, 2, 3, 4, 5, 6, 7}`. Because `6 × 8 = 48 ≡ 0 (mod 16)`, all four warp phases (`lane = 0..7`, `8..15`, `16..23`, `24..31`) have identical `mod 16` residues and are **100% conflict-free**.

Because every warp operates exclusively inside its own 3 KiB slice, the kernel needs **no CTA `__syncthreads()`, no `mbarrier`, no `fence.proxy.async`, no TMA, and no loop** — just one `__syncwarp()` and a single coalesced 256-bit `st.global.v8.b32`.

---

## 4. `prefixsum_v2` on H100 (SM90): `1,069 µs → 858.31 µs` (Official `#8 / 31`)

- **Workload**: `float32[268,435,456]` (1.0 GiB read + 1.0 GiB write = 2.0 GiB) Inclusive Scan
- **Achieved Effective Bandwidth**: `2.50 TB/s` (**`-73 µs` faster than CUDA 13.4 `cub::DeviceScan`** at `931 µs`)
- **Implementation**: [submissions/prefixsum_v2/submission.py](submissions/prefixsum_v2/submission.py)

### 4.1 Measured Progression on Live H100 SXM5

| Iteration | Key Architectural Change | H100 Score | Takeaway |
|---|---|---|---|
| `V1` (Triton) | 2-Pass Triton scan | `1,069 µs` | Extra global memory round-trip |
| `V3` | Single-pass decoupled lookback (`TILE=8192`) | `950 µs` | Register spills + 32,768-tile state array |
| `CUB` | CUDA 13.4 `cub::DeviceScan::InclusiveSum` | `931 µs` | Official NVIDIA library baseline |
| `V5` | `TILE=16384` + `st.global.cs` | `902.9 µs` | Beat CUB (`-28 µs`) |
| `V7 / V8` | 1D TMA / Warp-Specialized 3-stage TMA | `1,042–1,108 µs` | Low occupancy + unnecessary SMEM traffic |
| `V9` | `TILE=16384`, default WB stores + 40-shuffle scan | `888 µs` | Removing `.cs` stores saved **`-15 µs`** |
| `V11` | `V9` + full lookback/warp-scan overlap | `885 µs` (`875` best) | Overlaps Warp 0 lookback with Warps 1..31 local scan |
| **`V10` (Final)** | **`TILE=32768` (8,192 tiles, 64 KiB `g_state`) + 132B zero-SMEM + 64-bit epoch state + full overlap** | **`858.31 µs` Public / `859.20 µs` Secret** | **Official `#8 / 31`**, **`-73 µs` faster than CUDA 13.4 CUB** |

### 4.2 Key Engineering Decisions

1. **32,768-Float Register-Resident Tiles (`1024 threads × 8 float4`) + 132-Byte Zero-SMEM**: Cuts total tiles for 268M elements to just **8,192** (`64 KiB` `g_state` fits completely inside H100's 50 MiB L2). Data stays in registers `r0..r7`; SMEM only stores `s_warp_vals[32]` and `s_tile_prefix` (132 bytes).
2. **64-Bit Single-Word Epoch-Tagged State (`[epoch(30b) | flag(2b) | fp32(32b)]`)**: Incrementing `++g_epoch` on the host eliminates per-launch `cudaMemsetAsync`. Warp 0 polls via `ld.acquire.gpu.global.u64` / `st.release.gpu.global.u64` with `nanosleep.u32 32` backoff after 3 spins.
3. **Full Lookback ↔ Local Scan Overlap**: Before Barrier 1, each warp computes only a 5-deep tree reduction (`wsum`). While **Warp 0** runs decoupled lookback across `g_state`, **Warps 1..31 concurrently complete their 8-chunk `warp_scan_chunk(r0..r7)`** using 40 shuffles per warp (`lane_excl = s - v.w`).

---

## 5. Six Empirical Hardware Laws Verified on Live H100 & B200 Silicon

1. **`.L2::256B` hurt consistently on both H100 and B200 (`+8–12 µs`)** across all three kernels (`histogram_v2`, `grayscale_v2`, `prefixsum_v2`).
2. **`.cs` / `L2::evict_first` hurt streaming bandwidth on B200 and H100 stores (`+6.5–15 µs`)**: Dropping `L2::evict_first` saved `-8.8 µs` on B200 TMA (`V10→V11`), switching `.cs → .nc` saved `-4.0 µs` on B200 `v8.b32` (`V24→V26`), and dropping `.cs` stores saved `-15 µs` on H100 `prefixsum_v2` (`V5→V9`).
3. **Blackwell 256-bit `ld.global.nc.v8.b32` + conflict-free XOR swizzle beats 1D TMA on elementwise RGB→Gray**: Eliminating TMA setup, `mbarrier`, and CTA barriers broke the `598.0 µs` TMA floor down to `596.01 µs` (`7.21 TB/s`).
4. **Static persistent CTAs lose `+20–30 µs` on B200's dual-die / 8-stack HBM3e**: Letting Blackwell's GigaThread scheduler dynamically distribute single-step CTAs preserves uniform bandwidth across both dies and all 8 HBM3e stacks.
5. **On ~10 µs H100 kernels, any 2nd kernel launch or `__threadfence()` is fatal**: `cudaMemsetAsync` (`+1.6 µs`), `__threadfence()` + partials (`+2.2 µs`), and 2-pass (`+2.5 µs`) all lost decisively to a single-pass 128B-padded 32-bit lock-free epilogue.
6. **Zero-imbalance `128`-CTA tiling + distributed L2 prefetch beats full-SM `132`-CTA tiling**: Leaving 4 SMs idle to eliminate warp tail imbalance, branches, loops, and a single-SM prefetch straggler dropped H100 `histogram_v2` from `11.72 µs → 11.38 µs` (`#7 → #3`).
