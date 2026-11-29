# World `#2` on H100 `histogram_v2`, Beating CUDA 13.4 CUB by 86 µs, and 90.1% Peak HBM3e on Blackwell B200

### *Lessons from 110+ Live CUDA/PTX Experiments on the GPU MODE Official Leaderboards*

> **Summary:** Starting from Triton baselines, I hand-tuned inline CUDA/PTX kernels on real NVIDIA Hopper (**H100 SXM5**, SM90) and Blackwell (**B200**, SM100) GPUs through the official [GPU MODE KernelBot](https://github.com/gpu-mode/reference-kernels) evaluation harness (`pmpp_v2`). Across 110+ live A/B benchmarks and official leaderboard runs, all three submissions landed in the **Top 8**, led by **Official `#2 / 32` in the world on H100 `histogram_v2` (`11.200 µs` — 12.5× faster than CUDA 13.4 CUB)**, **Official `#8 / 52` on B200 `grayscale_v2` (`596.011 µs` Public / `595.94 µs` Secret — 7.21 TB/s)**, and **Official `#8 / 31` on H100 `prefixsum_v2` (`845.207 µs` Public / `829 µs` best — 85.8 µs faster than CUDA 13.4 `cub::DeviceScan`)**.

---

## 1. Official Leaderboard Results

- **Platform**: GPU MODE KernelBot (`popcorn-cli 1.3.32`, Modal live H100 & B200 runners, account `wjdrka`, verified 2026-11-29)
- **Measurement Contract**: Before every timed iteration, `eval.py` flushes L2 with a 256 MiB write (`clear_l2_cache()`) and times `custom_kernel(data)` with CUDA Events. In `leaderboard` mode, every iteration regenerates inputs from a fresh seed and verifies exact correctness (`recheck=True`) across both Public and Secret test suites.

| Leaderboard (`pmpp_v2`) | GPU | Official Rank | Public | Secret | Submission ID | vs. Triton Baseline | vs. CUDA 13.4 CUB |
|---|---|---|---|---|---|---|---|
| **`histogram_v2`** | **H100 (SM90)** | 🥈 **`#2 / 32`** | **`11.200 µs`** | **`11.334 µs`** | `#978947` | `42.61 → 11.200 µs` (**3.80×**) | `140.0 µs` (**12.5× faster**) |
| **`grayscale_v2`** | **B200 (SM100)** | 🔥 **`#8 / 52`** | **`596.011 µs`** | **`595.94 µs`** | `#978869` | `789.28 → 596.011 µs` (**7.21 TB/s**, 90.1% peak) | — |
| **`prefixsum_v2`** | **H100 (SM90)** | 🔥 **`#8 / 31`** | **`845.207 µs`** | **`846.740 µs`** (`829 µs` best) | `#978974` | `1,069 → 845.207 µs` (**1.26×**) | `931.0 µs` (**`-85.8 µs` faster**) |

Live API endpoints:
- [`histogram_v2` (H100)](https://site--bot--dxfjds728w5v.code.run/submissions/histogram_v2/H100)
- [`grayscale_v2` (B200)](https://site--bot--dxfjds728w5v.code.run/submissions/grayscale_v2/B200)
- [`prefixsum_v2` (H100)](https://site--bot--dxfjds728w5v.code.run/submissions/prefixsum_v2/H100)

---

## 2. `histogram_v2` on H100 (SM90): `42.61 µs → 11.200 µs` (Official `#2 / 32`)

- **Workload**: `uint8[10,485,760]` (10.0 MiB, 10% single hot-bin `evil_value` contention; tests cover 0%–100% contention) → exact `int64[256]`
- **Hardware Floor**: `10,485,760 B / 3.35 TB/s = 3.13 µs` HBM3 SOL (+ ~2.2 µs kernel launch & grid drain)
- **Implementation**: [submissions/histogram_v2/submission.py](submissions/histogram_v2/submission.py)

### 2.1 Measured Progression on Live H100 SXM5

| Iteration | Key Architectural Change | Public / Bench | Secret | Takeaway |
|---|---|---|---|---|
| `V1` (Triton) | Block-privatized Triton kernel | `42.61 µs` | `42.43 µs` | Baseline |
| `CUB` | CUDA 13.4 `cub::DeviceHistogram` | `140.0 µs` | — | Heavy launch & multi-pass overhead at 10 MiB |
| `V5` | CUDA `uint4` + `cudaMemsetAsync(out)` | `14.15 µs` | `14.31 µs` | Second GPU kernel launch (`cudaMemsetAsync`) costs ~1.6 µs |
| `V12` | Single-kernel lock-free `g_packed[256]` (no `cudaMemset`) | `12.74 µs` | `12.67 µs` | **`-1.63 µs`**: Eliminating the 2nd launch immediately pays off |
| `V13` | `R = 32` copies (`smem[256×32]`, `atomicAdd_block`) | `12.12 µs` | `12.06 µs` | **`-0.62 µs`**: `lane = tid & 31` eliminates all intra-warp bank conflicts |
| `V14` | 128B L2 cache-line stride + pre-zero `v0..v2` prefetch | `11.72 µs` | `12.16 µs` | **`-0.40 µs`**: Removes 16-way L2 false sharing & hides SMEM zeroing |
| `V33` | **`128 CTAs × 1024`** (`128×1024×5 = 655,360` exact) + 8-way rotated 128B U32 `ATOM.E.ADD` | `11.57 µs` | `11.78 µs` | Zero warp tail imbalance + 2× L2 ROP atomic throughput |
| `V36` | Zero-preamble `exact128<K>` + 128-SM distributed L2 prefetch | `11.380 µs` | `11.383 µs` | **Official `#3 / 32`** (passed NVIDIA CCCL architect `badelsteinlelbach` `11.66 µs` & `#4 Sam` `11.46 µs`) |
| `V45` | **All-5 non-volatile `ld.global.cs.v4.u32` issued at Cycle 0** + early L2 prefetch | `11.274 µs` | **`11.252 µs`** | **`-0.106 µs` Public / `-0.131 µs` Secret**: **Climbed to Official `#2 / 32`** (passed `salad` at `11.286 µs`!) |
| **`V47` (Final)** | **`V45` + 128-way unique bin rotation `((bid & 7) << 5) \| ((bid >> 3) << 1)`** | **`11.200 µs`** | **`11.334 µs`** | **Official `#2 / 32` in the world** — spreads all 128 CTAs across unique starting bins in L2 |

### 2.2 What Failed (and Why It Mattered)

- **Hopper DSMEM Clusters (`V11`, `V17`, `V43` `16×8` cluster) — `16.49–38.1 µs`**: Cluster launch + 2× `barrier.cluster` + co-scheduling stalls added `+5–26 µs`.
- **Fewer CTAs (`V40`/`V44` `80 CTAs`, `V41` `107 CTAs`) — `11.34–11.49 µs` Public, `11.49–11.81 µs` Secret**: Leaving SMs idle reduced global L2 atomics slightly (`10.7 µs` best on low-contention Public), but increased per-CTA byte volume and hurt Secret contention severely.
- **Full-SM `132 CTAs` (`V54`) — `12.24 µs` (`+1.04 µs`)**: `655,360 / 132 = 4,964.85` `uint4`s/CTA broke 128B cache-line alignment (`4964 × 16 = 79,424 B`, `mod 128 = 64`) and forced a predicated 5th load.
- **More CTAs (`V51` `256 CTAs × 512T`, 2 CTA/SM) — `11.6 µs`**: Halved inter-warp SMEM contention, but doubled global L2 atomics (`128 → 256` per bin).
- **2-Tier L2 Atomic Trees (`V42` `8×16`, `V52` `4×32`) — `11.8–11.9 µs`**: Because `eval.py` flushes L2 before every run, expanding the lock-free workspace from `32 KiB → 160 KiB` added cold HBM3 fetch latency that exceeded the reduction in L2 atomic contention.
- **Zero-Atomic Alternatives (`V31` SWAR `14.63 µs`, `V53` 128 KiB per-thread `uint8` + `dp4a.u32.u32` `14.1 µs`, `V50` warp-private `__match_any_sync` `81.7 µs`)**: `V53` achieved 100% immunity to `evil_value` contention with zero bank conflicts (`bank = lane`, byte-masked `STS.U8`), proving mathematically how close `128 KiB` zeroing + `32 × LDS.128` gets, while `MATCH.ANY` (`V50`) suffered massive Hopper emulation overhead.
- **`R = 64` (`V48`, `11.4 µs`), `R = 16` (`V24`, `11.95 µs`), `512T` collaborative epilogue (`V49`, `12.1 µs`), `red.shared` (`V46`, `12.37 µs` Secret)**: `32 KiB R=32` `atomicAdd_block` + `256T` epilogue remained the sharpest point across both Public and Secret suites.

### 2.3 Why `V47` Reached Official `#2 / 32` (`11.200 µs`)

```cpp
// All 5 streaming 128-bit loads issued at Cycle 0 (non-volatile asm -> full MLP across HBM3!)
const uint4 v0 = ld_cs_u4(cta_in4);
const uint4 v1 = ld_cs_u4(cta_in4 + THREADS);
const uint4 v2 = ld_cs_u4(cta_in4 + 2 * THREADS);
const uint4 v3 = ld_cs_u4(cta_in4 + 3 * THREADS);
const uint4 v4 = ld_cs_u4(cta_in4 + 4 * THREADS);

smem4[idx] = zero4;
smem4[idx + THREADS] = zero4;
__syncthreads();

// Distributed L2 prefetch: 2 lines/CTA across all 128 SMs right after SMEM zeroing
if (idx < 2u) {
    asm volatile("prefetch.global.L2 [%0];" :: "l"(packed32 + (((bid << 1) | idx) << 5)));
} else if (idx == 2u && bid < 16u) {
    asm volatile("prefetch.global.L2 [%0];" :: "l"(out + (bid << 4)));
}

// Epilogue: 128-way unique bin rotation spreads all 128 CTAs onto distinct L2 slices!
const unsigned int rot = ((bid & 7u) << 5) | ((bid >> 3) << 1);
const unsigned int bin = (idx + rot) & 255u;
```

1. **All-5 Cycle-0 `ld.global.cs.v4.u32` (Non-Volatile)**: Switching `v0..v4` to streaming `.cs` loads (avoiding L2 pollution against `g_packed32`) and firing all five 128-bit requests at Cycle 0 overlapped the entire 10 MiB cold HBM3 fetch latency with SMEM zeroing and `__syncthreads()`.
2. **128-Way Unique Bin Rotation (`V45 → V47`, `11.274 → 11.200 µs`)**: Upgrading `V36`'s 8-way rotation to `((bid & 7) << 5) | ((bid >> 3) << 1)` assigns every one of the 128 CTAs a distinct even starting bin in `[0..254]`, smoothing the global `ATOM.E.ADD.U32` wave across all H100 L2 slices.

---

## 3. `grayscale_v2` on B200 (SM100): `789.28 µs → 596.011 µs` (Official `#8 / 52`, Secret `595.94 µs`)

- **Workload**: `float32[16384, 16384, 3]` (3.0 GiB read) → `float32[16384, 16384]` (1.0 GiB write) = **4.0 GiB** total (`Y = 0.2989 R + 0.5870 G + 0.1140 B`)
- **Achieved Effective Bandwidth**: `4,294,967,296 B / 596.011 µs = 7.21 TB/s` (**90.1% of B200's 8.0 TB/s peak HBM3e bandwidth**)
- **Implementation**: [submissions/grayscale_v2/submission.py](submissions/grayscale_v2/submission.py)

### 3.1 Measured Progression on Live Blackwell B200 (23+ Variants Swept)

| Iteration | Key Architectural Change | Public / Bench | Secret | Takeaway |
|---|---|---|---|---|
| `V1` (Triton) | Default Triton RGB→Gray | `789.28 µs` | `788.35 µs` | Baseline |
| `V1-CUDA` | 128-bit SMEM transpose | `622.94 µs` | `622.94 µs` | `-166 µs` moving to native CUDA |
| `V11` / `V21` / `V35` | 1D TMA (`48K+16K` / `36K+12K` / 2-stage TMA+`st.v8`) | `598.0–608.2 µs` | `596.8 µs` | All single-step TMA variants hit a `598.0 µs` floor |
| `V17–V20` / `V34` / `V44` | Persistent TMA / persistent `592`-CTA `v8` | `618–666 µs` | — | Persistent grids lose `+20–70 µs` vs. Blackwell GigaThread dynamic CTA distribution across dual-die 8-stack HBM3e |
| `V22` / `V36` / `V47` | `6–8 CTAs/SM` (`256T`), `128T` `8 CTAs/SM` (`V45`), `512T` `2 CTAs/SM` (`V37`) | `598.6–751 µs` | `598.8–599.4 µs` | `256T × 4 CTAs/SM` is the exact Blackwell sweet spot |
| `V38` / `V40` / `V42` / `V43` / `V46` / `V48` | Zero-SMEM `float4` (`602`), `.cg` (`598`), no-`.nc` (`598`), `50%` carveout (`599`), `st.global.cs.v8` (`598.1`), `u32` exact (`600.4`) | `598.1–602.0 µs` | `598.1–598.8 µs` | Confirmed default carveout, `.nc` loads, native `wb` stores, and 64-bit `IMAD.WIDE` pointer math are all strictly optimal |
| **`V26` (Final)** | **1-step 100%-coalesced `ld.global.nc.v8.b32` + zero-conflict XOR-swizzled warp SMEM + `st.global.v8.b32`** | **`596.011 µs`** | **`595.94 µs`** | **Official `#8 / 52`** (Secret beats tied `#5–#7` at `595.957 µs`; zero TMA, zero `__syncthreads()`, zero loops) |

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
- **`LDS.128` (`i = 6 * lane + k`, `lane = 0..7`, `k ∈ {0..5}`)**: every single `k` yields a full permutation of `{0, 1, 2, 3, 4, 5, 6, 7}`. Because `6 × 8 = 48 ≡ 0 (mod 16)`, all four warp phases (`lane = 0..7`, `8..15`, `16..23`, `24..31`) are **100% conflict-free**.

Because every warp operates exclusively inside its own 3 KiB slice, the kernel needs **no CTA `__syncthreads()`, no `mbarrier`, no `fence.proxy.async`, no TMA, and no loop** — just one `__syncwarp()` and a single coalesced 256-bit `st.global.v8.b32`.

---

## 4. `prefixsum_v2` on H100 (SM90): `1,069 µs → 845.207 µs` (`829 µs` best, Official `#8 / 31`)

- **Workload**: `float32[268,435,456]` (1.0 GiB read + 1.0 GiB write = 2.0 GiB) Inclusive Scan
- **Achieved Effective Bandwidth**: `2.54 TB/s` mean / `2.59 TB/s` best (**`-85.8 µs` faster than CUDA 13.4 `cub::DeviceScan`** at `931 µs`)
- **Implementation**: [submissions/prefixsum_v2/submission.py](submissions/prefixsum_v2/submission.py)

### 4.1 Measured Progression on Live H100 SXM5

| Iteration | Key Architectural Change | H100 Score | Takeaway |
|---|---|---|---|
| `V1` (Triton) | 2-Pass Triton scan | `1,069 µs` | Extra global memory round-trip |
| `CUB` (`V29`) | Cached CUDA 13.4 `cub::DeviceScan::InclusiveSum` (`int64` offset) | `931–932 µs` | Official NVIDIA library baseline |
| `V15` / `V16` / `V20` | `256T 3CTA 8K` (`922`), `512T 2CTA 16K` (`884`), `544T 16+1 16K` (`879.8`) | `879.8–922 µs` | Larger register tiles monotonically reduce lookback & launch overhead |
| `V17–V19` / `V22` / `V24` / `V27` / `V32` | Persistent TMA (`1,128–1,258`), persistent `cp.async` 2-stage (`1,126`), persistent double-buf regs (`1,047`), multi-CTA TMA (`990`), SMEM transpose (`1,011`) | `990–1,258 µs` | Persistent `tile += 132` wave-locking and SMEM roundtrips lost decisively to non-persistent register-resident tiles |
| `V30` / `V33` / `V34` / `V35` | `48K VEC4=12` reg spill (`1,438`), `15+1 st.global.cs` (`1,241`), `64K` SMEM+reg hybrid (`1,148`), Cycle-0 `atomicAdd` tile counter (`1,297`) | `1,148–1,438 µs` | Proved hard 64-reg spill cliff, `st.global.cs` penalty, and Cycle-0 atomic serialization cost |
| `V10` | `TILE=32768` (`32` warps, Warp 0 lookback + Warps `1..31` overlap, `132 B` SMEM) | `858.31 µs` | Previous PB (`-73 µs` vs. CUB), still had post-barrier Warp-0 scan & reg pressure |
| **`V28` (Final)** | **`31+1` Warp-Specialized (`31` Data Warps + `1` Dedicated Lookback Warp 31), `TILE=31,744`, zero register spill, Cycle-0 L2 state prefetch** | **`845.207 µs` Public / `846.740 µs` Secret (`829 µs` best)** | **`-13.1 µs` over `V10`, `-85.8 µs` vs. CUDA 13.4 CUB** (best run beats `#7 mreso` `831.46 µs`) |

### 4.2 Why `31+1` Warp Specialization (`V28`) Broke the `858 µs` Wall

1. **Disjoint Register Live Ranges (`ZERO` Register Spill)**: In `V10`, Warp 0 executed *both* data loads (`r[0..7]` = 32 floats) and decoupled lookback, forcing `nvcc` to allocate lookback registers across the whole CTA and pushing `1024`-thread CTAs past the 64-register boundary. Separating **Warp 31** as a pure Lookback Warp with zero `r[0..7]` variables kept data warps `0..30` cleanly under 64 registers (`~44` regs -> **0 spill**).
2. **Zero Post-Barrier Warp-0 Scan**: Because Warp 31 owns no data tile, all 31 data warps finish `warp_scan_chunk(r0..r7)` *in parallel* with Warp 31's lookback and immediately execute coalesced `STG.128` stores after Barrier 2 — eliminating `V10`'s post-barrier Warp-0 straggler tail.
3. **Cycle-0 Predecessor L2 Prefetch**: While data warps wait on cold `x` HBM3 loads, Warp 31 immediately prefetches `state[tile_id - 1 - lane]` into L2 before Barrier 1.

---

## 5. Seven Empirical Hardware Laws Verified on Live H100 & B200 Silicon

1. **`.L2::256B` prefetch hints hurt streaming workloads on both H100 and B200 (`+3–12 µs`)** across all three kernels (`histogram_v2`, `grayscale_v2`, `prefixsum_v2`).
2. **`st.global.cs` destroys HBM write-combining bandwidth on both H100 and B200**: On B200 `grayscale_v2`, isolating `st.global.cs.v8.b32` (`V46`) cost `+2.1 µs` vs. default `wb` (`V26`); on H100 `prefixsum_v2`, `st.global.cs` + `L2::256B` (`V33`) cost `+360 µs`. Conversely, **read-only** `ld.global.cs.v4.u32` *helped* H100 `histogram_v2` (`V36 → V45`) because keeping streaming input reads out of L2 protected `g_packed32` atomics.
3. **Blackwell 256-bit `ld.global.nc.v8.b32` + conflict-free XOR swizzle beats 1D TMA on elementwise RGB→Gray**: Eliminating TMA setup, `mbarrier`, and CTA barriers broke the `598.0 µs` TMA floor down to `596.011 µs` (`7.21 TB/s`).
4. **Static persistent CTAs lose decisively on both B200 dual-die HBM3e and H100 decoupled-lookback scans**: Persistent `grayscale_v2` lost `+20–70 µs` vs. GigaThread single-step dispatch, while persistent `tile += 132` `prefixsum_v2` (`V19`, `V27`, `V32`) lost `+200–280 µs` due to wave-locked SM serialization.
5. **On ~11 µs H100 kernels, cold-L2 workspace size and 2nd launches are lethal**: `cudaMemsetAsync` (`+1.6 µs`), 2-tier L2 atomic workspaces (`160 KiB`, `+0.6 µs`), and 2-pass (`+2.5 µs`) all lost to a single-pass `32 KiB` 128B-padded 32-bit lock-free epilogue with 128-way unique bin rotation.
6. **Zero-imbalance `128`-CTA aligned tiling beats full-SM `132`-CTA tiling (`11.20 µs` vs. `12.24 µs`)**: Exact 128B-aligned 5-load tiling with 4 SMs idle beat unaligned 132-CTA tiling by `-1.04 µs`.
7. **Disjoint register live ranges (`31+1` warp specialization) beat uniform 32-warp CTAs (`858 → 845 µs`)**: Dedicating 1 warp exclusively to decoupled lookback eliminates both register spilling and post-barrier straggler scans, while Cycle-0 `atomicAdd` tile counters (`+452 µs`) serialize all 132 SMs before HBM reads even begin.
