# NVIDIA H100 (SM90) & B200 (SM100) 실기 CUDA/PTX 커널 최적화 기록: GPU MODE 공식 리더보드 3종 Top 3 · Top 10 달성기

> **TL;DR** — Triton 베이스라인에서 출발해 NVIDIA Hopper(H100 SXM5)와 Blackwell(B200) 실기 위에서 70회 이상의 가설·실측 A/B 실험을 거쳐, **GPU MODE KernelBot 공식 공개 리더보드 3개 종목 전부 Top 10 이내(`histogram_v2` H100 공식 3위, `grayscale_v2` B200 공식 8위, `prefixsum_v2` H100 공식 8위)**에 진입했습니다. 세 커널 모두 CUDA 13.4 공식 `CUB`/`CCCL` 기준치를 큰 폭으로 상회합니다.

---

## 1. 최종 공식 리더보드 성적표

- **측정 일시**: 2026-11-29 KST (`popcorn-cli 1.3.32`, 계정 `wjdrka`, Modal 실기 H100 / B200)
- **평가 계약**: 매 반복 전 `clear_l2_cache()`(256 MiB 쓰기) 수행 후 CUDA Event 구간 측정, `leaderboard` 모드에서는 매 반복 새 시드로 입력 재생성 + 전수 정합성 검증(`recheck=True`).
- **공개 리더보드 API**: `https://site--bot--dxfjds728w5v.code.run/submissions/{leaderboard}/{gpu}`

| 리더보드 (`pmpp_v2`) | GPU | 공식 순위 | Public | Secret | Submission ID | 초기 Triton 대비 | 공식 CUDA 13.4 CUB 대비 |
|---|---|---|---|---|---|---|---|
| **`histogram_v2`** | **NVIDIA H100** | 🥉 **`#3 / 32`** | **`11.38 µs`** | **`11.38 µs`** | `#978882` | `42.61 → 11.38 µs` (**3.74×**) | `140.0 µs` 대비 **12.3×** |
| **`grayscale_v2`** | **NVIDIA B200** | 🔥 **`#8 / 52`** | **`596.01 µs`** | **`595.94 µs`** | `#978869` | `789.28 → 596.01 µs` (**7.21 TB/s**, 피크 90.1%) | — |
| **`prefixsum_v2`** | **NVIDIA H100** | 🔥 **`#8 / 31`** | **`858.31 µs`** | **`859.20 µs`** | `#978823` | `1,069 → 858.31 µs` (**1.25×**) | `cub::DeviceScan` `931 µs` 대비 **`-73 µs`** |

---

## 2. Deep Dive #1 — `histogram_v2` on H100 (SM90): `42.61 µs → 11.38 µs` (공식 `#3 / 32`)

- **문제**: `uint8[10,485,760]` (10.0 MiB, `10%` 단일 hot bin contention) → `int64[256]` 정확 카운트
- **HBM3 이론 하한**: `10,485,760 B / 3.35 TB/s = 3.13 µs` (+ 커널 런치·드레인 `~2.2 µs`)
- **최종 소스**: [submissions/histogram_v2/submission.py](submissions/histogram_v2/submission.py)

### 2.1 실측 진화 과정 (H100 SXM5)

| 버전 | 핵심 아키텍처 변경 | Public / Bench | Secret | 핵심 교훈 |
|---|---|---|---|---|
| `V1` (Triton) | 기본 Triton 블록 히스토그램 | `42.61 µs` | `42.43 µs` | 베이스라인 |
| `CUB` | CUDA 13.4 `cub::DeviceHistogram` | `140.0 µs` | — | 소규모 10 MiB에서 다중 패스·준비 오버헤드 과다 |
| `V5` | CUDA `uint4` + `cudaMemsetAsync(out)` | `14.15 µs` | `14.31 µs` | 별도 `cudaMemsetAsync` 런치가 `~1.5–2.0 µs` 소모 |
| `V11` | Hopper `__cluster_dims__(4,1,1)` DSMEM | `21.09 µs` | `21.13 µs` | GPC 경계 2-wave 클러스터 스케줄링 페널티 |
| `V12` | 단일 커널 락프리 `g_packed[256]` (`cudaMemset` 제거) | `12.74 µs` | `12.67 µs` | **`-1.63 µs`**: 2번째 GPU 런치 제거 |
| `V13` | `R = 32` (`smem[256×32]`, 0 intra-warp bank conflict) | `12.12 µs` | `12.06 µs` | **`-0.62 µs`**: `lane = tid & 31` 전용 사본으로 뱅크 충돌 0 |
| `V14` | 128B L2 패딩(`PACKED_STRIDE=16`) + SMEM 제로잉 전 `v0,v1,v2` 프리페치 | `11.72 µs` | `12.16 µs` | **`-0.40 µs`**: L2 false sharing 제거 + cold HBM3 지연 은폐 |
| `V33` | **`128 CTAs × 1024`** (`128×1024×5 = 655,360` 완전 분할) + 블록 회전 128B 32-bit `ATOM.E.ADD.U32` | `11.57 µs` | `11.78 µs` | **`-0.15 µs` Public / `-0.38 µs` Secret**: 워프 tail imbalance 제거 + 32-bit L2 ROP 아토믹 2배 처리량 |
| **`V36` (최종)** | **제로-프리앰블 `exact128<K>` + 128 SM 분산 L2 프리페치 + 파이프라인 `v3/v4` + 트리 리덕션** | **`11.38 µs`** | **`11.38 µs`** | **`-0.19 µs` Public / `-0.40 µs` Secret**: 공식 **`#3 / 32`** (NVIDIA CCCL 아키텍트 `11.66 µs`·`#4` `11.46 µs` 돌파) |

### 2.2 실패해서 더 많은 것을 배운 기각 실험들

- **`V17` Cluster 2 (`__cluster_dims__(2,1,1)`)**: 평균 `38.1 µs` (최악 `2.53 ms`) — Modal H100에서 클러스터 공동 스케줄링 스파이크 발생.
- **`V18` `g_partials` + `__threadfence()` + 마지막 CTA 리덕션**: `13.9 µs` (`+2.2 µs`) — `__threadfence()`와 단일 카운터 직렬화 비용이 빈별 독립 락프리 아토믹보다 훨씬 큼.
- **`V28` 2-Pass 제로-아토믹 Hot-L2 리덕션**: `14.3 µs` (`+2.5 µs`) — 2차 커널 런치 갭(`~2.5 µs`)이 1-Pass 락프리 에필로그보다 느림.
- **`V23` 2-stage 1D TMA Bulk Load**: `13.34 µs` (`+1.6 µs`) — 10 MiB 단발성 커널에서는 `mbarrier` 동기화 오버헤드가 `__ldg` 대비 손해.
- **`V24` `R = 16` (`16 KiB`)**: `11.95 µs` (`+0.23 µs`) — SMEM 제로잉/리덕션은 절반이지만 워프 내 2-way 뱅크 충돌이 손실 초과.
- **`V31` `128 KiB` 제로-아토믹 스레드 전용 `4×uint8` 패킹 (`s_hist[64][512]`)**: `14.63 µs` — 128 KiB SMEM 초기화·SWAR 리덕션과 바이트당 ALU 비용이 `32 KiB R=32 atomicAdd_block`을 넘지 못함.
- **`V32` `16 KiB` `2×uint16` 패킹 + `R = 32`**: `12.30 µs` — 바이트당 `(b & 1) ? 0x10000 : 1` `SEL` 명령어 오버헤드가 SMEM 절감폭 초과.

### 2.3 `V36` 우승 커널의 핵심 구조 (`11.38 µs`)

```mermaid
flowchart LR
    A["Cycle 0: 0-branch __ldg(v0, v1, v2)"] --> B["Zero 32 KiB SMEM (2x STS.128) + __syncthreads()"]
    B --> C["Pipelined v3 -> accum(v0) -> v4 -> accum(v1)"]
    C --> D["Distributed L2 Prefetch (2 lines/CTA x 128 SMs)"]
    D --> E["accum(v2, v3, v4) into R=32 bank-conflict-free SMEM"]
    E --> F["idx >= 256 early exit; 8x rotated LDS.128 tree sum"]
    F --> G["8-way block-rotated 128B-padded U32 atomicAdd -> out[bin]"]
```

1. **왜 `128 CTAs`가 `132 CTAs`보다 빠른가?**
   - `10,485,760 B = 655,360 × uint4`. `132 CTAs × 1024 threads`로 나누면 CTA당 `4,960`~`4,992` `uint4`가 되어 **32개 워프 중 27개 워프가 어차피 5회 반복(`80 B/thread`)**하고 5개 워프는 4회 반복으로 놀게 됩니다(`has5` 분기 + tail imbalance).
   - 반면 `128 CTAs × 1024 threads × 5 = 655,360`으로 **정확히 0바이트 오차로 나누어떨어집니다.** 크리티컬 패스는 똑같은 `5 uint4/thread`이면서 분기·루프·64-bit 타일 나눗셈을 전부 없애고 전역 아토믹 CTA 수도 `132 → 128`로 줄였습니다.
2. **Straggler CTA 제거 (`V33 → V36`, `-0.19 µs` Public / `-0.40 µs` Secret)**
   - `V33`에서는 `blockIdx.x == 0` 하나가 `g_packed32`의 256개 캐시라인을 전부 프리페치해 0번 SM의 LSU 큐를 막아 전체 그리드의 straggler가 되었습니다.
   - `V36`에서는 이를 128개 SM 전체에 **CTA당 정확히 2라인(`idx < 2`)**으로 분산하고, `v0, v1, v2`가 끝난 루프 중간에 발행해 데이터 로드와 간섭 없이 cold L2 미스를 은폐했습니다.
3. **8-way 블록 회전 128B 패딩 32-bit 락프리 에필로그**
   - `n <= 16,777,215`이고 `grid <= 256`일 때 `[count(8b) | sum(24b)]`를 단일 `uint32_t`에 패킹해 128B 스트라이드(`bin << 5`)로 배치합니다. 64-bit 대비 L2 ROP 아토믹 처리량이 2배이며, `bin = (idx + ((bid & 7) << 5)) & 255` 회전으로 128개 CTA가 L2 파티션에 동시에 몰리는 버스트를 8방향으로 분산했습니다.

---

## 3. Deep Dive #2 — `grayscale_v2` on B200 (SM100): `789.28 µs → 596.01 µs` (공식 `#8 / 52`, Secret `595.94 µs`)

- **문제**: `float32[16384, 16384, 3]` (`3.0 GiB` 읽기) → `float32[16384, 16384]` (`1.0 GiB` 쓰기), 총 `4.0 GiB` 스트리밍 (`Y = 0.2989 R + 0.5870 G + 0.1140 B`)
- **달성 유효 대역폭**: `4,294,967,296 B / 596.01 µs = 7.21 TB/s` (**B200 이론 HBM3e 피크 `8.0 TB/s`의 90.1%**)
- **최종 소스**: [submissions/grayscale_v2/submission.py](submissions/grayscale_v2/submission.py)

### 3.1 실측 진화 과정 (Blackwell B200)

| 버전 | 핵심 아키텍처 | Public / Bench | Secret | 핵심 교훈 |
|---|---|---|---|---|
| `V1` (Triton) | 기본 Triton RGB→Gray | `789.28 µs` | `788.35 µs` | 베이스라인 |
| `V1-CUDA` | `128`-bit SMEM 전치 | `622.94 µs` | `622.94 µs` | CUDA 전환 `-166 µs` |
| `V3` | Zero-SMEM `ld.global.cs.v8.b32` (stride 96B) | `605.96 µs` | `605.20 µs` | Blackwell 256-bit 로드 위력, 단 stride-3 비병합 |
| `V10` | 1D TMA (`48K+16K`) + `L2::evict_first` (Load+Store) | `606.81 µs` | `606.57 µs` | B200에서 `evict_first`가 **`+8.8 µs` 역효과** |
| `V11` | 1D TMA (`48K+16K`, 3 CTA/SM) + 기본 L2 + 0-충돌 `float4` | `598.03 µs` | `596.77 µs` | `evict_first` 제거만으로 `-8.8 µs` |
| `V17` / `V19` / `V20` | Persistent 2-stage 풀-듀플렉스 TMA (`444`/`296` CTA) | `618–628 µs` | — | B200 2-다이·8-스택 HBM3e에서 정적 퍼시스턴트는 GigaThread 동적 분산 대비 `+20~30 µs` 손해 |
| `V21` | 1D TMA (`36K+12K`, 4 CTA/SM) + 기본 L2 | `598.10 µs` | `598.81 µs` | 1D TMA 계열은 모두 `598.0 µs` 벽에 수렴 |
| `V22` | 100% coalesced `v8.b32` + XOR 스위즐 (`__launch_bounds__(256,8)`) | `750.95 µs` | `763.02 µs` | 8 CTA/SM 강제로 32-reg 제한 → 로컬 메모리 스필 |
| `V24` | `V22` 수정 (`__launch_bounds__(256,4)` 무스필) + `ld.global.cs.v8.b32` | `600.0 µs` | — | 스필 제거로 `-151 µs` 급락 |
| `V25` | `V24`에서 `.cs` 제거 → `ld.global.v8.b32` (2-step) | `597.94 µs` | `598.02 µs` | TMA의 `598.03 µs` 벽 돌파 |
| **`V26` (최종)** | **1-step 100% coalesced `ld.global.nc.v8.b32` + 무충돌 XOR 스위즐 워프 SMEM + `st.global.v8.b32`** | **`596.01 µs`** | **`595.94 µs`** | **공식 `#8 / 52` 달성!** (Secret은 공동 `#5–#7` `595.96 µs` 추월, TMA·`__syncthreads()`·루프 전부 0) |

### 3.2 핵심 수학: 패딩 0바이트·완전 무충돌 XOR 스위즐 (`swz(i) = i ^ ((i >> 3) & 1)`)

RGB3(`float3`) 데이터를 100% coalesced 256-bit(`u32x8` = 8 floats = 32B)로 읽으면 워프(32 스레드)당 `3 × 32 × 32 B = 3 KiB` (`192`개의 `float4`)가 로드됩니다.
이를 워프 전용 SMEM(`float4 s_rgb4[8][192]`, 총 `24 KiB`)에 **쓰기(stride 2 `STS.128`)**하고 **읽기(stride 6 `LDS.128`)**할 때, 일반 인덱싱은 128-bit 뱅크 그룹(8개)에서 심각한 뱅크 충돌을 일으킵니다.

단 1사이클 비트 연산 `swz(i) = i ^ ((i >> 3) & 1u)`을 적용하면:
- **쓰기(`STS.128`, `i = 2*lane`, `lane = 0..7`)**: `0, 2, 4, 6, 9, 11, 13, 15` → `mod 8 = {0, 2, 4, 6, 1, 3, 5, 7}` (**8/8 전단사, 충돌 0**)
- **읽기(`LDS.128`, `i = 6*lane + k`, `lane = 0..7`)**: 모든 `k ∈ {0..5}`에 대해 `mod 8`이 `{0, 1, 2, 3, 4, 5, 6, 7}`의 **완전 전단사(충돌 0)**이며, `6 × 8 = 48 ≡ 0 (mod 16)`이므로 나머지 3개 phase(`lane = 8..31`)도 100% 무충돌입니다.
- **결과**: TMA 설정·`mbarrier`·`fence.proxy.async`·CTA `__syncthreads()`·반복 루프를 **전부 제거**하고 워프 단위 `__syncwarp()` 1회만으로 1D TMA(`598.03 µs`)를 `-2.02 µs` 앞서며 `596.01 µs` (`7.21 TB/s`)에 도달했습니다.

---

## 4. Deep Dive #3 — `prefixsum_v2` on H100 (SM90): `1,069 µs → 858.31 µs` (공식 `#8 / 31`)

- **문제**: `float32[268,435,456]` (`1.0 GiB` 읽기 + `1.0 GiB` 쓰기 = `2.0 GiB`) Inclusive Prefix Sum
- **달성 유효 대역폭**: `2,147,483,648 B / 858.31 µs = 2.50 TB/s` (CUDA 13.4 `cub::DeviceScan` `931 µs` 대비 `-73 µs`)
- **최종 소스**: [submissions/prefixsum_v2/submission.py](submissions/prefixsum_v2/submission.py)

### 4.1 실측 진화 과정 (H100 SXM5)

| 버전 | 핵심 아키텍처 | H100 기록 | 핵심 교훈 |
|---|---|---|---|
| `V1` (Triton) | 기본 2-Pass Triton 스캔 | `1,069 µs` | 다중 패스 대역폭 낭비 |
| `V3` | Single-pass decoupled lookback (`TILE=8192`) | `950 µs` | 레지스터 스필 + 32,768 타일 상태 버퍼 |
| `CUB` | CUDA 13.4 `cub::DeviceScan::InclusiveSum` | `931 µs` | 공식 벤치마크 기준 |
| `V5` | `TILE=16384` + `st.global.cs` | `902.9 µs` | 공식 CUB 돌파 (`-28 µs`) |
| `V7` / `V8` | 1D TMA / Warp-Specialized 3-stage TMA | `1,042–1,108 µs` | 1-CTA/SM 점유율 저하 + SMEM 왕복 손해 |
| `V9` | `TILE=16384`, `.cs` 제거(기본 WB) + 40-shuffle 최적화 | `888 µs` | `.cs` 스토어 제거만으로 **`-15 µs`** |
| `V11` | `V9` + Lookback/Warp-Scan 완전 중첩 | `885 µs` (`875` best) | Warp 0 룩백 동안 Warp 1..31 스캔 동시 수행 |
| **`V10` (최종)** | **`TILE=32768` (8,192 타일, `64 KiB` 상태) + 132B Zero-SMEM + 64-bit 단일워드 상태 + Lookback/Scan 완전 중첩** | **`858.31 µs` Public / `859.20 µs` Secret** | **공식 `#8 / 31` 달성!** (CUB 대비 `-73 µs`) |

### 4.2 `V10`의 핵심 설계 4가지

1. **초대형 `32,768`-float 타일 (`1024 threads × 8 float4`) + 제로-SMEM (`132 B`)**
   - `268M` 원소를 단 `8,192`개 타일로 압축해 전역 상태 배열 `g_state`를 **`64 KiB`(L2 상주)**로 축소했습니다.
   - 데이터는 SMEM을 거치지 않고 레지스터(`r0..r7`) 안에서 직접 `warp_scan_chunk`로 처리하며, SMEM은 `s_warp_vals[32]` + `s_tile_prefix` 단 **132바이트**만 사용합니다.
2. **64-bit 단일 워드 에폭 태깅 상태 (`[epoch(30b) | flag(2b) | fp32(32b)]`)**
   - 별도 `cudaMemsetAsync` 초기화 없이 `++g_epoch`만으로 매 호출 상태를 자동 무효화하며, `ld.acquire.gpu.global.u64` / `st.release.gpu.global.u64` + 3-spin 후 `nanosleep.u32 32`로 L2 폴링 트래픽을 최소화했습니다.
3. **Lookback ↔ Local Scan 완전 중첩**
   - Barrier 1 전에 각 워프가 5-deep 트리 합(`wsum`)만 먼저 계산해 `s_warp_vals`에 기록합니다.
   - 이후 **Warp 0가 전역 decoupled lookback을 수행하는 동안 Warps 1..31이 동시에 `r0..r7` 로컬 워프 스캔을 완료**합니다.
4. **40-Shuffle 스캔 & `blockIdx.x` 직접 타일 매핑**
   - `lane_excl = s - v.w`로 불필요한 shift shuffle을 제거(청크당 5 shuffles × 8 = 40 shuffles)했고, 전역 `tile_counter` 아토믹 대신 `blockIdx.x`를 직접 타일 ID로 사용해 런치 직렬화를 없앴습니다.

---

## 5. H100 (SM90) & B200 (SM100) 실기에서 검증한 6가지 하드웨어 법칙

1. **`.L2::256B` 프리페치 힌트는 H100·B200 모두에서 일관되게 손해였다 (`+8~12 µs`).**
   - `histogram_v2`, `prefixsum_v2`, `grayscale_v2` 세 커널 모두에서 실측 검증.
2. **B200(SM100) 스트리밍 워크로드에서는 `.cs` / `L2::evict_first`가 대역폭을 깎았다 (`+6.5~8.8 µs`).**
   - `grayscale_v2` TMA에서 `evict_first` 제거 시 `-8.8 µs`, `v8.b32`에서 `.cs → .nc` 전환 시 `-4.0 µs`. H100 `prefixsum_v2`에서도 `.cs` 스토어 제거 시 `-15 µs`.
3. **Blackwell B200의 256-bit `ld.global.nc.v8.b32` + 무충돌 XOR 스위즐은 단순 요소별 커널에서 1D TMA를 이긴다.**
   - 1D TMA는 `598.0 µs`에서 정체된 반면, 1-스텝 256-bit `v8.b32` + XOR 스위즐(`__syncwarp()`만 사용)은 `596.01 µs` (`7.21 TB/s`) 돌파.
4. **B200(2-다이·8-스택 HBM3e)에서 정적 퍼시스턴트 커널은 GigaThread 동적 CTA 분산보다 `+20~30 µs` 느렸다.**
   - 대규모 스트리밍 커널에서는 1-스텝 단발 CTA를 대량 발행해 하드웨어 스케줄러가 양 다이·전 HBM3e 스택에 균등 분산하게 두는 편이 압도적으로 유리.
5. **10 µs급 극초단 H100 커널에서는 "2번째 커널 런치"와 "`__threadfence()`"가 무조건 패배 요인이다.**
   - `cudaMemsetAsync`(`+1.6 µs`), `__threadfence()`+partials(`+2.2 µs`), 2-pass(`+2.5 µs`) 모두 단일 커널 128B 패딩 32-bit 락프리 에필로그에 패배.
6. **SM 수(132)에 억지로 맞추는 것보다, 워프 tail imbalance를 0으로 만드는 `128 CTAs` + 분산 L2 프리페치가 더 빠르다.**
   - 4개 SM을 비우더라도 분기·루프·워프 불균형과 0번 SM 프리페치 병목을 없앤 `V36`이 `11.72 µs → 11.38 µs`로 H100 Top 3 진입.

---

## 6. 이력서 / GitHub / LinkedIn 복붙용 요약

### 한국어 (이력서 · 포트폴리오)

- **GPU MODE (KernelBot) 공식 리더보드 H100 / B200 CUDA·PTX 커널 최적화** *(2026.11)*
  - **`histogram_v2` (NVIDIA H100) 공식 `#3 / 32` (`11.38 µs`)**: 초기 Triton(`42.61 µs`) 대비 **3.74×**, CUDA 13.4 공식 CUB(`140 µs`) 대비 **12.3×** 가속. 128-CTA 제로-프리앰블 분할, `R=32` 무뱅크충돌 SMEM, 128 SM 분산 `prefetch.global.L2`, 8-way 블록 회전 128B 패딩 32-bit 락프리 아토믹 설계.
  - **`grayscale_v2` (NVIDIA B200) 공식 `#8 / 52` (`596.01 µs` Public / `595.94 µs` Secret)**: Blackwell 네이티브 256-bit `ld.global.nc.v8.b32`/`st.global.v8.b32` + 패딩 0B·완전 무충돌 XOR 스위즐(`i ^ ((i >> 3) & 1)`) 워프 SMEM으로 **7.21 TB/s (B200 HBM3e 피크 90.1%)** 달성 (1D TMA 대비 `-2.0 µs`).
  - **`prefixsum_v2` (NVIDIA H100) 공식 `#8 / 31` (`858.31 µs`)**: CUDA 13.4 `cub::DeviceScan`(`931 µs`) 대비 **`-73 µs`** 단축. `32,768`-float 제로-SMEM(`132 B`) 타일, 64-bit 단일워드 에폭 태깅 디커플드 룩백 및 Warp `1..31` 스캔 완전 중첩 구현.

### English (Resume · LinkedIn · GitHub)

- **GPU MODE (KernelBot) Official Leaderboards — Hand-Tuned SM90 (H100) & SM100 (B200) CUDA/PTX Kernels** *(Nov 2026)*
  - **`histogram_v2` (H100) — Official `#3 / 32` (`11.38 µs`)**: Achieved **3.74×** speedup over Triton (`42.61 µs`) and **12.3×** over CUDA 13.4 `cub::DeviceHistogram` (`140 µs`), outperforming NVIDIA CCCL benchmark entries via zero-preamble exact `128`-CTA tiling, bank-conflict-free `R=32` SMEM, 128-SM distributed `prefetch.global.L2`, and 8-way block-rotated 128B-padded 32-bit lock-free global reduction.
  - **`grayscale_v2` (B200) — Official `#8 / 52` (`596.01 µs` Public / `595.94 µs` Secret)**: Reached **7.21 TB/s (90.1% of B200 8.0 TB/s HBM3e peak)** using 100%-coalesced native Blackwell 256-bit `ld.global.nc.v8.b32`/`st.global.v8.b32` and a zero-padding, conflict-free XOR-swizzled (`i ^ ((i >> 3) & 1)`) warp-private SMEM transpose, beating 1D TMA (`598.0 µs`) with zero CTA barriers.
  - **`prefixsum_v2` (H100) — Official `#8 / 31` (`858.31 µs`)**: Beat CUDA 13.4 `cub::DeviceScan` (`931 µs`) by **`-73 µs`** via `32,768`-element zero-SMEM (`132 B`) register-resident tiles, 64-bit epoch-tagged single-word decoupled lookback, and full lookback/warp-scan overlap.
