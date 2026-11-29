# NVIDIA H100 (SM90) & B200 (SM100) 실기 CUDA/PTX 커널 최적화 기록: GPU MODE 공식 리더보드 `histogram_v2` 세계 2위 · 전 종목 Top 8 달성기

> **TL;DR** — Triton 베이스라인에서 출발해 NVIDIA Hopper(H100 SXM5)와 Blackwell(B200) 실기 위에서 **110회 이상의 가설·실측 A/B 실험**을 거쳐, **GPU MODE KernelBot 공식 공개 리더보드 3개 종목 전부 Top 8 이내(`histogram_v2` H100 공식 세계 2위, `grayscale_v2` B200 공식 8위, `prefixsum_v2` H100 공식 8위)**에 진입했습니다. 세 커널 모두 CUDA 13.4 공식 `CUB`/`CCCL` 기준치를 큰 폭으로 상회합니다.

---

## 1. 최종 공식 리더보드 성적표

- **측정 일시**: 2026-11-29 KST (`popcorn-cli 1.3.32`, 계정 `wjdrka`, Modal 실기 H100 / B200)
- **평가 계약**: 매 반복 전 `clear_l2_cache()`(256 MiB 쓰기) 수행 후 CUDA Event 구간 측정, `leaderboard` 모드에서는 매 반복 새 시드로 입력 재생성 + 전수 정합성 검증(`recheck=True`).
- **공개 리더보드 API**: `https://site--bot--dxfjds728w5v.code.run/submissions/{leaderboard}/{gpu}`

| 리더보드 (`pmpp_v2`) | GPU | 공식 순위 | Public | Secret | Submission ID | 초기 Triton 대비 | 공식 CUDA 13.4 CUB 대비 |
|---|---|---|---|---|---|---|---|
| **`histogram_v2`** | **NVIDIA H100** | 🥈 **`#2 / 32`** | **`11.200 µs`** | **`11.334 µs`** | `#978947` | `42.61 → 11.200 µs` (**3.80×**) | `140.0 µs` 대비 **12.5×** |
| **`grayscale_v2`** | **NVIDIA B200** | 🔥 **`#8 / 52`** | **`596.011 µs`** | **`595.94 µs`** | `#978869` | `789.28 → 596.011 µs` (**7.21 TB/s**, 피크 90.1%) | — |
| **`prefixsum_v2`** | **NVIDIA H100** | 🔥 **`#8 / 31`** | **`845.207 µs`** | **`846.740 µs`** (`829 µs` best) | `#978974` | `1,069 → 845.207 µs` (**1.26×**) | `cub::DeviceScan` `931 µs` 대비 **`-85.8 µs`** |

---

## 2. Deep Dive #1 — `histogram_v2` on H100 (SM90): `42.61 µs → 11.200 µs` (공식 세계 `#2 / 32`)

- **문제**: `uint8[10,485,760]` (10.0 MiB, `10%` 단일 hot bin `evil_value` contention) → `int64[256]` 정확 카운트
- **HBM3 이론 하한**: `10,485,760 B / 3.35 TB/s = 3.13 µs` (+ 커널 런치·드레인 `~2.2 µs`)
- **최종 소스**: [submissions/histogram_v2/submission.py](submissions/histogram_v2/submission.py)

### 2.1 실측 진화 과정 (H100 SXM5)

| 버전 | 핵심 아키텍처 변경 | Public / Bench | Secret | 핵심 교훈 |
|---|---|---|---|---|
| `V1` (Triton) | 기본 Triton 블록 히스토그램 | `42.61 µs` | `42.43 µs` | 베이스라인 |
| `CUB` | CUDA 13.4 `cub::DeviceHistogram` | `140.0 µs` | — | 소규모 10 MiB에서 다중 패스·준비 오버헤드 과다 |
| `V5` | CUDA `uint4` + `cudaMemsetAsync(out)` | `14.15 µs` | `14.31 µs` | 별도 `cudaMemsetAsync` 런치가 `~1.6 µs` 소모 |
| `V12` | 단일 커널 락프리 `g_packed[256]` (`cudaMemset` 제거) | `12.74 µs` | `12.67 µs` | **`-1.63 µs`**: 2번째 GPU 런치 제거 |
| `V13` | `R = 32` (`smem[256×32]`, 0 intra-warp bank conflict) | `12.12 µs` | `12.06 µs` | **`-0.62 µs`**: `lane = tid & 31` 전용 사본으로 뱅크 충돌 0 |
| `V14` | 128B L2 패딩 + SMEM 제로잉 전 `v0..v2` 프리페치 | `11.72 µs` | `12.16 µs` | **`-0.40 µs`**: L2 false sharing 제거 + cold HBM3 지연 은폐 |
| `V33` | **`128 CTAs × 1024`** (`128×1024×5 = 655,360` 완전 분할) + 8-way 회전 128B U32 아토믹 | `11.57 µs` | `11.78 µs` | 워프 tail imbalance 제거 + 32-bit L2 ROP 아토믹 2배 처리량 |
| `V36` | 제로-프리앰블 `exact128<K>` + 128 SM 분산 L2 프리페치 | `11.380 µs` | `11.383 µs` | 공식 **`#3 / 32`** (NVIDIA CCCL 아키텍트 `11.66 µs`·`#4 Sam` `11.46 µs` 돌파) |
| `V45` | **Cycle 0에 5개 `ld.global.cs.v4.u32` (non-volatile) 전량 발행** + 조기 L2 프리페치 | `11.274 µs` | **`11.252 µs`** | **`-0.106 µs` Public / `-0.131 µs` Secret**: `salad`(`11.286 µs`) 돌파, **공식 세계 `#2 / 32` 등극!** |
| **`V47` (최종)** | **`V45` + 128-way 고유 빈 회전 `((bid & 7) << 5) \| ((bid >> 3) << 1)`** | **`11.200 µs`** | **`11.334 µs`** | **공식 세계 `#2 / 32` 확정** — 128개 CTA 전원이 서로 다른 시작 빈으로 L2 분산 |

### 2.2 실패해서 더 많은 것을 배운 기각 실험들

- **Hopper DSMEM 클러스터 (`V11`, `V17`, `V43` `16×8`)**: `16.49–38.1 µs` — 클러스터 런치·`barrier.cluster`·공동 스케줄링 스파이크 페널티.
- **소수 CTA (`V40`/`V44` `80 CTA`, `V41` `107 CTA`)**: Public `11.34–11.49 µs` (`10.7 µs` best), Secret `11.49–11.81 µs` — SM을 더 비우면 CTA당 데이터량 증가로 Secret 고경합(contention)에서 손해.
- **전체 SM `132 CTA` (`V54`)**: `12.24 µs` (`+1.04 µs`) — `4964 × 16 = 79,424 B`가 128B 캐시라인 경계에 어긋나고 5번째 로드 조건 분기 발생.
- **`256 CTA × 512T` 2-CTA/SM (`V51`)**: `11.6 µs` — SMEM 워프 경합은 절반이나 전역 L2 아토믹이 `128 → 256`회로 2배 증가.
- **2-Tier L2 아토믹 트리 (`V42` `8×16`, `V52` `4×32`)**: `11.8–11.9 µs` — `clear_l2_cache()` 환경에서 워크스페이스가 `32 → 160 KiB`로 늘면 cold HBM3 페치 비용이 경합 감소폭 초과.
- **제로-아토믹 대안 (`V31` SWAR `14.63 µs`, `V53` 128 KiB 스레드 전용 `uint8` + `dp4a.u32.u32` `14.1 µs`, `V50` 워프 전용 `__match_any_sync` `81.7 µs`)**: `V53`은 0-뱅크충돌·0-아토믹으로 고경합 완전 면역을 검증했으나 128 KiB 초기화/리덕션 비용이 `32 KiB R=32`를 못 넘음; `__match_any_sync`는 Hopper에서 7배 느림.
- **`R=64` (`V48` `11.4 µs`), `512T` 협업 에필로그 (`V49` `12.1 µs`), `red.shared` (`V46` Secret `12.37 µs`)**: `32 KiB R=32 atomicAdd_block` + `256T` 에필로그가 Public/Secret 균형 최적점.

### 2.3 `V47` 세계 2위 커널의 핵심 구조 (`11.200 µs`)

```mermaid
flowchart LR
    A["Cycle 0: All 5 non-volatile ld.global.cs.v4.u32"] --> B["Zero 32 KiB SMEM (2x STS.128) + __syncthreads()"]
    B --> C["Distributed L2 Prefetch (2 lines/CTA x 128 SMs)"]
    C --> D["accum(v0..v4) into R=32 bank-conflict-free SMEM"]
    D --> E["idx >= 256 early exit; 8x rotated LDS.128 tree sum"]
    E --> F["128-way unique bin-rotated 128B-padded U32 atomicAdd -> out[bin]"]
```

---

## 3. Deep Dive #2 — `grayscale_v2` on B200 (SM100): `789.28 µs → 596.011 µs` (공식 `#8 / 52`, Secret `595.94 µs`)

- **문제**: `float32[16384, 16384, 3]` (`3.0 GiB` 읽기) → `float32[16384, 16384]` (`1.0 GiB` 쓰기), 총 `4.0 GiB` (`Y = 0.2989 R + 0.5870 G + 0.1140 B`)
- **달성 유효 대역폭**: `4,294,967,296 B / 596.011 µs = 7.21 TB/s` (**B200 이론 HBM3e 피크 `8.0 TB/s`의 90.1%**)
- **최종 소스**: [submissions/grayscale_v2/submission.py](submissions/grayscale_v2/submission.py)

### 3.1 실측 진화 과정 (Blackwell B200, 23종 아키텍처 전수 검증)

| 버전 | 핵심 아키텍처 | Public / Bench | Secret | 핵심 교훈 |
|---|---|---|---|---|
| `V1` (Triton) | 기본 Triton RGB→Gray | `789.28 µs` | `788.35 µs` | 베이스라인 |
| `V11` / `V21` / `V35` | 1D TMA (`48K+16K` / `36K+12K` / 2-stage TMA+`st.v8`) | `598.0–608.2 µs` | `596.8 µs` | 단발 1D TMA는 `598.0 µs` 하한에 수렴 |
| `V17–V20` / `V34` / `V44` | Persistent TMA / Persistent `592`-CTA `v8` | `618–666 µs` | — | B200 2-다이·8-스택 HBM3e에서 정적 퍼시스턴트는 GigaThread 동적 분산 대비 `+20~70 µs` 손해 |
| `V22` / `V36` / `V37` / `V45` / `V47` | `6–8 CTA/SM`(`256T`), `128T 8 CTA/SM`, `512T 2 CTA/SM` | `598.6–751 µs` | `598.8–599.4 µs` | `256T × 4 CTA/SM`이 Blackwell 정확 최적점 |
| `V38` / `V40` / `V42` / `V43` / `V46` / `V48` | Zero-SMEM `float4`(`602`), `.cg`(`598`), non-`.nc`(`598`), `50%` carveout(`599`), `st.global.cs.v8`(`598.1`), `u32` exact(`600.4`) | `598.1–602.0 µs` | `598.1–598.8 µs` | 기본 carveout·`.nc` 로드·기본 `wb` 스토어·64-bit `IMAD.WIDE`가 모두 최적 |
| **`V26` (최종)** | **1-step 100% coalesced `ld.global.nc.v8.b32` + 무충돌 XOR 스위즐 워프 SMEM + `st.global.v8.b32`** | **`596.011 µs`** | **`595.94 µs`** | **공식 `#8 / 52`** (Secret은 공동 `#5–#7` `595.957 µs` 추월; TMA·`__syncthreads()`·루프 0) |

### 3.2 핵심 수학: 패딩 0바이트·완전 무충돌 XOR 스위즐 (`swz(i) = i ^ ((i >> 3) & 1)`)

워프(32 스레드)당 `3 × 32 × 32 B = 3 KiB` (`192`개의 `float4`)를 `ld.global.nc.v8.b32` 3회로 읽고 워프 전용 SMEM(`float4 s_rgb4[8][192]`)에 **쓰기(stride 2 `STS.128`)**·**읽기(stride 6 `LDS.128`)**할 때, `swz(i) = i ^ ((i >> 3) & 1u)` 단 1사이클 비트 연산만으로 `[0..191]` 전단사 및 양방향 **0.00% 뱅크 충돌**을 달성했습니다.

---

## 4. Deep Dive #3 — `prefixsum_v2` on H100 (SM90): `1,069 µs → 845.207 µs` (`829 µs` best, 공식 `#8 / 31`)

- **문제**: `float32[268,435,456]` (`1.0 GiB` 읽기 + `1.0 GiB` 쓰기 = `2.0 GiB`) Inclusive Prefix Sum
- **달성 유효 대역폭**: 평균 `2.54 TB/s` / 최고 `2.59 TB/s` (CUDA 13.4 `cub::DeviceScan` `931 µs` 대비 **`-85.8 µs`**)
- **최종 소스**: [submissions/prefixsum_v2/submission.py](submissions/prefixsum_v2/submission.py)

### 4.1 실측 진화 과정 (H100 SXM5)

| 버전 | 핵심 아키텍처 | H100 기록 | 핵심 교훈 |
|---|---|---|---|
| `V1` (Triton) | 기본 2-Pass Triton 스캔 | `1,069 µs` | 다중 패스 대역폭 낭비 |
| `CUB` (`V29`) | 캐시된 CUDA 13.4 `cub::DeviceScan::InclusiveSum` | `931–932 µs` | 공식 NVIDIA 라이브러리 기준 |
| `V15` / `V16` / `V20` | `256T 3CTA 8K`(`922`), `512T 2CTA 16K`(`884`), `544T 16+1 16K`(`879.8`) | `879.8–922 µs` | 레지스터 상주 타일이 클수록 룩백·런치 비용 단조 감소 |
| `V17–V19` / `V22` / `V24` / `V27` / `V32` | Persistent TMA(`1,128–1,258`), Persistent `cp.async` 2-stage(`1,126`), Persistent 이중 레지스터(`1,047`), 다중 CTA TMA(`990`), SMEM 전치(`1,011`) | `990–1,258 µs` | `tile += 132` 정적 웨이브 직렬화 및 SMEM 왕복 손해 |
| `V30` / `V33` / `V34` / `V35` | `48K VEC4=12` 레지스터 스필(`1,438`), `15+1 st.cs`(`1,241`), `64K` SMEM+레지스터 하이브리드(`1,148`), Cycle-0 `atomicAdd` 동적 타일(`1,297`) | `1,148–1,438 µs` | 64-reg 스필 절벽·`st.cs` 페널티·Cycle-0 아토믹 직렬화 실측 확정 |
| `V10` | `TILE=32768` (`32` 워프, Warp 0 룩백 + Warp `1..31` 중첩, `132 B` SMEM) | `858.31 µs` | 이전 최고 기록(`-73 µs` vs. CUB), Barrier 2 이후 Warp 0 후속 스캔 잔존 |
| **`V28` (최종)** | **`31+1` 워프 특화 (`31` 데이터 워프 + `1` 전용 룩백 워프 31), `TILE=31,744`, 0-스필, Cycle-0 선행 상태 L2 프리페치** | **`845.207 µs` Public / `846.740 µs` Secret (`829 µs` best)** | **`V10` 대비 `-13.1 µs`, CUB 대비 `-85.8 µs` 단축!** (최고 기록은 `#7 mreso` `831.46 µs` 돌파) |

### 4.2 `31+1` 워프 특화(`V28`)가 `858 µs` 벽을 깬 이유

1. **레지스터 생존 구간 완전 분리 (0 스필)**: `V10`에서는 Warp 0가 데이터(`r[0..7]`)와 룩백 변수를 동시에 보유해 `64-reg` 캡 압박이 걸렸습니다. `V28`은 **Warp 31**을 `r[0..7]`이 전혀 없는 전용 룩백 워프로 분리해 데이터 워프 `0..30`을 `~44` 레지스터(완전 무스필)로 유지했습니다.
2. **Barrier 2 이후 Warp-0 지연 스캔 제거**: 모든 31개 데이터 워프가 Warp 31의 룩백과 병렬로 `warp_scan_chunk(r0..r7)`를 마치고 Barrier 2 직후 동시에 `STG.128`을 발행합니다.
3. **Cycle-0 선행 상태 L2 프리페치**: 데이터 워프가 `x` HBM3 로드를 기다리는 동안 Warp 31이 `state[tile_id - 1 - lane]`을 L2로 미리 프리페치합니다.

---

## 5. H100 (SM90) & B200 (SM100) 실기에서 검증한 7가지 하드웨어 법칙

1. **`.L2::256B` 프리페치 힌트는 H100·B200 모두에서 스트리밍 워크로드에 일관되게 손해였다 (`+3~12 µs`).**
2. **`st.global.cs`는 H100·B200 양쪽 모두에서 HBM 쓰기 결합 대역폭을 훼손했다**: B200 `grayscale_v2` 단독 검증(`V46`) `+2.1 µs`, H100 `prefixsum_v2`(`V33`) `+360 µs`. 반대로 **읽기 전용** `ld.global.cs.v4.u32`는 H100 `histogram_v2`(`V36 → V45`)에서 `g_packed32` L2 아토믹을 보호하며 `-0.11 µs` 이득을 줬다.
3. **Blackwell 256-bit `ld.global.nc.v8.b32` + 무충돌 XOR 스위즐은 요소별 커널에서 1D TMA를 이긴다 (`596.01 µs` vs. `598.0 µs`).**
4. **정적 퍼시스턴트 CTA는 B200 듀얼 다이 HBM3e(`+20~70 µs`)와 H100 룩백 스캔(`+200~280 µs`) 모두에서 패배했다.**
5. **11 µs급 극초단 H100 커널에서는 cold-L2 워크스페이스 크기(`32 KiB` vs `160 KiB`, `+0.6 µs`)와 2번째 런치(`+1.6~2.5 µs`)가 치명적이다.**
6. **정렬된 `128 CTA` 무불균형 분할이 전체 SM `132 CTA`를 압도한다 (`11.20 µs` vs. `12.24 µs`).**
7. **레지스터 생존 구간을 분리한 `31+1` 워프 특화가 균일 32-워프 CTA를 이기며(`858 → 845 µs`), Cycle-0 동적 타일 아토믹(`+452 µs`)은 HBM 로드 전 전 SM을 직렬화한다.**

---

## 6. 이력서 / GitHub / LinkedIn 복붙용 요약

### 한국어 (이력서 · 포트폴리오)

- **GPU MODE (KernelBot) 공식 리더보드 H100 / B200 CUDA·PTX 커널 최적화** *(2026.11)*
  - **`histogram_v2` (NVIDIA H100) 공식 세계 `#2 / 32` (`11.200 µs`)**: 초기 Triton(`42.61 µs`) 대비 **3.80×**, CUDA 13.4 공식 CUB(`140 µs`) 대비 **12.5×** 가속. 128-CTA 제로-프리앰블 분할, Cycle-0 5-로드 `ld.global.cs.v4.u32`, `R=32` 무뱅크충돌 SMEM, 128 SM 분산 L2 프리페치, 128-way 고유 빈 회전 128B 32-bit 락프리 아토믹 설계.
  - **`grayscale_v2` (NVIDIA B200) 공식 `#8 / 52` (`596.011 µs` Public / `595.94 µs` Secret)**: Blackwell 네이티브 256-bit `ld.global.nc.v8.b32`/`st.global.v8.b32` + 패딩 0B·완전 무충돌 XOR 스위즐(`i ^ ((i >> 3) & 1)`) 워프 SMEM으로 **7.21 TB/s (B200 HBM3e 피크 90.1%)** 달성 (1D TMA 대비 `-2.0 µs`, Secret은 공동 `#5` 추월).
  - **`prefixsum_v2` (NVIDIA H100) 공식 `#8 / 31` (`845.207 µs` Public / `829 µs` best)**: CUDA 13.4 `cub::DeviceScan`(`931 µs`) 대비 **`-85.8 µs`** 단축. `31+1` 워프 특화(전용 룩백 워프 31 + 0-스필 `31,744`-float 레지스터 상주 타일), 64-bit 에폭 태깅 디커플드 룩백 및 Cycle-0 L2 상태 프리페치 구현.

### English (Resume · LinkedIn · GitHub)

- **GPU MODE (KernelBot) Official Leaderboards — Hand-Tuned SM90 (H100) & SM100 (B200) CUDA/PTX Kernels** *(Nov 2026)*
  - **`histogram_v2` (H100) — Official World `#2 / 32` (`11.200 µs`)**: Achieved **3.80×** speedup over Triton (`42.61 µs`) and **12.5×** over CUDA 13.4 `cub::DeviceHistogram` (`140 µs`) via zero-preamble exact `128`-CTA tiling, Cycle-0 all-5 `ld.global.cs.v4.u32`, bank-conflict-free `R=32` SMEM, 128-SM distributed `prefetch.global.L2`, and 128-way unique bin-rotated 128B-padded 32-bit lock-free global reduction.
  - **`grayscale_v2` (B200) — Official `#8 / 52` (`596.011 µs` Public / `595.94 µs` Secret)**: Reached **7.21 TB/s (90.1% of B200 8.0 TB/s HBM3e peak)** using 100%-coalesced native Blackwell 256-bit `ld.global.nc.v8.b32`/`st.global.v8.b32` and a zero-padding, conflict-free XOR-swizzled (`i ^ ((i >> 3) & 1)`) warp-private SMEM transpose, beating 1D TMA (`598.0 µs`) with zero CTA barriers.
  - **`prefixsum_v2` (H100) — Official `#8 / 31` (`845.207 µs`, `829 µs` best)**: Beat CUDA 13.4 `cub::DeviceScan` (`931 µs`) by **`-85.8 µs`** via `31+1` warp-specialized zero-spill `31,744`-element register-resident tiles (dedicated Lookback Warp 31, zero post-barrier Warp-0 scan), 64-bit epoch-tagged decoupled lookback, and Cycle-0 L2 state prefetch.
