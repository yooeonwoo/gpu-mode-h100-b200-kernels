# NVIDIA H100 (SM90) & B200 (SM100) 실기 CUDA/PTX 커널 최적화 기록: GPU MODE 공식 리더보드 전 종목 Top 5 · 2관왕 포디엄(🥈 2위 · 🥉 3위 · 5위) 달성기

> **TL;DR** — Triton 베이스라인에서 출발해 Modal 전용 CUDA 13.4 마이크로아키텍처 실험실(**77회+ SASS·레지스터·`clock64()`·L2 워터마크 실측**)과 **110회+ 공식 KernelBot 제출**을 결합해, **GPU MODE 공식 공개 리더보드 3개 종목 전부 세계 Top 5 이내**에 진입했습니다:
> - **`histogram_v2` (H100 SM90)**: 🥈 **공식 세계 `#2 / 32`** — **`11.117 µs` Public / `11.149 µs` Secret** (`#979067`, CUDA 13.4 CUB 대비 **12.6×**)
> - **`prefixsum_v2` (H100 SM90)**: 🥉 **공식 세계 `#3 / 31`** — **`718.224 µs` Public** (`#979081`, **`2.990 TB/s`**, 기존 8위 `845.2 µs` 대비 **`-126.98 µs`** 단축, CUDA 13.4 CUB 대비 **`-212.8 µs`**, **세계 1위 `717.685 µs`까지 단 `+0.539 µs` (`0.075%`)!**)
> - **`grayscale_v2` (B200 SM100)**: 🔥 **공식 세계 `#5 / 52`** — **`591.509 µs` Public** (`#979074`, **`7.261 TB/s`**, B200 피크 90.8%, 공동 6~8위 `595.957 µs` 벽을 **`-4.45 µs`** 격파; 역대 최고 Secret **`593.493 µs`** `#979106`)

---

## 1. 최종 공식 리더보드 성적표

- **측정 일시**: 2026-11-29 KST (`popcorn-cli 1.3.32`, 계정 `wjdrka`, Modal 실기 H100 / B200)
- **평가 계약**: 매 반복 전 `clear_l2_cache()`(256 MiB 쓰기) 수행 후 CUDA Event 구간 측정, `leaderboard` 모드에서는 매 반복 새 시드로 입력 재생성 + 전수 정합성 검증(`recheck=True`).
- **공개 리더보드 API**: `https://site--bot--dxfjds728w5v.code.run/submissions/{leaderboard}/{gpu}`

| 리더보드 (`pmpp_v2`) | GPU | 공식 순위 | 최고 Public | 최고 Secret | 공식 Submission ID | 초기 Triton 대비 | 공식 CUDA 13.4 CUB 대비 |
|---|---|---|---|---|---|---|---|
| **`histogram_v2`** | **NVIDIA H100** | 🥈 **`#2 / 32`** | **`11.117 µs`** | **`11.149 µs`** | `#979067` (`V49`) | `42.61 → 11.117 µs` (**3.83×**) | `140.0 µs` 대비 **12.6×** |
| **`prefixsum_v2`** | **NVIDIA H100** | 🥉 **`#3 / 31`** | **`718.224 µs`** | **`721.483 µs`** | `#979081` (`V34`), `#979092` (`V35`) | `1,069 → 718.224 µs` (**1.49×**, **`2.990 TB/s`**) | `cub::DeviceScan` `931 µs` 대비 **`-212.8 µs`** |
| **`grayscale_v2`** | **NVIDIA B200** | 🔥 **`#5 / 52`** | **`591.509 µs`** | **`593.493 µs`** | `#979074` (`V28`), `#979106` (`V33`) | `789.28 → 591.509 µs` (**`7.261 TB/s`**, 피크 90.8%) | — |

---

## 2. Deep Dive #1 — `prefixsum_v2` on H100 (SM90): `1,069 µs → 845.2 µs → 718.224 µs` (🥉 공식 세계 `#3 / 31`)

- **문제**: `float32[268,435,456]` (`1.0 GiB` 읽기 + `1.0 GiB` 쓰기 = **`2.0 GiB`**) Inclusive Prefix Sum
- **달성 유효 대역폭**: 공식 Public **`2.990 TB/s`** (`718.224 µs`, H100 피크 3.35 TB/s의 **89.3%**), Modal 실측 중앙값 **`2.995 TB/s`** (`716.74 µs` — 순수 `SOL memcpy` 대비 단 `+6.05 µs`!)
- **세계 1위와의 격차**: `#1 benglennon123` (`717.685 µs`)까지 **`+0.539 µs`**, `#2 Artem Lukoianov` (`717.877 µs`)까지 **`+0.347 µs`**, `#5 salad` (`745.588 µs`)보다 **`-27.36 µs` 빠름!**
- **최종 소스**: [submissions/prefixsum_v2/submission.py](submissions/prefixsum_v2/submission.py) (`#979081` `V34` 원본)

### 2.1 실측 진화 과정 (`#8 → #4 → 🥉 #3`, `-126.98 µs` 대약진!)

| 버전 | 핵심 아키텍처 돌파구 | H100 기록 (Public / Secret) | 유효 BW | 핵심 교훈 |
|---|---|---|---|---|
| `V1` (Triton) | 기본 2-Pass Triton 스캔 | `1,069 µs` | `2.01 TB/s` | 다중 패스 대역폭 낭비 |
| `CUB` (`V29`) | 캐시된 CUDA 13.4 `cub::DeviceScan::InclusiveSum` | `931.0 µs` | `2.31 TB/s` | 공식 NVIDIA 라이브러리 기준 |
| `V28` (`#978974`) | `31+1` 워프 특화 레지스터 타일 (`1024T`, `1 CTA/SM`) | `845.207 µs` / `846.740 µs` (`#8`) | `2.54 TB/s` | `1 CTA/SM` 구조는 HBM3 읽기/쓰기 전이중 중첩 부족 |
| `V31` (`#979061`) | **`16+1` (`544T`, `2 CTAs/SM`) + 하이브리드 `S=13` `cp.async.cg` (`104 KiB` SMEM) + Pre-Wait `R=3` 레지스터 스캔 (`2^15` 완전 분할)** | **`724.811 µs`** / **`723.413 µs`** (`#4`) | `2.96 TB/s` | **`-120.4 µs` 폭발!!** `2 CTAs/SM`으로 HBM3 전이중 읽기/쓰기 중첩 달성 + `cp.async` 비행 중 `R=3` 스캔 100% 은폐 |
| `V32` (`#979075`) | **Hopper 2-CTA 포터블 클러스터 (`__cluster_dims__(2,1,1)`)** | **`722.880 µs`** / **`722.480 µs`** (`#4`) | `2.97 TB/s` | **`-1.93 µs`**: 인접 타일을 같은 GPC에 동시 배치해 룩백 거리·지역성 최적화 |
| **`V34` (`#979081`, 최종)** | **`cudaLaunchKernelEx` `cl(2) LoadBalancing` + Head-Untouched Tail-36 MiB L2 Write-Retention (`ld.EF`, 스토어 분기 0) + `spec=2` + `__nanosleep(128)`** | **🥉 `718.224 µs`** / `722.856 µs` (**`#3 / 31`**) | **`2.990 TB/s`** | **`-4.66 µs` 돌파!!** `#4 Ganto12`(`719.04 µs`) 격파, **세계 1위까지 단 `+0.539 µs`!** |
| `V35` (`#979092`) | Fused Pass 2+3 (`S=12 R=4`, `STS.128` 0회, `LDS.128` -33%, `WOUT1`-first) | `726.080 µs` / **`721.483 µs`** | — | **공식 Secret 역대 최고 기록 (`V34` Secret 대비 `-1.37 µs`)** |
| `V37` / `V40 WTEU` (`#979101`) | `__nanosleep(128)` 지연 프리룩백 + `HEAD st.global.wt` + `TAIL 36M ld.EF + st.EU` | `720.693 µs` / `722.504 µs` (**Modal: `717.01 µs` mean / `716.74 µs` med / `715.20 µs` best!**) | **`2.995 TB/s`** | Cycle-0 L2 폴링 미스 제거 + `st.wt` 헤드 정리로 Modal H100 `SOL memcpy` 대비 `+6.05 µs` 달성 |

### 2.2 `V34` (`718.224 µs`, 🥉 세계 3위) 핵심 파이프라인

```mermaid
flowchart LR
    A["cl(2) LoadBalancing: 2 CTAs/SM (544T, 55 regs, 0 spill)"] --> B["cp.async.cg(S=13, 104 KiB) + Tail-36M L2::evict_first"]
    B --> C["Pre-Wait R=3 __ldg + Warp Scan (100% hidden in HBM3 flight)"]
    C --> D["Pass 1 SMEM Sum -> bar.arrive 1 -> Pass 2 SMEM Prescan"]
    A --> E["Dedicated Warp 16: Speculative Lookback (spec=2) + 128B State + nanosleep(128)"]
    E --> F["bar.arrive 2 -> Coalesced STG.128 (0 store branch, Tail retained in 50 MiB L2)"]
    D --> F
```

### 2.3 Modal Labs 25–40에서 실측 기각한 접근들

- **DSMEM 클러스터 병합 룩백 (`V35`/`V36`, Lab 28 — `736–827 µs`)**: `st.shared::cluster` + `fence.acq_rel.cluster`는 정상 동작했으나, `barrier.cluster.wait`가 빠른 CTA를 느린 CTA에 묶어 `-14 µs` 이상 손해.
- **1D TMA 벌크 로드 (`cp.async.bulk`, Lab 36 — `725–741 µs`)**: `mbarrier` + 데이터 워프 동기화 오버헤드가 워프 독립 `cp.async.cg`보다 컸음.
- **264-CTA 퍼시스턴트 동적 `atomicAdd` 루프 (Lab 35 — `727–773 µs`)**: 반복 간 `__syncthreads()` + `atomicAdd`가 CTA 간 HBM3 읽기/쓰기 중첩을 깨뜨림.
- **`cudaLimitPersistingL2CacheSize=31M` (Lab 29 — `1,335–1,793 µs`)**, **`ALL-EF-IN` (`737–742 µs`)**, **`cp.async.ca` (`748 µs`)**, **4-CTA/SM `8+1` (`726 µs`)**.

---

## 3. Deep Dive #2 — `histogram_v2` on H100 (SM90): `42.61 µs → 11.117 µs` (🥈 공식 세계 `#2 / 32`)

- **문제**: `uint8[10,485,760]` (10.0 MiB, `10%` hot-bin `evil_value` 경합, `0%–100%` 경합 테스트) → `int64[256]` 정확 카운트
- **Modal `clock64()` 구간별 X-Ray 실측 (Lab 9)**:
  - `clear_l2()` 직후 빈 커널(`empty_kernel`) 런치 바닥: **`5.22 µs`**
  - `V49` 실제 GPU 실행 시간: **`5.92 µs`** (`SMEM 제로잉 + PRE=2`: `0.06 µs`, `로드 + red.shared`: `4.66 µs`, `512T 협업 에필로그`: `0.63 µs`, `전역 32-bit 아토믹`: `0.57 µs`)
- **최종 소스**: [submissions/histogram_v2/submission.py](submissions/histogram_v2/submission.py) (`#979067` `V49` 원본)

### 3.1 실측 진화 과정 (H100 SXM5)

| 버전 | 핵심 아키텍처 변경 | Public | Secret | 핵심 교훈 |
|---|---|---|---|---|
| `V1` (Triton) | 기본 Triton 블록 히스토그램 | `42.61 µs` | `42.43 µs` | 베이스라인 |
| `CUB` | CUDA 13.4 `cub::DeviceHistogram` | `140.0 µs` | — | 10 MiB에서 다중 패스·준비 오버헤드 과다 |
| `V5 → V12` | 단일 커널 락프리 `g_packed[256]` (`cudaMemsetAsync` 제거) | `14.15 → 12.74 µs` | `12.67 µs` | **`-1.63 µs`**: 2번째 GPU 런치 제거 |
| `V13 → V14` | `R=32` 0-뱅크충돌 SMEM + 128B L2 패딩 + 프리페치 | `12.12 → 11.72 µs` | `12.06 µs` | 뱅크 충돌·L2 false sharing 제거 |
| `V36` | 제로-프리앰블 `128×1024` 분할 + 128 SM 분산 L2 프리페치 | `11.380 µs` | `11.383 µs` | 공식 **`#3 / 32`** (`badelsteinlelbach` `11.66 µs`·`Sam` `11.46 µs` 추월) |
| `V47` (`#978947`) | Cycle-0 5-로드 `ld.global.cs.v4.u32` + 128-way 고유 빈 회전 | `11.200 µs` | `11.334 µs` | `salad`(`11.286 µs`) 추월, **🥈 공식 세계 `#2 / 32` 등극!** |
| **`V49` (`#979067`, 최종)** | **`128×512 cl(1)` (`63` regs, `0` spill) + `PRE=2` 파이프라인 + 직접 바이트 오프셋 `red.shared.cta.add.u32` + 512T 무충돌 협업 에필로그** | **🥈 `11.117 µs`** | **🥈 `11.149 µs`** | **`-0.083 µs` Public / `-0.185 µs` Secret!** Public·Secret·100% all-zero 최악 경합 모두 **`11.12–11.20 µs`** 평탄화! |

- **Modal Labs 9–11 기각 검증**: 제로-아토믹 128 KiB `SWAR32`/`U8-DIR`(`14.81 µs`)은 RMW(`LDS+ADD+STS`) 지연 때문에 fire-and-forget `red.shared`(`11.14 µs`)에 패배; 청크 TMA(`12.53–14.01 µs`), `R=64/128`(`11.26–11.68 µs`), `132 CTA`(`11.45 µs`) 모두 `V49`에 패배.

---

## 4. Deep Dive #3 — `grayscale_v2` on B200 (SM100): `789.28 µs → 596.011 µs → 591.509 µs` (🔥 공식 세계 `#5 / 52`, `7.261 TB/s`)

- **문제**: `float32[16384, 16384, 3]` (`3.0 GiB` 읽기) → `float32[16384, 16384]` (`1.0 GiB` 쓰기), 총 **`4.0 GiB`**
- **달성 유효 대역폭**: **`7.261 TB/s`** (`591.509 µs` — **B200 HBM3e 이론 피크 `8.0 TB/s`의 90.8%**)
- **전 세계 52명 중 `595.957 µs` 벽을 깬 단 5팀 중 하나** (`#6–#8` 전원 `595.957 µs` 동률 대비 **`-4.45 µs` 격차!**)
- **최종 소스**: [submissions/grayscale_v2/submission.py](submissions/grayscale_v2/submission.py) (`V33` `#979106`, 0-`createpolicy` `46`-reg Secret PB `593.493 µs`)

### 4.1 실측 진화 과정 (Blackwell B200, Labs 13–26 + 공식 제출)

| 버전 | 핵심 아키텍처 돌파구 | Public | Secret | 유효 BW | 핵심 교훈 |
|---|---|---|---|---|---|
| `V1` (Triton) | 기본 Triton RGB→Gray | `789.28 µs` | `788.35 µs` | `5.44 TB/s` | 베이스라인 |
| `V11` / `V21` / `V35` | 1D TMA (`48K`/`36K`/2-stage) | `598.0–608.2 µs` | `596.8 µs` | `7.18 TB/s` | 단발 1D TMA는 `598.0 µs` 하한 |
| `V26` (`#978869`) | 1-step 100% coalesced 256-bit `ld.global.nc.v8.b32` + 패딩 0B 무충돌 XOR 스위즐 `i ^ ((i >> 3) & 1)` + `st.global.v8.b32` | `596.011 µs` (`#8`) | `595.94 µs` | `7.21 TB/s` | 글로벌 `#6–#8` `595.957 µs` 벽 도달 |
| **`V28` (`#979074`)** | **2-Zone Blackwell 126 MiB L2 Write-Retention (`Head`: `ld.nc + st.L2::ef`; `Tail 126M`: `ld.nc.chint(EF) + st.chint(EL,0.5)`) + `cl(4)`** | **🔥 `591.509 µs` (`#5 / 52`)** | `602.771 µs` | **`7.261 TB/s`** | **`-4.50 µs`로 `595.957 µs` 벽 완전 돌파!!** `#4 Sam`(`590.93 µs`)까지 `+0.58 µs`, `#1 Nebius`(`588.29 µs`)까지 `+3.22 µs` |
| `V29` / `V31` | Zero-`createpolicy` `PURE46` (`46` regs, `5 CTAs/SM`) `last 56 MiB` (`< 63 MiB` 50% L2 워터마크) `ld.nc.L2::ef + st.wb` | `594.28–594.47 µs` | `593.906 µs` | Modal: `7.255 TB/s` (`592.00 µs` / `best 590.88 µs`) | `V28` 대비 Secret `-8.9 µs` 안정화, Modal 실측 `-3.4 µs` 빠름 |
| **`V33` (`#979106`, 최종)** | **`PURE46 56 MiB` + `HEAD st.global.cs.v8.b32` + `cl(4)`** | `594.440 µs` | **🔥 `593.493 µs`** | **`7.237 TB/s`** | **역대 최고 Secret (`V26` 대비 `-2.45 µs`)**, 0-`createpolicy`, `46` regs, `0` spill |

### 4.2 Blackwell B200 126 MiB L2 Write-Retention 물리 법칙 (Labs 15–25)

1. **정확한 대역폭 분해 (Lab 15)**: 순수 읽기 `SOL_ro (3 GiB TMA 96K) = 449.38 µs` + 순수 쓰기 `SOL_wo (1 GiB STG.256) = 147.09 µs`. `3:1` 읽기:쓰기 비율 때문에 일반 `ld.nc + st.wb`는 커널 종료 시 `126 MiB` L2의 75%를 1회성 `rgb`로 채우고 `out`은 ~31 MiB만 남김.
2. **스킵-스토어 이론 천장 진단 (Lab 23)**: 마지막 `64 MiB` 쓰기 생략(`DIAG-1`) = `593.56 µs`, 마지막 `128 MiB` 쓰기 생략(`DIAG-2`) = **`584.35 µs` (`-12.89 µs`)** — 588 µs대 세계 1위권의 핵심이 커널 종료 시점의 L2 write-retention임을 정량 입증.
3. **오직 `L2::evict_first`만 작동 — `.cs`/`.lu`/`.cv`는 무효 (Lab 24)**: `ld.global.cs`/`lu`/`cv`/`nc`는 전원 `596.2–596.7 µs`(보존 효과 0)였으며, 오직 `ld.global.nc.L2::evict_first.v8.b32`만이 **`592.00 µs` mean / `590.88 µs` best (`7.255 TB/s`)**를 달성했고 B200 L2의 50% dirty writeback 워터마크 직하인 **`56–64 MiB`**에서 정확히 정점을 찍음.
4. **세밀한 듀얼-다이 스트라이핑 & 1-커널 우위 (Labs 23 & 25)**: `2×512M`·`4×256M`·`8×128M` 파티션 리매핑은 모두 악화(`595.5–600.5 µs`)해 B200 HBM3e의 세밀한 듀얼-다이 스트라이핑을 확인. 2-커널 온칩 SRAM 버퍼 슈퍼테일(`28.9–47.4 MiB`)은 커널 간 드레인 배리어 비용으로 `603.2 µs` 기록.

---

## 5. H100 (SM90) & B200 (SM100) 실기에서 검증한 10가지 하드웨어 법칙

1. **2-Zone L2 Write-Retention은 B200(`126 MiB` L2)과 H100(`50 MiB` L2) 양쪽 모두에서 결정적이다**: 전체가 아닌 마지막 L2 워터마크 구간 읽기만 `L2::evict_first`로 지정해 전역 `.L2::evict_first` 페널티(`+7 µs`)를 피하면서 `grayscale_v2` `#8 → #5`(`-4.50 µs`), `prefixsum_v2` `#4 → 🥉 #3`(`-4.66 µs`) 도약.
2. **`2 CTAs/SM` 하이브리드 `cp.async.cg` + Pre-Wait 레지스터 스캔이 H100 HBM3 전이중 대역폭을 연다 (`-120.4 µs`)**: `1024T 1 CTA/SM`(`845 µs`)에서 `16+1 544T 2 CTAs/SM`(`S=13` SMEM + `R=3` 사전 스캔, `55` regs, `0` spill)로 전환해 `2.54 → 2.990 TB/s` 달성.
3. **Hopper `cl(2) LoadBalancing` 클러스터는 `cl(1)`과 DSMEM 병합 룩백을 모두 이긴다**: `cl(2) LoadBalancing`은 `-2.4 µs`를 절감한 반면 DSMEM `barrier.cluster.wait`는 빠른 CTA를 느린 CTA에 묶어 `+14 µs` 손해.
4. **Cycle-0 `__nanosleep(128)` 지연 프리룩백이 불필요한 L2 폴링 미스를 없앤다**: Modal H100 `prefixsum_v2`를 `717.01 µs` mean / `716.74 µs` med(`2.995 TB/s`)까지 단축.
5. **Blackwell SM100에서 `ld.global.cs`/`lu`/`cv`는 L2 evict-first를 발동시키지 않는다**: 오직 `L2::evict_first`만 3:1 읽기 트래픽으로부터 `out`을 보호하며 `56–64 MiB` 워터마크에서 최적화.
6. **H100 `histogram_v2`에서 fire-and-forget `red.shared.cta.add.u32`가 모든 제로-아토믹 대안을 압도한다 (`11.12 µs` vs. `14.81 µs`)**: `5.22 µs` 런치 바닥 위 실제 GPU 연산은 단 `5.92 µs`.
7. **`.L2::256B` 프리페치 힌트는 H100·B200 스트리밍 워크로드 모두에서 손해다 (`+1~12 µs`)**.
8. **Blackwell 256-bit `ld.global.nc.v8.b32` + 0-패딩 XOR 스위즐 `i ^ ((i >> 3) & 1)`은 1D TMA를 압도한다 (`591.5 µs` vs. `598.0 µs`)**.
9. **정적 퍼시스턴트 CTA는 B200 `grayscale_v2`(`+20~70 µs`)와 H100 `prefixsum_v2`(`+5~280 µs`) 모두에서 GigaThread 하드웨어 디스패치에 패배한다**.
10. **동일 Modal GPU 풀에서도 노드별 실리콘 편차가 `2~6 µs` 존재한다**: 모든 A/B 비교는 반드시 동일 GPU 위 `SOL memcpy` / `DIAG-0` 기준선 대비 상대 격차로 검증해야 한다.

---

## 6. 이력서 / GitHub / LinkedIn 복붙용 요약

### 한국어 (이력서 · 포트폴리오)

- **GPU MODE (KernelBot) 공식 리더보드 H100 / B200 CUDA·PTX 커널 최적화 — 전 종목 Top 5 · 2관왕 포디엄** *(2026.11)*
  - **`histogram_v2` (NVIDIA H100) 🥈 공식 세계 `#2 / 32` (`11.117 µs` Public / `11.149 µs` Secret)**: 초기 Triton(`42.61 µs`) 대비 **3.83×**, CUDA 13.4 CUB(`140 µs`) 대비 **12.6×** 가속. `128×512 cl(1)` `63`-reg 무스필 커널, `PRE=2` Cycle-0 `ld.global.cs.v4.u32`, 직접 바이트 오프셋 `red.shared.cta.add.u32`, 512T 무충돌 협업 에필로그 및 128-way 고유 빈 회전 락프리 리덕션 구현(`clock64()` 실측 GPU 실행 `5.92 µs`).
  - **`prefixsum_v2` (NVIDIA H100) 🥉 공식 세계 `#3 / 31` (`718.224 µs` Public / `721.483 µs` Secret PB)**: 세계 1위(`717.685 µs`)까지 **`+0.539 µs` (`0.075%`)**, CUDA 13.4 `cub::DeviceScan`(`931 µs`) 대비 **`-212.8 µs`** 단축(**`2.990 TB/s`**, HBM3 피크 89.3%). `16+1` 워프 특화 `2 CTAs/SM`(`55` regs, `0` spill), `S=13` `cp.async.cg` + Pre-Wait `R=3` 레지스터 스캔(`2^15` 완전 분할), Hopper `cl(2) LoadBalancing` 클러스터, Tail-36 MiB L2 Write-Retention 구현.
  - **`grayscale_v2` (NVIDIA B200) 🔥 공식 세계 `#5 / 52` (`591.509 µs` Public / `593.493 µs` Secret PB)**: **Two-Zone Blackwell 126 MiB L2 Write-Retention** + 네이티브 256-bit `v8.b32` + 패딩 0B 무충돌 XOR 스위즐(`i ^ ((i >> 3) & 1)`) + `cl(4)` 클러스터로 **`7.261 TB/s` (B200 HBM3e 피크 90.8%)** 달성, 글로벌 `#6–#8` 벽(`595.957 µs`) **`-4.45 µs`** 격파.

### English (Resume · LinkedIn · GitHub)

- **GPU MODE (KernelBot) Official Leaderboards — Hand-Tuned SM90 (H100) & SM100 (B200) CUDA/PTX Kernels (Top 5 All 3 Tracks, 2 Global Podiums)** *(Nov 2026)*
  - **`histogram_v2` (H100) — 🥈 Official World `#2 / 32` (`11.117 µs` Public / `11.149 µs` Secret)**: **3.83×** over Triton (`42.61 µs`) and **12.6×** over CUDA 13.4 CUB (`140 µs`) via zero-spill `128×512 cl(1)` (`63` regs), `PRE=2` Cycle-0 `ld.global.cs.v4.u32`, direct byte-offset `red.shared.cta.add.u32`, 512T conflict-free cooperative epilogue, and 128-way unique bin-rotated 32-bit lock-free reduction (`5.92 µs` GPU time via `clock64()` X-ray).
  - **`prefixsum_v2` (H100) — 🥉 Official World `#3 / 31` (`718.224 µs` Public / `721.483 µs` Secret PB)**: Within **`+0.539 µs` (`0.075%`)** of World `#1` (`717.685 µs`) and **`-212.8 µs`** faster than CUDA 13.4 `cub::DeviceScan` (`931 µs`) at **`2.990 TB/s`** (89.3% HBM3 peak) via `16+1` warp-specialized `2 CTAs/SM` (`55` regs, `0` spill), `S=13` `cp.async.cg` + pre-wait `R=3` register scan (`2^15` exact tile), Hopper `cl(2) LoadBalancing` clusters, and Tail-36 MiB L2 write-retention.
  - **`grayscale_v2` (B200) — 🔥 Official World `#5 / 52` (`591.509 µs` Public / `593.493 µs` Secret PB)**: Reached **`7.261 TB/s` (90.8% of B200 8.0 TB/s HBM3e peak)** by combining Two-Zone Blackwell 126 MiB L2 Write-Retention with native 256-bit `v8.b32`, zero-padding conflict-free XOR-swizzled (`i ^ ((i >> 3) & 1)`) warp SMEM, and `cl(4)` clusters — breaking the `#6–#8` `595.957 µs` wall by **`-4.45 µs`**.
