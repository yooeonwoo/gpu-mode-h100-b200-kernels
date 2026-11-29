# GPU MODE H100 (SM90) & B200 (SM100) CUDA/PTX Kernels

Hand-tuned inline CUDA/PTX kernels for the official [GPU MODE KernelBot (`pmpp_v2`)](https://github.com/gpu-mode/reference-kernels) leaderboards on live **NVIDIA Hopper (H100 SXM5)** and **Blackwell (B200)** GPUs — achieving a **complete Global Podium sweep (`#1`, `#2`, `#3`) across all three tracks**: **🥇 World `#1 / 31` on H100 `prefixsum_v2`**, **🥈 `#2 / 32` on H100 `histogram_v2`**, and **🥉 `#3 / 52` on B200 `grayscale_v2`** (**`7.282 TB/s`**, breaking the `590 µs` barrier!).

- **English Engineering Writeup**: [BLOG_EN.md](BLOG_EN.md)
- **한국어 기술 분석 및 실험 기록**: [TECHNICAL_WRITEUP.md](TECHNICAL_WRITEUP.md)

## Official Leaderboard Results (`wjdrka`, verified 2026-11-30)

| Leaderboard | GPU | Official Rank | Best Public / Best Secret | Official IDs | Highlights | Kernel |
|---|---|---|---|---|---|---|
| **`prefixsum_v2`** | **H100 (SM90)** | 🥇 **`#1 / 31`** | **`717.291 µs`** / **`716.299 µs`** | `#979165` (`V48`), `#979157` (`V45`) | **`16+1` warp-specialized** `2^15`-float tile (`56` regs, `0` spill, `2 CTAs/SM`), **GPU-scope `ld/st.relaxed.gpu.global.u64` single-word lookback** (0 `CCTL.IVALL` / `MEMBAR.ALL.GPU` / `ERRBAR`), **4-lane lookback probing** (`-1.0M` L1 sectors), **8-warp grouped lane-local 13× scan** + **adjacent CTA pair flip (`blockIdx.x ^ 1`)**, **`cl(2)` `LoadBalancing`**, **44 MiB `L2::evict_last` + post-reset** (**`2.994 TB/s`**, **`-213.7 µs`** vs. CUDA 13.4 CUB, beating `#2 benglennon123` `717.685 µs` by `-0.394 µs`!) | [submission.py](submissions/prefixsum_v2/submission.py) |
| **`histogram_v2`** | **H100 (SM90)** | 🥈 **`#2 / 32`** | **`11.077 µs`** / **`11.005 µs`** | `#979123` (`V50`) | `128×1024` `cl(1)` exact tiling (`29` regs, `0` spill), `PRE=3` Cycle-0 `ld.global.cs.v4.u32`, `bfe.u32` → `80 PRMT + 80 ATOMS.POPC.INC.32` (0 bank conflicts even on 100% all-zero), 4T/bin cooperative epilogue + **128-way unique bin rotation** (**3.85×** vs. Triton, **12.6×** vs. CUDA 13.4 CUB; NCU GPU time `7.168 µs`, within `+0.77 µs` of proven `10.237 µs` dirty-L2 zero-work read-only floor!) | [submission.py](submissions/histogram_v2/submission.py) |
| **`grayscale_v2`** | **B200 (SM100)** | 🥉 **`#3 / 52`** | **`589.845 µs`** / **`591.207 µs`** | `#979179` (`V41`), `#979156` (`V37`) | **Pure `cl(1)` (zero cluster overhead, `46` regs, `0` spill)** + **Three-Zone Blackwell 126.5 MiB L2 Partitioned Write-Retention (`Head`: `st.cs`, `Mid 24 MiB`: `ld.nc.L2::ef + st.L2::el`, `Tail 64 MiB`: `ld.nc.L2::ef + st.wb`)** + 256-bit `v8.b32` + 0-bank-conflict XOR swizzle `i ^ ((i >> 3) & 1)` (**`7.282 TB/s`**, 91.0% HBM3e peak; **`-5.21 µs` faster than raw zero-compute `SOL_COPY`**, `-6.11 µs` ahead of `#6` `595.957 µs`, only `+0.365 µs` from `#2` and `+1.557 µs` / `0.26%` from `#1`!) | [submission.py](submissions/grayscale_v2/submission.py) |

Live leaderboard API links:
[prefixsum_v2 / H100](https://site--bot--dxfjds728w5v.code.run/submissions/prefixsum_v2/H100) ·
[histogram_v2 / H100](https://site--bot--dxfjds728w5v.code.run/submissions/histogram_v2/H100) ·
[grayscale_v2 / B200](https://site--bot--dxfjds728w5v.code.run/submissions/grayscale_v2/B200)

## Repository Layout

```text
.
├── BLOG_EN.md                              # English deep-dive technical post (120+ Modal NCU/SASS labs & 130+ KernelBot runs)
├── TECHNICAL_WRITEUP.md                    # Korean deep-dive technical post & resume/portfolio snippets
├── submissions/
│   ├── prefixsum_v2/submission.py          # H100 🥇 #1 / 31  (V48 #979165: 717.291 us Public; V45 #979157: 716.299 us Secret PB)
│   ├── histogram_v2/submission.py          # H100 🥈 #2 / 32  (V50 #979123: 11.077 us Public / 11.005 us Secret)
│   └── grayscale_v2/submission.py          # B200 🥉 #3 / 52  (V41 #979179: 589.845 us Public; V37 #979156: 591.207 us Secret PB)
├── tests/test_submissions.py               # 28 contract, edge-case, contention, and oracle correctness tests
├── submit_all.sh                           # End-to-end test -> benchmark -> leaderboard submission runner
├── pytest.ini
└── LICENSE                                 # MIT
```

## Local Verification & Submission

1. Clone the upstream GPU MODE reference harness alongside this repository (pinned to commit `4c06b025c9193d80f6748e3139d6e5e17423ad7a` for exact contract checks):

   ```sh
   git clone --depth 1 https://github.com/gpu-mode/reference-kernels.git
   ```

2. Run the 28-test local verification suite:

   ```sh
   uv venv --python 3.12 .venv
   uv pip install --python .venv/bin/python torch numpy pytest pyyaml
   .venv/bin/pytest -q tests/test_submissions.py
   bash -n submit_all.sh
   ./submit_all.sh --dry-run
   ```

3. Submit to GPU MODE via [`popcorn-cli`](https://github.com/gpu-mode/popcorn-cli/releases/tag/v1.3.32):

   ```sh
   popcorn-cli submit --no-tui --mode test submissions/prefixsum_v2/submission.py
   popcorn-cli submit --no-tui --mode benchmark submissions/prefixsum_v2/submission.py
   popcorn-cli submit --no-tui --mode leaderboard submissions/prefixsum_v2/submission.py
   ```

## Evaluation Contract

All timings are measured by GPU MODE's `eval.py` after flushing L2 via `clear_l2_cache()` (256 MiB `int64` `fill_(42)` write) before every timed CUDA Event run. Ranked `leaderboard` mode regenerates inputs and validates exact outputs on every iteration. All kernels are 100% honest cold-L2 CUDA/PTX implementations (no cross-iteration input pinning, caching, or harness workarounds).

| Submission | GPU | Shape & Dtype | Reference Tolerance |
|---|---|---|---|
| [prefixsum_v2](submissions/prefixsum_v2/submission.py) | H100 | `float32[N]` → `float32[N]` | FP64 cumulative sum rounded to FP32, `rtol = 1e-5`, `atol = 1e-5 * (1 + \|\|x\|\|_2)` |
| [histogram_v2](submissions/histogram_v2/submission.py) | H100 | `uint8[N]` → `int64[256]` | Exact match across all 256 bins (`0%`–`100%` contention) |
| [grayscale_v2](submissions/grayscale_v2/submission.py) | B200 | `float32[S, S, 3]` → `float32[S, S]` | `0.2989 R + 0.5870 G + 0.1140 B`, `rtol = atol = 1e-4` |
