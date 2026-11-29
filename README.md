# GPU MODE H100 (SM90) & B200 (SM100) CUDA/PTX Kernels

Hand-tuned inline CUDA/PTX kernels for the official [GPU MODE KernelBot (`pmpp_v2`)](https://github.com/gpu-mode/reference-kernels) leaderboards on live **NVIDIA Hopper (H100 SXM5)** and **Blackwell (B200)** GPUs — achieving **Top 5 in the world across all three tracks**, including **two global podiums**: **🥈 `#2 / 32` on H100 `histogram_v2`**, **🥉 `#3 / 31` on H100 `prefixsum_v2`** (within **`+0.539 µs` / `0.075%`** of World `#1`), and **🔥 `#5 / 52` on B200 `grayscale_v2`** (**`7.26 TB/s`**, smashing the `#6–#8` wall by `-4.45 µs`).

- **English Engineering Writeup**: [BLOG_EN.md](BLOG_EN.md)
- **한국어 기술 분석 및 실험 기록**: [TECHNICAL_WRITEUP.md](TECHNICAL_WRITEUP.md)

## Official Leaderboard Results (`wjdrka`, verified 2026-11-29)

| Leaderboard | GPU | Official Rank | Public / Best Secret | Official IDs | Highlights | Kernel |
|---|---|---|---|---|---|---|
| **`histogram_v2`** | **H100 (SM90)** | 🥈 **`#2 / 32`** | **`11.117 µs`** / **`11.149 µs`** | `#979067` (`V49`) | `128×512` `cl(1)` exact tiling (`63` regs, `0` spill), `PRE=2` Cycle-0 `ld.global.cs.v4.u32`, direct byte-offset `red.shared.cta.add.u32` (0 bank conflicts even on 100% all-zero), 512T 0-conflict cooperative epilogue + **128-way unique bin rotation** (**3.83×** vs. Triton, **12.6×** vs. CUDA 13.4 CUB) | [submission.py](submissions/histogram_v2/submission.py) |
| **`prefixsum_v2`** | **H100 (SM90)** | 🥉 **`#3 / 31`** | **`718.224 µs`** / **`721.483 µs`** | `#979081` (`V34`), `#979092` (`V35`) | **`16+1` warp-specialized** `2^15`-float zero-spill tile (`55` regs, `2 CTAs/SM`), `S=13` `cp.async.cg` + pre-wait `R=3` register scan, Hopper **`cl(2)` `LoadBalancing` cluster** (`cudaLaunchKernelEx`), **Head-Untouched Tail-36 MiB L2 Write-Retention** (**`2.990 TB/s`**, **`-212.8 µs`** vs. CUDA 13.4 CUB, only **`+0.539 µs`** from World `#1`!) | [submission.py](submissions/prefixsum_v2/submission.py) |
| **`grayscale_v2`** | **B200 (SM100)** | 🔥 **`#5 / 52`** | **`591.509 µs`** / **`593.493 µs`** | `#979074` (`V28`), `#979106` (`V33`) | **Two-Zone Blackwell 126 MiB L2 Write-Retention** + 1-step 100%-coalesced 256-bit `ld.global.nc.v8.b32` / `st.global.v8.b32` + zero-padding conflict-free XOR swizzle `i ^ ((i >> 3) & 1)` + **`cl(4)`** cluster (**`7.261 TB/s`**, 90.8% HBM3e peak; `-4.45 µs` ahead of tied `#6–#8` at `595.957 µs`; repo holds zero-`createpolicy` `46`-reg `V33` Secret PB) | [submission.py](submissions/grayscale_v2/submission.py) |

Live leaderboard API links:
[histogram_v2 / H100](https://site--bot--dxfjds728w5v.code.run/submissions/histogram_v2/H100) ·
[prefixsum_v2 / H100](https://site--bot--dxfjds728w5v.code.run/submissions/prefixsum_v2/H100) ·
[grayscale_v2 / B200](https://site--bot--dxfjds728w5v.code.run/submissions/grayscale_v2/B200)

## Repository Layout

```text
.
├── BLOG_EN.md                              # English deep-dive technical post (190+ live Modal & KernelBot experiments)
├── TECHNICAL_WRITEUP.md                    # Korean deep-dive technical post & resume/portfolio snippets
├── submissions/
│   ├── histogram_v2/submission.py          # H100 #2 / 32  (V49 #979067: 11.117 us Public / 11.149 us Secret)
│   ├── prefixsum_v2/submission.py          # H100 #3 / 31  (V34 #979081: 718.224 us Public / 722.856 us Secret)
│   └── grayscale_v2/submission.py          # B200 #5 / 52  (V33 #979106: 593.493 us Secret PB; V28 #979074: 591.509 us Public #5)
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
   popcorn-cli submit --no-tui --mode test submissions/histogram_v2/submission.py
   popcorn-cli submit --no-tui --mode benchmark submissions/histogram_v2/submission.py
   popcorn-cli submit --no-tui --mode leaderboard submissions/histogram_v2/submission.py
   ```

## Evaluation Contract

All timings are measured by GPU MODE's `eval.py` after flushing L2 via `clear_l2_cache()` (256 MiB write) before every timed CUDA Event run. Ranked `leaderboard` mode regenerates inputs and validates exact outputs on every iteration.

| Submission | GPU | Shape & Dtype | Reference Tolerance |
|---|---|---|---|
| [histogram_v2](submissions/histogram_v2/submission.py) | H100 | `uint8[N]` → `int64[256]` | Exact match across all 256 bins (`0%`–`100%` contention) |
| [prefixsum_v2](submissions/prefixsum_v2/submission.py) | H100 | `float32[N]` → `float32[N]` | FP64 cumulative sum rounded to FP32, `rtol = 1e-5`, `atol = 1e-5 * (1 + ||x||_2)` |
| [grayscale_v2](submissions/grayscale_v2/submission.py) | B200 | `float32[S, S, 3]` → `float32[S, S]` | `0.2989 R + 0.5870 G + 0.1140 B`, `rtol = atol = 1e-4` |
