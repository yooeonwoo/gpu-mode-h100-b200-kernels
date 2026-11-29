# GPU MODE H100 (SM90) & B200 (SM100) CUDA/PTX Kernels

Hand-tuned inline CUDA/PTX kernels for the official [GPU MODE KernelBot (`pmpp_v2`)](https://github.com/gpu-mode/reference-kernels) leaderboards on live **NVIDIA Hopper (H100 SXM5)** and **Blackwell (B200)** GPUs — achieving **Top 3 on H100 `histogram_v2`** and **Top 10 across all three tracks**, outperforming official CUDA 13.4 CUB/CCCL baselines.

- **English Engineering Writeup**: [BLOG_EN.md](BLOG_EN.md)
- **한국어 기술 분석 및 실험 기록**: [TECHNICAL_WRITEUP.md](TECHNICAL_WRITEUP.md)

## Official Leaderboard Results (`wjdrka`, verified 2026-11-29)

| Leaderboard | GPU | Official Rank | Public / Secret | Submission ID | Highlights | Kernel |
|---|---|---|---|---|---|---|
| **`histogram_v2`** | **H100 (SM90)** | 🥉 **`#3 / 32`** | **`11.38 µs` / `11.38 µs`** | `#978882` | Zero-preamble `128`-CTA exact tiling, `R=32` bank-conflict-free SMEM, 128-SM distributed L2 prefetch, 8-way rotated 128B 32-bit lock-free epilogue (**3.74×** vs. Triton, **12.3×** vs. CUDA 13.4 CUB) | [submission.py](submissions/histogram_v2/submission.py) |
| **`grayscale_v2`** | **B200 (SM100)** | 🔥 **`#8 / 52`** | **`596.01 µs` / `595.94 µs`** | `#978869` | 1-step 100%-coalesced Blackwell 256-bit `ld.global.nc.v8.b32` + zero-padding conflict-free XOR swizzle `i ^ ((i >> 3) & 1)` warp SMEM + `st.global.v8.b32` (**7.21 TB/s**, 90.1% HBM3e peak, zero TMA / zero CTA barriers) | [submission.py](submissions/grayscale_v2/submission.py) |
| **`prefixsum_v2`** | **H100 (SM90)** | 🔥 **`#8 / 31`** | **`858.31 µs` / `859.20 µs`** | `#978823` | `32,768`-float register-resident zero-SMEM (`132 B`) tile, 64-bit epoch-tagged decoupled lookback + full Warp `1..31` scan overlap (**`-73 µs`** vs. CUDA 13.4 `cub::DeviceScan`) | [submission.py](submissions/prefixsum_v2/submission.py) |

Live leaderboard API links:
[histogram_v2 / H100](https://site--bot--dxfjds728w5v.code.run/submissions/histogram_v2/H100) ·
[grayscale_v2 / B200](https://site--bot--dxfjds728w5v.code.run/submissions/grayscale_v2/B200) ·
[prefixsum_v2 / H100](https://site--bot--dxfjds728w5v.code.run/submissions/prefixsum_v2/H100)

## Repository Layout

```text
.
├── BLOG_EN.md                              # English deep-dive technical post (70+ live experiments & SM90/SM100 laws)
├── TECHNICAL_WRITEUP.md                    # Korean deep-dive technical post & resume/portfolio snippets
├── submissions/
│   ├── histogram_v2/submission.py          # H100 #3 / 32  (11.38 us)
│   ├── grayscale_v2/submission.py          # B200 #8 / 52  (596.01 us Public / 595.94 us Secret)
│   └── prefixsum_v2/submission.py          # H100 #8 / 31  (858.31 us)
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
| [grayscale_v2](submissions/grayscale_v2/submission.py) | B200 | `float32[S, S, 3]` → `float32[S, S]` | `0.2989 R + 0.5870 G + 0.1140 B`, `rtol = atol = 1e-4` |
| [prefixsum_v2](submissions/prefixsum_v2/submission.py) | H100 | `float32[N]` → `float32[N]` | FP64 cumulative sum rounded to FP32, `rtol = 1e-5`, `atol = 1e-5 * (1 + ||x||_2)` |
