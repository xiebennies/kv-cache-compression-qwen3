# KV Cache Compression for Qwen3-8B

A hackathon entry that compresses the KV cache of **Qwen3-8B** on long contexts (4k–16k tokens) while keeping generation quality as close to the uncompressed model as possible.

| Leaderboard | Compression ratio | Performance | Final score |
|---|---|---|---|
| Public | **99.11×** | **99.90** | — |
| Hidden | 38.66× | 79.38 | **15.35** |

Hidden-leaderboard score = compression ratio × (performance / 100)<sup>4</sup>. Check: 38.66 × 0.7938<sup>4</sup> ≈ 15.35.
Screenshots are in [`results/`](results/).

## Files

| File | Description |
|---|---|
| [`compress.py`](compress.py) | The submitted `KVCompressor` (`compress()` / `decompress()`) |
| `assets.pt` | Pre-calibrated generic parameters: a 128×128 PCA basis and per-dimension variances for every (layer, head), calibrated on generic text and independent of the test data |
| [`results/`](results/) | Public and hidden leaderboard screenshots |

## Task setup

The grader prefills only the context, calls `compress()`, serializes the result, calls `decompress()`, then appends the question and runs greedy decoding.
`decompress()` may not run the model; it can only use the object returned by `compress()` and fixed parameters set in `__init__`.

## Method

### 1. Token selection (which KV entries to keep)

- **KVzip importance.** Append "Repeat the previous context exactly." to the context and use the attention paid while reconstructing it (max over each GQA group), weighted by ‖W_O v‖, as the importance of every (layer, head, token) entry. The global top-k entries survive, and each head keeps its own tokens.
- **Structured shortcut.** Regexes detect RULER-like structure (needle sentences, `VAR X = ...` chains, numbered word lists) and keep only the informative spans plus a small KVzip extra. When it fires, it reaches about 100× with almost no quality loss.
- **General path.** When no structure is detected, keep `keep_safe = 0.2` of the entries chosen by KVzip.

### 2. Transform coding

- Keys are **un-rotated (RoPE removed)**; positions are restored from the stored keep mask. Values are used as is.
- Each (layer, head) is centered by the fp16 mean of its kept rows and projected onto the fixed PCA basis from `assets.pt`.
- Bits per PCA dimension are allocated by **reverse water-filling** on the calibrated variances (2 bits/dim on average), and each dimension is quantized with a Gaussian **Lloyd-Max** codebook plus a per-row uint8 log2 gain.
- **Mixed precision:** the most important entries use 3 bits.
- **Sink tokens are stored raw in bf16.** Their keys lie far outside the calibrated distribution and receive most of the attention; quantizing them made the attention KL about 10× worse.
- A final **lossless zlib** pass compresses the coded object.

`decompress()` multiplies back by the basis, adds the mean and re-applies RoPE from the config formula, without any model weights.

## Analysis: why 99× on the public set but 39× on the hidden set?

**1. 39× is exactly the theoretical ratio of the general path.**
Keeping 20% of entries at 2 bits/dim (versus 16-bit bf16) gives 1 / (0.2 × 2/16) = 40×. Subtracting about 3% overhead for gains, means and keep masks leaves about 38.7×, almost exactly the observed 38.66×.

**2. The hidden set almost never triggered the structured shortcut.**
The ratio is total original bytes ÷ total compressed bytes. If even a few hidden samples had taken the ~100× structured path, the overall ratio would be clearly above 40×. So nearly every hidden sample fell back to the general path.

**3. Likely shape of the hidden data.**
The public set was most likely fixed RULER templates (magic-number needles, VAR chains, common/frequent word extraction), which is exactly what the regexes target. The hidden set was probably reworded templates or other task types such as multi-document QA or summarization. There the location of the key information is unknown in advance, and 20% KVzip selection with 2-bit quantization drops performance to about 79.

**4. Another possible loss.**
`score_budget = 30s`: on a slower grading machine, chunks that are not scored in time keep a score of -1e30 and are dropped, which hurts long contexts.

## Lessons learned

- **The 4th-power scoring makes performance far more important than compression.** Going from 79 to 95 performance multiplies the score by 2.06. A more conservative general path, such as 20% kept at 3 bits (~26×) or 30% at 3 bits (~18×), would match or beat 15.35 if it reached about 95 performance.
- **Structure-specific vs general compression.** Structure-aware selection reaches ~100× nearly losslessly in distribution, but fails completely once the distribution shifts. Shortcuts should be designed to cost nothing when they miss, and validated locally on reworded templates and non-RULER data such as LongBench.
- **Coding is independent of selection.** RoPE removal + PCA + water-filling + Lloyd-Max + raw sink tokens is a transform-coding stage that can follow any token-selection method.

## Environment

Competition grading environment: Python 3.13, torch 2.11 (CUDA 12.8), transformers 4.57, NVIDIA RTX 5090 (32 GB).
`compress.py` depends only on `torch`, `numpy`, `transformers` and the standard library; `assets.pt` must sit in the same directory as `compress.py`.

`tools/calib_hpca.py` (PCA basis calibration) and `results/SUMMARY.md` (ablations), which the code comments mention, were internal tools during the competition and are not included here.

## Team

Built as a team project (team name: 北投早餐你問我 你比問一百個北投人都準).
