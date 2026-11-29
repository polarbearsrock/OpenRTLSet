# Results: the paper's full-set recipe on small models

**Question.** Do smaller Qwen2.5-Coder models gain as much as the paper's larger ones from the same OpenRTLSet fine-tuning recipe?

**Answer.** Mostly, they gain more. Some of the paper's headline gain is the model learning an output format, so this compares real skill: code is extracted from markdown before scoring, for the base model and the fine-tuned model alike. On that measure:
- **Gains by size:** pass@1 on VerilogEval-Machine rises by +22 points for 0.5B, +28 for 1.5B and +32 for 3B. The paper's 7B gains +8.
- **On VerilogEval-Human:** 1.5B and 3B also gain more than the paper's 7B (+16 and +18 vs +10), and 0.5B gains about the same (+9.5).
- **Fine-tuned 3B vs the paper's 7B:** fine-tuned 3B lands within about 2 points of the paper's fine-tuned 7B at pass@1, on both benchmarks. It trails by 6–10 points at pass@10.
- **The paper's headline 7B gain is mostly format:** its +53 points on VerilogEval-Machine is largely the model learning to answer without markdown fences.

![pass@1 before and after fine-tuning, by model size](figures/gains_by_size.svg)

*How to read the chart:*
- **Dotted segment:** the part of the gain that the paper's scoring counts, but that only reflects the base model dropping its markdown fences.
- **Solid segment:** skill actually gained. The labels give its size in points.
- **0.5B** is the mean of two training seeds.
- **The 7B fine-tuned score** is the paper's number (Tables V and VI); the 7B base scores are our measurements. The full tables are below.

## What was run

- **Recipe:** the paper's full-set recipe, unchanged.
  - LoRA rank 16, alpha 32, dropout 0.1 on `o_proj`.
  - AdamW at 8e-5, cosine schedule over 102,400 steps, no warmup, weight decay 1e-4, gradient clipping at 0.3.
  - Effective batch 2, and loss on every token.
- **Data:** the Hugging Face release of OpenRTLSet. After dropping texts longer than 8,192 tokens, 126,641 training texts remain.
  - [README.md](README.md) lists how this port differs from the paper's cluster setup.
- **Models:** Qwen2.5-Coder-0.5B, 1.5B and 3B Instruct.
  - Each is trained to the paper's two evaluated checkpoints, 20,480 and 40,960 steps.
  - 0.5B was trained twice (seeds 100 and 101); 1.5B and 3B once (seed 100).
  - Qwen2.5-Coder-7B was evaluated as a base model only.
- **Hardware:** one Mac Studio (M5 Ultra, 96 GB), MLX 0.32.4. Training to step 40,960 took 2.5 h for 0.5B, 4.2 h for 1.5B and 7.1 h for 3B.
- **Evaluation:** VerilogEval v1, Machine (143 problems) and Human (156 problems).
  - 20 samples per problem at temperature 0.7, scored as pass@1/5/10.
  - All models are loaded unquantized in bf16. Section 6 explains why we don't use the paper's 4-bit loading.
- **Two scorings:**
  - **Strict** scores the raw completion, which is what the paper scored.
  - **Lenient** first extracts the code from a markdown block. Base models almost always answer in a ```` ```verilog ```` block, which strict scoring fails as a syntax error.
  - After fine-tuning the two scorings agree within 1.3 points.
- **Confidence intervals:** 95% paired bootstraps over problems.

## 1. Gain by model size

Fine-tuned scores are from step 40,960.

### VerilogEval-Machine, pass@1

| Model | Base, strict | Base, lenient | Fine-tuned, strict | Gain, paper's scoring | Gain in real skill [95% CI] |
|---|---|---|---|---|---|
| 0.5B | 0.0 | 8.3 | 29.8 | +29.8 | **+21.8** [+16.9, +26.8] |
| 1.5B | 0.0 | 19.4 | 47.2 | +47.2 | **+27.9** [+22.6, +33.3] |
| 3B | 0.0 | 24.1 | 55.9 | +55.9 | **+31.7** [+25.4, +38.2] |
| 7B | 1.3 | 49.5 | 57.9 (paper) | +56.6 | **+8.4** (no CI: paper's fine-tune) |

### VerilogEval-Human, pass@1

| Model | Base, strict | Base, lenient | Fine-tuned, strict | Gain, paper's scoring | Gain in real skill [95% CI] |
|---|---|---|---|---|---|
| 0.5B | 0.0 | 2.8 | 11.9 | +11.9 | **+9.5** [+6.4, +13.0] |
| 1.5B | 0.0 | 5.1 | 21.1 | +21.1 | **+16.0** [+11.5, +20.7] |
| 3B | 0.0 | 8.9 | 27.1 | +27.1 | **+18.3** [+12.8, +24.0] |
| 7B | 1.4 | 18.6 | 28.4 (paper) | +27.0 | **+9.8** (no CI: paper's fine-tune) |

Notes on these tables:
- **"Gain in real skill"** is fine-tuned lenient minus base lenient.
- **0.5B rows** average the two seeds.
- **The paper's own base-7B strict score** is 4.7 (Table II, Machine only). Using it puts the paper-scoring 7B gain at +53.2, the figure behind the paper's headline.

## 2. Smaller models gain more real skill

- **On Machine:** all three small models gain far more than the paper's 7B, +22 to +32 points against +8.
- **On Human:** 1.5B and 3B gain more (+16 and +18 against +10), and 0.5B about the same (+9.5).
- **Significance:** every one of our gains has an interval that excludes zero by a wide margin.

The fine-tuned scores suggest why. After fine-tuning, 3B (55.9) and the paper's 7B (57.9) end up within 2 points of each other, even though they started 25 points apart (24.1 vs 49.5). This is consistent with the recipe lifting models toward a common level, so the models that start furthest below it gain the most. The level does rise with size: the paper's fine-tuned 32B reaches 65.1. But it rises much more slowly than the base scores do.

## 3. Most of the paper's 7B gain is formatting

Under the paper's strict scoring, base Qwen2.5-Coder-7B solves 4.7% of VerilogEval-Machine. Once its code is taken out of the markdown block, it solves 49.5%. The fine-tuned 7B reaches 57.9%.

So of the paper's reported +53 points:
- about 45 come from the model learning to answer without markdown fences;
- about 8 are new skill.

For the small models, formatting is a smaller share of the strict gain: 28% for 0.5B, 41% for 1.5B and 43% for 3B, against 84% for 7B.

## 4. Fine-tuned 3B vs the paper's fine-tuned 7B

| | Machine pass@1 / 5 / 10 | Human pass@1 / 5 / 10 |
|---|---|---|
| Fine-tuned 3B (ours) | 55.9 / 70.5 / 74.1 | 27.1 / 38.2 / 41.7 |
| Fine-tuned 7B (paper) | 57.9 / 74.9 / 80.2 | 28.4 / 45.6 / 51.9 |
| Base 7B, lenient (ours) | 49.5 / 65.7 / 69.7 | 18.6 / 27.8 / 29.6 |

- **pass@1:** the 2-point gaps are within noise; a single pass@1 score has a standard error of about 3 points.
- **pass@10:** the paper's 7B is clearly ahead, so it produces a correct answer on more problems when given several tries.
- **Fine-tuned 3B vs base 7B:** 3B beats it by +6.3 points on Machine [−0.4, +12.9] and +8.6 on Human [+2.6, +14.8].
- **Fine-tuned 1.5B vs base 7B:** it ties (−2.3 [−9.0, +4.5] Machine, +2.6 [−3.3, +8.5] Human).

## 5. Checkpoints and run-to-run noise

| Paired comparison, lenient pass@1 | Machine | Human |
|---|---|---|
| Step 40,960 vs 20,480, 0.5B seed 100 | +0.7 [−2.0, +3.4] | +1.4 [+0.1, +2.8] |
| Step 40,960 vs 20,480, 0.5B seed 101 | +1.8 [−0.7, +4.4] | −0.4 [−2.1, +1.2] |
| Step 40,960 vs 20,480, 1.5B | **+2.9** [+0.2, +5.5] | **+3.7** [+1.9, +5.6] |
| Step 40,960 vs 20,480, 3B | +0.2 [−2.2, +2.5] | +0.6 [−1.5, +2.8] |
| 0.5B seed 100 vs seed 101, step 40,960 | −1.2 [−4.2, +1.8] | +2.0 [+0.2, +3.9] |

- **Training longer:** going from step 20,480 to 40,960 clearly helps only 1.5B. 3B is already at its final score by step 20,480, at half the compute.
- **Seeds:** the two 0.5B seeds agree on Machine but differ by 2 points on Human. Treat single-run differences under about 2–3 points as noise.

## 6. Small models must be scored unquantized

The paper's evaluation script loads every model in bitsandbytes 4-bit FP4. That is harmless at 7B but damages the small models, and it breaks 3B outright.

| Base model, lenient pass@1 (Machine \| Human) | Unquantized bf16 | Paper's 4-bit FP4 |
|---|---|---|
| 0.5B | 8.3 \| 2.8 | 3.7 \| 1.7 |
| 1.5B | 19.4 \| 5.1 | 9.3 \| 3.5 |
| 3B | 24.1 \| 8.9 | 0.8 \| 0.8 |
| 7B | 49.5 \| 18.6 | 49.3 \| 17.0 |

Our port of the 4-bit loading matches transformers + bitsandbytes token for token, so this damage comes from the paper's setup, not from the port. All results above are bf16.

## 7. A training bug, and its fix

The first round of training used MLX's fused attention kernel in bf16. That kernel computes wrong gradients when a layer's attention scores get large: anywhere from about 50% off to many orders of magnitude too large. Its forward pass is fine, so evaluation was never affected. The damage depends on where the worst layer sits, because bad gradients only reach the trainable layers beneath it.

- **0.5B:** its worst layer (layer 4) sits above trainable layers 0–3, so the original 0.5B runs blew up. Each seed has one checkpoint that fell to 0.1–0.3 pass@1.
- **1.5B:** mildly affected. Against the original run, the fixed run scores +1.9 [−0.3, +4.1] on Machine.
- **3B:** unaffected. Its loss curve is identical to 3 decimals.

`train.py` now feeds the kernel fp32 inputs (`--attention fp32`, the default). With dropout off, it then matches a PyTorch + PEFT run on identical data and starting weights to within 0.05% loss per step ([parity.py](parity.py)). **Every fine-tuned result in this document comes from the fixed runs.** The `use_fp32_attention` docstring in [train.py](train.py) has the details.

## Caveats

- **The 7B fine-tune is the paper's, not ours.** Its numbers come from PyTorch on two A40 GPUs, scored with 4-bit loading. The paper doesn't say which checkpoint (20,480 or 40,960) its tables report, or how many samples it drew per problem. Our harness does reproduce the paper's base-7B strict score within 1.5 points (3.25 vs 4.7, using the same 4-bit loading), but the 7B gain mixes our base measurement with their fine-tuned one. Fine-tuning 7B here would remove that mismatch.
- **One training run each for 1.5B and 3B.** The 0.5B seeds suggest about 2 points of run-to-run spread.
- **Remaining differences from the paper's training:**
  - Our LoRA weights and optimizer state are fp32; the paper's are bf16.
  - The sample order differs.
  - MLX and CUDA numerics differ slightly.
- **Data inherited from the paper:** 42% of the training texts come from a single fuzzer repository (`lac-dcc/chimera`).
- **Only VerilogEval v1** was used. With 143 and 156 problems, a single pass@1 score carries about ±3 points of standard error.

## All fine-tuned checkpoints

Strict pass@1 / 5 / 10, Machine \| Human:

| Run | Step 20,480 | Step 40,960 |
|---|---|---|
| 0.5B, seed 100 | 27.6/42.9/47.5 \| 11.1/19.6/23.6 | 29.5/46.6/53.1 \| 13.3/22.2/26.1 |
| 0.5B, seed 101 | 27.6/43.9/50.1 \| 10.6/18.6/21.7 | 30.0/43.9/48.7 \| 10.5/20.8/25.7 |
| 1.5B | 44.4/61.1/66.1 \| 17.4/29.2/34.1 | 47.2/63.9/68.8 \| 21.1/32.9/38.1 |
| 3B | 55.7/68.8/72.3 \| 26.5/39.0/42.7 | 55.9/70.5/74.1 \| 27.1/38.2/41.7 |

## Reproducing

To retrain and re-evaluate, follow the steps in [README.md](README.md). The runs used here are `runs/qwen{0.5b,1.5b,3b}-fix` and `runs/qwen0.5b-fix-seed101`; their evaluations are `results/ft-*-fix-*-bf16`.

The raw evaluations (about 1 GB of completions) are not in git. [`scores/`](scores/) holds what the tables need from each one: its `summary.json` plus how many of the 20 samples passed on each problem. To regenerate every table and the chart in this document from those files:

```bash
.venv/bin/python mac/summarize.py
```

After a new evaluation, add `--collect` to rebuild `scores/` from `results/` first.
