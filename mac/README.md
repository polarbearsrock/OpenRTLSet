# OpenRTLSet on Apple silicon

This folder ports the paper's **full-set fine-tuning recipe** and its **VerilogEval v1 evaluation** to a single Mac with [MLX](https://github.com/ml-explore/mlx). The goal is to apply the paper's exact technique to smaller models (Qwen2.5-Coder 0.5B, 1.5B, 3B) and see whether they gain as much as the paper's 7B–34B models.

**Results are in [RESULTS.md](RESULTS.md).** In short, the small models gain more real skill than the paper's 7B, and fine-tuned 3B comes within about 2 points of the paper's fine-tuned 7B at pass@1.

Nothing outside `mac/` is changed. The original cluster code lives in `LLM_flow/`.

## Setup

Needs Homebrew, then:

```bash
brew install python@3.12 autoconf bison flex gperf
python3.12 -m venv .venv && .venv/bin/pip install -r mac/requirements.txt
bash mac/setup_tools.sh        # builds Icarus Verilog 12, installs and patches VerilogEval v1
.venv/bin/hf download ESCAD/OpenRTLSet --repo-type dataset
for m in 0.5B 1.5B 3B 7B; do .venv/bin/hf download Qwen/Qwen2.5-Coder-$m-Instruct; done
.venv/bin/python mac/prepare_data.py   # writes mac/data/full/ (126,641 examples)
```

`setup_tools.sh` makes two changes to third-party code:
- **Icarus Verilog:** adds `#include <mach-o/dyld.h>` so it builds on macOS.
- **VerilogEval v1:** switches on its simulation block, which ships commented out on purpose because it runs model-written Verilog through the simulator.

## Workflow

```bash
# Train: stops at the paper's last evaluated checkpoint (40,960 steps), saving every 10,240
.venv/bin/python mac/train.py --model 1.5B --out runs/qwen1.5b-full

# Evaluate a base model, or a checkpoint (Machine + Human, 20 samples per problem), unquantized
.venv/bin/python mac/evaluate.py --model 1.5B --out results/base-1.5b-bf16
.venv/bin/python mac/evaluate.py --model 1.5B --run runs/qwen1.5b-full --step 20480 --out results/ft-1.5b-20480-bf16

# The paper's 4-bit FP4 loading, for comparing with its 7B numbers
.venv/bin/python mac/evaluate.py --model 7B --precision paper-fp4 --out results/base-7b
```

`evaluate.py` writes every raw completion plus `summary.json`, which holds pass@1/5/10 under two scorings:
- **strict:** the raw completion, exactly what the paper scored.
- **lenient:** code extracted from a markdown block, with any repeated `module top_module(...);` header removed.

Base instruct models usually answer in a ```` ```verilog ```` block, which strict scoring counts as a syntax error. Comparing the two scores separates learning the output format from learning Verilog.

**Why small models are scored unquantized.** The paper scored every model after compressing its weights to bitsandbytes 4-bit FP4 (`--precision paper-fp4` here). That is harmless at 7B, but it roughly halves the scores of 0.5B and 1.5B, and it breaks Qwen2.5-Coder-3B outright: the answers become garbled text. This is not a porting bug. The paper's own stack (transformers + bitsandbytes, run on CPU) gives the same output token for token. A fine-tuned model scored against a baseline that FP4 has damaged would mostly be measuring repaired damage, so the default is `--precision bf16`.

Base models, lenient pass@1 on VerilogEval-Machine (bf16 vs FP4): 0.5B 8.3 vs 3.7, 1.5B 19.4 vs 9.3, 3B 24.1 vs 0.8, 7B 49.5 vs 49.3.

**Why attention gets fp32 inputs during training.** MLX 0.32's fused attention kernel (`mx.fast.scaled_dot_product_attention`) computes wrong gradients in bf16 when a layer's attention scores get large, and Qwen2.5 has a few such layers. In our first runs this made 0.5B training blow up, nudged 1.5B slightly, and left 3B untouched. `train.py --attention fp32`, the default, feeds the same kernel fp32 inputs; the forward pass and evaluation never needed it. With dropout off, the fixed trainer matches a PyTorch + PEFT run on identical data and starting weights to within 0.05% loss per step. `parity.py` runs that comparison.

Measured on an M5 Ultra (96 GB):
- **Training to step 40,960:** 0.5B ≈ 2.5 h, 1.5B ≈ 4.2 h, 3B ≈ 7.1 h.
- **One evaluation (both benchmarks):** about 20–25 min per model in bf16. In paper-fp4 it takes 30 min to 2 h, longest for models FP4 makes ramble.

## How closely this follows the paper

| | Paper (LLM_flow/) | Here |
|---|---|---|
| Data | `final_verilog_dataset.jsonl` (cluster file) | HF `ESCAD/OpenRTLSet`, same prompt format, >8,192-token examples dropped |
| LoRA | r 16, α 32, dropout 0.1, targets `qkv_proj,o_proj` | same; Qwen2.5 has no `qkv_proj`, so LoRA lands **only on `o_proj`** in both |
| Optimizer | AdamW, lr 8e-5 cosine over 102,400 steps, no warmup, wd 1e-4, clip 0.3 | same (clipping and bias correction added on top of mlx_lm) |
| Batch | 2 GPUs × 1 sequence | 1 sequence × 2 accumulation steps (same loss averaging) |
| Loss | all tokens, no prompt masking, fp32 logits | same (mlx_lm's default loss counts one extra padding target; fixed) |
| Checkpoints evaluated | 20,480 and 40,960 | same |
| Eval weights | bitsandbytes **4-bit FP4**, double quant, fp16 compute, rest fp32 | **unquantized bf16 by default** (see above). `--precision paper-fp4` uses the same quantization (bitsandbytes' own code) in MLX; its greedy output matches transformers + bitsandbytes token for token on 3B |
| Sampling | T 0.7; top_p 0.8, top_k 20, repetition penalty from each model's generation_config | same, applied in Hugging Face's order |
| Length | 8,192 tokens, prompt included | same |

**Can't be matched exactly:**
- **Sample order:** the paper's data file and its multi-GPU sharding differ from ours.
- **Random draws:** CUDA and Metal produce different random numbers.
- **Numerics:** small floating-point differences between the two GPU stacks.

**Two quirks of the paper that a faithful replication inherits:**
- **No real validation set:** its "validation" set is the training set, so no validation loss is tracked here either.
- **Fuzzer-heavy data:** 42% of the training examples come from one fuzzer repo (`lac-dcc/chimera`).

## Files

- `prepare_data.py`: builds the training text exactly as the paper's `gen_tokenized_dataset.py`.
- `train.py`: LoRA training with the paper's recipe.
- `evaluate.py`: paper-style generation plus strict and lenient scoring.
- `parity.py`: checks `train.py` against a PyTorch + PEFT run, step by step, on identical inputs.
- `summarize.py`: builds the tables and the chart in `RESULTS.md` (`figures/gains_by_size.svg`) from `scores/`.
- `scores/`: one file per evaluation, its `summary.json` plus per-problem pass counts. It is the part of `results/` the tables need; `summarize.py --collect` rebuilds it.
- `verilogeval_v1.py`: runs VerilogEval v1's scorer on macOS by forcing the Linux "fork" start method.
- `setup_tools.sh`, `requirements.txt`: environment setup.
- `bench_generate.py`, `configs/full_recipe.yaml`: speed benchmarks only.
