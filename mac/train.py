"""LoRA fine-tuning with the paper's full-set recipe, on Apple silicon (MLX).

Reproduces LLM_flow/finetuning/job_scripts/openrtlset-131k/*/run_ft_*.slurm
(HF Trainer + PEFT + DeepSpeed on 2 GPUs) as closely as MLX allows. It uses
mlx_lm's training loop but overrides the parts that differ from the paper:

  paper (PyTorch)                         here
  --------------------------------------  -------------------------------------------
  2 GPUs x batch 1, mean of the two       batch 1, 2 gradient-accumulation micro-steps
  per-sequence mean losses                (same averaging)
  labels = input_ids, no prompt masking   loss on every next-token target of the text,
                                          no padding targets (mlx_lm's default loss
                                          also counts one padding position; fixed here)
  logits upcast to fp32 for the loss      logits upcast to fp32 for the loss
  LoRA r16 / alpha 32 / dropout 0.1 on    rank 16, scale 2.0, dropout 0.1 on
  "qkv_proj,o_proj" -> o_proj only        self_attn.o_proj (Qwen2.5 has no qkv_proj)
  AdamW (torch), betas .9/.999, eps 1e-8, AdamW with bias correction (mlx_lm's default
  weight decay 1e-4                       turns it off), same betas/eps/decay
  max_grad_norm 0.3                       global-norm clipping at 0.3 (mlx_lm has none)
  cosine LR 8e-5 over 102,400 steps,      same schedule; training stops at --max-steps
  no warmup; ckpts every 10,240 steps     (default 40,960, the paper's last evaluated
                                          checkpoint); adapters saved every 10,240 steps
  text = chat template + pad token        same text, tokenized as-is (mlx_lm's text
                                          dataset would append an extra <|im_end|>)
  bf16 weights, gradient checkpointing    bf16 weights, gradient checkpointing

Not reproducible: the exact sample order (their data file and multi-GPU sharding
differ) and their CUDA numerics. The paper's "validation" set was the training
set and its eval interval exceeded max_steps, so no validation runs here either.

Usage:
  python mac/train.py --model 0.5B --out runs/qwen0.5b-full
  python mac/train.py --model 0.5B --out runs/smoke --max-steps 40 --save-steps 20 --report-steps 10
"""
import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from importlib.metadata import version
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np
from mlx.utils import tree_flatten
from mlx_lm import load
from mlx_lm.tuner.callbacks import TrainingCallback
from mlx_lm.tuner.datasets import CacheDataset
from mlx_lm.tuner.trainer import TrainingArgs, train
from mlx_lm.tuner.utils import linear_to_lora_layers

LORA = {"rank": 16, "scale": 2.0, "dropout": 0.1, "keys": ["self_attn.o_proj"]}
GRAD_ACCUM = 2  # = the paper's 2 GPUs x per-device batch 1


def model_repo(name: str) -> str:
    return name if "/" in name else f"Qwen/Qwen2.5-Coder-{name}-Instruct"


class TokenDataset:
    """Pre-tokenized examples; process() adds nothing (no extra EOS)."""

    def __init__(self, seqs):
        self._seqs = seqs

    def __getitem__(self, idx):
        return self._seqs[idx]

    def __len__(self):
        return len(self._seqs)

    def process(self, d):
        return (d, 0)


def tokenize_file(path: Path, hf_tokenizer, cache: Path):
    """Tokenize the paper-format texts once and cache them (all Qwen2.5 sizes share a tokenizer)."""
    if cache.exists():
        z = np.load(cache)
        flat, offsets = z["flat"], z["offsets"]
    else:
        texts = [json.loads(line)["text"] for line in open(path)]
        seqs = []
        for i in range(0, len(texts), 4096):
            seqs.extend(hf_tokenizer(texts[i:i + 4096]).input_ids)
        offsets = np.cumsum([0] + [len(s) for s in seqs]).astype(np.int64)
        flat = np.concatenate([np.asarray(s, dtype=np.int32) for s in seqs])
        np.savez(cache, flat=flat, offsets=offsets)
    return [flat[offsets[i]:offsets[i + 1]] for i in range(len(offsets) - 1)]


def paper_loss(model, batch, lengths):
    """Mean next-token cross-entropy over each text's own tokens (fp32 logits)."""
    inputs, targets = batch[:, :-1], batch[:, 1:]
    logits = model(inputs).astype(mx.float32)
    steps = mx.arange(1, targets.shape[1] + 1)
    # target j is token j+1; real targets are tokens 1 .. length-1
    mask = mx.logical_and(steps >= lengths[:, 0:1], steps < lengths[:, 1:])
    ce = nn.losses.cross_entropy(logits, targets) * mask
    ntoks = mask.sum()
    return ce.sum() / ntoks, ntoks


class ClippedAdamW(optim.AdamW):
    """AdamW that clips the (already accumulated and averaged) gradient's global norm."""

    def __init__(self, *args, max_grad_norm: float, **kwargs):
        super().__init__(*args, **kwargs)
        self.max_grad_norm = max_grad_norm

    def apply_gradients(self, gradients, parameters):
        gradients, _ = optim.clip_grad_norm(gradients, self.max_grad_norm)
        return super().apply_gradients(gradients, parameters)


def use_fp32_attention():
    """Feed attention fp32 queries/keys/values (output cast back to bf16).

    MLX 0.32's fused attention (mx.fast.scaled_dot_product_attention) computes a wrong backward
    pass in bf16 when a layer's attention scores are large (hundreds to ~13,000; Qwen2.5 has a few
    such layers). Its forward pass stays accurate, so evaluation is unaffected. The gradient
    through that call comes out wrong by ~50% up to ~1e10x, and the error flows into every LoRA
    layer upstream of it. In 0.5B the worst layer is layer 4, so on ~15% of training sequences the
    LoRA gradients of layers 0-3 blow up and clipping crushes the real gradient. In 1.5B and 3B
    the worst layer is layer 0, which has nothing trainable upstream, so they only got smaller,
    non-exploding errors from other layers. With fp32 inputs the same kernel's gradient matches
    an fp32 reference, and training matches PyTorch on identical inputs (mac/parity.py)."""
    fused = mx.fast.scaled_dot_product_attention

    def sdpa(queries, keys, values, *args, **kwargs):
        f32 = mx.float32
        return fused(queries.astype(f32), keys.astype(f32), values.astype(f32), *args, **kwargs).astype(queries.dtype)

    mx.fast.scaled_dot_product_attention = sdpa


class JsonlLogger(TrainingCallback):
    def __init__(self, path: Path):
        self.f = open(path, "a")

    def on_train_loss_report(self, info):
        info = dict(info)
        info["optimizer_step"] = info["iteration"] // GRAD_ACCUM
        info["time"] = time.time()
        self.f.write(json.dumps(info) + "\n")
        self.f.flush()


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="0.5B, 1.5B, 3B, 7B or a HF repo id")
    ap.add_argument("--out", required=True, help="run directory")
    ap.add_argument("--data", default=str(Path(__file__).resolve().parent / "data/full/train.jsonl"))
    ap.add_argument("--max-steps", type=int, default=40960, help="optimizer steps to train")
    ap.add_argument("--schedule-steps", type=int, default=102400, help="cosine schedule length (paper max_steps)")
    ap.add_argument("--save-steps", type=int, default=10240)
    ap.add_argument("--report-steps", type=int, default=100)
    ap.add_argument("--lr", type=float, default=8e-5)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--max-grad-norm", type=float, default=0.3)
    ap.add_argument("--max-seq-length", type=int, default=8192)
    ap.add_argument("--seed", type=int, default=100)
    ap.add_argument("--attention", choices=["fp32", "bf16"], default="fp32",
                    help="fp32 works around MLX's bf16 attention-gradient bug (see use_fp32_attention); "
                         "bf16 = the fused kernel as used for the first 0.5B/1.5B/3B runs")
    a = ap.parse_args()
    if a.attention == "fp32":
        use_fp32_attention()

    out = Path(a.out)
    if (out / "adapters.safetensors").exists():
        sys.exit(f"{out} already has a trained adapter; pick a new --out")
    out.mkdir(parents=True, exist_ok=True)

    mx.random.seed(a.seed)  # LoRA init and dropout
    np.random.seed(a.seed)  # data order
    repo = model_repo(a.model)
    model, tokenizer = load(repo)

    data = Path(a.data)
    seqs = tokenize_file(data, tokenizer._tokenizer, data.with_suffix(".tokens.npz"))
    assert seqs[0][0] == tokenizer._tokenizer.convert_tokens_to_ids("<|im_start|>")
    assert seqs[0][-1] == tokenizer._tokenizer.pad_token_id, "texts should end with the pad token, as in the paper"
    assert max(len(s) for s in seqs) <= a.max_seq_length

    model.freeze()
    num_layers = len(model.layers)
    linear_to_lora_layers(model, num_layers, LORA)
    n_train = sum(v.size for _, v in tree_flatten(model.trainable_parameters()))
    print(f"{repo}: {len(seqs)} examples, LoRA on {LORA['keys']} in {num_layers} layers, {n_train:,} trainable params")

    schedule = optim.cosine_decay(a.lr, a.schedule_steps)
    opt = ClippedAdamW(learning_rate=schedule, betas=[0.9, 0.999], eps=1e-8,
                       weight_decay=a.weight_decay, bias_correction=True,
                       max_grad_norm=a.max_grad_norm)

    meta = {
        "model": repo, "args": vars(a), "lora_parameters": LORA, "num_layers": num_layers,
        "grad_accumulation_steps": GRAD_ACCUM, "trainable_params": n_train,
        "train_examples": len(seqs), "train_tokens": int(sum(len(s) for s in seqs)),
        "data_sha256": sha256(data),
        "git_commit": subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip(),
        "versions": {p: version(p) for p in ("mlx", "mlx-lm", "transformers")},
        "started": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    (out / "run.json").write_text(json.dumps(meta, indent=1))
    # What mlx_lm.load(adapter_path=...) reads
    (out / "adapter_config.json").write_text(json.dumps(
        {"fine_tune_type": "lora", "num_layers": num_layers, "lora_parameters": LORA, "model": repo}, indent=1))

    args = TrainingArgs(
        batch_size=1,
        iters=a.max_steps * GRAD_ACCUM,
        val_batches=0,
        steps_per_report=a.report_steps * GRAD_ACCUM,
        steps_per_eval=10**12,
        steps_per_save=a.save_steps * GRAD_ACCUM,
        adapter_file=out / "adapters.safetensors",
        max_seq_length=a.max_seq_length,
        grad_checkpoint=True,
        grad_accumulation_steps=GRAD_ACCUM,
    )
    t0 = time.time()
    train(model=model, optimizer=opt, train_dataset=CacheDataset(TokenDataset(seqs)), val_dataset=None,
          args=args, loss=paper_loss, training_callback=JsonlLogger(out / "train_log.jsonl"))

    # mlx_lm names checkpoints by micro-step; add the paper's optimizer-step names
    for it_file in sorted(out.glob("*_adapters.safetensors")):
        step = int(it_file.name.split("_")[0]) // GRAD_ACCUM
        link = out / f"checkpoint-{step}.safetensors"
        if not link.exists():
            os.symlink(it_file.name, link)
    meta["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
    meta["train_hours"] = round((time.time() - t0) / 3600, 2)
    (out / "run.json").write_text(json.dumps(meta, indent=1))
    print(f"done in {meta['train_hours']} h; checkpoints: {sorted(p.name for p in out.glob('checkpoint-*'))}")


if __name__ == "__main__":
    main()
