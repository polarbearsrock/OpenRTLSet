"""Check mac/train.py (MLX) against a PyTorch run of the paper's recipe on identical inputs.

Both sides see the same examples in the same order (mlx_lm's length-sorted, seeded permutation,
rebuilt here) and start from the same LoRA weights (MLX's seeded init, copied into PEFT). Each
logs one line per optimizer step, so the two loss curves can be compared step by step.

  mlx    runs mac/train.py itself, logging every optimizer step (optionally with LoRA dropout off)
  torch  transformers + PEFT + torch AdamW, as LLM_flow/finetuning/.../train_iccad_challenge_2024.py
         sets them up: bf16 base weights, LoRA r16/alpha 32 on "qkv_proj,o_proj", AdamW
         (wd 1e-4), cosine 8e-5 over 102,400 steps, clip 0.3, mean of two per-sequence mean
         losses per step (= 2 GPUs x batch 1). --lora-dtype bf16 adds the paper's
         peft_module_casting_to_bf16 (LoRA weights, and so AdamW state, in bf16; norms in fp32;
         bf16 autocast). --lora-dtype fp32 keeps LoRA in fp32, as MLX does.

With dropout off the two sides should track each other closely; dropout masks can't be matched
across frameworks, so with dropout on only the overall behaviour is comparable.

Usage:
  python mac/parity.py mlx   --seed 101 --steps 150 --dropout 0 --out runs/parity/mlx-s101-nodrop
  python mac/parity.py torch --seed 101 --steps 150 --dropout 0 --lora-dtype fp32 --out runs/parity/torch-s101-nodrop-fp32
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import train  # noqa: E402  (mac/train.py)

LR, SCHEDULE, WD, CLIP, ACCUM = 8e-5, 102400, 1e-4, 0.3, 2


def data_order(seed, n):
    """The first n examples mlx_lm's iterate_batches yields after np.random.seed(seed), batch size 1."""
    z = np.load(HERE / "data/full/train.tokens.npz")
    flat, off = z["flat"], z["offsets"]
    lens = np.diff(off)
    np.random.seed(seed)
    idx = sorted(range(len(lens)), key=lambda i: lens[i])  # stable, like mlx_lm's sorted()
    perm = np.random.permutation(len(idx))
    return [flat[off[idx[p]]:off[idx[p] + 1]] for p in perm[:n]]


def mlx_lora_init(repo, seed):
    """LoRA A matrices exactly as train.py creates them (same seed, same random calls)."""
    import mlx.core as mx
    from mlx_lm import load
    from mlx_lm.tuner.utils import linear_to_lora_layers
    mx.random.seed(seed)
    model, _ = load(repo)
    model.freeze()
    linear_to_lora_layers(model, len(model.layers), dict(train.LORA))
    return [np.array(layer.self_attn.o_proj.lora_a.astype(mx.float32)) for layer in model.layers]


def run_mlx(a):
    train.LORA["dropout"] = a.dropout
    sys.argv = ["train.py", "--model", a.model, "--seed", str(a.seed), "--max-steps", str(a.steps),
                "--report-steps", "1", "--save-steps", str(10**9), "--attention", a.attention, "--out", a.out]
    train.main()


def run_torch(a):
    import torch
    import torch.nn.functional as F
    from peft import LoraConfig, get_peft_model
    from peft.tuners.lora import LoraLayer
    from transformers import AutoModelForCausalLM

    dev = "mps"
    repo = train.model_repo(a.model)
    seqs = data_order(a.seed, a.steps * ACCUM)
    init_a = mlx_lora_init(repo, a.seed)

    model = AutoModelForCausalLM.from_pretrained(repo, torch_dtype=torch.bfloat16, attn_implementation="sdpa")
    model.config.use_cache = False
    cfg = LoraConfig(r=16, lora_alpha=32, lora_dropout=a.dropout, bias="none", task_type="CAUSAL_LM",
                     target_modules=["qkv_proj", "o_proj"])
    model = get_peft_model(model, cfg)  # adapters start in fp32 (PEFT upcasts them)
    for name, mod in model.named_modules():
        if isinstance(mod, LoraLayer) and name.endswith("o_proj"):
            i = int(name.split(".layers.")[1].split(".")[0])
            with torch.no_grad():
                mod.lora_A["default"].weight.copy_(torch.from_numpy(init_a[i].T))  # MLX (in, r) -> torch (r, in)
                mod.lora_B["default"].weight.zero_()
    if a.lora_dtype == "bf16":  # utils.peft_module_casting_to_bf16 with bf16=True
        for name, mod in model.named_modules():
            if isinstance(mod, LoraLayer):
                mod.to(torch.bfloat16)
            if "norm" in name:
                mod.to(torch.float32)
    model.to(dev).train()
    params = [p for p in model.parameters() if p.requires_grad]
    print(f"trainable {sum(p.numel() for p in params):,} params, dtype {params[0].dtype}", flush=True)

    opt = torch.optim.AdamW(params, lr=LR, betas=(0.9, 0.999), eps=1e-8, weight_decay=WD)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 0.5 * (1 + math.cos(math.pi * s / SCHEDULE)))
    autocast = a.lora_dtype == "bf16"
    torch.manual_seed(a.seed)

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    log = open(out / "train_log.jsonl", "w")
    t0 = time.time()
    for step in range(1, a.steps + 1):
        losses = []
        for seq in seqs[(step - 1) * ACCUM: step * ACCUM]:
            ids = torch.from_numpy(seq.astype(np.int64))[None].to(dev)
            with torch.autocast(dev, dtype=torch.bfloat16, enabled=autocast):
                logits = model(input_ids=ids[:, :-1]).logits
            loss = F.cross_entropy(logits.float()[0], ids[0, 1:])
            (loss / ACCUM).backward()
            losses.append(loss.item())
        lr = sched.get_last_lr()[0]
        gnorm = torch.nn.utils.clip_grad_norm_(params, CLIP).item()
        opt.step()
        sched.step()
        opt.zero_grad(set_to_none=True)
        rec = {"optimizer_step": step, "train_loss": float(np.mean(losses)), "grad_norm": gnorm,
               "learning_rate": lr, "time": time.time() - t0}
        if step % 50 == 0 or step == a.steps:
            rec["lora_B_norm"] = float(torch.sqrt(sum((p.float() ** 2).sum() for n, p in model.named_parameters()
                                                      if "lora_B" in n)).item())
            print(f"step {step} loss {rec['train_loss']:.3f} gnorm {gnorm:.3f} "
                  f"{(time.time() - t0) / step:.2f}s/step", flush=True)
        log.write(json.dumps(rec) + "\n")
        log.flush()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("side", choices=["mlx", "torch"])
    ap.add_argument("--model", default="0.5B")
    ap.add_argument("--seed", type=int, default=101)
    ap.add_argument("--steps", type=int, default=150, help="optimizer steps")
    ap.add_argument("--dropout", type=float, default=0.0, help="LoRA dropout (paper: 0.1)")
    ap.add_argument("--lora-dtype", choices=["fp32", "bf16"], default="fp32", help="torch side only")
    ap.add_argument("--attention", choices=["fp32", "bf16"], default="fp32", help="mlx side only (train.py --attention)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    run_mlx(a) if a.side == "mlx" else run_torch(a)


if __name__ == "__main__":
    main()
