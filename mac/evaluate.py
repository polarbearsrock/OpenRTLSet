"""Generate VerilogEval v1 completions like the paper and score them two ways.

Reproduces LLM_flow/verilogeval-inferences/generate_qwen_granite.py as run by the
paper's job scripts (prompt_type "baseline", desc_key "detail_description",
--temperature 0.7 --sample_k 20 --fp16, max_length 8192), on Apple silicon:

  * Prompt: chat template of the paper's system + user text, then .format_map()
    with the description and module header, tokenized as-is.
  * Weights: --precision bf16 (the default) runs the unquantized model.
    --precision paper-fp4 reproduces the paper's loading: bitsandbytes
    load_in_4bit (FP4, blocksize 64, double quantization, fp16 compute, other
    modules fp32). We quantize each linear layer (not lm_head) with
    bitsandbytes' own CPU code, then run the dequantized fp16 weights with fp16
    matmuls inside an fp32 model. FP4 is harmless at 7B but halves 0.5B/1.5B
    and wrecks Qwen2.5-Coder-3B (the paper's own transformers + bitsandbytes
    stack gives the same garbage), so small models are scored in bf16.
  * Fine-tuned models: LoRA is merged into the base weights before quantizing,
    like the paper's merge_and_unload step.
  * Sampling, in Hugging Face's order: repetition penalty over prompt + output,
    temperature 0.7, top-k, top-p. top_k / top_p / repetition_penalty come from
    the model's generation_config (the paper passed None, so HF used them).
    MLX's built-in sampler applies top-p before temperature, so we don't use it.
  * Stops at <|im_end|> or <|endoftext|>, or at 8192 total tokens; decoded with
    skip_special_tokens.

Scoring (VerilogEval v1 + Icarus Verilog 12, run in a separate process):
  strict  = the raw completion, exactly what the paper scored
  lenient = code pulled out of a markdown block, with a repeated
            `module top_module (...);` header removed, so a correct design
            isn't failed just for its formatting

Usage:
  python mac/evaluate.py --model 7B --precision paper-fp4 --out results/base-7b
  python mac/evaluate.py --model 1.5B --run runs/qwen1.5b-full --step 20480 --out results/ft-1.5b-20480
  python mac/evaluate.py --model 0.5B --out results/smoke --limit 5 --k 4
"""
import argparse
import json
import os
import re
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from huggingface_hub import hf_hub_download
from mlx.utils import tree_flatten, tree_unflatten
from mlx_lm import load
from mlx_lm.generate import BatchGenerator
from mlx_lm.sample_utils import make_repetition_penalty
from mlx_lm.tuner.utils import linear_to_lora_layers

SYS = "You only complete chats with syntax correct Verilog code. End the Verilog module code completion with 'endmodule'. Do not include module, input and output definitions."
QUESTION = "Implement the Verilog module based on the following description. Assume that signals are positive clock/clk edge triggered unless otherwise stated."
PROBLEM = "\n\n{description}\n\nModule header:\n\n{module_header}\n"
ROOT = Path(__file__).resolve().parent.parent
VE = ROOT / "external/verilog-eval"
BENCHMARKS = {
    "machine": ("data/VerilogEval_Machine.jsonl", "descriptions/VerilogDescription_Machine.jsonl"),
    "human": ("data/VerilogEval_Human.jsonl", "descriptions/VerilogDescription_Human.jsonl"),
}
IVERILOG_BIN = Path.home() / "iverilog12/bin"


def model_repo(name):
    return name if "/" in name else f"Qwen/Qwen2.5-Coder-{name}-Instruct"


# ---------------------------------------------------------------- model setup

def merge_adapter(model, run_dir: Path, step):
    cfg = json.loads((run_dir / "adapter_config.json").read_text())
    ckpt = run_dir / (f"checkpoint-{step}.safetensors" if step else "adapters.safetensors")
    model.freeze()
    linear_to_lora_layers(model, cfg["num_layers"], cfg["lora_parameters"])
    model.load_weights(str(ckpt), strict=False)
    fused = [(n, m.fuse()) for n, m in model.named_modules() if hasattr(m, "fuse")]
    model.update_modules(tree_unflatten(fused))
    return ckpt


class FP4Linear(nn.Module):
    """A bitsandbytes Linear4bit stand-in: fp16 weights dequantized from FP4, fp16 matmul."""

    def __init__(self, weight16, bias16):
        super().__init__()
        self.weight = weight16
        if bias16 is not None:
            self.bias = bias16

    def __call__(self, x):
        y = x.astype(mx.float16) @ self.weight.T
        if "bias" in self:
            y = y + self.bias
        return y.astype(x.dtype)


def quantize_like_paper(model):
    import torch
    import bitsandbytes.functional as F

    model.set_dtype(mx.float32)  # paper: torch_dtype=float32 for non-quantized modules
    swaps = []
    for name, m in model.named_modules():
        if isinstance(m, nn.Linear) and "lm_head" not in name:
            w = torch.from_numpy(np.array(m.weight.astype(mx.float32)))
            q, state = F.quantize_4bit(w, blocksize=64, compress_statistics=True, quant_type="fp4")
            w16 = F.dequantize_4bit(q, state, quant_type="fp4").to(torch.float16)
            b16 = m.bias.astype(mx.float16) if "bias" in m else None
            swaps.append((name, FP4Linear(mx.array(w16.numpy()), b16)))
    model.update_modules(tree_unflatten(swaps))
    mx.eval(model.parameters())
    return len(swaps)


def auto_batch(model, repo, precision, max_length, cap=160):
    """Sequences to generate at once so the KV cache fits even if every sequence runs to
    max_length. Budget = 90% of the GPU's recommended working set, minus the weights and
    4 GB of headroom, divided by 2.2 because growing the cache briefly holds two copies.
    The paper-fp4 setup keeps the cache in fp32."""
    cfg = json.load(open(hf_hub_download(repo, "config.json")))
    head_dim = cfg.get("head_dim") or cfg["hidden_size"] // cfg["num_attention_heads"]
    per_token = cfg["num_hidden_layers"] * 2 * cfg["num_key_value_heads"] * head_dim
    per_token *= 4 if precision == "paper-fp4" else 2
    weights = sum(v.nbytes for _, v in tree_flatten(model.parameters()))
    usable = 0.9 * mx.device_info()["max_recommended_working_set_size"]
    budget = (usable - weights - 4e9) / 2.2
    return max(8, min(cap, int(budget / (max_length * per_token))))


# ---------------------------------------------------------------- sampling

def hf_order_sampler(temp, top_k, top_p):
    """Temperature, then top-k, then top-p (Hugging Face's warper order), then sample."""

    def sample(logprobs):
        x = logprobs.astype(mx.float32) / temp
        idx = mx.argpartition(-x, kth=top_k - 1, axis=-1)[:, :top_k]
        vals = mx.take_along_axis(x, idx, axis=-1)
        order = mx.argsort(vals, axis=-1)  # ascending, as in HF's TopPLogitsWarper
        vals = mx.take_along_axis(vals, order, axis=-1)
        idx = mx.take_along_axis(idx, order, axis=-1)
        cum = mx.cumsum(mx.softmax(vals, axis=-1), axis=-1)
        remove = cum <= (1.0 - top_p)
        keep_last = mx.zeros((remove.shape[0], 1), dtype=mx.bool_)
        remove = mx.concatenate([remove[:, :-1], keep_last], axis=-1)
        vals = mx.where(remove, -mx.inf, vals)
        choice = mx.random.categorical(vals, axis=-1)
        return mx.take_along_axis(idx, choice[:, None], axis=-1).squeeze(-1)

    return sample


# ---------------------------------------------------------------- prompts

def load_problems(bench, limit=None):
    data_file, desc_file = BENCHMARKS[bench]
    headers = {}
    for line in open(VE / data_file):
        p = json.loads(line)
        headers[p["task_id"]] = p["prompt"]
    descs = [json.loads(l) for l in open(VE / desc_file) if l.strip()]
    if limit:
        descs = descs[:limit]
    return descs, headers


def build_prompts(hf_tok, descs, headers, k):
    template = hf_tok.apply_chat_template(
        [{"role": "system", "content": SYS}, {"role": "user", "content": QUESTION + PROBLEM}],
        tokenize=False, add_generation_prompt=True)
    items = []
    for d in descs:
        text = template.format_map({"description": d["detail_description"], "module_header": headers[d["task_id"]]})
        ids = hf_tok(text).input_ids
        items.extend((d["task_id"], ids) for _ in range(k))
    return items


# ---------------------------------------------------------------- lenient extraction

FENCE = re.compile(r"```[ \t]*([A-Za-z]*)[ \t]*\n(.*?)(?:```|\Z)", re.S)


def _end_of_module_header(code, start):
    """Index just past the ';' that ends `module name #(...) (...);`, or -1."""
    i = code.find("(", start)
    semi = code.find(";", start)
    if i == -1 or (semi != -1 and semi < i):
        return semi + 1 if semi != -1 else -1
    depth = 0
    for j in range(i, len(code)):
        c = code[j]
        if c == "(":
            depth += 1
        elif c == ")":
            depth -= 1
            if depth == 0:
                k = j + 1
                while k < len(code) and code[k].isspace():
                    k += 1
                if code.startswith("#", i - 1) or (k < len(code) and code[k] == "("):
                    return _end_of_module_header(code, k)  # parameter list, then ports
                return code.find(";", j) + 1 if code.find(";", j) != -1 else -1
    return -1


def lenient(completion):
    code = completion
    blocks = FENCE.findall(completion)
    if blocks:
        with_end = [b for _, b in blocks if "endmodule" in b]
        code = with_end[0] if with_end else blocks[0][1]
    m = re.search(r"\bmodule\s+top_module\b", code)
    if m:
        end = _end_of_module_header(code, m.end())
        if end > 0:
            code = code[end:]
    if "endmodule" not in code:
        code = code.rstrip() + "\nendmodule\n"
    return code


# ---------------------------------------------------------------- scoring

def pass_at_k(n, c, k):
    if n - c < k:
        return 1.0
    return 1.0 - float(np.prod(1.0 - k / np.arange(n - c + 1, n + 1)))


def score(samples_file: Path, problem_file: Path, workers: int):
    """Run VerilogEval v1 in a fresh process (forking a process that has used Metal is unsafe)."""
    env = dict(os.environ, PATH=f"{IVERILOG_BIN}:{os.environ['PATH']}")
    subprocess.run([sys.executable, "-W", "ignore", str(ROOT / "mac/verilogeval_v1.py"), str(samples_file),
                    f"--problem_file={problem_file}", f"--n_workers={workers}"],
                   env=env, check=True, capture_output=True)
    rows = [json.loads(l) for l in open(f"{samples_file}_results.jsonl")]
    per_task = {}
    for r in rows:
        per_task.setdefault(r["task_id"], []).append(r["passed"])
    out = {}
    for k in (1, 5, 10):
        vals = [pass_at_k(len(v), sum(v), k) for v in per_task.values() if len(v) >= k]
        if vals:
            out[f"pass@{k}"] = round(100 * float(np.mean(vals)), 2)
    kinds = Counter()
    for r in rows:
        res = r["result"]
        kinds["passed" if r["passed"] else
              "syntax_error" if "syntax error" in res else
              "compile_error" if "compile error" in res else
              "timed_out" if "timed out" in res else
              "wrong_output" if "out of" in res else "other"] += 1
    out["outcomes"] = dict(kinds)
    return out


# ---------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="0.5B, 1.5B, 3B, 7B or a HF repo id")
    ap.add_argument("--run", help="training run directory (omit for the base model)")
    ap.add_argument("--step", type=int, help="checkpoint step in --run (default: final adapters)")
    ap.add_argument("--precision", choices=["bf16", "paper-fp4"], default="bf16",
                    help="bf16 = unquantized; paper-fp4 = the paper's bitsandbytes 4-bit loading")
    ap.add_argument("--benchmarks", nargs="+", choices=list(BENCHMARKS), default=["machine", "human"])
    ap.add_argument("--k", type=int, default=20, help="samples per problem")
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--max-length", type=int, default=8192, help="prompt + completion tokens")
    ap.add_argument("--batch", type=int, help="sequences generated at once (default: sized to fit memory)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--limit", type=int, help="only the first N problems (smoke tests)")
    ap.add_argument("--workers", type=int, default=16, help="parallel simulations when scoring")
    ap.add_argument("--score-only", action="store_true",
                    help="re-score existing generations.jsonl instead of generating")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    repo = model_repo(a.model)
    gc = json.load(open(hf_hub_download(repo, "generation_config.json")))
    mx.random.seed(a.seed)

    meta = {"model": repo, "args": vars(a), "generation_config": gc,
            "started": time.strftime("%Y-%m-%d %H:%M:%S")}
    if not a.score_only:
        model, tok = load(repo)
        hf_tok = tok._tokenizer
        if a.run:
            meta["adapter"] = str(merge_adapter(model, Path(a.run), a.step))
        if a.precision == "paper-fp4":
            meta["fp4_linear_layers"] = quantize_like_paper(model)
        model.eval()
        if a.batch is None:
            a.batch = auto_batch(model, repo, a.precision, a.max_length)
        meta["batch"] = a.batch
        sampler = hf_order_sampler(a.temperature, gc["top_k"], gc["top_p"])
        penalty = make_repetition_penalty(gc["repetition_penalty"], context_size=a.max_length)
        stop_ids = sorted(tok.eos_token_ids)

    # keep results of benchmarks run earlier into the same --out
    summary_file = out / "summary.json"
    summary = json.loads(summary_file.read_text()) if summary_file.exists() else {}
    summary.setdefault("runs", []).append(meta)

    for bench in a.benchmarks:
        bdir = out / bench
        bdir.mkdir(exist_ok=True)
        descs, headers = load_problems(bench, a.limit)
        if a.score_only:
            rows = [json.loads(l) for l in open(bdir / "generations.jsonl")]
            gen_seconds = None
            prev = summary.get(bench, {})
            gen_minutes = prev.get("generation_minutes")
        else:
            rows, gen_seconds = generate(model, hf_tok, bench, descs, headers, a, sampler, penalty, stop_ids)
            gen_minutes = round(gen_seconds / 60, 1)
            with open(bdir / "generations.jsonl", "w") as f:
                f.writelines(json.dumps(r) + "\n" for r in rows)
        for mode, fn in (("strict", lambda c: c), ("lenient", lenient)):
            with open(bdir / f"samples_{mode}.jsonl", "w") as f:
                f.writelines(json.dumps({"task_id": r["task_id"], "completion": fn(r["completion"])}) + "\n"
                             for r in rows)

        problem_file = VE / BENCHMARKS[bench][0]
        if a.limit:  # VerilogEval requires every problem to be attempted; score against the subset
            keep = {d["task_id"] for d in descs}
            problem_file = bdir / "problems_subset.jsonl"
            with open(problem_file, "w") as f:
                f.writelines(l for l in open(VE / BENCHMARKS[bench][0]) if json.loads(l)["task_id"] in keep)

        res = {
            "problems": len(descs), "samples": len(rows), "generation_minutes": gen_minutes,
            "mean_completion_tokens": round(float(np.mean([r["n_tokens"] for r in rows])), 1),
            "hit_max_length": sum(r["finish_reason"] == "length" for r in rows),
            "strict": score(bdir / "samples_strict.jsonl", problem_file, a.workers),
            "lenient": score(bdir / "samples_lenient.jsonl", problem_file, a.workers),
        }
        summary[bench] = res
        summary_file.write_text(json.dumps(summary, indent=1))
        print(bench, json.dumps({k: res[k] for k in ("strict", "lenient", "generation_minutes")}), flush=True)

    meta["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
    summary_file.write_text(json.dumps(summary, indent=1))


def generate(model, hf_tok, bench, descs, headers, a, sampler, penalty, stop_ids):
    """k samples per problem, in the paper's prompt order; returns rows and seconds taken."""
    items = build_prompts(hf_tok, descs, headers, a.k)
    prompts = [ids for _, ids in items]
    t0 = time.time()
    gen = BatchGenerator(model, stop_tokens=[[t] for t in stop_ids], sampler=sampler,
                         logits_processors=[penalty], completion_batch_size=a.batch,
                         prefill_batch_size=16)
    # all_tokens seeds the repetition penalty's context with the prompt (HF includes it);
    # the prompt's last token is fed back in as the first generation input
    uids = gen.insert(prompts, max_tokens=[a.max_length - len(p) for p in prompts],
                      all_tokens=[list(p[:-1]) for p in prompts])
    tokens = {u: [] for u in uids}
    finish = {}
    while responses := gen.next_generated():
        for r in responses:
            if r.finish_reason != "stop":
                tokens[r.uid].append(r.token)
            if r.finish_reason is not None:
                finish[r.uid] = r.finish_reason
                if len(finish) % 250 == 0 or len(finish) == len(uids):
                    print(f"{bench}: {len(finish)}/{len(uids)} samples done, "
                          f"{(time.time() - t0) / 60:.1f} min", flush=True)
    gen.close()
    rows = []
    for (task_id, _), u in zip(items, uids):
        rows.append({"task_id": task_id,
                     "completion": hf_tok.decode(tokens[u], skip_special_tokens=True),
                     "n_tokens": len(tokens[u]), "finish_reason": finish.get(u)})
    return rows, time.time() - t0


if __name__ == "__main__":
    main()
