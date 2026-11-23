"""Measure MLX batched generation speed with the paper's VerilogEval v1 prompts.

Prompts are built like LLM_flow/verilogeval-inferences/generate_qwen_granite.py
(prompt_type "baseline"): the chat template is applied to the system and user
messages, then .format_map() fills in the description and module header.
Sampling follows what the paper's script ends up using: temperature 0.7
(passed explicitly) plus each model's generation_config defaults for top_p,
top_k and repetition_penalty (passed as None there, so HF falls back to them).

Times N_PROBLEMS x 20 samples per model and projects one full evaluation pass:
(143 Machine + 156 Human problems) x 20 samples.
"""
import argparse
import json
import time
from pathlib import Path

import mlx.core as mx
from huggingface_hub import hf_hub_download
from mlx_lm import batch_generate, load
from mlx_lm.sample_utils import make_logits_processors, make_sampler

SYS = "You only complete chats with syntax correct Verilog code. End the Verilog module code completion with 'endmodule'. Do not include module, input and output definitions."
QUESTION = "Implement the Verilog module based on the following description. Assume that signals are positive clock/clk edge triggered unless otherwise stated."
PROBLEM = "\n\n{description}\n\nModule header:\n\n{module_header}\n"
VE = Path("external/verilog-eval")


def prompts_for(tokenizer, n_problems, k):
    headers = {}
    for line in open(VE / "data/VerilogEval_Machine.jsonl"):
        p = json.loads(line)
        headers[p["task_id"]] = p["prompt"]
    descs = [json.loads(l) for l in open(VE / "descriptions/VerilogDescription_Machine.jsonl")][:n_problems]
    template = tokenizer.apply_chat_template(
        [{"role": "system", "content": SYS}, {"role": "user", "content": QUESTION + PROBLEM}],
        tokenize=False, add_generation_prompt=True)
    out = []
    for d in descs:
        text = template.format_map({"description": d["detail_description"], "module_header": headers[d["task_id"]]})
        out.extend([tokenizer.encode(text)] * k)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["0.5B", "1.5B", "3B", "7B"])
    ap.add_argument("--n-problems", type=int, default=8)
    ap.add_argument("--k", type=int, default=20)
    ap.add_argument("--max-tokens", type=int, default=2048)
    ap.add_argument("--batch", type=int, default=160)
    a = ap.parse_args()

    full_pass = (143 + 156) * 20
    rows = []
    for size in a.models:
        repo = f"Qwen/Qwen2.5-Coder-{size}-Instruct"
        gc = json.load(open(hf_hub_download(repo, "generation_config.json")))
        model, tok = load(repo)
        prompts = prompts_for(tok, a.n_problems, a.k)
        sampler = make_sampler(temp=0.7, top_p=gc["top_p"], top_k=gc["top_k"])
        procs = make_logits_processors(repetition_penalty=gc["repetition_penalty"], repetition_context_size=8192)
        mx.reset_peak_memory()
        t0 = time.perf_counter()
        resp = batch_generate(model, tok, prompts, max_tokens=a.max_tokens, sampler=sampler,
                              logits_processors=procs, completion_batch_size=a.batch,
                              prefill_batch_size=16, return_token_ids=True)
        dt = time.perf_counter() - t0
        lens = [len(t) for t in resp.token_ids]
        gen = sum(lens)
        capped = sum(n >= a.max_tokens for n in lens)
        tps = gen / dt
        row = {
            "model": size, "samples": len(prompts), "seconds": round(dt, 1),
            "gen_tokens": gen, "mean_tokens": round(gen / len(lens)),
            "hit_max_tokens": capped, "tokens_per_sec": round(tps),
            "peak_mem_gb": round(mx.get_peak_memory() / 1e9, 1),
            "projected_hours_per_full_pass": round(full_pass * (gen / len(lens)) / tps / 3600, 2),
            "repetition_penalty": gc["repetition_penalty"],
        }
        rows.append(row)
        print(json.dumps(row), flush=True)
        Path("mac/bench").mkdir(parents=True, exist_ok=True)
        with open(f"mac/bench/gen_{size}_samples.jsonl", "w") as f:
            for t in resp.texts[:: a.k]:
                f.write(json.dumps({"text": t}) + "\n")
        del model
        mx.clear_cache()
    Path("mac/bench/generate.json").write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
