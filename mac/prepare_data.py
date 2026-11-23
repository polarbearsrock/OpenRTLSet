"""Build the full-set (131k) fine-tuning data for MLX, matching the paper's format.

Mirrors LLM_flow/finetuning/gen_token_dataset_scripts/openrtlset-131k/gen_tokenized_dataset.py:
  - system prompt, user prefix and "Module header" wording are copied verbatim
  - user = prefix + description (text after the last </think>) + module header
  - assistant = verilog_code (module body only)
  - text = chat template (no generation prompt), right-stripped, + tokenizer.pad_token
  - examples longer than 8192 tokens are dropped
  - no prompt masking: the loss covers the whole sequence

The paper's "validation" set is the training set itself. MLX needs a separate
valid.jsonl, so we write a small random sample of the training set (also only
used for loss monitoring, as in the paper).

Output: mac/data/full/{train,valid}.jsonl in MLX "text" format, plus stats.json.
All Qwen2.5-Coder sizes share one tokenizer, so one file serves every model.
"""
import argparse
import json
import random
import statistics
from pathlib import Path

from datasets import load_from_disk
from huggingface_hub import snapshot_download
from transformers import AutoTokenizer

MAX_SEQ_LENGTH = 8192
SYS_STRING = '''You only complete chats with syntax correct Verilog code. End the Verilog module code completion with 'endmodule'. Do not include module, input and output definitions.'''
USER_PREFIX_STRING = '''Implement the Verilog module based on the following description. Assume that signals are positive clock/clk edge triggered unless otherwise stated.\n\n'''
MODULE_HEADER_STRING = "\n\nModule header:\n\n"


def description(llm_response: str) -> str:
    think_end = "</think>"
    if think_end in llm_response:
        llm_response = llm_response[llm_response.rfind(think_end) + len(think_end):]
    return llm_response.strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokenizer", default="Qwen/Qwen2.5-Coder-0.5B-Instruct")
    ap.add_argument("--out", default="mac/data/full")
    ap.add_argument("--n-valid", type=int, default=200)
    ap.add_argument("--seed", type=int, default=100)  # the paper's training seed
    a = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(a.tokenizer)
    path = snapshot_download("ESCAD/OpenRTLSet", repo_type="dataset", local_files_only=True)
    ds = load_from_disk(path + "/dataset")

    texts, lengths, dropped_empty = [], [], 0
    for r in ds:
        desc = description(r["llm_response"] or "")
        if not desc:
            dropped_empty += 1
            continue
        user = (USER_PREFIX_STRING + desc + MODULE_HEADER_STRING + r["ioheader"]).strip()
        msgs = [
            {"role": "system", "content": SYS_STRING},
            {"role": "user", "content": user},
            {"role": "assistant", "content": r["verilog_code"]},
        ]
        text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False).rstrip() + tok.pad_token
        texts.append(text)

    for i in range(0, len(texts), 2048):
        lengths.extend(len(x) for x in tok(texts[i:i + 2048]).input_ids)

    keep = [(t, n) for t, n in zip(texts, lengths) if n <= MAX_SEQ_LENGTH]
    kept_lengths = [n for _, n in keep]

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "train.jsonl", "w") as f:
        for t, _ in keep:
            f.write(json.dumps({"text": t}) + "\n")
    rng = random.Random(a.seed)
    with open(out / "valid.jsonl", "w") as f:
        for t, _ in rng.sample(keep, a.n_valid):
            f.write(json.dumps({"text": t}) + "\n")

    chimera = sum("chimera" in (u or "") for u in ds["Repo_url"])
    q = statistics.quantiles(kept_lengths, n=100)
    stats = {
        "rows_in_dataset": len(ds),
        "dropped_empty_description": dropped_empty,
        "dropped_over_8192_tokens": len(texts) - len(keep),
        "train_examples": len(keep),
        "tokens_total": sum(kept_lengths),
        "tokens_mean": round(statistics.mean(kept_lengths), 1),
        "tokens_median": statistics.median(kept_lengths),
        "tokens_p90": q[89],
        "tokens_p99": q[98],
        "tokens_max": max(kept_lengths),
        "rows_from_chimera_repo": chimera,
    }
    (out / "stats.json").write_text(json.dumps(stats, indent=1))
    print(json.dumps(stats, indent=1))


if __name__ == "__main__":
    main()
