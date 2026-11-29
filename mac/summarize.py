"""Tables and the gains-by-size chart for mac/RESULTS.md, built from the scores in mac/scores/.

  python mac/summarize.py             # prints the tables (markdown), writes mac/figures/gains_by_size.svg
  python mac/summarize.py --collect   # first rebuilds mac/scores/ from the raw evaluations in results/

results/ (about 1 GB of completions) is not in git. mac/scores/ is the part of it the tables need, one
file per evaluation: its summary.json plus, for each problem, how many of the 20 samples passed.

Scores are pass@1 in percent (20 samples per problem). "strict" scores the raw completion, as the
paper did; "lenient" first pulls the code out of a markdown block. Confidence intervals are 95%
paired bootstraps over problems (10,000 resamples).
"""
import json
import sys
from collections import Counter
from functools import cache
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
RES = HERE.parent / "results"
SCORES = HERE / "scores"
FIG = HERE / "figures" / "gains_by_size.svg"
BENCH = ("machine", "human")

# arXiv 2606.10285, Qwen2.5-Coder-7B fine-tuned on the full 131k set (Tables V and VI), pass@1/5/10 in %.
PAPER_FT_7B = {"machine": (57.9, 74.9, 80.2), "human": (28.4, 45.6, 51.9)}
PAPER_BASE_7B_STRICT = 4.7  # Table II, Machine only
BASE = {s: f"base-{s.lower()}-bf16" for s in ("0.5B", "1.5B", "3B", "7B")}
FT = {"0.5B": ["ft-0.5b-fix-40960-bf16", "ft-0.5b-fix-seed101-40960-bf16"],
      "1.5B": ["ft-1.5b-fix-40960-bf16"], "3B": ["ft-3b-fix-40960-bf16"]}
rng = np.random.default_rng(0)


def collect():
    """Write mac/scores/<run>.json for every evaluation in results/ (smoke tests skipped)."""
    SCORES.mkdir(exist_ok=True)
    for summ in sorted(RES.glob("*/summary.json")):
        run = summ.parent.name
        if run.startswith("smoke-"):
            continue
        out = json.load(open(summ))
        out["passes_per_problem"] = {}
        for bench in BENCH:
            out["passes_per_problem"][bench] = {}
            for mode in ("strict", "lenient"):
                passed, seen = Counter(), Counter()
                for line in open(summ.parent / bench / f"samples_{mode}.jsonl_results.jsonl"):
                    x = json.loads(line)
                    seen[x["task_id"]] += 1
                    passed[x["task_id"]] += x["passed"]
                assert set(seen.values()) == {20}, f"{run} {bench} {mode}: expected 20 samples per problem"
                out["passes_per_problem"][bench][mode] = {t: passed[t] for t in seen}
        out["samples_per_problem"] = 20
        (SCORES / f"{run}.json").write_text(json.dumps(out, indent=1) + "\n")
        print(f"wrote {(SCORES / f'{run}.json').relative_to(HERE.parent)}")


@cache
def summary(run):
    return json.load(open(SCORES / f"{run}.json"))


def score(run, bench, mode, k=1):
    return summary(run)[bench][mode][f"pass@{k}"]


def per_problem(runs, bench, mode="lenient"):
    """Per-problem pass rate (%), averaged over runs (e.g. two seeds)."""
    rates = []
    for run in runs:
        s = summary(run)
        n = s["samples_per_problem"]
        rates.append({t: 100 * (c / n) for t, c in s["passes_per_problem"][bench][mode].items()})
    return {t: np.mean([r[t] for r in rates]) for t in rates[0]}


def paired(a_runs, b_runs, bench):
    pa, pb = per_problem(a_runs, bench), per_problem(b_runs, bench)
    d = np.array([pa[t] - pb[t] for t in sorted(pa)])
    boots = d[rng.integers(0, len(d), (10000, len(d)))].mean(1)
    return d.mean(), np.percentile(boots, 2.5), np.percentile(boots, 97.5)


def mean_score(runs, bench, mode, k=1):
    return float(np.mean([score(r, bench, mode, k) for r in runs]))


def gains():
    """Per size and benchmark: base strict, base lenient, fine-tuned, real-skill gain and CI."""
    out = {}
    for b in BENCH:
        for s in ("0.5B", "1.5B", "3B", "7B"):
            row = {"base_strict": score(BASE[s], b, "strict"), "base_lenient": score(BASE[s], b, "lenient")}
            if s in FT:
                row["ft"] = mean_score(FT[s], b, "lenient")
                row["ft_strict"] = mean_score(FT[s], b, "strict")
                row["ci"] = paired(FT[s], [BASE[s]], b)
            else:
                row["ft"] = row["ft_strict"] = PAPER_FT_7B[b][0]
                row["ci"] = None
            out[b, s] = row
    return out


def print_tables(g):
    for b in BENCH:
        print(f"\n### VerilogEval-{b.capitalize()}, pass@1\n")
        print("| Model | Base, strict | Base, lenient | Fine-tuned, strict | Gain, paper's scoring | Gain in real skill [95% CI] |")
        print("|---|---|---|---|---|---|")
        for s in ("0.5B", "1.5B", "3B", "7B"):
            r = g[b, s]
            ci = f" [{r['ci'][1]:+.1f}, {r['ci'][2]:+.1f}]" if r["ci"] else " (paper's fine-tune)"
            print(f"| {s} | {r['base_strict']:.1f} | {r['base_lenient']:.1f} | {r['ft_strict']:.1f} | "
                  f"{r['ft_strict'] - r['base_strict']:+.1f} | {r['ft'] - r['base_lenient']:+.1f}{ci} |")

    print("\n### Every fine-tuned checkpoint, strict pass@1/5/10 (Machine | Human)\n")
    print("| Run | Step 20,480 | Step 40,960 |\n|---|---|---|")
    for label, tag in [("0.5B, seed 100", "0.5b-fix"), ("0.5B, seed 101", "0.5b-fix-seed101"),
                       ("1.5B", "1.5b-fix"), ("3B", "3b-fix")]:
        cells = []
        for step in (20480, 40960):
            run = f"ft-{tag}-{step}-bf16"
            cells.append(" \\| ".join("/".join(f"{score(run, b, 'strict', k):.1f}" for k in (1, 5, 10)) for b in BENCH))
        print(f"| {label} | {cells[0]} | {cells[1]} |")

    print("\n### Paired comparisons, lenient pass@1 difference [95% CI]\n")
    print("| Comparison | Machine | Human |\n|---|---|---|")
    rows = [
        ("Step 40,960 vs 20,480, 0.5B (seed 100)", ["ft-0.5b-fix-40960-bf16"], ["ft-0.5b-fix-20480-bf16"]),
        ("Step 40,960 vs 20,480, 0.5B (seed 101)", ["ft-0.5b-fix-seed101-40960-bf16"], ["ft-0.5b-fix-seed101-20480-bf16"]),
        ("Step 40,960 vs 20,480, 1.5B", ["ft-1.5b-fix-40960-bf16"], ["ft-1.5b-fix-20480-bf16"]),
        ("Step 40,960 vs 20,480, 3B", ["ft-3b-fix-40960-bf16"], ["ft-3b-fix-20480-bf16"]),
        ("0.5B seed 100 vs seed 101", ["ft-0.5b-fix-40960-bf16"], ["ft-0.5b-fix-seed101-40960-bf16"]),
        ("1.5B, fixed vs original training", ["ft-1.5b-fix-40960-bf16"], ["ft-1.5b-40960-bf16"]),
        ("3B, fixed vs original training", ["ft-3b-fix-40960-bf16"], ["ft-3b-40960-bf16"]),
        ("Fine-tuned 1.5B vs base 7B", ["ft-1.5b-fix-40960-bf16"], [BASE["7B"]]),
        ("Fine-tuned 3B vs base 7B", ["ft-3b-fix-40960-bf16"], [BASE["7B"]]),
    ]
    for label, a, b_ in rows:
        cells = ["{:+.1f} [{:+.1f}, {:+.1f}]".format(*paired(a, b_, b)) for b in BENCH]
        print(f"| {label} | {cells[0]} | {cells[1]} |")

    print("\n### Base models: unquantized bf16 vs the paper's 4-bit FP4, lenient pass@1 (Machine | Human)\n")
    print("| Model | bf16 | FP4 |\n|---|---|---|")
    for s in ("0.5B", "1.5B", "3B", "7B"):
        fp4 = BASE[s].replace("-bf16", "")
        print(f"| {s} | " + " | ".join(" \\| ".join(f"{score(r, b, 'lenient'):.1f}" for b in BENCH) for r in (BASE[s], fp4)) + " |")
    print(f"\nBase 7B strict, Machine: bf16 {score(BASE['7B'], 'machine', 'strict'):.1f}, "
          f"FP4 {score('base-7b', 'machine', 'strict'):.2f}, paper {PAPER_BASE_7B_STRICT}")


def svg(g):
    """Dumbbell chart, one row per model: base (strict, lenient) -> fine-tuned, Machine and Human side by side."""
    W, H = 760, 318
    panels = {"machine": 64, "human": 440}
    pw, xmax = 290, 70.0
    rows = {"0.5B": 106, "1.5B": 152, "3B": 198, "7B": 244}
    x = lambda p, v: panels[p] + pw * v / xmax
    e = []
    style = """
  .bg{fill:#ffffff} .t1{fill:#0b0b0b} .t2{fill:#52514e} .grid{stroke:#e2e1dc} .strict{stroke:#8a8984;fill:#ffffff}
  .fmt{stroke:#b5b4ae} .base{stroke:#6da7ec;fill:#ffffff} .seg{stroke:#9ec5f4} .ft{fill:#1c5cab;stroke:#ffffff}
  @media (prefers-color-scheme: dark){
  .bg{fill:#0d1117} .t1{fill:#f0efec} .t2{fill:#c3c2b7} .grid{stroke:#3a3a38} .strict{stroke:#a3a29c;fill:#0d1117}
  .fmt{stroke:#5f5e5a} .base{stroke:#256abf;fill:#0d1117} .seg{stroke:#1c5cab} .ft{fill:#6da7ec;stroke:#0d1117}}
  text{font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',Helvetica,Arial,sans-serif;font-size:12px}
  .h{font-size:13px;font-weight:600}"""
    e.append(f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" role="img" '
             f'aria-label="pass@1 before and after fine-tuning, by model size"><style>{style}</style>')
    e.append(f'<rect class="bg" width="{W}" height="{H}" rx="8"/>')
    # legend
    lx, ly = 64, 22
    e.append(f'<circle class="strict" cx="{lx}" cy="{ly}" r="4" stroke-width="1.5"/>'
             f'<text class="t2" x="{lx + 10}" y="{ly + 4}">Base, raw output (paper\'s scoring)</text>')
    lx += 232
    e.append(f'<circle class="base" cx="{lx}" cy="{ly}" r="5" stroke-width="2"/>'
             f'<text class="t2" x="{lx + 11}" y="{ly + 4}">Base, code taken from markdown</text>')
    lx += 222
    e.append(f'<circle class="ft" cx="{lx}" cy="{ly}" r="6" stroke-width="2"/>'
             f'<text class="t2" x="{lx + 11}" y="{ly + 4}">Fine-tuned</text>')
    lx += 92
    e.append(f'<path class="ft" d="M{lx} {ly - 7} L{lx + 7} {ly} L{lx} {ly + 7} L{lx - 7} {ly} Z" stroke-width="2"/>'
             f'<text class="t2" x="{lx + 12}" y="{ly + 4}">Paper\'s 7B</text>')
    for p, x0 in panels.items():
        e.append(f'<text class="t1 h" x="{x0}" y="66">VerilogEval-{p.capitalize()}</text>')
        for v in range(0, 61, 20):
            xv = x(p, v)
            e.append(f'<line class="grid" x1="{xv}" y1="80" x2="{xv}" y2="266" stroke-width="1"/>'
                     f'<text class="t2" x="{xv}" y="284" text-anchor="middle">{v}</text>')
        e.append(f'<text class="t2" x="{x0 + pw / 2}" y="306" text-anchor="middle">pass@1 (%)</text>')
        for s, y in rows.items():
            r = g[p, s]
            xs, xb, xf = x(p, r["base_strict"]), x(p, r["base_lenient"]), x(p, r["ft"])
            e.append(f'<text class="t1" x="{x0 - 12}" y="{y + 4}" text-anchor="end">{s}</text>')
            e.append(f'<line class="fmt" x1="{xs}" y1="{y}" x2="{xb}" y2="{y}" stroke-width="2" stroke-dasharray="2 3"/>')
            e.append(f'<line class="seg" x1="{xb}" y1="{y}" x2="{xf}" y2="{y}" stroke-width="4" stroke-linecap="round"/>')
            e.append(f'<circle class="strict" cx="{xs}" cy="{y}" r="4" stroke-width="1.5"/>')
            e.append(f'<circle class="base" cx="{xb}" cy="{y}" r="5" stroke-width="2"/>')
            if s == "7B":
                e.append(f'<path class="ft" d="M{xf} {y - 7} L{xf + 7} {y} L{xf} {y + 7} L{xf - 7} {y} Z" stroke-width="2"/>')
            else:
                e.append(f'<circle class="ft" cx="{xf}" cy="{y}" r="6" stroke-width="2"/>')
            e.append(f'<text class="t2" x="{xf + 12}" y="{y + 4}">{r["ft"] - r["base_lenient"]:+.0f}</text>')
    e.append("</svg>")
    FIG.parent.mkdir(exist_ok=True)
    FIG.write_text("\n".join(e) + "\n")
    print(f"\nwrote {FIG.relative_to(HERE.parent)}")


if __name__ == "__main__":
    if "--collect" in sys.argv[1:]:
        collect()
    g = gains()
    print_tables(g)
    svg(g)
