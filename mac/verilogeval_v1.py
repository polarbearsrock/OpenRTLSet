"""Run VerilogEval v1's scorer on macOS.

VerilogEval v1 (NVlabs/verilog-eval, branch release/1.0.0) was written for
Linux, where multiprocessing starts workers with "fork". macOS defaults to
"spawn", which breaks its nested worker processes. Switching to "fork" makes
it behave as it did on the paper's Linux cluster; the scoring code is unchanged.

Usage (Icarus Verilog 12's iverilog/vvp must be on PATH):
    python mac/verilogeval_v1.py SAMPLES.jsonl --problem_file=external/verilog-eval/data/VerilogEval_Human.jsonl
"""
import multiprocessing

if __name__ == "__main__":
    multiprocessing.set_start_method("fork", force=True)
    from verilog_eval.evaluate_functional_correctness import main

    main()
