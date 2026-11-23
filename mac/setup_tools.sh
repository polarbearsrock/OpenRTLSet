#!/bin/bash
# Set up the non-Python tools for the Mac port. Run from the repository root
# after creating .venv (python3.12 -m venv .venv && .venv/bin/pip install -r mac/requirements.txt).
#
#   1. Icarus Verilog 12 (v12-branch, the version VerilogEval v1 asks for), built into ~/iverilog12.
#      macOS needs one extra include in driver/main.c for _NSGetExecutablePath.
#   2. VerilogEval v1 (NVlabs/verilog-eval, branch release/1.0.0) in external/verilog-eval, with the
#      simulation block in execution.py switched on (it ships commented out as a safety opt-in:
#      it compiles and simulates model-written Verilog), and added to the venv's import path.
#
# Needs Homebrew: brew install autoconf bison flex gperf
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
IVERILOG_COMMIT=4fd5291632232fbe1ba49b2c26bb6b2bf1c6c9cf
VERILOG_EVAL_COMMIT=4fa0ac4ed70ff1685114c25cd2e4c17cbba6a0c4

if [ ! -x "$HOME/iverilog12/bin/iverilog" ]; then
  export PATH="/opt/homebrew/opt/bison/bin:/opt/homebrew/opt/flex/bin:/opt/homebrew/bin:$PATH"
  mkdir -p "$HOME/src" && cd "$HOME/src"
  [ -d iverilog ] || git clone --branch v12-branch https://github.com/steveicarus/iverilog.git
  cd iverilog && git checkout -q "$IVERILOG_COMMIT"
  grep -q "mach-o/dyld.h" driver/main.c || \
    { printf '#ifdef __APPLE__\n#include <mach-o/dyld.h>\n#endif\n' | cat - driver/main.c > driver/main.c.new && mv driver/main.c.new driver/main.c; }
  sh autoconf.sh && ./configure --prefix="$HOME/iverilog12" && make -j8 && make install
fi
"$HOME/iverilog12/bin/iverilog" -V 2>&1 | sed -n 1p

cd "$ROOT"
if [ ! -d external/verilog-eval ]; then
  git clone --branch release/1.0.0 https://github.com/NVlabs/verilog-eval.git external/verilog-eval
fi
git -C external/verilog-eval checkout -q "$VERILOG_EVAL_COMMIT" -- . 2>/dev/null || true
.venv/bin/python - <<'EOF'
from pathlib import Path
p = Path("external/verilog-eval/verilog_eval/execution.py")
s = p.read_text()
s = s.replace('# BEGIN CODE BLOCK\n"""\n', "# BEGIN CODE BLOCK\n").replace('failed: info string not matched.")\n"""\n', 'failed: info string not matched.")\n')
p.write_text(s)
EOF
SITE=$(.venv/bin/python -c 'import site; print(site.getsitepackages()[0])')
echo "$ROOT/external/verilog-eval" > "$SITE/verilog_eval_v1.pth"
.venv/bin/python -W ignore -c 'import verilog_eval.evaluation; print("verilog_eval v1 importable")'
