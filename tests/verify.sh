#!/usr/bin/env bash
# Frozen. Run from the repo root: bash tests/verify.sh m0|m1|m2|m3|m4|m5|m6
# Each stage runs every earlier stage first. Raw output goes to verify-output/.
# The last line is PASS or FAIL.
set -uo pipefail
cd "$(dirname "$0")/.." || exit 1
export PATH="$HOME/.blood/bin:$PATH"
B=models/ggml-base.en.bin
S=models/ggml-small.en.bin
run() { printf '\n$ %s\n' "$*"; "$@" || { echo "FAILED: $*"; exit 1; }; }
py() { run bash tests/py.sh "$@"; }
same() { printf '\n$ %s  (compare with %s)\n' "$1" "$2"; bash -c "$1" | diff - "$2" || { echo "FAILED: $1"; exit 1; }; }

base() {
  run shasum -a 256 -c docs/FROZEN.sha256
  run blood check
  run blood test src
  run blood build wb.main --release -o whisper_blood
  run blood build gate0.main --release -o gate0_run
  run ./whisper_blood selfcheck
}
m0() { base; py tests/kernel_cases.py; py gate0/check.py; }
m1() {
  m0
  same "./whisper_blood info $B" tests/expected/info_base.en.txt
  same "./whisper_blood info $S" tests/expected/info_small.en.txt
  py tests/check_weights.py base.en small.en
  py tests/check_inputs.py
}
m2() { m1; py tests/check_stage.py mel base.en; }
m3() { m2; py tests/check_stage.py enc base.en small.en; }
m4() {
  m3
  py tests/check_stage.py dec base.en small.en
  py tests/check_tokens.py greedy base.en small.en
}
m5() {
  m4
  py tests/check_tokens.py lanes base.en audio/jfk.wav audio/1284.wav audio/1995.wav audio/260.wav
  py tests/check_tokens.py lanes small.en audio/jfk.wav audio/1284_240.wav audio/260_240.wav
  py tests/check_wer.py base.en
}
m6() {
  m5
  run blood lint
  run bash tests/check_no_net.sh
  py bench/run_bench.py --quick
}

stage="${1:-}"
case "$stage" in m0|m1|m2|m3|m4|m5|m6) ;; *) echo "usage: bash tests/verify.sh m0|m1|m2|m3|m4|m5|m6"; exit 2 ;; esac
mkdir -p verify-output
log="verify-output/$stage-$(date -u +%Y%m%dT%H%M%SZ).log"
( "$stage" ) 2>&1 | tee "$log"
if [ "${PIPESTATUS[0]}" -eq 0 ]; then echo PASS | tee -a "$log"; else echo FAIL | tee -a "$log"; exit 1; fi
