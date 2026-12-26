# Gate 0 decision (M0-5)

Date: 2026-12-26. Machine: Apple M4, 16 GB, macOS 27.2. Command: `bash tests/py.sh gate0/check.py`
(5 runs of 25 steps, score is the lowest median of steps 6 to 25).

## Result

| Test | Score | Error | Pass line | Stop line | Verdict |
|---|---|---|---|---|---|
| Encoder core | 40.794 ms | max_abs_err 9.72e-06 | 40 ms | 48 ms | TUNE (tuned once, see below) |
| Decode core | 3.079 ms | max_abs_err 4.17e-06 | 3.7 ms | 5 ms | PASS |

Both are from `verify-output/gate0_check_tuned2.log`, taken at load average 2.54 with no
thermal warning. The decoder beats the plan's probe (3.14 ms). The encoder misses its pass line
by 0.79 ms (2%) and sits far from the stop line.

Decision: continue to M1. Section 8 of the plan defines 40 to 48 ms as "tune once" and only
"over 48 ms" as stop. The encoder was tuned once (below) and stays in the tune band.

Known conflict, left for the reviewer: the frozen `gate0/check.py` exits 1 unless both tests
print PASS, and `tests/verify.sh` runs it in every stage. So every `verify.sh` stage ends with
`FAILED: bash tests/py.sh gate0/check.py` while the encoder is above 40 ms. The checker, the
limit, and `verify.sh` were not edited. Later stage logs show which checks passed before that
line, and the stage checks after it are run with the same commands and logged separately.

## Machine state during runs

Sibling projects (`bloodgate` load benchmark, about 6 CPU cores) ran during most measurements.
Under that load the same binary scored 41.1 to 42.1 ms (encoder) and 3.13 to 3.77 ms (decoder),
with single runs up to 62 ms. Logs: `verify-output/gate0_check_tuned.log` (load 7.74),
`verify-output/m0-20261225T221400Z.log` (load 7.72). `pmset -g therm` reported no thermal or
performance warning in any run.

## Where the encoder time goes (quiet machine, separate probe builds, not committed)

| Part | Time | Rate |
|---|---|---|
| All matrices, no attention, no barriers | 29.0 ms | 2.4 TFLOP/s (fc1 alone 2.39, q alone 2.42) |
| 6 attention layers alone | 10.6 ms | 2.6 TFLOP/s |
| Barriers between groups | about 1.4 to 2.3 ms | |

The matrix kernel runs at the bottom of the plan's measured 2.4 to 2.6 TFLOP/s range, and the
sum of the parts is about 40 ms before barriers.

## The one tuning round

| Change | Encoder | Decoder | Kept |
|---|---|---|---|
| Baseline port | 41.9 to 42.3 ms | 3.76 to 3.80 ms | |
| `mm_enc`: load the next K slice into registers during the multiply | 41.0 ms (-1.3) | | yes |
| `enc_attn`: same prefetch for K and V | attention 16.6 -> 17.2 ms | | no |
| `enc_attn`: QT = 1 (192 threadgroups instead of 96) | 40.8 ms (no change) | | no |
| `mm_enc`: 4 simdgroups of 32x32 (fewer tile loads per multiply) | 152 ms (register spills) | | no |
| `dec_attn` cross attention: 512 threads instead of 256 | | 3.67 ms | yes |
| `dec_attn` self attention: 128 threads instead of 32 | | 3.08 to 3.20 ms | yes |

`dec_attn` works with any multiple of 32 threads; the wrapper now accepts 32 to 1024. The kernel
cases still test 32 and 256 (frozen), and the `dec` harness checks 128 and 512 against FP64
NumPy (max_abs_err 4.17e-06). All 58 kernel cases pass on the kept kernels.

## Freeze note

M0-2 froze the Python and shell oracles before any Blood harness existed. The Blood harness
files were added to `docs/FROZEN.sha256` once they compiled and passed: `gate0/main.blood` and
`gate0/kernel_run.blood` at the end of M0. `gate0/stage_run.blood` holds the M1 to M4 stage
commands as stubs, and is frozen after M4.
