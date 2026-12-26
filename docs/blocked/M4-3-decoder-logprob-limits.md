# BLOCKED: the decoder log-probability limits fail on long windows (oracle limits)

Ticket: M4-3. Status: `check_stage.py dec` passes 7 of 14. Every JFK row (28 steps) passes; every
long-window row (120 to 124 steps) fails one of the two limits. The limits were not changed
(rule 4). Token parity, the end-to-end measure, is exact on all of these windows.

## Failing command

```text
$ bash tests/py.sh tests/check_stage.py dec base.en small.en
ok   dec base.en fed rows 1 slots [7] row 0 (28 steps): max 0.00113, within 1e-3 100.000%
ok   dec base.en fed rows 3 slots [5, 0, 3] row 0 (28 steps): max 0.00123, within 1e-3 100.000%
FAIL dec base.en fed rows 3 slots [5, 0, 3] row 1 (123 steps): max 0.0145, within 1e-3 98.212%
ok   dec base.en fed rows 3 slots [5, 0, 3] row 2 (120 steps): max 0.00232, within 1e-3 99.979%
ok   dec base.en chain rows 3 slots [2, 6, 1] row 0 (28 steps): max 0.0113, within 1e-3 87.319%
FAIL dec base.en chain rows 3 slots [2, 6, 1] row 1 (123 steps): max 0.0395, within 1e-3 76.736%
FAIL dec base.en chain rows 3 slots [2, 6, 1] row 2 (120 steps): max 0.0599, within 1e-3 84.558%
ok   dec small.en fed rows 1 slots [7] row 0 (28 steps): max 0.00219, within 1e-3 99.967%
ok   dec small.en fed rows 3 slots [5, 0, 3] row 0 (28 steps): max 0.00216, within 1e-3 99.964%
FAIL dec small.en fed rows 3 slots [5, 0, 3] row 1 (124 steps): max 0.00637, within 1e-3 99.889%
FAIL dec small.en fed rows 3 slots [5, 0, 3] row 2 (121 steps): max 0.00781, within 1e-3 99.874%
ok   dec small.en chain rows 3 slots [2, 6, 1] row 0 (28 steps): max 0.0098, within 1e-3 91.897%
FAIL dec small.en chain rows 3 slots [2, 6, 1] row 1 (124 steps): max 0.043, within 1e-3 94.580%
FAIL dec small.en chain rows 3 slots [2, 6, 1] row 2 (121 steps): max 0.0435, within 1e-3 95.330%
7 of 14 stage checks passed
```

Rows 1 and 2 are the windows 1284.wav frames 0 to 3000 and 260.wav frames 24000 to 27000.

## Chain limit (max 3e-2): the half cache alone exceeds it

The chain limit compares against OpenAI's FP32 decoder with no rounding. The plan's own reference
for a half cache (`ref_stages.decode_half`, FP32, self and cross K and V rounded to half) already
misses it on the same windows:

```text
reference half-cache decoder vs pure FP32 decoder (both from tests/ref_stages.py):
base.en  jfk.wav:   max 0.01039     base.en  1284.wav: max 0.05975     base.en  260.wav: max 0.0594
small.en jfk.wav:   max 0.009933    small.en 1284.wav: max 0.041       small.en 260.wav: max 0.04423
```

Our chain errors (0.0395, 0.0599, 0.043, 0.0435) are the size of this effect. The plan states
"`half` KV alone gives up to 1e-2", which holds for the 28-step JFK window and not for 120-step
windows. The half cache is the design in section 5.3.

## Fed limit (99.9% within 1e-3, max 3e-3): the FP32 reference misses it against FP64

Script `docs/blocked/M4-3-dec64.py` (run from the repo root with `bash tests/py.sh`) runs the same `decode_half` in FP64, with the same
rounding of K and V to half, and compares:

```text
base.en  1284.wav: fp32 ref vs fp64: max 0.01309,  within 1e-3 98.093%, worst step 89
base.en  1284.wav: ours     vs fp64: max 0.002493, within 1e-3 99.791%, worst step 17
base.en  260.wav:  fp32 ref vs fp64: max 0.002193, within 1e-3 99.946%
base.en  260.wav:  ours     vs fp64: max 0.002244, within 1e-3 99.973%
small.en 1284.wav: fp32 ref vs fp64: max 0.002667, within 1e-3 99.997%
small.en 1284.wav: ours     vs fp64: max 0.006331, within 1e-3 99.889%, worst step 90
```

On base.en 1284 the FP32 reference itself is off by 0.0131 at step 89, and our values are closer
to FP64. The cause is the rounding of self K and V to half: a 1e-6 difference in an FP32 value can
move it to the next half value, and over 120 steps and 6 or 12 layers these flips move a few
timestamp log-probabilities by up to about 0.01. At the worst step 99.96% of the 51,864 values
shift by the same 0.006 (median shift 0.0061, std 0.0013), which is a change in the normalizer
from a few high-probability timestamp tokens. The top token agrees with the reference at every
step of every row.

## Evidence that the decoder is correct

`check_tokens.py greedy`: base.en 4 of 4, small.en 3 of 3 (exact JFK tokens, 8 identical copies,
slot swap). Our greedy tokens against OpenAI's `whisper.decode` on the two long windows:

```text
base.en  1284.wav@0:     122 tokens, identical, avg_logprob ours -0.1018 ref -0.1019
base.en  260.wav@24000:  119 tokens, identical, avg_logprob ours -0.2669 ref -0.2669
small.en 1284.wav@0:     123 tokens, identical, avg_logprob ours -0.0825 ref -0.0824
small.en 260.wav@24000:  120 tokens, identical, avg_logprob ours -0.2331 ref -0.2331
```

## What the owner needs to decide

Whether the fed and chain limits should hold on 120-step windows, or only on short windows as
measured in the plan. Both limits sit in the frozen `tests/check_stage.py`. Until they change,
`verify.sh m4` and later stages end with `FAILED: bash tests/py.sh tests/check_stage.py dec ...`.
