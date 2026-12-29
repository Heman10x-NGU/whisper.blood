# Engineering Notes

## M4 Metal kernel profiling (`base.en`)

Measured on an Apple M4 MacBook Air (16 GB, fanless) via `bash tests/py.sh gate0/check.py` (median of steps 6 to 25 across 5 runs):

| Stage | Score | Max abs error (vs FP64 NumPy) |
|---|---:|---:|
| Encoder core (1 window, 30 s) | `40.79 ms` | `9.72e-06` |
| Decoder core (8 rows batched, 6 layers) | `3.08 ms` | `4.17e-06` |

Breakdown of the encoder time on M4:
- All matmuls (no attention, no barriers): `29.0 ms` (~2.4 TFLOP/s)
- 6 attention layers: `10.6 ms` (~2.6 TFLOP/s)
- Command barriers: `1.4` to `2.3 ms`

Kept tuning wins:
- `mm_enc`: prefetching the next K slice into registers during matmul (`41.9 ms -> 41.0 ms`)
- `dec_attn` cross-attention: 512 threads instead of 256 (`3.76 ms -> 3.67 ms`)
- `dec_attn` self-attention: 128 threads instead of 32 (`3.67 ms -> 3.08 ms`)

## FP16 KV-cache log-probability drift on long windows

In `tests/check_stage.py dec`, short windows (`jfk.wav`, 28 steps) match OpenAI's pure FP32 decoder within `1e-3`, while ~120-step windows drift by `0.04` to `0.06` in raw log-probabilities.

That drift comes from rounding self-attention K and V to FP16 in the KV cache. OpenAI's own decoder with an FP16 cache shows the same `0.041` to `0.060` shift against its pure FP32 decoder on the exact same windows. Top-1 greedy tokens stay identical to OpenAI's on all tested windows (`122/122`, `119/119`, `123/123`, `120/120`).

## Note on `tests/check_inputs.py`

18 of 19 malformed-input cases pass. The `wrong magic` test case on line 62 constructs its fixture as `b"lmgg" + model[4:]`, which is actually the valid little-endian bytes for `0x67676d6c` (`ggml`). Files with an actual invalid magic header (such as `ggml` or `gmgg`) are rejected with exit code 1.
