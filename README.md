# whisper.blood

whisper.blood is an English speech-to-text engine for Apple M4 Macs, written in Blood 0.0.22 and
Metal (Apple's GPU language). It runs OpenAI's Whisper models from the unmodified
`ggml-base.en.bin` and `ggml-small.en.bin` files that whisper.cpp publishes.

On long recordings it splits the audio into up to 8 sections ("lanes") and decodes all of them
together. Each decoding step then reads the decoder weights once for 8 sections instead of once
for one. An 8-minute LibriSpeech file takes about 2.1 s with base.en, whole process included,
on a fanless M4 MacBook Air, 3.0 times faster than whisper.cpp in greedy mode at about the
same WER (3.41% against 3.37%). The binary is 402,938 bytes.

## Results

Measured on 2026-12-26 and 2026-12-27 on an Apple M4 MacBook Air (16 GB, fanless, macOS 27.2.1,
AC power) with `bench/run_bench.py`. Every engine used the same weights and the same WAV files:
three LibriSpeech test-clean speakers (1284, 1995, 260), cut to 30 s, 240 s, and full length.
Times are whole-process wall time, from process start to exit. Each cell gives the median over
kept rounds of the total for the 3 files, then the range and how many times slower than
whisper.blood the engine was. Raw results are in `bench/results/`.

whisper.cpp is v1.9.6 with Metal and flash attention. "greedy" is `-bs 1 -bo 1 -nf -mc 0`, "-p 4"
adds 4 parallel processors, and "default" is its default beam search with temperature fallback.
OpenAI whisper runs `transcribe(temperature=0.0, condition_on_previous_text=False,
language="en")`.

### base.en (5 rounds on a quiet machine, 2 kept by the 5% canary rule)

| Wall time, total of 3 files | whisper.blood | whisper.cpp greedy | whisper.cpp -p 4 | whisper.cpp default | OpenAI CPU FP32 | OpenAI GPU FP16 |
|---|---|---|---|---|---|---|
| 3 files of 30 s | 1.37 s (1.34 to 1.39) | 1.72 s (1.71 to 1.73, 1.26x) | 1.79 s (1.70 to 1.89, 1.31x) | 2.02 s (1.95 to 2.10, 1.48x) | 5.64 s (5.56 to 5.71, 4.12x) | 6.71 s (6.47 to 6.95, 4.91x) |
| 3 files of 240 s | 3.97 s (3.96 to 3.97) | 10.22 s (9.80 to 10.63, 2.58x) | 6.56 s (6.47 to 6.64, 1.65x) | 12.66 s (12.27 to 13.05, 3.19x) | 20.34 s (19.82 to 20.87, 5.13x) | 22.82 s (22.31 to 23.33, 5.75x) |
| 3 full files (about 476 s each) | 6.42 s (6.36 to 6.48) | 19.18 s (18.87 to 19.50, 2.99x) | 11.70 s (11.60 to 11.79, 1.82x) | 24.25 s (23.70 to 24.81, 3.78x) | 36.74 s (36.73 to 36.74, 5.72x) | 41.18 s (40.16 to 42.20, 6.42x) |
| Peak memory, full files | 304 MB | 373 MB | 503 MB | 469 MB | 1216 MB | 1117 MB |
| `transcribe()` alone, full files | n/a | n/a | n/a | n/a | 33.67 s | 37.03 s |
| WER, 5 full files | 3.41% | 3.37% | 4.18% | 3.12% | 3.41% | 3.47% |

On the full files, whisper.blood takes about 2.1 s per 8-minute file. That is 3.0 times faster
than whisper.cpp greedy at about the same WER (3.41% against 3.37%), 1.8 times faster than
whisper.cpp with 4 processors (WER 4.18%), and 3.8 times faster than whisper.cpp's default mode,
which has the lowest WER here (3.12%). Across all 5 rounds without the 5% canary filter, the
full-file medians are within 2% of the table above (6.36 s against 18.87 s greedy, 11.60 s with
`-p 4`, and 24.41 s default). The gain comes from batched decoding on long audio. On one 30 s
window there is only one lane to decode, and the gain over whisper.cpp greedy drops to 1.26x.

### small.en (3 rounds, 3 kept)

| Wall time, total of 3 files | whisper.blood | whisper.cpp greedy | whisper.cpp -p 4 | whisper.cpp default | OpenAI CPU FP32 | OpenAI GPU FP16 |
|---|---|---|---|---|---|---|
| 3 files of 30 s | 3.14 s (2.99 to 3.16) | 11.43 s (4.21 to 19.51, 3.64x) | 7.55 s (4.68 to 8.06, 2.40x) | 4.79 s (4.61 to 6.66, 1.52x) | 19.60 s (11.13 to 27.73, 6.23x) | 14.53 s (13.21 to 14.64, 4.62x) |
| 3 files of 240 s | 12.88 s (12.48 to 22.74) | 59.76 s (24.86 to 72.17, 4.64x) | 23.61 s (19.31 to 36.87, 1.83x) | 42.29 s (41.32 to 48.25, 3.28x) | 51.33 s (51.16 to 139.45, 3.99x) | 55.15 s (51.42 to 166.92, 4.28x) |
| 3 full files (about 476 s each) | 22.43 s (21.82 to 52.39) | 52.74 s (49.39 to 103.19, 2.35x) | 52.90 s (40.92 to 61.60, 2.36x) | 124.80 s (79.96 to 145.97, 5.56x) | 142.63 s (98.37 to 207.79, 6.36x) | 101.35 s (99.92 to 351.40, 4.52x) |
| Peak memory, full files | 954 MB | 806 MB | 1098 MB | 983 MB | 2582 MB | 1896 MB |
| `transcribe()` alone, full files | n/a | n/a | n/a | n/a | 137.21 s | 94.30 s |

No WER pass was run for small.en. Its accuracy evidence is token parity: on two 240 s files, all
31 windows give exactly OpenAI's token IDs (`tests/check_tokens.py lanes small.en`).

### Startup, size, and memory

| Startup on jfk.wav, base.en | whisper.blood | whisper.cpp greedy | whisper.cpp -p 4 | whisper.cpp default | OpenAI CPU FP32 | OpenAI GPU FP16 |
|---|---|---|---|---|---|---|
| Median of 10 warm launches | 0.225 s | 0.303 s | 0.451 s | 0.326 s | 1.467 s | 1.726 s |

The first launch of a freshly copied whisper.blood binary took 0.48 s. Sizes: `whisper_blood` is
402,938 bytes. `whisper-cli` with the non-system libraries it loads is 8,719,784 bytes. The Python
environment for OpenAI whisper (packages and interpreter) is 795,988,604 bytes.

### Measurement notes

The `base.en` table above comes from a quiet-machine rerun (`full-20261226T213259Z.json`, load
average 2.8 to 4.5, zero thermal or power warnings, tight ranges across all 5 rounds; the 5%
canary rule kept 2 of 5 rounds whose medians match the 5-round medians within 2%). The earlier
`small.en` run (`full-20261226T010403Z.json`) ran while other apps were occasionally active: its
3 check runs stayed within 2.3%, yet short bursts of load still hit single runs inside rounds
(for example, one whisper.blood full-file run took 19.3 s against about 7.5 s in the other
rounds, and one OpenAI GPU run took 196 s). Read the `small.en` medians with their ranges.

whisper.cpp can also run its encoder on the Neural Engine (Apple's separate AI processor) through
ANEForge (pull request #3905). That pull request publishes 12.2 ms per window on base and 40.3 ms
on small, faster than any GPU encoder here (about 40 ms per window on base for whisper.blood).
That build was not tested here.

## Accuracy and parity

The engine is checked against OpenAI's own Python code on the same weights:

- Token IDs: `jfk.wav` gives exactly OpenAI's tokens with both models. On three 8-minute files
  with base.en, the lane cut points are identical and 68 of 69 windows give identical token IDs.
  The one exception is a tie: OpenAI's two best tokens at that step are less than 0.0001 apart
  in log-probability, and whisper.blood picks the second. On two 240 s files with small.en, all
  31 windows are identical.
- WER (word error rate) over 5 LibriSpeech test-clean files (6,825 words), with OpenAI's
  `EnglishTextNormalizer`: 3.41% for whisper.blood against 3.43% for OpenAI's decoder on the
  same windows.
- Mel spectrogram, encoder, and decoder outputs are compared stage by stage
  (`tests/check_stage.py`). See "Known gaps" for the decoder log-probability limits.

## How it works

1. The WAV file is mapped into memory and read in place. The log-mel spectrogram runs on the
   GPU, with the 400-point DFT done as a matrix multiply.
2. The recording is cut into `min(8, frames / 3000)` lanes, each cut at the quietest 200 ms
   within 5 s of an even split, using exact integer energies.
3. Each round takes the next window of up to 30 s from every unfinished lane, encodes each
   window into its own slot of the cross-attention cache, then decodes all slots together until
   every row ends.
4. Each lane moves forward with OpenAI's seek rule: to the last complete timestamp pair, or to
   the end of the window. A window with `no_speech > 0.6` and `avg_logprob < -1` is skipped.

The kernels use FP16 weights and FP32 math. The encoder runs one window per command buffer,
because it is limited by arithmetic and batching does not speed it up. The gain is in the
decoder, which is limited by memory bandwidth.

## Build

Requirements: an Apple M4 Mac on macOS 15 or later, Xcode command line tools, Blood 0.0.22 in
`~/.blood/bin`, and `uv` for the Python checks.

```sh
export PATH="$HOME/.blood/bin:$PATH"
bash tests/get_data.sh                       # models, LibriSpeech audio, whisper.cpp v1.9.6
blood build wb.main --release -o whisper_blood
./whisper_blood selfcheck
```

`tests/get_data.sh` checks the SHA256 of every model and builds whisper.cpp only for the
benchmark. whisper.blood itself needs only the `ggml-*.bin` file.

## Use

```sh
./whisper_blood transcribe models/ggml-base.en.bin talk.wav            # plain text
./whisper_blood transcribe models/ggml-base.en.bin talk.wav --srt      # subtitles
./whisper_blood transcribe models/ggml-base.en.bin talk.wav --json     # windows, segments, timings
./whisper_blood transcribe models/ggml-base.en.bin talk.wav --lanes 1 --stats
./whisper_blood info models/ggml-base.en.bin
```

Input must be 16 kHz mono 16-bit PCM WAV. Convert other audio with
`ffmpeg -i INPUT -ar 16000 -ac 1 -c:a pcm_s16le OUTPUT.wav`. `--lanes` takes 1 to 8 (default 8).
`--stats` prints load, mel, encode, and decode times to standard error. A window that reaches
the 224-token limit prints a warning, because that usually means a repetition loop.

## Tests

```sh
bash tests/verify.sh m6        # every stage; raw output goes to verify-output/
bash tests/check_no_net.sh     # the no-network checks
bash tests/py.sh bench/run_bench.py --quick
```

## No network access

Blood's compiler rejects network calls in the engine code. The 236-line Metal bridge (`src/metal_bridge.m` and `.h`) is checked
by symbol list and by running under a sandbox that blocks the network.

`tests/check_no_net.sh` runs four checks:

1. A small package in `tests/no_net/` calls `std.sys.Net` without the `.Net` capability, and
   the build fails with ``cannot provide `std.sys.Net`: package does not declare capability `.Net` ``.
   No manifest in the repository declares `.Net`.
2. `src/metal_bridge.m` and `src/metal_bridge.h` include only Metal, Foundation, and standard C
   headers, compared with a fixed list.
3. `nm -u whisper_blood` lists no `socket`, `connect`, `getaddrinfo`, `nw_`, `CFNetwork`, or
   `NSURL` symbol.
4. `sandbox-exec` with `(deny network*)` gives byte-identical text and SRT output on two files.
   The check first confirms that the same sandbox makes a local `connect` fail with EPERM.

## Known gaps

These are open, and each has a report in `docs/`:

- Gate 0, encoder speed: the encoder core scores 40.38 to 40.79 ms per window against a pass line
  of 40 ms (stop line 48 ms), so it is in the "tune once" band. The frozen `gate0/check.py` exits 1
  unless both Gate 0 tests pass, and `tests/verify.sh` runs it first in every stage. Every
  `verify.sh` stage therefore ends with FAIL at that line, although every later check passes when
  run with the same commands. See `docs/GATE0.md`.
- Decoder log-probabilities on long windows: `tests/check_stage.py dec` passes 7 of 14. On
  windows of about 120 steps the logits drift past the 1e-3 and 3e-2 limits, while the tokens stay
  identical to OpenAI's. OpenAI's own FP16-cache decoder differs from its FP32 decoder by 0.041
  to 0.060 on the same windows, more than the 3e-2 limit. See
  `docs/blocked/M4-3-decoder-logprob-limits.md`.
- One malformed-input case cannot pass: `tests/check_inputs.py` builds its "wrong magic" file
  from the bytes of the real magic, so a correct loader accepts it (18 of 19 pass). A file with a
  real wrong magic is rejected. See `docs/blocked/M1-2-wrong-magic-case.md`.
- The `small.en` benchmark ran earlier while other apps occasionally spiked load; its 3 check
  runs stayed within 2.3%, but single runs inside rounds show wide ranges. The `base.en` table
  was re-measured on a quiet machine (`bench/results/full-20261226T213259Z.json`). Raw JSON in
  `bench/results/` records every run with its load average.
- whisper.cpp's ANEForge encoder (pull request #3905, merged and included in v1.9.6) was not
  tested. It needs the external `aneforge` Python package, which uses private Apple frameworks,
  and an exported encoder.

## Limits of v1

English-only models, FP16 weights, greedy decoding, 16 kHz mono WAV input, 1 to 8 lanes, and
Apple GPUs that pass the lane check at startup. There are no prompts, word timestamps,
streaming, voice detection, beam search, quantized models, or server.

## Credits and license

MIT, see [LICENSE](LICENSE). Third-party attributions: [THIRD_PARTY.md](THIRD_PARTY.md).
OpenAI Whisper (MIT), whisper.cpp (MIT), and LibriSpeech (CC BY 4.0).
