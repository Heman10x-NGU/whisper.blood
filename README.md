<div align="center">

# whisper.blood

**Speech-to-text inference written from scratch in [Blood `0.0.22`](https://github.com/anomalyco/blood/releases/tag/v0.0.22) and Apple Metal**

Runs unmodified `whisper.cpp` weights · **403 KB** binary · **8-lane** batched decoding · **24 minutes of speech in 6.4 s** on a fanless M4 MacBook Air (**223× real-time**) · Zero `.Net` capability

<p>
  <a href="https://github.com/Heman10x-NGU/whisper.blood/stargazers"><img src="https://img.shields.io/github/stars/Heman10x-NGU/whisper.blood?style=flat-square&color=E81728" alt="GitHub stars"></a>
  <img src="https://img.shields.io/badge/Blood-0.0.22-E81728?style=flat-square" alt="Blood 0.0.22">
  <img src="https://img.shields.io/badge/Apple_Silicon-Metal-111111?style=flat-square" alt="Apple Silicon Metal">
  <img src="https://img.shields.io/badge/binary-403_KB-E81728?style=flat-square" alt="403 KB binary">
  <img src="https://img.shields.io/badge/speed-223x_realtime-E81728?style=flat-square" alt="223x real-time">
  <img src="https://img.shields.io/badge/network-zero_.Net_cap-111111?style=flat-square" alt="Zero network capability">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-blue?style=flat-square" alt="MIT License"></a>
</p>

<p>
  <a href="#quick-start"><b>Quick Start</b></a> ·
  <a href="#benchmarks"><b>Benchmarks</b></a> ·
  <a href="#accuracy-and-parity"><b>Accuracy</b></a> ·
  <a href="#how-it-works"><b>How It Works</b></a> ·
  <a href="CONTRIBUTING.md"><b>Contribute</b></a> ·
  <a href="https://github.com/sponsors/Heman10x-NGU"><b>Sponsor</b></a>
</p>

<p>
  <b>Leave a star if you like it ⭐</b><br>
  PRs welcome for <b>multilingual / large-v3-turbo</b>, <b>quantized weights</b>, <b>M1/M2/M3 Macs</b>, <b>beam search</b>, and <b>CUDA/Linux</b>.
</p>

<p>
  <img src="assets/launch_preview.gif" alt="whisper.blood launch demo" width="760">
</p>

</div>

---

**`whisper.blood`** is an offline English speech-to-text engine for Apple Silicon written in [Blood `0.0.22`](https://github.com/anomalyco/blood/releases/tag/v0.0.22) and custom Metal shaders (zero C++, zero Python, zero PyTorch). It loads the exact unmodified `ggml-base.en.bin` and `ggml-small.en.bin` weight files published by `whisper.cpp`.

- **403 KB single binary (`402,938` bytes):** 21.6× smaller than `whisper-cli` + its loaded libraries (8.72 MB) and 1,975× smaller than an OpenAI Whisper Python environment (796 MB). The model weights (`148 MB` for `base.en`) stay separate.
- **3.0× faster than `whisper.cpp` greedy on long recordings:** transcribes 3 full ~8-minute LibriSpeech recordings (23.9 minutes total) in **6.42 s** on a fanless M4 MacBook Air (**223× real-time**, ~2.1 s per 8-minute file) vs 19.18 s for `whisper.cpp` greedy and 41.18 s for OpenAI Whisper on Apple GPU.
- **Same accuracy as OpenAI greedy:** **3.41% WER** across 5 full LibriSpeech files (6,825 words), matching OpenAI CPU FP32 (3.41%) and right next to `whisper.cpp` greedy (3.37%). **68 of 69 windows** on `base.en` and **31 of 31 windows** on `small.en` output the exact same token IDs as OpenAI's Python decoder.
- **Zero network access enforced at compile time:** `src/package.blood` omits the `.Net` capability so the Blood compiler rejects network calls, `nm -u whisper_blood` has 0 network symbols, and `sandbox-exec` with `(deny network*)` gives byte-identical output.
- **Small codebase:** 2,631 lines of Blood and Metal (plus a 236-line Objective-C Metal bridge), easy to read, fork, and extend.

---

## Quick start

You need an Apple Silicon Mac (tested on M4) on macOS 15 or later, Xcode Command Line Tools, and [Blood `0.0.22`](https://github.com/anomalyco/blood/releases/tag/v0.0.22).

**1. Install Blood `0.0.22`**

```sh
curl -fsSL https://github.com/anomalyco/blood/raw/v0.0.22/tools/install/install.sh -o install.sh
sh install.sh --version 0.0.22
export PATH="$HOME/.blood/bin:$PATH"
```

**2. Clone, build, and download `base.en` (148 MB) + a sample clip**

```sh
git clone https://github.com/Heman10x-NGU/whisper.blood && cd whisper.blood
blood build wb.main --release -o whisper_blood
./whisper_blood selfcheck

mkdir -p models audio
curl -fL -o models/ggml-base.en.bin \
  https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-base.en.bin
curl -fL -o audio/jfk.wav \
  https://github.com/ggml-org/whisper.cpp/raw/master/samples/jfk.wav
```

**3. Transcribe**

```sh
./whisper_blood transcribe models/ggml-base.en.bin audio/jfk.wav
```

Convert any audio or video file to 16 kHz mono 16-bit PCM WAV with `ffmpeg`:

```sh
ffmpeg -i talk.mp3 -ar 16000 -ac 1 -c:a pcm_s16le talk.wav
./whisper_blood transcribe models/ggml-base.en.bin talk.wav --stats
```

---

## Why 8-lane batched decoding is faster

Whisper's decoder is limited by memory bandwidth, not compute. On a single stream, the GPU reads ~116 MB of decoder weights off memory just to emit one token, so most of the GPU sits idle waiting on memory.

`whisper.blood` splits long audio into up to **8 lanes**, placing each cut at the **quietest 200 ms pause** within 5 seconds of an even split (so cuts don't chop across words the way blind chunking does). All 8 lanes then decode together, reusing each weight read across 8 tokens at once:

- Compared to `whisper.cpp` greedy (1 lane), long recordings run **3.0× faster** at the same WER (**3.41%** vs **3.37%**).
- Compared to `whisper.cpp -p 4` (blind 4-way split), `whisper.blood` is **1.8× faster** and avoids the split-boundary accuracy drop (**3.41%** vs **4.18%** WER).
- On a short 30-second clip there is only 1 lane to decode, so the gain over `whisper.cpp` greedy is **1.26×** (1.37 s vs 1.72 s).

---

## Benchmarks

Measured on 2026-12-26 and 2026-12-27 on an **Apple M4 MacBook Air** (16 GB, fanless, macOS 27.2.1, AC power) with `bench/run_bench.py`. Every engine ran on the exact same weights and the exact same WAV files: three LibriSpeech `test-clean` speakers (`1284`, `1995`, `260`), cut to 30 s, 240 s, and full length (~476 s each, 1,432 s / 23.9 min total).

Times are **whole-process wall time**, from process start to exit. Each cell shows the median over kept rounds of the 3-file total, followed by the range and how many times slower than `whisper.blood` that engine was. Raw JSON logs are in `bench/results/`.

`whisper.cpp` is v1.9.6 with Metal and flash attention:
- **greedy:** `-bs 1 -bo 1 -nf -mc 0`
- **`-p 4`:** greedy + 4 parallel processors
- **default:** default beam search with temperature fallback
- **OpenAI Whisper:** `transcribe(temperature=0.0, condition_on_previous_text=False, language="en")`

### `base.en` (5 rounds on a quiet machine, 2 kept by the 5% canary rule)

| Metric (total of 3 files) | `whisper.blood` | `whisper.cpp` greedy | `whisper.cpp -p 4` | `whisper.cpp` default | OpenAI CPU FP32 | OpenAI GPU FP16 |
|---|---:|---:|---:|---:|---:|---:|
| 3 files of 30 s | **1.37 s** (1.34–1.39) | 1.72 s (1.26×) | 1.79 s (1.31×) | 2.02 s (1.48×) | 5.64 s (4.12×) | 6.71 s (4.91×) |
| 3 files of 240 s | **3.97 s** (3.96–3.97) | 10.22 s (2.58×) | 6.56 s (1.65×) | 12.66 s (3.19×) | 20.34 s (5.13×) | 22.82 s (5.75×) |
| 3 full files (~23.9 min total) | **6.42 s** (6.36–6.48) | 19.18 s (**2.99×**) | 11.70 s (**1.82×**) | 24.25 s (**3.78×**) | 36.74 s (**5.72×**) | 41.18 s (**6.42×**) |
| Peak memory (full files) | **304 MB** | 373 MB | 503 MB | 469 MB | 1,216 MB | 1,117 MB |
| `transcribe()` alone (full files) | n/a | n/a | n/a | n/a | 33.67 s | 37.03 s |
| WER (5 full files, 6,825 words) | **3.41%** | 3.37% | 4.18% | **3.12%** | 3.41% | 3.47% |

Across all 5 rounds without the 5% canary filter, the full-file medians stay within 2% of the table above (`6.36 s` vs `18.87 s` greedy, `11.60 s` `-p 4`, and `24.41 s` default). `whisper.cpp` default mode has the lowest WER here (3.12%) thanks to beam search + temperature fallback, at 3.78× slower wall time.

### `small.en` (3 rounds, 3 kept)

| Metric (total of 3 files) | `whisper.blood` | `whisper.cpp` greedy | `whisper.cpp -p 4` | `whisper.cpp` default | OpenAI CPU FP32 | OpenAI GPU FP16 |
|---|---:|---:|---:|---:|---:|---:|
| 3 files of 30 s | **3.14 s** (2.99–3.16) | 11.43 s (3.64×) | 7.55 s (2.40×) | 4.79 s (1.52×) | 19.60 s (6.23×) | 14.53 s (4.62×) |
| 3 files of 240 s | **12.88 s** (12.48–22.74) | 59.76 s (4.64×) | 23.61 s (1.83×) | 42.29 s (3.28×) | 51.33 s (3.99×) | 55.15 s (4.28×) |
| 3 full files (~23.9 min total) | **22.43 s** (21.82–52.39) | 52.74 s (**2.35×**) | 52.90 s (**2.36×**) | 124.80 s (**5.56×**) | 142.63 s (**6.36×**) | 101.35 s (**4.52×**) |
| Peak memory (full files) | 954 MB | **806 MB** | 1,098 MB | 983 MB | 2,582 MB | 1,896 MB |
| `transcribe()` alone (full files) | n/a | n/a | n/a | n/a | 137.21 s | 94.30 s |

No separate WER pass was run for `small.en`. Its accuracy check is token parity: across two 240 s files, all **31 of 31 windows** match OpenAI's token IDs exactly (`tests/check_tokens.py lanes small.en`).

### Startup and footprint

| Metric (`base.en`, `jfk.wav`) | `whisper.blood` | `whisper.cpp` greedy | `whisper.cpp -p 4` | `whisper.cpp` default | OpenAI CPU FP32 | OpenAI GPU FP16 |
|---|---:|---:|---:|---:|---:|---:|
| Median of 10 warm launches | **0.225 s** | 0.303 s | 0.451 s | 0.326 s | 1.467 s | 1.726 s |
| Binary / runtime footprint | **403 KB** | 8.72 MB | 8.72 MB | 8.72 MB | 796 MB | 796 MB |

The first launch of a freshly copied `whisper_blood` binary took 0.48 s. Exact footprints: `whisper_blood` is `402,938` bytes; `whisper-cli` plus the non-system libraries it loads is `8,719,784` bytes; the Python interpreter and packages for OpenAI Whisper are `795,988,604` bytes.

<details>
<summary><b>Measurement notes (quiet-machine rerun, small.en load bursts, ANEForge)</b></summary>

- The `base.en` table comes from a quiet-machine rerun (`bench/results/full-20261226T213259Z.json`, load average 2.8 to 4.5, zero thermal or power warnings, tight ranges across all 5 rounds).
- The `small.en` run (`bench/results/full-20261226T010403Z.json`) ran earlier while other apps were occasionally active: its 3 canary runs stayed within 2.3%, yet short load bursts still hit single runs inside rounds (one `whisper.blood` full-file run took 19.3 s vs ~7.5 s in the other rounds, and one OpenAI GPU run took 196 s). Read the `small.en` medians alongside their ranges.
- `whisper.cpp` can also run its encoder on the Apple Neural Engine via ANEForge (PR #3905, merged in v1.9.6). That PR publishes 12.2 ms per window on `base` and 40.3 ms on `small`, faster than any GPU encoder here (~40 ms per window on `base` for `whisper.blood`). That build requires the external `aneforge` Python package (which uses private Apple frameworks) and an exported encoder, and was not tested here.

</details>

---

## Accuracy and parity

`whisper.blood` is checked directly against OpenAI's Python code on the exact same weights:

- **Word Error Rate (`base.en`):** **3.41%** over 5 full LibriSpeech `test-clean` files (6,825 words, normalized with OpenAI's `EnglishTextNormalizer`), matching OpenAI CPU FP32 (**3.41%**) and OpenAI's decoder on the same lane windows (**3.43%**).
- **Token ID parity:** `jfk.wav` matches OpenAI's token IDs exactly on both models. Across 3 full 8-minute files with `base.en`, all lane cut points are identical and **68 of 69 windows** produce the exact same token IDs (the single exception is a tie where OpenAI's top two tokens are less than `0.0001` apart in log-probability). Across two 240 s files with `small.en`, **31 of 31 windows** are identical.
- **Stage-by-stage checks:** mel spectrogram, encoder, and decoder outputs are compared stage by stage (`tests/check_stage.py`). See [Known gaps](#known-gaps-and-v1-limits) for decoder log-probability limits on 120-step windows.

---

## How it works

1. The WAV file is memory-mapped and read in place. The log-mel spectrogram runs on the GPU, computing the 400-point DFT as a matrix multiply.
2. The recording is cut into `min(8, frames / 3000)` lanes, each cut at the quietest 200 ms within 5 s of an even split using exact integer energies.
3. Each round takes the next window (up to 30 s) from every unfinished lane, encodes each window into its own slot of the cross-attention cache, then decodes all active slots together until every row ends.
4. Each lane advances using OpenAI's seek rule: to the last complete timestamp pair, or to the end of the window. A window with `no_speech > 0.6` and `avg_logprob < -1` is skipped.

The Metal kernels use FP16 weights and FP32 math. The encoder runs one window per command buffer (it is compute-bound, so batching does not speed it up); the speedup comes from the memory-bandwidth-bound decoder.

---

## Usage

```sh
./whisper_blood transcribe models/ggml-base.en.bin talk.wav            # plain text
./whisper_blood transcribe models/ggml-base.en.bin talk.wav --srt      # subtitles
./whisper_blood transcribe models/ggml-base.en.bin talk.wav --json     # windows, segments, timings
./whisper_blood transcribe models/ggml-base.en.bin talk.wav --lanes 1 --stats
./whisper_blood info models/ggml-base.en.bin
./whisper_blood selfcheck
```

- Input must be **16 kHz mono 16-bit PCM WAV**.
- `--lanes` takes `1` to `8` (default `8`).
- `--stats` prints load, mel, encode, and decode timings to stderr.
- A window that hits the 224-token limit prints a warning to stderr (usually a repetition loop).

---

## Zero network access

Blood's compiler rejects network calls in the engine code (`src/package.blood` only declares `[.Env, .Fs, .Stdio]`). Because the 236-line Objective-C Metal bridge (`src/metal_bridge.m` and `src/metal_bridge.h`) sits outside Blood's capability checker, `tests/check_no_net.sh` verifies both layers with 4 checks:

1. A test package in `tests/no_net/` calls `std.sys.Net` without declaring `.Net`, and the build fails with ``cannot provide `std.sys.Net`: package does not declare capability `.Net` ``. No manifest in the repo declares `.Net`.
2. `src/metal_bridge.m` and `src/metal_bridge.h` include only Metal, Foundation, and standard C headers against a fixed allowlist.
3. `nm -u whisper_blood` lists 0 `socket`, `connect`, `getaddrinfo`, `nw_`, `CFNetwork`, or `NSURL` symbols.
4. `sandbox-exec` with `(deny network*)` produces byte-identical text and SRT output on two files after confirming the same sandbox blocks a local `connect` with `EPERM`.

---

## Tests and benchmarks

To reproduce the full test suite and benchmark comparisons (requires `uv` and downloads models, LibriSpeech `test-clean`, and builds `whisper.cpp` v1.9.6):

```sh
bash tests/get_data.sh                    # verified SHA256 downloads + whisper.cpp v1.9.6 baseline
blood check
blood test src
bash tests/check_no_net.sh                # 9 of 9 no-network checks
bash tests/py.sh tests/check_tokens.py lanes base.en audio/jfk.wav audio/1284.wav audio/1995.wav audio/260.wav
bash tests/py.sh tests/check_wer.py base.en
bash tests/py.sh bench/run_bench.py --quick
```

To run the full milestone verification script (`m0` through `m6`; raw output goes to `verify-output/`):

```sh
bash tests/verify.sh m6
```

*(See [Known gaps](#known-gaps-and-v1-limits) for the two frozen oracle limits in `verify.sh`.)*

---

## Known gaps and v1 limits

**v1 scope:** English-only models (`base.en`, `small.en`), FP16 weights, greedy decoding, 16 kHz mono WAV input, 1 to 8 lanes, and Apple Silicon GPUs that pass the lane check at startup. No prompts, word-level timestamps, live streaming, VAD, beam search, quantized models, or HTTP server yet.

<details>
<summary><b>Open engineering notes (reports in <code>docs/</code>)</b></summary>

- **Gate 0 encoder speed (`docs/GATE0.md`):** the encoder core scores `40.38` to `40.79 ms` per window against a pass line of `40 ms` (stop line `48 ms`), sitting in the "tune once" band. Because the frozen `gate0/check.py` exits 1 unless both Gate 0 tests pass, `tests/verify.sh` exits at that line while every later stage passes when run directly.
- **Decoder log-probabilities on long windows (`docs/blocked/M4-3-decoder-logprob-limits.md`):** `tests/check_stage.py dec` passes 7 of 14. On ~120-step windows, FP16 KV-cache rounding causes raw logits to drift `0.04` to `0.06` vs pure FP32 (matching OpenAI's own FP16-cache drift of `0.041` to `0.060`), while the chosen tokens stay identical to OpenAI's.
- **Malformed-input test bug (`docs/blocked/M1-2-wrong-magic-case.md`):** 18 of 19 cases in `tests/check_inputs.py` pass; the remaining frozen test builds its "wrong magic" fixture from the real magic bytes. Files with actual wrong magic bytes are rejected.

</details>

---

## Contributing

PRs are very welcome. The entire engine is under 3,000 lines, so it is straightforward to jump into. See **[CONTRIBUTING.md](CONTRIBUTING.md)** for the checklist and open areas (multilingual & `large-v3-turbo`, quantized weights, M1/M2/M3 testing & encoder tuning, beam search, streaming/VAD, and CUDA/Linux).

## Support

If `whisper.blood` is useful to you, leave a star on the repo or [sponsor development on GitHub](https://github.com/sponsors/Heman10x-NGU).

More bare-metal inference & infra written in Blood: [llama.blood](https://github.com/Heman10x-NGU/llama.blood) · [bloodgate](https://github.com/Heman10x-NGU/bloodgate)

## License

MIT. See [LICENSE](LICENSE) and [THIRD_PARTY.md](THIRD_PARTY.md).
OpenAI Whisper (MIT), `whisper.cpp` (MIT), and LibriSpeech (CC BY 4.0).
