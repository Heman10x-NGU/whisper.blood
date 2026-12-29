# Contributing to whisper.blood

Keep PRs small and focused on one change. If a PR adds a new model architecture, a new backend, and a new CLI feature at the same time, split it into separate PRs.

## High-impact areas for PRs

The engine is ~2.9K lines of Blood, Metal, and Objective-C, so it is easy to fork and extend. Good places to jump in:

- **More models:** multilingual `base` / `small` / `medium` and `large-v3-turbo` (multilingual tokenizer, language detection, 128-mel support for `large-v3`).
- **Quantized weights:** `Q8_0`, `Q5_0`, and `Q4_0` `ggml` weight loaders and Metal matmul kernels.
- **Apple Silicon tuning & benchmarks:** test and tune on M1, M2, M3, and M4 Pro / Max / Ultra Macs, and push the encoder under Gate 0's `40 ms` target (`docs/GATE0.md`).
- **Decoding features:** optional beam search (`--beam-size`), temperature fallback, initial prompt, and word-level timestamps.
- **Live / streaming workflows:** VAD + rolling chunking or a separate local server binary (see the zero-network rule below).
- **Other backends:** CUDA, Vulkan, or CPU backends for Linux and Windows.
- **Audio input:** direct pipe input (`-` / stdin) or additional container formats without bloating the core binary.

## Before you open a PR

Make sure [Blood `0.0.22`](https://github.com/anomalyco/blood/releases/tag/v0.0.22) is on your `PATH` (`export PATH="$HOME/.blood/bin:$PATH"`).

1. Check that frozen test oracles are untouched (do not edit files in `docs/FROZEN.sha256` without calling it out clearly in your PR):
   ```sh
   shasum -a 256 -c docs/FROZEN.sha256
   ```
2. Type-check and run unit tests:
   ```sh
   blood check
   blood test src
   ```
3. Build the release binary and verify GPU shaders and zero-network isolation:
   ```sh
   blood build wb.main --release -o whisper_blood
   ./whisper_blood selfcheck
   bash tests/check_no_net.sh
   ```
4. If your change touches kernels, audio preprocessing, lane splitting, or decoding, download the reference fixtures once (`bash tests/get_data.sh`) and run parity + WER checks:
   ```sh
   bash tests/py.sh tests/check_tokens.py lanes base.en audio/jfk.wav audio/1284.wav audio/1995.wav audio/260.wav
   bash tests/py.sh tests/check_tokens.py lanes small.en audio/jfk.wav audio/1284_240.wav audio/260_240.wav
   bash tests/py.sh tests/check_wer.py base.en
   ```
5. Add a test that fails before your fix and passes after it.

*(Note: `tests/verify.sh` runs `gate0/check.py` first, which currently exits 1 because the M4 encoder runs at ~40.4 to 40.8 ms against a 40.0 ms line; see `docs/GATE0.md`. Run the individual checks above and paste their output in your PR.)*

## Keep the CLI binary network-free

`whisper_blood` is guaranteed to have zero network access at compile time and link time:

- Never add `.Net` to `src/package.blood`.
- Keep `src/metal_bridge.m` and `src/metal_bridge.h` within the header allowlist checked by `tests/check_no_net.sh`.
- `bash tests/check_no_net.sh` must pass (`9 of 9` checks, `0` network symbols in `nm -u whisper_blood`).
- If you want to build an HTTP/WebSocket server, put it in a separate binary package so the core CLI stays sealed.

## Benchmarks and hardware PRs

Right now everything is tested locally on a fanless Apple M4 MacBook Air (16 GB). If your PR optimizes kernels or adds support for another Apple Silicon chip or GPU backend:

- Run `bash tests/py.sh bench/run_bench.py --quick` (or a full `base.en` run) before and after on the same machine, on AC power.
- Paste your hardware (`chip`, RAM, macOS / OS version), the exact command, before/after wall times, peak memory, and WER / token parity output in the PR description.
- State clearly what you did not test.

## Sponsoring hardware & compute

If you or your team want to sponsor GPU compute or Mac CI hardware for ongoing Blood inference work, open an issue or sponsor at https://github.com/sponsors/Heman10x-NGU.
