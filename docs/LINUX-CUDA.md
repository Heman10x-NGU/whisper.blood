# CUDA on Linux (experimental)

The Linux build implements the existing `wb_*` interface in CUDA C++ and keeps the Blood scheduler, token rules and output code. macOS still uses the Metal backend. No new network capability, model downloader or Python runtime is required by the CLI.

## Build

Use a trusted checkout and model. Install Blood 0.0.22 and a CUDA toolkit with nvcc, cuBLAS development files, a compatible host compiler and driver. Tested on Linux x86-64, Quadro RTX 8000 (`sm_75`), GCC 15, nvcc 13.3 and cuBLAS 13.0, English `base.en` only. Select your own GPU architecture explicitly.

```sh
make -f Makefile.cuda ARCH=sm_75 check
export LD_LIBRARY_PATH="$PWD/src${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
./whisper_blood transcribe models/ggml-base.en.bin audio/1284.wav --stats
python3 tests/cuda_abi.py "$PWD/src/libwb_cuda.so"
python3 tests/cuda_bench.py ./whisper_blood models/ggml-base.en.bin audio
```

The build creates `src/libwb_cuda.so` and `./whisper_blood`, not a static executable. If the toolkit is in a nonstandard location, pass `CUDA_LDFLAGS=-L/path/to/lib` and add that directory to `LD_LIBRARY_PATH` as well. The ABI test exercises standalone attention before any matrix multiplication. The benchmark needs the three full LibriSpeech files in `audio` matching the repository references. It measures subprocess launch through exit, prints all three rounds, then compares token IDs at matching lane and frame boundaries. Any difference is reported with exit status 1, not waived as a tie. Use the upstream reference tests to adjudicate near-ties.

## Constraints

The host dispatches immediately on the default CUDA stream, using one context and a shared high-water scratch allocation. The CLI owns that state until exit. Encoder attention materializes the score matrix per window. FP16 matrix products split FP32 inputs into a high half and residual half and accumulate in FP32 to limit rounding drift. Buffer allocations are zero-filled, including the position buffer used in cross-attention.

The runtime uses the first visible GPU (`CUDA_VISIBLE_DEVICES`), uploads the entire input file to device memory, and assumes a single host thread. Keep files unchanged during mapping. Use trusted input files and restart the process after a GPU error. This is not a concurrent library API. The macOS-only sandbox checks do not run on Linux; the CUDA dependencies are not a network sandbox. No Windows, other GPU architecture, other model, or live microphone coverage is claimed.
