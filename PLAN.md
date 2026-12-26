# whisper.blood build plan

You are building a Whisper speech-to-text engine in Blood 0.0.22 and Metal (Apple's GPU language) for one machine class: Apple M4 with 16 GB. It loads the unmodified `ggml-base.en.bin` file, splits a long recording into 8 sections, and decodes all 8 together so that each step reads the decoder weights once.

Goal: transcribe about 8 minutes of speech in about 2.4 s on a fanless M4 MacBook Air, which is about 200 times real time. On the same files, whisper.cpp v1.9.6 measured 6.3 s in greedy mode, 4.4 s with 4 parallel processors, and 9.9 s with default settings. OpenAI's PyTorch package measured 8.2 to 13.2 s.

How to read the numbers: "measured" means it ran on this machine on 2026-12-26. "Computed" means arithmetic from measured values. "Design" means an untested choice. The 2.4 s goal is computed from measured kernel speeds, because the engine does not exist yet.

## 1. Rules for every ticket

1. A correct BLOCKED report is a successful outcome. A workaround is a failure. When a stop condition hits, write `docs/blocked/<ticket>.md` with the failing command, its full output, and what you tried. Then stop.
2. Change only the files listed in your ticket.
3. Never edit a file listed in `docs/FROZEN.sha256`. A test ticket lands first, its files are added to that list, and only then does the code it tests begin.
4. Never loosen a tolerance, a timing limit, a file list, or a token rule.
5. Do not write an API name from memory. Copy it from this plan, from `llama.blood/src/`, from `llama.blood/docs/blood-ref/`, or from the output of `blood map --sig 'NAME*'`.
6. Run `bash tests/verify.sh <stage>` from the repo root. Your report quotes the log in `verify-output/`, lists failed runs too, and ends with a "Not done" list.
7. Work on a branch such as `v1-build`. Never merge, and never push to `main`. Ask the owner before the first commit and before any push.
8. `llama.blood/` is read-only for this project. Copy from it, and never change it.

## 2. Changes to the brief, with evidence

The core idea of the brief is right: decode many chunks at once and read the decoder weights once per step. These details changed after measurement.

| Brief said | Plan says | Evidence |
|---|---|---|
| Batching chunks speeds up the encoder | Batching speeds up the decoder only. The encoder runs one window per command buffer | The encoder is limited by arithmetic. One window alone takes 35.3 ms and 8 windows together take 35.7 ms each on base.en (measured) |
| Batch 8 or 16 | Batch 8 | 16 sections need 28 windows per file where 8 sections need 24. The extra encoder work cancels the decode savings, and WER (word error rate) rises from 3.43% to 3.55% |
| Independent 30 s chunks | 8 sections, each following OpenAI's own window rule | Independent windows lose text at the edges: 12.4% WER for fixed 30 s cuts, and 8.2% for cuts at quiet points. The section scheme gets 3.43% |
| Zero-copy mmap of the weights | One aligned copy at startup | 75 of the 99 FP16 tensors in `ggml-base.en.bin` start at odd byte offsets, and no FP32 tensor is 4-byte aligned. The copy costs 15 ms for base.en. Audio samples do stay zero-copy |
| FFT for the mel spectrogram | A direct 400-point DFT, run as a matrix multiply on the GPU | It reuses an existing kernel. Error against FP64 is 3.0e-5, and the limit is 1e-4 |
| Exact BPE tokenizer | Token decoding only | Greedy transcription never encodes text. The model file already stores raw bytes for each token. Encoding matters only for `--prompt`, which is outside v1 |
| Encoder output within 1e-3 | 99.9% of values within 1e-3, relative error at most 2e-5, and no value off by more than 1e-2 | PyTorch in FP32 misses a flat 1e-3 limit against its own FP64 result: 1.6e-3 on CPU and 3.3e-3 on the GPU |
| Gate 0 checks everything | M0 builds and freezes all references, and gates on the hard kernels. Each later milestone turns its own parity check green | A speed failure then shows up in the first hours |
| Match whisper.cpp transcripts exactly | Match OpenAI's token IDs exactly. Compare with whisper.cpp by WER | whisper.cpp uses an approximate GELU and slightly different token rules, so its IDs differ from OpenAI's |
| Capabilities guarantee no network access | Three extra checks back that claim | Capabilities restrict Blood code. They do not restrict the C bridge (section 9) |

### Model choice

Use `ggml-base.en.bin` as the headline model. It is small (148 MB), it is the default model in whisper.cpp's documentation, and all 245 tensors are bit-identical to OpenAI's own `base.en.pt` (measured). All three engines therefore run the same weights.

Use `ggml-small.en.bin` as the second row of the results table. It needs no new kernels, only different sizes. All 479 tensors match OpenAI's file.

Do not use `ggml-large-v3-turbo-q5_0.bin` in v1. Its encoder needs about 2,270 GFLOP per window, so at least 630 ms of each window is arithmetic that batching cannot reduce. PyTorch also cannot load the Q5_0 file, so a three-way comparison on identical weights is impossible.

| File | Bytes | SHA256 |
|---|---|---|
| `ggml-base.en.bin` | 147,964,211 | `a03779c86df3323075f5e796cb2ce5029f00ec8869eee3fdfb897afe36c6d002` |
| `ggml-small.en.bin` | 487,614,201 | `c6138d6d58ecc8322097e0f987c32f1be8bb0a18532a3f88f734d1bbf9c41e5d` |

Download from `https://huggingface.co/ggerganov/whisper.cpp/resolve/main/<file>`.

## 3. Silicon floor and expected speed

### 3.1 What the hardware allows

| Limit | Value | Source |
|---|---|---|
| Memory bandwidth, nominal | 120 GB/s | Apple |
| Memory read rate, best | 97 to 99 GB/s | measured |
| 8x8 matrix multiply, best | 3.5 to 3.6 TFLOP/s | measured |
| Encoder matrix kernels, real shapes | 2.4 to 2.6 TFLOP/s | measured |

FP16 arithmetic is no faster than FP32 on this GPU. Weights and the KV cache (stored keys and values that attention reads) are FP16 to save memory traffic. All sums stay in FP32.

### 3.2 Encoder: limited by arithmetic

| Per 30 s window | base.en | small.en |
|---|---|---|
| Arithmetic, including the cross-attention KV projection | 96.7 GFLOP | 386.6 GFLOP |
| Floor at 3.6 TFLOP/s (computed) | 27 ms | 107 ms |
| Core kernels: matrices plus attention (measured) | 35 to 36 ms | 140 to 143 ms |
| Full encoder estimate (computed) | 45 ms | 170 ms |
| whisper.cpp encode (measured) | 53 to 59 ms | 179 to 220 ms |

### 3.3 Decoder: limited by memory bandwidth

Each step reads the decoder weights once, plus one cross-attention cache per row. That cache is 18.4 MB per row on base.en and 55.3 MB on small.en.

| Per step | base.en, 1 row | base.en, 8 rows | small.en, 1 row | small.en, 8 rows |
|---|---|---|---|---|
| Bytes read | 116 MB | 251 MB | 335 MB | 739 MB |
| Floor at 97.5 GB/s (computed) | 1.19 ms | 2.57 ms | 3.44 ms | 7.58 ms |
| Core kernels (measured) | 1.75 ms | 3.14 ms | 4.31 ms | 8.27 to 8.51 ms |
| Full step estimate (computed) | 2.1 ms | 3.8 ms | 5.0 ms | 10 ms |
| whisper.cpp per token, 1 row (measured) | 1.95 to 2.35 ms | none | 5.15 to 6.1 ms | none |

An 8-row step on base.en costs about 0.48 ms per token, which is where the speedup comes from.

### 3.4 Expected totals

A file of about 476 s needs 23 to 24 windows and about 300 decode steps with 8 sections (measured with the reference in appendix B).

```text
base.en:   24 x 45 ms + 300 x 3.8 ms + 0.12 s startup, load, and mel  = about 2.4 s
small.en:  24 x 170 ms + 300 x 10 ms + 0.2 s                          = about 7.3 s
Hard floor for base.en with this algorithm: 24 x 27 ms + 300 x 2.57 ms = 1.4 s
```

| About 8 minutes of speech | base.en measured | Expected multiplier | small.en measured | Expected multiplier |
|---|---|---|---|---|
| whisper.cpp greedy | 6.33 s | 2.6x | 17.44 s | 2.4x |
| whisper.cpp greedy, `-p 4` | 4.37 s | 1.8x | 12.80 s | 1.7x |
| whisper.cpp default (beam 5) | 9.94 s | 4.1x | 22.48 s | 3.1x |
| OpenAI PyTorch, fastest device | 8.17 to 13.15 s (CPU) | 3.4x to 5.5x | 25.84 s (GPU) | 3.5x |

The base.en whisper.cpp numbers are averages over 5 files. The small.en numbers come from one file each. On short clips the gain is small, because there is only one section to decode: about 0.17 s against 0.23 s for the 11 s JFK clip on base.en.

Accuracy on the same 5 files (2,381 s, base.en, measured): this algorithm 3.43%, OpenAI sequential 3.41%, whisper.cpp greedy 3.37%, whisper.cpp default 3.12%, whisper.cpp `-p 4` 4.18%. The default mode of whisper.cpp is more accurate because it runs beam search, so the README must show both columns side by side.

## 4. Repository and packages

### 4.1 Tree

```text
whisper.blood/
  PLAN.md  README.md  THIRD_PARTY.md  workspace.blood  package.lock  .gitignore
  src/
    package.blood
    metal_bridge.h  metal_bridge.m    copied from llama.blood, prefix wb_, plus one function
    metal.blood                       the only file that names a wb_* symbol
    kernel_api.blood                  Mat, Norm, At, parameter helpers
    kernels/common.metal              the only #include, constants, structs, gelu, lane helpers
    kernels/matmul_enc.metal          mm_enc_f16, mm_enc_f32
    kernels/attn_enc.metal            enc_attn
    kernels/matmul_dec.metal          mm_dec_f16_r1, mm_dec_f16_r8
    kernels/attn_dec.metal            dec_attn
    kernels/audio.metal               pcm_unfold, mel_log, mel_window, unfold2
    kernels/ops.metal                 add_ln, kv_store, embed_tok, pick, lane_map
    enc_matmul.blood  enc_attn.blood  enc_ops.blood  enc_audio.blood
    model.blood  vocab.blood  wav.blood  mel.blood
    encoder.blood  decoder.blood  token_rules.blood
    lanes.blood  output.blood  main.blood
    *_tests.blood
  gate0/
    package.blood  main.blood  kernel_run.blood  stage_run.blood    dev harness, never shipped
    make_fixtures.py  check.py
  tests/
    verify.sh  py.sh  requirements.txt  get_data.sh  build_audio.py
    ref_stages.py  ref_lanes.py  check_weights.py  kernel_cases.py  check_stage.py
    check_tokens.py  check_wer.py  check_no_net.sh  no_net/  expected/
  bench/run_bench.py
  docs/FROZEN.sha256  docs/GATE0.md
  models/  audio/  vendor/            all three ignored by git
```

### 4.2 Manifests

`workspace.blood`:

```blood
Workspace {
    members: ["src", "gate0"]
    toolchain: "0.0.22"
}
```

`src/package.blood`:

```blood
Package {
    name: "wb"
    src: "."
    entry: "wb.main"
    caps: [.Env, .Fs, .Stdio]
    test_caps: [.Env, .Fs, .Stdio]
    ffi: Ffi {
        symbols: ["wb_*"]
        macos: Link {
            c_sources: ["metal_bridge.m"]
            include_dirs: ["."]
            c_flags: ["-std=gnu23", "-fobjc-arc", "-O2", "-Wall", "-Wextra", "-Werror"]
            frameworks: ["Metal", "Foundation"]
        }
    }
    batches: [
        Batch { name: "wb", include: ["src/*.blood"], exclude: ["src/*_tests.blood"] }
        Batch { name: "tests", marks: [.Test, .Leaf], include: ["src/*_tests.blood"] }
    ]
}
```

`gate0/package.blood`:

```blood
Package {
    name: "gate0"
    src: "."
    entry: "gate0.main"
    caps: [.Env, .Fs, .Stdio]
    deps: [Dep { name: "wb", caps: [.Env, .Fs, .Stdio], allow_ffi: true }]
}
```

Never add `.Net` to any manifest. Put `export PATH="$HOME/.blood/bin:$PATH"` before every command.

| Task | Command |
|---|---|
| Type-check | `blood check` |
| Test | `blood test src` |
| Build the engine | `blood build wb.main --release -o whisper_blood` |
| Build the harness | `blood build gate0.main --release -o gate0_run` |
| Show a shader error | `./whisper_blood selfcheck` |

### 4.3 What to copy from `llama.blood`

| Copy | Change |
|---|---|
| `src/metal_bridge.{h,m}`, `src/metal.blood` | Rename `bc_` to `wb_`, `BC_` to `WB_`, and the namespace to `wb`. Update the `#embed` list. Add `wb_buffer_copy` |
| `src/kernels/matmul_pre.metal` | Keep the body. Replace the three decoders with `PreF16` (appendix A) and `PreF32`. Fuse bias and GELU at the store |
| `gate0/kernel_run.blood`, `gate0/main.blood` | Keep the `params.bin` pattern and the NaN fill. Replace the kernel list |
| `tests/verify.sh`, `tests/py.sh`, `bench/run_bench.py` | Keep the structure. Replace the stages and commands |

`tests/requirements.txt` pins `openai-whisper==20250625`, `torch==2.16.0`, and `numpy==2.5.5`. These versions worked together on Python 3.13.

### 4.4 Core data structures (design)

```blood
pub struct Config { pub n_vocab: u32  pub n_audio_ctx: u32  pub d: u32  pub n_head: u32  pub n_audio_layer: u32  pub n_text_ctx: u32  pub n_text_layer: u32  pub n_mels: u32 }
pub struct Mat   { pub off: u64  pub n_in: u32  pub n_out: u32  pub row_bytes: u32  pub bias: Option<u64> }
pub struct Norm  { pub w: u64  pub b: u64 }
pub struct Attn  { pub ln: Norm  pub q: Mat  pub k: Mat  pub v: Mat  pub out: Mat }
pub struct Block { pub self_attn: Attn  pub cross: Option<Attn>  pub mlp_ln: Norm  pub fc1: Mat  pub fc2: Mat }
pub struct Model { pub cfg: Config  pub weights: Buf  pub vocab: Vocab  pub enc: Vec<Block>  pub dec: Vec<Block>  pub conv1: Mat  pub conv2: Mat  pub filters: u64  pub enc_pos: u64  pub dec_pos: u64  pub embed: Mat  pub enc_ln: Norm  pub dec_ln: Norm }

pub struct Wav   { pub buf: Buf  pub data_off: u64  pub n_samples: u32 }
pub struct Mel   { pub buf: Buf  pub n_frames: u32  pub gmax: f32  pub energy: Vec<u64> }
pub struct Row   { pub slot: u32  pub token: u32  pub pos: u32  pub ranges: [u32; 4] }
pub struct Pick  { pub token: u32  pub logprob: f32  pub no_speech: f32 }
pub struct Decoded { pub tokens: Vec<u32>  pub avg_logprob: f32  pub no_speech: f32  pub hit_limit: bool }
pub struct Segment { pub start_cs: u32  pub end_cs: u32  pub tokens: Vec<u32> }
pub struct Lane  { pub seek: u32  pub end: u32  pub segments: Vec<Segment> }
```

```blood
pub fn Model.open(g: Gpu, path: str) -> Model needs { GpuSys } fails { GpuError }
pub fn Wav.open(g: Gpu, path: str) -> Wav needs { GpuSys } fails { GpuError }
pub fn Mel.run(g: Gpu, m: Model, w: Wav) -> Mel needs { GpuSys } fails { GpuError }
pub fn Encoder.run(e: Encoder, mel: Mel, first: u32, n: u32, slot: u32) -> GpuSpan needs { GpuSys } fails { GpuError }
pub fn Decoder.step(d: Decoder, rows: [Row]) -> Vec<Pick> needs { GpuSys } fails { GpuError }
pub fn next_ranges(sampled: [u32]) -> [u32; 4]
pub fn plan_lanes(energy: [u64], max_lanes: u32) -> Vec<Lane>
pub fn apply_window(mut lane: Lane, size: u32, r: Decoded)
```

`start_cs` and `end_cs` are hundredths of a second, so timestamps stay integers.

## 5. Data layouts and contracts

### 5.1 The ggml model file

All integers are little-endian `i32`. This old format is different from GGUF, so the `gguf` package does not apply.

1. The magic number is `0x67676d6c`. Then come 11 header integers: `n_vocab, n_audio_ctx, n_audio_state, n_audio_head, n_audio_layer, n_text_ctx, n_text_state, n_text_head, n_text_layer, n_mels, ftype`.
2. The mel filters follow: `n_mel` (80), `n_fft` (201), then 80 x 201 FP32 values.
3. The vocabulary follows: a count (50,257), then a `u32` length and raw bytes for each token.
4. Tensors fill the rest, starting at byte 586,235. Each has `n_dims, name_len, type` (0 is FP32, 1 is FP16), then the dims in reverse order, then the name, then the data with no padding.

| | base.en | small.en |
|---|---|---|
| `d` (state width) | 512 | 768 |
| Heads, each 64 wide | 8 | 12 |
| Encoder and decoder layers | 6 and 6 | 12 and 12 |
| Vocabulary, text context | 51,864 and 448 | 51,864 and 448 |

Loading steps:

- Map the file with `Gpu.map_file`. Walk the tensor headers with small `Buf.read` calls.
- Allocate one weight buffer. Copy each tensor with `wb_buffer_copy` to the next offset that is a multiple of 256.
- Copy `encoder.conv1.weight` row by row. Each row has 240 FP16 values. Place rows 512 bytes apart so that `n_in` becomes 256. Metal zero-fills new buffers, so the extra columns are zero.
- Build the DFT matrix on the CPU and store it in the same buffer (section 6.1).
- Treat every length as untrusted. Reject a wrong magic number, a tensor that ends past the file, an unknown type, a duplicate name, and a missing name. Reject multilingual files (`n_vocab` other than 51,864) with a clear message.

The new bridge function checks both ranges before it copies:

```c
int32_t wb_buffer_copy(uint64_t src, uint64_t src_off, uint64_t dst, uint64_t dst_off, uint64_t len);
```

### 5.2 Tensor names

`encoder.conv1`, `encoder.conv2`, `encoder.positional_embedding`, `encoder.ln_post`, `decoder.token_embedding.weight`, `decoder.positional_embedding`, and `decoder.ln` appear once. Each block `encoder.blocks.N` or `decoder.blocks.N` has `attn_ln`, `attn.query`, `attn.key`, `attn.value`, `attn.out`, `mlp_ln`, `mlp.0`, and `mlp.2`. Decoder blocks add `cross_attn_ln` and `cross_attn.{query,key,value,out}`. Every `key` has a weight and no bias. The token embedding is also the output matrix.

### 5.3 KV cache

K and V are separate `half` buffers. A slot holds one window. Offsets are in elements:

```text
cross  [slot][L][H][1500][64]     cap = 1500
self   [slot][L][H][256][64]      cap = 256, because a window samples at most 224 tokens
at(slot, l, h, t, i) = slot*slot_stride + ((l*H + h)*cap + t)*64 + i
slot_stride = L*H*cap*64
```

Bind one layer at a time with byte offset `2*l*H*cap*64`, and let the shader add the rest. For 8 slots, the cross cache is 147 MB on base.en and 442 MB on small.en.

Rows refer to slots by number. When a row finishes, leave it out of the next step. Nothing moves in memory.

### 5.4 Shader constants and structs

```metal
constant uint FC_BIAS [[function_constant(0)]];   // 1: add bias at the store
constant uint FC_GELU [[function_constant(1)]];   // 1: apply gelu after bias
constant uint FC_XA   [[function_constant(2)]];   // lane XOR masks from lane_map, 1 on M4
constant uint FC_XB   [[function_constant(3)]];   //                               8 on M4
struct MmParams      { uint n_in, n_out, n_rows, row_bytes; };
struct EncAttnParams { uint n_tok, n_heads, n_win, pad; };
struct LnParams      { uint n_rows, n_embd, b_rows; float eps; };
struct KvParams      { uint n_rows, rows_per_slot, n_heads, cap, slot_stride; };
struct DecAttnParams { uint n_heads, cap, slot_stride, n_rows; };
struct EmbedParams   { uint n_embd, n_rows; };
struct PickParams    { uint n_vocab, n_rows, want_no_speech, no_speech_id; };
struct PickOut       { uint token; float logprob, no_speech, pad; };
struct MelParams     { uint first_frame, n_frames, n_samples, stride; };
struct WindowParams  { uint first_frame, n_frames, n_mels, stride; float floor_log; };
struct UnfoldParams  { uint n_rows_in, n_rows_out, n_ch, step; };
```

Every field is 4 bytes. Send structs with `Enc.params(index, [u32...])`, and pass floats through `.to_bits()`.

### 5.5 Kernels and bindings

Activations are FP32. `N` is the row count of the call, `F` a frame count, and `B` the active decoder rows.

| Kernel | 0 | 1 | 2 | 3 | 4 | 5 | 6 |
|---|---|---|---|---|---|---|---|
| `pcm_unfold` | `short pcm[]` | x `[F, 416]` | `ulong energy[]` | `MelParams` | | | |
| `mm_enc_f16`, `mm_enc_f32` | weight | x `[N, n_in]` | y `[N, n_out]` | `MmParams` | bias | | |
| `mel_log` | spec `[F, 402]` | filters `[80, 201]` | logmel `[all, 80]` | `float fmax[]` | `MelParams` | | |
| `mel_window` | logmel | x1 `[3000, 256]` | `WindowParams` | | | | |
| `unfold2` | h `[3000, d]` | x2 `[1500, 3d]` | `UnfoldParams` | | | | |
| `add_ln` | a `[N, d]` | b `[b_rows, d]` | ln weight | ln bias | sum `[N, d]` | norm `[N, d]` | `LnParams` |
| `enc_attn` | q `[1500, d]` | k | v | out | `EncAttnParams` | | |
| `kv_store` | x `[N, d]` | cache `half` | `uint slot[]` | `uint pos[]` | `KvParams` | | |
| `embed_tok` | `uint token[B]` | `uint pos[B]` | embedding `half` | positions | a `[B, d]` | b `[B, d]` | `EmbedParams` |
| `mm_dec_f16_r1`, `_r8` | weight | x `[B, n_in]` | y `[B, n_out]` | `MmParams` | bias | | |
| `dec_attn` | q `[B, d]` | K cache | V cache | out `[B, d]` | `DecAttnParams` | `uint slot[B]` | `uint len[B]` |
| `pick` | logits `[B, 51864]` | `uint4 ranges[B]` | `uint mask[1621]` | `PickOut out[B]` | `PickParams` | | |
| `lane_map` | `float2 out[32]` | ramp `float[64]` | | | | | |

Dispatch shapes, as measured in the probes:

| Kernel | Threadgroups | Threads per group | Threadgroup memory |
|---|---|---|---|
| `mm_enc_*` | `ceil(n_out/64), ceil(N/64)` | 256 | 17.9 KB, static |
| `enc_attn` | `ceil(1500/128), H, 1` | 256 | 17.4 KB, static |
| `mm_dec_f16_r8` | `ceil(n_out/16)` | 128 (4 simdgroups) | 2 KB at index 0 |
| `mm_dec_f16_r1` | `ceil(n_out/16)` | 128 | none |
| `dec_attn`, cross | `H, B` | 256 (8 simdgroups) | 6,000 bytes at 0, 2,176 at 1 |
| `dec_attn`, self | `H, B` | 32 | 1,024 bytes at 0, 272 at 1 |

What each small kernel does:

- `add_ln` writes `sum = a + b[row % b_rows]` and `norm = LayerNorm(sum)`. Every residual add in Whisper is followed by a LayerNorm, so this one kernel covers all of them.
- `kv_store` converts to `half` and writes row `r` to slot `slot[r / rows_per_slot]` at token `pos[r / rows_per_slot] + r % rows_per_slot`. The encoder uses `rows_per_slot = 1500`, and the decoder uses 1. Call it once for K and once for V.
- `embed_tok` writes token rows to `a` and position rows to `b`, so that `add_ln` can finish the job.
- `unfold2` prepares a stride-2 convolution as a matrix multiply (section 5.6).
- `lane_map` reports which elements of an 8x8 tile each lane holds (section 7).

### 5.6 The math

- LayerNorm: `(x - mean) / sqrt(mean((x - mean)^2) + 1e-5) * w + b`.
- Attention: `softmax(q . k / 8) v` with 64-wide heads. The encoder has no mask. The decoder needs none, because each step has one query row and attends only to stored tokens.
- A convolution with 3 taps is a matrix multiply over unfolded rows. Row `t` holds, for channel `c` and tap `j`, the value `x[step*t + j - 1][c]` at column `3c + j`. Positions outside the input are 0. `conv1` has step 1 and 3,000 rows. `conv2` has step 2 and 1,500 rows. The file already stores weights in this column order.
- GELU must be the exact form. Metal has no `erf`, so use this formula, which has a maximum error of 3.3e-7 in FP32 (measured in NumPy). The common `tanh` form is off by 4.7e-4 and fails the encoder gate.

```metal
static inline float gelu(float x) {
  const float z = fabs(x) * 0.70710678f, t = 1.0f / (1.0f + 0.3275911f * z);
  const float p = ((((1.061405429f * t - 1.453152027f) * t + 1.421413741f) * t - 0.284496736f) * t + 0.254829592f) * t;
  const float q = 0.5f * p * exp(-z * z);
  return x > 0 ? x - x * q : x * q;
}
```

### 5.7 Encoder command buffer

Run one window per command buffer, and put a barrier after each numbered group. One window at a time also keeps each GPU job short. Eight small.en windows in one job would hold the GPU for over a second and could freeze the screen.

```text
 1 mel_window                          8 out mm_enc
 2 conv1 mm_enc (bias, gelu)           9 add_ln(h, y, mlp_ln)
 3 unfold2                            10 mlp.0 mm_enc (bias, gelu)
 4 conv2 mm_enc (bias, gelu)          11 mlp.2 mm_enc
 5 add_ln(h, positions, attn_ln[0])   12 add_ln(h, y, next attn_ln, or ln_post after the last layer)
 6 q, k, v mm_enc                     groups 6 to 12 repeat per layer
 7 enc_attn
 then for each decoder layer: 13 cross key and value mm_enc   14 kv_store K and V into the slot
```

### 5.8 Decoder command buffer

Run one command buffer per step for all active rows. Use the `r1` kernels when one row is active and `r8` kernels otherwise.

```text
 1 embed_tok                           7 cross q
 2 add_ln (attn_ln[0])                 8 dec_attn cross (len = 1500)
 3 self q, k, v                        9 cross out
 4 kv_store K and V                   10 add_ln (mlp_ln)
 5 dec_attn self (len = pos + 1)      11 mlp.0 (bias, gelu)
 6 out, then add_ln (cross_attn_ln)   12 mlp.2, then add_ln (next attn_ln, or decoder.ln)
 after the last layer: 13 output matrix (embedding, no bias)   14 pick
```

Groups 6 and 12 contain two dispatches each, with a barrier between them. Groups 3 to 12 repeat per layer.

## 6. Audio, tokens, and sections

### 6.1 WAV and mel spectrogram

Read RIFF chunks in order until you find `fmt ` and `data`. Never assume that audio starts at byte 44. Files written by `ffmpeg` start at byte 78, because `ffmpeg` adds a `LIST` chunk. Accept 16-bit PCM, mono, 16 kHz only. For anything else, fail with a message that contains this command:

```text
ffmpeg -i INPUT -ar 16000 -ac 1 -c:a pcm_s16le OUTPUT.wav
```

Bind the mapped file at the data offset, so the GPU reads the samples with no copy. Chunks are padded to even lengths, so `short` alignment holds.

The mel steps match OpenAI's `log_mel_spectrogram(audio, 80, padding=480000)`:

1. The number of frames is `n_samples / 160`, rounded down.
2. Frame `t` covers samples `160t - 200` to `160t + 199`. Index `i < 0` reads sample `-i`. An index past the end reads 0. Divide samples by 32768.
3. `pcm_unfold` writes 400 samples per row, plus 16 zeros so that `n_in` is 416. It also writes the exact integer energy of each frame: the sum of squares of samples `160t` to `160t + 159`.
4. The DFT matrix has 402 rows. Row `k` (0 to 200) is `hann[n] * cos(2*pi*(k*n mod 400)/400)`, and row `201 + k` is the same with `sin`. `hann[n] = 0.5 - 0.5*cos(2*pi*n/400)`. Compute in `f64` and store as `f32`. Run it with `mm_enc_f32`.
5. `mel_log` computes `power = re^2 + im^2`, applies the 80 filters from the model file, and stores `log10(max(value, 1e-10))`. It also stores the maximum of each frame.
6. The CPU takes the maximum over the whole file as `gmax`.
7. `mel_window` stores `(max(v, gmax - 8) + 4) / 4`. Frames after the end of the window hold 0.0.

Process 3,000 frames per dispatch group so that the scratch buffers stay under 5 MB. All groups share one command buffer.

### 6.2 Token rules

| Token | ID | Token | ID |
|---|---|---|---|
| End of text | 50256 | No speech | 50361 |
| Start of transcript | 50257 | No timestamps | 50362 |
| First timestamp (0.00 s) | 50363 | Last timestamp (30.00 s) | 51863 |

Each window starts from the single token 50257. Sample at most 224 tokens. A timestamp token means `(id - 50363) * 0.02` seconds from the window start.

These 91 IDs are never allowed. Build the bit mask from them:

```text
1 2 7 8 9 10 14 25 26 27 28 29 31 58 59 60 61 62 63 90 91 92 93 357 366 438 532 685 705 796 930 1058
1220 1267 1279 1303 1343 1377 1391 1635 1782 1875 2162 2361 2488 3467 4008 4211 4600 4808 5299 5855
6329 7203 9609 9959 10563 10786 11420 11709 11907 13163 13697 13700 14808 15306 16410 16791 17992
19203 19510 20724 22305 22935 27007 30109 30420 33409 34949 40283 40493 40549 47282 49146
50257 50357 50358 50359 50360 50361 50362
```

The CPU turns OpenAI's timestamp rules into two half-open ranges per row, `{text_lo, text_hi, ts_lo, ts_hi}`:

| Sampled so far | Text range | Timestamp range |
|---|---|---|
| Nothing | empty | 50363 to 50414 |
| Last is a timestamp, and it is the only token or follows another timestamp | 0 to 50363 | empty |
| Last is a timestamp after text | 50256 to 50363 | last timestamp to 51864 |
| Last is text | 0 to 50363 | last timestamp + 1 to 51864, or from 50363 if there is none |

`pick` then does this for each row, after it applies the mask:

1. `ts` is the log-sum-exp of the timestamp range. `mt` is the largest text logit.
2. If `ts > mt`, choose the largest timestamp logit, and set `logprob = logit - ts`.
3. Otherwise, choose the largest text logit, and set `logprob = logit - logsumexp(text and timestamps)`.
4. Ties go to the lower ID. When `want_no_speech` is 1 (first step only), also return the softmax probability of token 50361 over the unmasked logits.

`avg_logprob` is the sum of all log-probabilities, including the end token, divided by the number of tokens plus 1.

This rule was checked against OpenAI's `whisper.decode` on 12 windows and 1,125 tokens, across both models, with zero mismatches.

Expected tokens for `jfk.wav`, identical on both models:

```text
50363 843 523 616 5891 3399 11 1265 407 644 534 1499 460 466 329 345 11 1265 644 345 460 466 329 534 1499 13 50913
"And so my fellow Americans, ask not what your country can do for you, ask what you can do for your country."
avg_logprob: base.en -0.2479, small.en -0.2370
```

To print text, join the raw bytes of all tokens below 50256 in a segment, and decode them as UTF-8. Replace broken sequences.

### 6.3 The section schedule ("lanes")

A lane is one section of the recording. Each lane runs OpenAI's normal window-by-window algorithm, and all lanes decode together.

1. Use `min(8, frames / 3000)` lanes, and at least 1.
2. Place each cut near an even split, at the quietest 200 ms within 5 s on either side. Use the integer energies, so that the cut is exact and repeatable.
3. In each round, take the next window of up to 3,000 frames from every unfinished lane. Encode each window into its slot, then decode all slots together until every row ends.
4. Move each lane forward with OpenAI's seek rule: to the last complete timestamp pair, or to the end of the window.
5. Skip a window when `no_speech > 0.6` and `avg_logprob < -1`.
6. Repeat until all lanes finish. Print the segments in lane order.

Appendix B is the reference. It calls OpenAI's own decoder. It matched the version used for the WER measurements word for word on two 240 s files.

A rejected design: cutting at quiet points and turning timestamps off needs fewer windows and would save about 0.4 s on base.en (computed). On small.en, one 23 s window returned only its last sentence, with a normal confidence score (-0.13), and WER rose from 1.7% to 6.0%. Do not bring that mode back.

### 6.4 Command line

```text
whisper_blood selfcheck
whisper_blood info MODEL
whisper_blood transcribe MODEL AUDIO.wav [--srt | --json] [--lanes N] [--stats]
```

`--lanes` accepts 1 to 8. `--json` prints the fields of appendix B plus timings. `--stats` prints load, mel, encode, and decode times to standard error. Warn on standard error when a window hits the 224-token limit, because that usually means a repetition loop.

## 7. Traps

| Trap | What to do |
|---|---|
| `blood check` says ok when Objective-C or shader code is broken | Run the build and `./whisper_blood selfcheck` as well |
| Blood compiles C for macOS 15, so macOS 26 API names fail with `-Werror` | Use macOS 15 APIs only |
| Which lane holds which tile element is unspecified in Metal | Run `lane_map` at startup. On M4 a row is shared by lanes `l`, `l^1`, `l^8`, and `l^9`. Pass the two masks as function constants. If the map has another shape, stop with a clear error |
| Loops over `simdgroup_matrix` arrays run 6 times slower without unrolling | Put `clang loop unroll(full)` on them, as in appendix A. The slow version measured 0.37 TFLOP/s |
| `-INFINITY` is unsafe when fast math is on | Use `-1e30f` everywhere, including in `dec_attn`. The probe in appendix A still has `-INFINITY` there |
| Multiplying `half` tiles by `float` tiles is slower in the encoder (2.46 against 3.08 TFLOP/s) | Convert weights to `float` while staging, as `PreF16` does |
| Metal does not order dispatches in a concurrent encoder | Call `Enc.barrier()` before reading a fresh result. It costs about 3.3 microseconds |
| Threadgroup memory lengths must be multiples of 16 | Round up |
| `whisper-cli -nt` changes decoding, and gave 25% WER | Never pass `-nt`. Use `-otxt` |
| PyTorch on the Apple GPU can be slower than on the CPU | Test both devices, and report the faster one |
| Integer arithmetic in Blood traps on overflow | Use `u64` for bytes and energies |
| `[u8]` slices have no `.to_owned()` | Use `.to_vec()` |
| `"""` strings interpolate `$` | Keep shader code in `.metal` files |
| `#embed` of an empty file breaks the C initializer | Every `.metal` file has at least one comment line. ASCII only |
| Only the body of `main` or a test may `provide { wb.GpuSys }` in `gate0` | Add subcommands to `main`. Helpers declare `needs { wb.GpuSys }` |
| `blood lint` exits 1 on any warning | Required from M6 on |

The f64 methods `.cos()`, `.sin()`, `.sqrt()`, `.to_f32()`, and `.to_bits()` compile and run in Blood 0.0.22 (measured).

## 8. Milestones

The time boxes add up to 13 hours. They are budgets that follow the 10 to 14 hour target, so treat an overrun as a reason to report. Each stage of `tests/verify.sh` runs all earlier stages first.

| Milestone | Delivers | Time box |
|---|---|---|
| M0, Gate 0 | Hard kernels at speed, and all references frozen | 2.5 h |
| M1 | Model file, vocabulary, WAV | 1 h |
| M2 | Mel spectrogram | 1.5 h |
| M3 | Full encoder and cross-attention cache | 2.5 h |
| M4 | One window decoded, exact JFK tokens | 2 h |
| M5 | 8 lanes, SRT, accuracy, speed target | 2 h |
| M6 | Command line, no-network proof, benchmark, README | 1.5 h |

M1 has no dependency on the kernels in M0, so you can build it while you wait for measurements. If time runs out, cut in this order: small.en results, the `r1` decode kernel, and SRT output. Never cut a parity check.

### Numerical parity limits

"Fed" means that the stage receives the reference's input, so errors do not pile up. "Chain" means that it receives our own earlier stage. `ref_stages.py` runs PyTorch in FP32 on the CPU, and in FP64 for the encoder.

| Stage | Input | Limit | Size of the reference's own error |
|---|---|---|---|
| Mel spectrogram | chain | max 1e-4 | FP32 DFT error is 3.0e-5 |
| Conv stem | fed | max 1e-3 | FP32 error is 2.1e-5 |
| Encoder output | fed | 99.9% within 1e-3, relative Frobenius error 2e-5, max 1e-2 | FP32 errors are 7.1e-5, 6.6e-6, and 3.3e-3 |
| Cross-attention K and V, before conversion to `half` | fed | max 1e-3 | not measured |
| Decoder log-probabilities, all 51,864 | fed `half` KV | 99.9% within 1e-3, max 3e-3 | FP32 error is 2.1e-4 |
| Decoder log-probabilities, all 51,864 | chain, against pure FP32 | max 3e-2 | `half` KV alone gives up to 1e-2 |

For the fed decoder check, the reference rounds its self-attention K and V to `half` as well. Compare log-probabilities instead of raw logits, because only they affect the output.

### M0: Gate 0

Gate 0 answers one question first: do the hard kernels keep their probe speed inside Blood, with correct output?

| Test | Work | Floor | Probe | Pass | Tune once | Stop |
|---|---|---|---|---|---|---|
| Encoder core | base.en, 1 window, 6 layers of matrices and attention | 27 ms with everything | 35.3 ms | 40 ms or less | 40 to 48 ms | over 48 ms |
| Decode core | base.en, 8 rows, 6 layers of matrices, self and cross attention, output matrix | 2.57 ms | 3.14 ms | 3.7 ms or less | 3.7 to 5 ms | over 5 ms |

Both need `max_abs_err <= 1e-3` against NumPy in FP64. At the two stop lines, an 8-minute file would take about 3.2 s. That is still 2x whisper.cpp greedy, but only 1.4x its `-p 4` mode, which is too weak for a headline.

| Ticket | Files | Work |
|---|---|---|
| M0-1 | skeleton, `src/metal_bridge.*`, `src/metal.blood`, `kernels/common.metal`, `kernels/ops.metal` (`lane_map` only) | Copy and rename as in section 4.3. `selfcheck` compiles all shaders, checks the lane map, and prints both masks |
| M0-2 | `tests/get_data.sh`, `tests/build_audio.py`, `tests/ref_stages.py`, `tests/ref_lanes.py`, `tests/check_*.py`, `tests/kernel_cases.py`, `gate0/*`, `tests/verify.sh` | Data, references, and harness. Then freeze |
| M0-3 | `matmul_enc.metal`, `attn_enc.metal`, `enc_matmul.blood`, `enc_attn.blood` | Port from appendix A. Add bias and GELU |
| M0-4 | `matmul_dec.metal`, `attn_dec.metal`, same Blood files | Port from appendix A. Add bias, GELU, slots, and a length per row |
| M0-5 | `docs/GATE0.md` | Decision: record the scores and the machine state |

- `gate0_run enc DIR OUT` and `gate0_run dec DIR OUT` run 25 steps, fill the output with NaN before the last one, and print the median GPU time of steps 6 to 25. `gate0/check.py` runs each command 5 times with 2 s between runs. The score is the lowest median.
- Kernel cases: `N` of 1, 7, 64, 65, 1500, and 3000 for `mm_enc`. Token counts of 32, 1472, and 1500 for `enc_attn`. `B` of 1, 2, 7, and 8 for decode kernels, with slots in shuffled order. Lengths of 1, 2, 31, 33, 224, and 1500 for `dec_attn`.
- Banned: skipping tokens, approximating `exp`, and special cases for fixture sizes.
- Verify: `bash tests/verify.sh m0`.

Test data:

- `jfk.wav` comes from whisper.cpp's `samples/` folder. Its SHA256 is `59dfb9a4acb36fe2a2affc14bacbee2920ff435cb13cc314a08c13f66ba7860e`.
- Long files come from LibriSpeech test-clean (CC BY 4.0, `https://www.openslr.org/resources/12/test-clean.tar.gz`, 346,663,984 bytes). For speakers 1284, 1320, 1995, 2094, and 260, join the FLAC files in sorted order until the next one would pass 480 s. Convert with `ffmpeg -ar 16000 -ac 1 -c:a pcm_s16le`. Join the transcripts in the same order as ground truth.

| Speaker | Clips | Duration | SHA256 of the WAV, first 16 digits |
|---|---|---|---|
| 1284 | 62 | 475.3 s | `942234ce87f15fda` |
| 1320 | 58 | 477.1 s | `1396febaf5cfd2d8` |
| 1995 | 71 | 478.2 s | `c7a7487a46689101` |
| 2094 | 59 | 472.9 s | `69ffac1df2645b72` |
| 260 | 81 | 478.1 s | `5e99b0c4092c9d1d` |

These files were built with ffmpeg 9.0.2 from a partial download of the archive. If a hash differs, compare the clip count first. If the full archive adds clips, freeze your new hashes and rerun the reference and every baseline. Also cut a 240 s and a 30 s version of each file.

### M1: Model file, vocabulary, and WAV

| Ticket | Files | Work |
|---|---|---|
| M1-1 | `src/model.blood`, `src/vocab.blood`, `src/main.blood` | Loader from section 5.1, and `info MODEL` |
| M1-2 | `src/wav.blood` | RIFF reader from section 6.1 |

- Verify: `bash tests/verify.sh m1`. `check_weights.py` reads our weight buffer back through `gate0_run weights`, compares every tensor with OpenAI's `.pt` file, and requires bit-identical values on both models. This also proves that the benchmark uses unmodified weights.
- Test malformed input: a truncated model, a wrong magic number, a tensor length past the end of the file, a stereo WAV, an 8 kHz WAV, a `data` chunk that claims more bytes than the file has, and a file with a `LIST` chunk.

### M2: Mel spectrogram

| Ticket | Files | Work |
|---|---|---|
| M2-1 | `kernels/audio.metal`, `src/enc_audio.blood`, `src/mel.blood`, `kernels/matmul_enc.metal` (`PreF32`) | Section 6.1 |

- Verify: `bash tests/verify.sh m2`. Compare all frames of `jfk.wav`, two long files, a 1 s file, and a file of pure silence. Energies must match exactly.
- Speed, reported and not gated: at most 30 ms for 8 minutes.

### M3: Encoder

| Ticket | Files | Work |
|---|---|---|
| M3-1 | `kernels/ops.metal`, `kernels/audio.metal`, `src/enc_ops.blood` | `add_ln`, `kv_store`, `mel_window`, `unfold2` |
| M3-2 | `src/encoder.blood`, `gate0/stage_run.blood` | The sequence in section 5.7, plus a debug mode that reads back each stage |

- Verify: `bash tests/verify.sh m3`. It checks the conv stem, the encoder output, and all cross-attention K and V, on both models, for `jfk.wav` and two windows of long files.
- When a check fails, compare layer by layer, and fix the first layer that differs.
- Speed gate: a full base.en window, including the cross-attention cache, takes 50 ms or less. The target is 45 ms. Above 55 ms, write BLOCKED with a time table per kernel.

### M4: One window

| Ticket | Files | Work |
|---|---|---|
| M4-1 | `kernels/ops.metal`, `src/enc_ops.blood` | `embed_tok`, `pick` |
| M4-2 | `src/token_rules.blood` | `next_ranges`, `avg_logprob`, and the mask. Test every row of the table in section 6.2 |
| M4-3 | `src/decoder.blood` | The sequence in section 5.8 for 1 to 8 rows |

- Verify: `bash tests/verify.sh m4`, which requires both decoder log-probability limits, plus the exact JFK tokens from section 6.2 on both models with `avg_logprob` within 1e-3.
- Verify: 8 copies of one window give 8 identical token lists. Swapping two slots swaps exactly those two outputs.
- Speed gate: an 8-row base.en step takes 4.5 ms or less, wall time. The target is 3.8 ms.

### M5: Lanes

| Ticket | Files | Work |
|---|---|---|
| M5-1 | `src/lanes.blood` | Port of `cuts` and `apply_window` from appendix B, and the round loop |
| M5-2 | `src/output.blood`, `src/main.blood` | Plain text, SRT, and JSON |
| M5-3 | only if the target is missed | One tuning pass, in this order: commit the next step before reading the last one, then refill a finished row without waiting for the round to end |

Token rule: compare every window with `ref_lanes.py` in order, on `jfk.wav` and three long files with base.en, and on two 240 s files with small.en. A window passes if all token IDs match. It also passes if, at the first difference, the reference's two best choices are less than 0.02 apart in log-probability and ours is the second. The gap between "timestamp" and "text" in step 2 of `pick` counts as such a choice. The value 0.02 is twice the measured effect of the `half` cache. At most 1 window in 20 may use this path, and the log prints each one. After such a window, stop comparing that lane, because its later windows start at a different time.

- Verify: `bash tests/verify.sh m5`. Cut points must match the reference exactly.
- WER over the 5 files must be within 0.3 points of the reference's own WER. Expect about 3.43% on base.en. Use OpenAI's `EnglishTextNormalizer` for every engine.
- Speed target: at most 13.0 s for all 5 files with base.en, or 2.6 s per file, as whole-process wall time. Above 15.9 s, write BLOCKED with a time table.

### M6: Command line, proof, and benchmark

| Ticket | Files | Work |
|---|---|---|
| M6-1 | `src/main.blood` | Finish section 6.4 with clear errors and exit code 1 on failure |
| M6-2 | `tests/check_no_net.sh`, `tests/no_net/` | The four checks in section 9 |
| M6-3 | `bench/run_bench.py` | Section 10. `--quick` runs one round on short files |
| M6-4 | `README.md`, `THIRD_PARTY.md` | Results, build steps, limits, and credits |

- Verify: `bash tests/verify.sh m6`, `blood lint`, then a build and a full test run from a fresh clone of the commit.

## 9. No-network guarantee

Blood refuses to compile code that uses the network when the manifest lacks the `.Net` capability. This was tested. The error is ``cannot provide `std.sys.Net`: package does not declare capability `.Net` ``. That guarantee covers Blood code only, because the C bridge could call any system function. Back the claim with four checks:

1. A tiny package in `tests/no_net/` uses `std.sys.Net` without the capability. The build must fail with that message.
2. `metal_bridge.m` includes only Metal, Foundation, and standard C headers. The test compares its `#include` and `#import` lines with a fixed list.
3. `nm -u whisper_blood` lists no `socket`, `connect`, `getaddrinfo`, `nw_`, `CFNetwork`, or `NSURL` symbol.
4. `sandbox-exec -p '(version 1)(allow default)(deny network*)' ./whisper_blood transcribe ...` gives the same output as a normal run.

Accurate wording for the README: "Blood's compiler rejects network calls in the engine code. The 200-line Metal bridge is checked by symbol list and by running under a sandbox that blocks the network."

## 10. Benchmark rules

Engines, all on the same weights and the same WAV files:

| Engine | Command or settings |
|---|---|
| whisper.blood | `./whisper_blood transcribe MODEL FILE` |
| whisper.cpp greedy | `whisper-cli -m MODEL -f FILE -t 4 -np -otxt -of OUT -bs 1 -bo 1 -nf -mc 0` |
| whisper.cpp parallel | the same, plus `-p 4` |
| whisper.cpp default | `whisper-cli -m MODEL -f FILE -t 4 -np -otxt -of OUT` |
| OpenAI whisper | `transcribe(temperature=0.0, condition_on_previous_text=False, language="en")`, on CPU in FP32 and on the Apple GPU in FP16 |

Build whisper.cpp at tag v1.9.6 (commit `96ec4d9823e9d0211944172da35f9f29134af990`) with `cmake -B build -DCMAKE_BUILD_TYPE=Release -DWHISPER_BUILD_TESTS=OFF && cmake --build build -j 8`. Metal and flash attention are on by default.

| Metric | How to measure |
|---|---|
| Binary size | Our binary, against `whisper-cli` plus its non-system libraries from `otool -L` (8,765,552 bytes measured), against the Python environment (about 1.1 GB) |
| Startup | Process start to exit for `jfk.wav`, as first launch after a build and as the median of 10 warm launches |
| One 30 s window | Wall time on the 30 s files |
| 8-chunk file | Wall time on the 240 s files |
| 16-chunk file | Wall time on the full files of about 476 s |
| Accuracy | WER on the full files, in the same table as speed |
| Peak memory | `/usr/bin/time -l` |

- Report whole-process wall time as the main number. For PyTorch, also report the time of `transcribe()` alone, because importing Python packages takes about 1 s.
- Run at least 5 rounds on base.en and 3 on small.en, with speakers 1284, 1995, and 260. Reverse the engine order each round, and rest 5 s between runs. Run accuracy once on all 5 files.
- Use AC power, and close other apps. Log `pmset -g therm` before each round. The test machine has no fan, so heat can slow it down.
- Start each round with whisper.cpp greedy on one 240 s file. Discard a round where that run is more than 5% slower than in the best round, and report how many you discarded.
- Report medians and ranges, and keep the raw JSON in `bench/results/`.

What the README may claim:

- State the multiplier against each whisper.cpp mode, and show WER next to it.
- Say that the gain comes from batched decoding on long audio, and that short clips gain little.
- Disclose that whisper.cpp can also run its encoder on the Neural Engine (Apple's separate AI processor). Its ANEForge pull request (#3905) publishes 12.2 ms per window on base and 40.3 ms on small, which is faster than any GPU encoder here. That number was not reproduced for this plan. Test that build in M6 if it compiles, and otherwise say that it was not tested.
- Do not claim "fastest Whisper on Mac", a faster encoder through batching, or lower energy use. Run a fresh search before you write "first".

Credit OpenAI Whisper (MIT), whisper.cpp (MIT), and LibriSpeech (CC BY 4.0) in `THIRD_PARTY.md`.

## 11. Risks

| Risk | What we know | Response |
|---|---|---|
| Small kernels and barriers cost more than estimated | The estimates of 45 ms and 3.8 ms include 10 ms and 0.7 ms for untested parts | Speed gates in M3 and M4 catch it before M5 |
| whisper.cpp with `-p 4` weakens the headline | Expected lead is 1.8x | Show it openly. Our WER is also lower than that mode's (3.43% against 4.18%) |
| The Neural Engine encoder narrows the gap | It removes about 1 s of whisper.cpp's 6.3 s, and decoding stays the same (computed) | Disclose it. A Neural Engine encoder is a v2 idea |
| Greedy decoding can loop on music or noise | v1 has no temperature retry, and all accuracy tests used clean read speech | Warn at the token limit. Say in the README that noisy audio was not tested |
| Cutting into lanes can hurt some recordings | On 240 s files the text differs from one-lane output by 1.8% to 2.3% of words | `--lanes 1` gives the plain sequential result |
| Metal changes the lane layout on another GPU | The layout is unspecified, and M4 is the only GPU tested | Every command runs the lane check at startup and stops with an error if it fails |
| Heat slows the fanless laptop | No throttling warning appeared during probes | Rest times, reversed order, and discarded rounds |

## 12. Limits of v1

English-only models, FP16 weights, greedy decoding, 16 kHz mono WAV input, 1 to 8 lanes, and Apple GPUs that pass the lane check. There are no prompts, word timestamps, streaming, voice detection, beam search, quantized models, or server. Anything on this list goes to v2, even if it looks easy.

## 13. The three rules that matter most

1. A correct BLOCKED report is a successful outcome. A workaround is a failure.
2. Never edit a frozen file, a limit, or a file list.
3. Report raw output from `verify-output/`, including failures, and end with a "Not done" list.

## Appendix A: Tested kernels

These are the probe kernels behind the numbers in section 3. They compile on this machine, and their output matches FP64 references: `enc_attn` within 1.0e-6, `mm_f16` within 1.4e-6, `mm1` within 4.8e-7, and `xattn` within 1.2e-8. Port them, then make the listed changes.

### Encoder matrix decoder

Use this in place of `PreQ4_0` in `llama.blood/src/kernels/matmul_pre.metal`. `PreF32` is the same with `packed_float4` and `4 * (k + j0)`. To fuse bias and GELU, change the final store to compute `v = out + bias[o0 + c]`, and then `gelu(v)`.

```metal
struct PreF16 {
  static void decode(const device uchar *row, uint k, uint part, threadgroup float *ws_col) {
    const uint j0 = 8 * part;
    const device packed_half4 *p = (const device packed_half4 *)(row + 2 * (k + j0));
    const float4 a = float4(half4(p[0])), b = float4(half4(p[1]));
    ws_col[(j0 + 0) * PRE_OS] = a.x;
    ws_col[(j0 + 1) * PRE_OS] = a.y;
    ws_col[(j0 + 2) * PRE_OS] = a.z;
    ws_col[(j0 + 3) * PRE_OS] = a.w;
    ws_col[(j0 + 4) * PRE_OS] = b.x;
    ws_col[(j0 + 5) * PRE_OS] = b.y;
    ws_col[(j0 + 6) * PRE_OS] = b.z;
    ws_col[(j0 + 7) * PRE_OS] = b.w;
  }
};
```

### Encoder attention

`QT` is 2: each simdgroup handles 16 queries. Changes to make: read `col` from a ramp tile instead of the formula, replace the masks 1 and 8 with `FC_XA` and `FC_XB`, and rename the struct.

```metal
struct EaP {
  uint T, H, C, pad;
};
constant uint KB = 32;
template <typename T> static inline float2 part(T m) {
  return reinterpret_cast<thread float2 &>(m.thread_elements());
}
static inline simdgroup_float8x8 tile(float2 v) {
  simdgroup_float8x8 m;
  reinterpret_cast<thread float2 &>(m.thread_elements()) = v;
  return m;
}
#define UR _Pragma("clang loop unroll(full)")
constant float NEG = -1e30f;
kernel void enc_attn(device const float *q [[buffer(0)]], device const float *k [[buffer(1)]],
                     device const float *v [[buffer(2)]], device float *o [[buffer(3)]],
                     constant EaP &p [[buffer(4)]], uint3 tg [[threadgroup_position_in_grid]],
                     uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                     uint l [[thread_index_in_simdgroup]]) {
  threadgroup float ks[KB * 68], vs[KB * 68];
  const uint D = p.H * 64;
  const ulong base = ulong(tg.z) * p.T * D + tg.y * 64;
  const uint q0 = min(tg.x * QT * 64 + sg * QT * 8, p.T - QT * 8);
  simdgroup_float8x8 Q[QT][8], O[QT][8];
  float M[QT], Z[QT];
  UR for (uint a = 0; a < QT; a++) {
    UR for (uint c = 0; c < 8; c++) {
      simdgroup_load(Q[a][c], q + base + ulong(q0 + a * 8) * D + c * 8, D);
      O[a][c] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }
    M[a] = NEG;
    Z[a] = 0;
  }
  const uint col = (l % 2) * 2 + ((l / 8) % 2) * 4;
  for (uint t = 0; t < p.T; t += KB) {
    UR for (uint i = 0; i < 2; i++) {
      const uint e = tid + i * 256, r = e / 16, c = (e % 16) * 4;
      const bool ok = t + r < p.T;
      const ulong s = base + ulong(min(t + r, p.T - 1)) * D + c;
      const float4 a = float4(*(device const packed_float4 *)(k + s)) * 0.125f,
                   b = float4(*(device const packed_float4 *)(v + s));
      *(threadgroup packed_float4 *)(ks + r * 68 + c) = ok ? a : 0;
      *(threadgroup packed_float4 *)(vs + r * 68 + c) = ok ? b : 0;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    simdgroup_float8x8 S[QT][KB / 8];
    UR for (uint b = 0; b < KB / 8; b++) {
      UR for (uint a = 0; a < QT; a++) S[a][b] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
      UR for (uint c = 0; c < 8; c++) {
        simdgroup_float8x8 kt;
        simdgroup_load(kt, ks + b * 8 * 68 + c * 8, 68, ulong2(0, 0), true);
        UR for (uint a = 0; a < QT; a++) simdgroup_multiply_accumulate(S[a][b], Q[a][c], kt, S[a][b]);
      }
    }
    UR for (uint a = 0; a < QT; a++) {
      float2 s[KB / 8];
      float m = NEG;
      UR for (uint b = 0; b < KB / 8; b++) {
        s[b] = part(S[a][b]);
        if (t + KB > p.T) s[b] = select(float2(NEG), s[b], t + b * 8 + col + uint2(0, 1) < p.T);
        m = max(m, max(s[b].x, s[b].y));
      }
      m = max(m, simd_shuffle_xor(m, 1));
      m = max(m, simd_shuffle_xor(m, 8));
      const float nm = max(M[a], m), f = exp(M[a] - nm);
      float z = 0;
      UR for (uint b = 0; b < KB / 8; b++) {
        s[b] = exp(s[b] - nm);
        z += s[b].x + s[b].y;
        S[a][b] = tile(s[b]);
      }
      z += simd_shuffle_xor(z, 1);
      z += simd_shuffle_xor(z, 8);
      Z[a] = Z[a] * f + z;
      M[a] = nm;
      UR for (uint c = 0; c < 8; c++) O[a][c] = tile(part(O[a][c]) * f);
    }
    UR for (uint b = 0; b < KB / 8; b++) UR for (uint c = 0; c < 8; c++) {
      simdgroup_float8x8 vt;
      simdgroup_load(vt, vs + b * 8 * 68 + c * 8, 68);
      UR for (uint a = 0; a < QT; a++) simdgroup_multiply_accumulate(O[a][c], S[a][b], vt, O[a][c]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  UR for (uint a = 0; a < QT; a++) {
    const float iz = 1.0f / Z[a];
    UR for (uint c = 0; c < 8; c++)
        simdgroup_store(tile(part(O[a][c]) * iz), o + base + ulong(q0 + a * 8) * D + c * 8, D);
  }
}
```

### Decoder matrices and attention

Changes to make: add bias and GELU, replace `p.T` with `len[tg.y]`, compute `base` as `slot[tg.y] * slot_stride + tg.x * cap * 64`, and replace `-INFINITY` with `-1e30f`. The `r8` kernel is `mm_f16<1>`, and the `r1` kernel is `mm1`.

```metal
struct MmP {
  uint n_in, n_out, rows, pad;
};
constant uint OT = 2; // output tiles per threadgroup (16 columns)
template <uint R>     // R = rows/8
kernel void mm_f16(device const half *w [[buffer(0)]], device const float *x [[buffer(1)]],
                   device float *y [[buffer(2)]], constant MmP &p [[buffer(3)]],
                   threadgroup float *red [[threadgroup(0)]], uint tg [[threadgroup_position_in_grid]],
                   uint sg [[simdgroup_index_in_threadgroup]], uint ns [[simdgroups_per_threadgroup]],
                   uint tid [[thread_index_in_threadgroup]], uint nt [[threads_per_threadgroup]]) {
  const uint o0 = tg * 8 * OT;
  simdgroup_float8x8 acc[OT][R];
  for (uint a = 0; a < OT; a++)
    for (uint r = 0; r < R; r++) acc[a][r] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  const uint tiles = p.n_in / 8, k0 = tiles * sg / ns * 8, k1 = tiles * (sg + 1) / ns * 8;
  for (uint k = k0; k < k1; k += 8) {
    simdgroup_float8x8 xt[R];
    for (uint r = 0; r < R; r++)
      simdgroup_load(xt[r], x + r * 8 * p.n_in + k, p.n_in, ulong2(0, 0), true); // [k8][row8]
    for (uint a = 0; a < OT; a++) {
      if (o0 + a * 8 >= p.n_out) continue;
      simdgroup_half8x8 wt;
      simdgroup_load(wt, w + ulong(o0 + a * 8) * p.n_in + k, p.n_in); // [out8][k8]
      for (uint r = 0; r < R; r++) simdgroup_multiply_accumulate(acc[a][r], wt, xt[r], acc[a][r]);
    }
  }
  const uint C = 8 * R; // row stride in red
  for (uint a = 0; a < OT; a++)
    for (uint r = 0; r < R; r++) simdgroup_store(acc[a][r], red + sg * (OT * 8 * C) + a * 8 * C + r * 8, C);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint e = tid; e < OT * 8 * C; e += nt) {
    float s = 0;
    for (uint g = 0; g < ns; g++) s += red[g * (OT * 8 * C) + e];
    uint o = o0 + e / C, r = e % C;
    if (o < p.n_out && r < p.rows) y[ulong(r) * p.n_out + o] = s;
  }
}
template [[host_name("mm8")]] kernel void mm_f16<1>(device const half *, device const float *, device float *,
                                                    constant MmP &, threadgroup float *, uint, uint, uint, uint,
                                                    uint);
kernel void mm1(device const half *w [[buffer(0)]], device const float *x [[buffer(1)]],
                device float *y [[buffer(2)]], constant MmP &p [[buffer(3)]],
                uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                uint l [[thread_index_in_simdgroup]]) {
  float s[4] = {0, 0, 0, 0};
  const uint o0 = (tg * 4 + sg) * 4;
  for (uint k = l; k < p.n_in / 4; k += 32) {
    float4 xv = float4(*(device const packed_float4 *)(x + 4 * k));
    for (uint i = 0; i < 4; i++)
      s[i] += dot(float4(*(device const packed_half4 *)(w + ulong(o0 + i) * p.n_in + 4 * k)), xv);
  }
  for (uint i = 0; i < 4; i++) {
    float v = simd_sum(s[i]);
    if (l == 0 && o0 + i < p.n_out) y[o0 + i] = v;
  }
}
struct AtP {
  uint T, H, stride_t, pad;
};
// one threadgroup per (head, row). q [B,H,64] f32, K/V [B,T,H,64] or [B,H,T,64] half. Here [B,H,T,64].
kernel void xattn(device const float *q [[buffer(0)]], device const half *K [[buffer(1)]],
                  device const half *V [[buffer(2)]], device float *o [[buffer(3)]], constant AtP &p [[buffer(4)]],
                  threadgroup float *sc [[threadgroup(0)]], threadgroup float2 *red [[threadgroup(1)]],
                  uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                  uint ns [[simdgroups_per_threadgroup]], uint l [[thread_index_in_simdgroup]]) {
  const ulong base = (ulong(tg.y) * p.H + tg.x) * p.stride_t * 64;
  const float2 ql = float2(*(device const packed_float2 *)(q + (tg.y * p.H + tg.x) * 64 + 2 * l)) * 0.125f;
  device const half2 *k = (device const half2 *)(K + base) + l;
  device const half2 *v = (device const half2 *)(V + base) + l;
  const uint t0 = p.T * sg / ns, t1 = p.T * (sg + 1) / ns;
  float m = -INFINITY;
  for (uint t = t0; t < t1; t++) {
    float s = simd_sum(dot(ql, float2(k[t * 32])));
    if (l == 0) sc[t] = s;
    m = max(m, s);
  }
  float2 a = 0;
  float z = 0;
  for (uint t = t0; t < t1; t++) { // online over this simdgroup's own frames
    float e = exp(simd_broadcast_first(l == 0 ? sc[t] : 0.0f) - m);
    a += e * float2(v[t * 32]);
    z += e;
  }
  red[sg * 34 + l] = a;
  if (l == 0) { red[sg * 34 + 32] = float2(m, z); }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0) {
    float M = -INFINITY;
    for (uint g = 0; g < ns; g++) M = max(M, red[g * 34 + 32].x);
    float2 r = 0;
    float Z = 0;
    for (uint g = 0; g < ns; g++) {
      float e = exp(red[g * 34 + 32].x - M);
      r += e * red[g * 34 + l];
      Z += e * red[g * 34 + 32].y;
    }
    *(device packed_float2 *)(o + (tg.y * p.H + tg.x) * 64 + 2 * l) = packed_float2(r / Z);
  }
}
```

## Appendix B: Reference for the lanes algorithm

Save this as `tests/ref_lanes.py`.

```python
"""Reference for the lanes algorithm: OpenAI's model and OpenAI's own decode(), our window schedule."""
import json, sys, wave
import numpy as np, torch, whisper

TB, EOT, WIN = 50363, 50256, 3000  # first timestamp token, end of text, frames per window


def cuts(pcm, max_lanes):
    n = len(pcm) // 160  # frames of 10 ms
    e = (pcm[: n * 160].astype(np.int64).reshape(n, 160) ** 2).sum(1)
    pad = np.concatenate([np.zeros(10, np.int64), e, np.zeros(9, np.int64)])
    smooth = np.convolve(pad, np.ones(20, np.int64), "valid")  # smooth[i] = sum of e[i-10 .. i+9]
    lanes = max(1, min(max_lanes, n // WIN))
    mids = [n * i // lanes for i in range(1, lanes)]
    return [0] + [m - 500 + int(np.argmin(smooth[m - 500 : m + 500])) for m in mids] + [n]


def apply_window(lane, size, r):
    """OpenAI's seek rule. Appends (start_s, end_s, tokens) segments and moves lane['seek']."""
    t, t0 = r.tokens, lane["seek"] * 0.01
    if r.no_speech_prob > 0.6 and r.avg_logprob < -1.0:
        lane["seek"] += size
        return
    ts = [x >= TB for x in t]
    single_end = ts[-2:] == [False, True]
    ends = [i for i in range(1, len(t)) if ts[i] and ts[i - 1]]
    if ends:
        if single_end: ends.append(len(t))
        a = 0
        for b in ends:
            part = t[a:b]
            lane["segments"].append((t0 + (part[0] - TB) * 0.02, t0 + (part[-1] - TB) * 0.02, [x for x in part if x < EOT]))
            a = b
        lane["seek"] += size if single_end else max((t[a - 1] - TB) * 2, 1)
    else:
        stamps = [x for x in t if x >= TB]
        dur = (stamps[-1] - TB) * 0.02 if stamps and stamps[-1] != TB else size * 0.01
        lane["segments"].append((t0, t0 + dur, [x for x in t if x < EOT]))
        lane["seek"] += size


def transcribe(model, pcm, max_lanes=8):
    mel = whisper.log_mel_spectrogram(torch.from_numpy(pcm.astype(np.float32) / 32768.0), 80, padding=480000)
    opt, c, windows = whisper.DecodingOptions(language="en", fp16=False), cuts(pcm, max_lanes), []
    lanes = [dict(id=i, seek=c[i], end=c[i + 1], segments=[]) for i in range(len(c) - 1)]
    while live := [l for l in lanes if l["seek"] < l["end"]]:  # one round
        spans = [(l["seek"], min(WIN, l["end"] - l["seek"])) for l in live]
        mels = torch.stack([whisper.pad_or_trim(mel[:, s : s + k], WIN) for s, k in spans])
        for l, (s, k), r in zip(live, spans, whisper.decode(model, mels, opt)):
            windows.append(dict(lane=l["id"], first_frame=s, n_frames=k, tokens=r.tokens, avg_logprob=r.avg_logprob, no_speech=r.no_speech_prob))
            apply_window(l, k, r)
    return windows, [s for l in lanes for s in l["segments"]]


if __name__ == "__main__":
    name, root, wav, out = sys.argv[1:5]
    model = whisper.load_model(name, device="cpu", download_root=root).float()
    pcm = np.frombuffer(wave.open(wav).readframes(-1), np.int16)
    windows, segments = transcribe(model, pcm)
    json.dump(dict(windows=windows, segments=segments), open(out, "w"))
```
