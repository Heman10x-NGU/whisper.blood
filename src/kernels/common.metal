// Shared by every kernel file. The only #include. ASCII only.
#include <metal_stdlib>
using namespace metal;
constant uint FC_BIAS [[function_constant(0)]];   // 1: add bias at the store
constant uint FC_GELU [[function_constant(1)]];   // 1: apply gelu after bias
constant uint FC_XA   [[function_constant(2)]];   // lane XOR masks from lane_map, 1 on M4
constant uint FC_XB   [[function_constant(3)]];   //                               8 on M4
struct MmParams      { uint n_in, n_out, n_rows, row_bytes; };
struct EncAttnParams { uint n_tok, n_heads, n_win, pad; };
struct LnParams      { uint n_rows, n_embd, b_rows; float eps; };
struct KvParams      { uint n_rows, rows_per_slot, n_heads, cap, slot_stride; };
struct DecAttnParams { uint n_heads, cap, slot_stride, n_rows; };
struct DecAttnWeightsParams { uint n_heads, cap, slot_stride, n_rows, n_align, align_frames; };
struct EmbedParams   { uint n_embd, n_rows; };
struct PickParams    { uint n_vocab, n_rows, want_no_speech, no_speech_id; };
struct PickOut       { uint token; float logprob, no_speech, pad; };
struct MelParams     { uint first_frame, n_frames, n_samples, stride; };
struct WindowParams  { uint first_frame, n_frames, n_mels, stride; float floor_log; };
struct UnfoldParams  { uint n_rows_in, n_rows_out, n_ch, step; };

// Never -INFINITY: fast math may fold it away.
constant float NEG = -1e30f;
#define UR _Pragma("clang loop unroll(full)")

// Exact GELU. Metal has no erf, so this is Abramowitz-Stegun 7.1.26 (max error 3.3e-7 in FP32).
static inline float gelu(float x) {
  const float z = fabs(x) * 0.70710678f, t = 1.0f / (1.0f + 0.3275911f * z);
  const float p = ((((1.061405429f * t - 1.453152027f) * t + 1.421413741f) * t - 0.284496736f) * t + 0.254829592f) * t;
  const float q = 0.5f * p * exp(-z * z);
  return x > 0 ? x - x * q : x * q;
}

// The two elements of an 8x8 tile that this lane holds, and the reverse.
template <typename T> static inline float2 part(T m) {
  return reinterpret_cast<thread float2 &>(m.thread_elements());
}
static inline simdgroup_float8x8 tile(float2 v) {
  simdgroup_float8x8 m;
  reinterpret_cast<thread float2 &>(m.thread_elements()) = v;
  return m;
}
