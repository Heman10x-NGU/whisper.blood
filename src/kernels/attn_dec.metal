// Decoder attention over a half KV cache, one threadgroup per (head, row). Ported from the
// probe kernel xattn in PLAN.md appendix A. q and out are f32 [rows][64 * n_heads]. The K and V
// caches are bound at one layer and hold [slot][layer][head][cap][64]; row r reads slot slot[r]
// and its first len[r] tokens (len >= 1). Any number of simdgroups works; Gate 0 measured 4 for
// self attention (cap 256) and 16 for cross attention (cap 1500) as the fastest. Threadgroup
// memory: cap floats at 0, and 34 float2 per simdgroup at 1. Never -INFINITY, because fast math may fold it away.

kernel void dec_attn(device const float *q [[buffer(0)]], device const half *K [[buffer(1)]],
                     device const half *V [[buffer(2)]], device float *o [[buffer(3)]],
                     constant DecAttnParams &p [[buffer(4)]], device const uint *slot [[buffer(5)]],
                     device const uint *len [[buffer(6)]],
                     threadgroup float *sc [[threadgroup(0)]], threadgroup float2 *red [[threadgroup(1)]],
                     uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                     uint ns [[simdgroups_per_threadgroup]], uint l [[thread_index_in_simdgroup]]) {
  const ulong base = ulong(slot[tg.y]) * p.slot_stride + ulong(tg.x) * p.cap * 64;
  const ulong qo = (ulong(tg.y) * p.n_heads + tg.x) * 64 + 2 * l;
  const float2 ql = float2(*(device const packed_float2 *)(q + qo)) * 0.125f;
  device const half2 *k = (device const half2 *)(K + base) + l;
  device const half2 *v = (device const half2 *)(V + base) + l;
  const uint n = len[tg.y];
  const uint t0 = n * sg / ns, t1 = n * (sg + 1) / ns;
  float2 a = 0;
  float m = NEG, z = 0;
  if (t0 < t1) {
    for (uint t = t0; t < t1; t++) {
      float s = simd_sum(dot(ql, float2(k[t * 32])));
      if (l == 0) sc[t] = s;
      m = max(m, s);
    }
    for (uint t = t0; t < t1; t++) { // online over this simdgroup's own frames
      float e = exp(simd_broadcast_first(l == 0 ? sc[t] : 0.0f) - m);
      a += e * float2(v[t * 32]);
      z += e;
    }
  }
  // A simdgroup with no tokens (n < ns) keeps a = 0, m = NEG, z = 0 and adds nothing below.
  red[sg * 34 + l] = a;
  if (l == 0) { red[sg * 34 + 32] = float2(m, z); }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0) {
    float M = NEG;
    for (uint g = 0; g < ns; g++) M = max(M, red[g * 34 + 32].x);
    float2 r = 0;
    float Z = 0;
    for (uint g = 0; g < ns; g++) {
      float e = red[g * 34 + 32].y > 0 ? exp(red[g * 34 + 32].x - M) : 0.0f;
      r += e * red[g * 34 + l];
      Z += e * red[g * 34 + 32].y;
    }
    *(device packed_float2 *)(o + qo) = packed_float2(r / Z);
  }
}

// Same as dec_attn, plus records raw scaled QK cross-attention logits sc[t] (t < align_frames) for
// selected alignment heads into weights_out [n_rows][n_align][align_frames]. Dispatched only on
// alignment layers when --word-timestamps is enabled; dec_attn above stays untouched on the hot path.
kernel void dec_attn_weights(device const float *q [[buffer(0)]], device const half *K [[buffer(1)]],
                             device const half *V [[buffer(2)]], device float *o [[buffer(3)]],
                             constant DecAttnWeightsParams &p [[buffer(4)]], device const uint *slot [[buffer(5)]],
                             device const uint *len [[buffer(6)]], device const uint *head_map [[buffer(7)]],
                             device float *weights_out [[buffer(8)]],
                             threadgroup float *sc [[threadgroup(0)]], threadgroup float2 *red [[threadgroup(1)]],
                             uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                             uint ns [[simdgroups_per_threadgroup]], uint l [[thread_index_in_simdgroup]]) {
  const ulong base = ulong(slot[tg.y]) * p.slot_stride + ulong(tg.x) * p.cap * 64;
  const ulong qo = (ulong(tg.y) * p.n_heads + tg.x) * 64 + 2 * l;
  const float2 ql = float2(*(device const packed_float2 *)(q + qo)) * 0.125f;
  device const half2 *k = (device const half2 *)(K + base) + l;
  device const half2 *v = (device const half2 *)(V + base) + l;
  const uint n = len[tg.y];
  const uint t0 = n * sg / ns, t1 = n * (sg + 1) / ns;
  const uint ah = head_map[tg.x];
  const bool record = ah != 0xffffffffu;
  device float *wrow = record ? (weights_out + (ulong(tg.y) * p.n_align + ah) * p.align_frames) : nullptr;
  float2 a = 0;
  float m = NEG, z = 0;
  if (t0 < t1) {
    for (uint t = t0; t < t1; t++) {
      float s = simd_sum(dot(ql, float2(k[t * 32])));
      if (l == 0) {
        sc[t] = s;
        if (record && t < p.align_frames) wrow[t] = s;
      }
      m = max(m, s);
    }
    for (uint t = t0; t < t1; t++) {
      float e = exp(simd_broadcast_first(l == 0 ? sc[t] : 0.0f) - m);
      a += e * float2(v[t * 32]);
      z += e;
    }
  }
  red[sg * 34 + l] = a;
  if (l == 0) { red[sg * 34 + 32] = float2(m, z); }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0) {
    float M = NEG;
    for (uint g = 0; g < ns; g++) M = max(M, red[g * 34 + 32].x);
    float2 r = 0;
    float Z = 0;
    for (uint g = 0; g < ns; g++) {
      float e = red[g * 34 + 32].y > 0 ? exp(red[g * 34 + 32].x - M) : 0.0f;
      r += e * red[g * 34 + l];
      Z += e * red[g * 34 + 32].y;
    }
    *(device packed_float2 *)(o + qo) = packed_float2(r / Z);
  }
}
