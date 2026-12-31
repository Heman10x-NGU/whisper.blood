// Small kernels: lane_map (M0-1), add_ln and kv_store (M3-1), embed_tok and pick (M4-1).

// Reports which elements of an 8x8 tile each lane holds. ramp[i] = i, read as an 8x8 tile with
// stride 8, so each value is row * 8 + col. out[lane] is that lane's two values.
kernel void lane_map(device float2 *out [[buffer(0)]], device const float *ramp [[buffer(1)]],
                     uint l [[thread_index_in_simdgroup]]) {
  simdgroup_float8x8 m;
  simdgroup_load(m, ramp, 8);
  out[l] = part(m);
}

// sum = a + b[row % b_rows] and norm = LayerNorm(sum) * w + bias, per row of n_embd <= 1024.
// One threadgroup of 256 threads per row. a and sum may be the same buffer.
kernel void add_ln(device const float *a [[buffer(0)]], device const float *b [[buffer(1)]],
                   device const float *w [[buffer(2)]], device const float *bias [[buffer(3)]],
                   device float *sum [[buffer(4)]], device float *norm [[buffer(5)]],
                   constant LnParams &p [[buffer(6)]], uint row [[threadgroup_position_in_grid]],
                   uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                   uint l [[thread_index_in_simdgroup]]) {
  threadgroup float red[8];
  if (row >= p.n_rows) return;
  const uint n = p.n_embd;
  const ulong ra = ulong(row) * n, rb = ulong(row % p.b_rows) * n;
  float v[4];
  float s = 0.0f;
  UR for (uint i = 0; i < 4; i++) {
    const uint c = tid + i * 256;
    v[i] = c < n ? a[ra + c] + b[rb + c] : 0.0f;
    s += v[i];
  }
  s = simd_sum(s);
  if (l == 0) red[sg] = s;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  s = 0.0f;
  for (uint g = 0; g < 8; g++) s += red[g];
  const float mean = s / float(n);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float q = 0.0f;
  UR for (uint i = 0; i < 4; i++) {
    const uint c = tid + i * 256;
    const float d = v[i] - mean;
    if (c < n) q += d * d;
  }
  q = simd_sum(q);
  if (l == 0) red[sg] = q;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  q = 0.0f;
  for (uint g = 0; g < 8; g++) q += red[g];
  const float inv = precise::rsqrt(q / float(n) + p.eps);
  UR for (uint i = 0; i < 4; i++) {
    const uint c = tid + i * 256;
    if (c < n) {
      sum[ra + c] = v[i];
      norm[ra + c] = (v[i] - mean) * inv * w[c] + bias[c];
    }
  }
}

// Converts x [n_rows, 64 * n_heads] to half and writes row r to slot slot[r / rows_per_slot] at
// token pos[r / rows_per_slot] + r % rows_per_slot. The cache is bound at one layer:
// [slot][layer][head][cap][64], slot_stride elements per slot. Threads (64, 4), groups
// (n_heads, ceil(n_rows / 4)).
kernel void kv_store(device const float *x [[buffer(0)]], device half *cache [[buffer(1)]],
                     device const uint *slot [[buffer(2)]], device const uint *pos [[buffer(3)]],
                     constant KvParams &p [[buffer(4)]], uint2 gid [[thread_position_in_grid]]) {
  const uint c = gid.x, r = gid.y, width = p.n_heads * 64;
  if (c >= width || r >= p.n_rows) return;
  const uint s = r / p.rows_per_slot, t = pos[s] + r % p.rows_per_slot;
  const ulong dst = ulong(slot[s]) * p.slot_stride + (ulong(c / 64) * p.cap + t) * 64 + c % 64;
  cache[dst] = half(x[ulong(r) * width + c]);
}

// a[r] = embedding[token[r]] (half to float), b[r] = positions[pos[r]]. add_ln then adds them.
// Threads (64, 4), groups (ceil(n_embd / 64), ceil(n_rows / 4)).
kernel void embed_tok(device const uint *token [[buffer(0)]], device const uint *pos [[buffer(1)]],
                      device const half *embedding [[buffer(2)]], device const float *positions [[buffer(3)]],
                      device float *a [[buffer(4)]], device float *b [[buffer(5)]],
                      constant EmbedParams &p [[buffer(6)]], uint2 gid [[thread_position_in_grid]]) {
  const uint c = gid.x, r = gid.y;
  if (c >= p.n_embd || r >= p.n_rows) return;
  a[ulong(r) * p.n_embd + c] = float(embedding[ulong(token[r]) * p.n_embd + c]);
  b[ulong(r) * p.n_embd + c] = positions[ulong(pos[r]) * p.n_embd + c];
}

// The larger value wins; equal values go to the lower ID.
static inline bool better(float v, uint i, float bv, uint bi) { return v > bv || (v == bv && i < bi); }

// Reduces (v, i) over the threadgroup. Every thread gets the result.
static inline void best_of(thread float &v, thread uint &i, threadgroup float *tv, threadgroup uint *ti,
                           uint sg, uint ns, uint l) {
  for (uint off = 16; off > 0; off /= 2) {
    const float ov = simd_shuffle_down(v, off);
    const uint oi = simd_shuffle_down(i, off);
    if (better(ov, oi, v, i)) { v = ov; i = oi; }
  }
  if (l == 0) { tv[sg] = v; ti[sg] = i; }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  v = tv[0];
  i = ti[0];
  for (uint g = 1; g < ns; g++) if (better(tv[g], ti[g], v, i)) { v = tv[g]; i = ti[g]; }
  threadgroup_barrier(mem_flags::mem_threadgroup);
}

static inline float sum_of(float s, threadgroup float *tv, uint sg, uint ns, uint l) {
  s = simd_sum(s);
  if (l == 0) tv[sg] = s;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float t = 0.0f;
  for (uint g = 0; g < ns; g++) t += tv[g];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  return t;
}

// Greedy choice for each row (PLAN.md 6.2). ranges[r] = {text_lo, text_hi, ts_lo, ts_hi}, half
// open. Masked IDs are never chosen. ts is the log-sum-exp of the timestamp range and mt the best
// text logit: if ts > mt the best timestamp wins with logprob = logit - ts, otherwise the best
// text token wins with logprob = logit - logsumexp(text and timestamps). With want_no_speech, also
// the softmax probability of no_speech_id over all logits, before any mask.
// One threadgroup of 1024 threads per row.
kernel void pick(device const float *logits [[buffer(0)]], device const uint4 *ranges [[buffer(1)]],
                 device const uint *mask [[buffer(2)]], device PickOut *out [[buffer(3)]],
                 constant PickParams &p [[buffer(4)]], uint row [[threadgroup_position_in_grid]],
                 uint tid [[thread_index_in_threadgroup]], uint nt [[threads_per_threadgroup]],
                 uint sg [[simdgroup_index_in_threadgroup]], uint ns [[simdgroups_per_threadgroup]],
                 uint l [[thread_index_in_simdgroup]]) {
  threadgroup float tv[32];
  threadgroup uint ti[32];
  if (row >= p.n_rows) return;
  device const float *x = logits + ulong(row) * p.n_vocab;
  const uint4 r = ranges[row];
  float mt = NEG, ms = NEG, ma = NEG;
  uint it = 0xffffffffu, is = 0xffffffffu, ia = 0;
  for (uint v = tid; v < p.n_vocab; v += nt) {
    const float z = x[v];
    if (z > ma) ma = z;
    if ((mask[v / 32] >> (v % 32)) & 1u) continue;
    if (v >= r.x && v < r.y && z > mt) { mt = z; it = v; }
    if (v >= r.z && v < r.w && z > ms) { ms = z; is = v; }
  }
  best_of(mt, it, tv, ti, sg, ns, l);
  best_of(ms, is, tv, ti, sg, ns, l);
  best_of(ma, ia, tv, ti, sg, ns, l);
  const float mm = max(mt, ms);
  float s_ts = 0.0f, s_tt = 0.0f, s_all = 0.0f;
  for (uint v = tid; v < p.n_vocab; v += nt) {
    const float z = x[v];
    if (p.want_no_speech) s_all += precise::exp(z - ma);
    if ((mask[v / 32] >> (v % 32)) & 1u) continue;
    const bool in_ts = v >= r.z && v < r.w;
    if (in_ts) s_ts += precise::exp(z - ms);
    if (in_ts || (v >= r.x && v < r.y)) s_tt += precise::exp(z - mm);
  }
  s_ts = sum_of(s_ts, tv, sg, ns, l);
  s_tt = sum_of(s_tt, tv, sg, ns, l);
  s_all = sum_of(s_all, tv, sg, ns, l);
  if (tid == 0) {
    const bool have_ts = is != 0xffffffffu;
    const float ts = have_ts ? ms + precise::log(s_ts) : NEG;
    PickOut o;
    if (have_ts && ts > mt) {
      o.token = is;
      o.logprob = ms - ts;
    } else {
      o.token = it;
      o.logprob = mt - (mm + precise::log(s_tt));
    }
    o.no_speech = p.want_no_speech ? precise::exp(x[p.no_speech_id] - ma) / s_all : 0.0f;
    o.pad = 0;
    out[row] = o;
  }
}

// embed_tok for chained steps: row r reads token[slot[r]], which pick_text of the previous step wrote.
kernel void embed_slot(device const uint *token [[buffer(0)]], device const uint *pos [[buffer(1)]],
                       device const half *embedding [[buffer(2)]], device const float *positions [[buffer(3)]],
                       device float *a [[buffer(4)]], device float *b [[buffer(5)]],
                       constant EmbedParams &p [[buffer(6)]], device const uint *slot [[buffer(7)]],
                       uint2 gid [[thread_position_in_grid]]) {
  const uint c = gid.x, r = gid.y;
  if (c >= p.n_embd || r >= p.n_rows) return;
  a[ulong(r) * p.n_embd + c] = float(embedding[ulong(token[slot[r]]) * p.n_embd + c]);
  b[ulong(r) * p.n_embd + c] = positions[ulong(pos[r]) * p.n_embd + c];
}

// Greedy choice without timestamps: the best unmasked ID up to and including eot (text and the end token).
// On the first step a blank and the end token are not allowed either. Writes token[slot] for the
// next step and log[slot] for the CPU.
constant uint BLANK = 220;
struct PickTextParams { uint n_vocab, n_rows, first, eot; };
kernel void pick_text(device const float *logits [[buffer(0)]], device const uint *mask [[buffer(1)]],
                      device uint *token [[buffer(2)]], device PickOut *log [[buffer(3)]],
                      constant PickTextParams &p [[buffer(4)]], device const uint *slot [[buffer(5)]],
                      uint row [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                      uint nt [[threads_per_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                      uint ns [[simdgroups_per_threadgroup]], uint l [[thread_index_in_simdgroup]]) {
  threadgroup float tv[32];
  threadgroup uint ti[32];
  if (row >= p.n_rows) return;
  device const float *x = logits + ulong(row) * p.n_vocab;
  const uint text_end = p.eot + 1;
  float mt = NEG;
  uint it = 0xffffffffu;
  for (uint v = tid; v < text_end; v += nt) {
    const float z = x[v];
    if (z <= mt || ((mask[v / 32] >> (v % 32)) & 1u) || (p.first && (v == BLANK || v == p.eot))) continue;
    mt = z;
    it = v;
  }
  best_of(mt, it, tv, ti, sg, ns, l);
  float s = 0.0f;
  for (uint v = tid; v < text_end; v += nt) s += ((mask[v / 32] >> (v % 32)) & 1u) ? 0.0f : exp(x[v] - mt);
  s = sum_of(s, tv, sg, ns, l);
  if (tid == 0) {
    token[slot[row]] = it;
    log[slot[row]] = PickOut{it, -precise::log(s), 0.0f, 0.0f};
  }
}
