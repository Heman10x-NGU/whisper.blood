// Decoder matmul for 1 to 8 rows: y [rows, n_out] = x [rows, n_in] * W^T (+ bias, then gelu).
// Ported from the probe kernels in PLAN.md appendix A. Weights are FP16 rows, row_bytes apart.
// x must hold 8 rows of n_in floats even when rows < 8 (the r8 kernel loads whole 8x8 tiles).
// Needs n_in % 8 == 0 and n_out % 8 == 0.

constant uint OT = 2; // output tiles per threadgroup (16 columns)
template <uint R>     // R = rows/8
kernel void mm_f16(device const half *w [[buffer(0)]], device const float *x [[buffer(1)]],
                   device float *y [[buffer(2)]], constant MmParams &p [[buffer(3)]],
                   device const float *bias [[buffer(4)]],
                   threadgroup float *red [[threadgroup(0)]], uint tg [[threadgroup_position_in_grid]],
                   uint sg [[simdgroup_index_in_threadgroup]], uint ns [[simdgroups_per_threadgroup]],
                   uint tid [[thread_index_in_threadgroup]], uint nt [[threads_per_threadgroup]]) {
  const uint o0 = tg * 8 * OT;
  const uint rs = p.row_bytes / 2; // weight row stride in halves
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
      simdgroup_load(wt, w + ulong(o0 + a * 8) * rs + k, rs); // [out8][k8]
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
    if (o < p.n_out && r < p.n_rows) {
      if (FC_BIAS) s += bias[o];
      if (FC_GELU) s = gelu(s);
      y[ulong(r) * p.n_out + o] = s;
    }
  }
}
template [[host_name("mm_dec_f16_r8")]] kernel void mm_f16<1>(device const half *, device const float *, device float *,
                                                              constant MmParams &, device const float *, threadgroup float *,
                                                              uint, uint, uint, uint, uint);

// One row. 4 simdgroups of 4 output columns each: 16 columns per threadgroup. Needs n_in % 4 == 0.
kernel void mm_dec_f16_r1(device const half *w [[buffer(0)]], device const float *x [[buffer(1)]],
                          device float *y [[buffer(2)]], constant MmParams &p [[buffer(3)]],
                          device const float *bias [[buffer(4)]],
                          uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                          uint l [[thread_index_in_simdgroup]]) {
  float s[4] = {0, 0, 0, 0};
  const uint o0 = (tg * 4 + sg) * 4;
  const uint rs = p.row_bytes / 2;
  for (uint k = l; k < p.n_in / 4; k += 32) {
    float4 xv = float4(*(device const packed_float4 *)(x + 4 * k));
    for (uint i = 0; i < 4; i++)
      if (o0 + i < p.n_out) s[i] += dot(float4(*(device const packed_half4 *)(w + ulong(o0 + i) * rs + 4 * k)), xv);
  }
  for (uint i = 0; i < 4; i++) {
    float v = simd_sum(s[i]);
    if (l == 0 && o0 + i < p.n_out) {
      if (FC_BIAS) v += bias[o0 + i];
      if (FC_GELU) v = gelu(v);
      y[o0 + i] = v;
    }
  }
}

// The same kernel for 9 to 16, 17 to 24, and 25 to 32 rows. x must hold 16, 24, or 32 rows.
#define MM_ROWS(NAME, R) template [[host_name(NAME)]] kernel void mm_f16<R>(device const half *, device const float *, device float *, \
    constant MmParams &, device const float *, threadgroup float *, uint, uint, uint, uint, uint);
MM_ROWS("mm_dec_f16_r16", 2)
MM_ROWS("mm_dec_f16_r24", 3)
MM_ROWS("mm_dec_f16_r32", 4)
