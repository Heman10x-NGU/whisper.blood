// Encoder self-attention, no mask: out = softmax(q k / 8) v with 64-wide heads (PLAN.md A).
// One threadgroup holds 8 simdgroups of QT * 8 = 16 queries for one head of one window.
// q, k, v, and out are f32 [n_win][n_tok][64 * n_heads]. Grid: ceil(n_tok / 128), n_heads, n_win.
// Needs n_tok >= 16. Lanes l, l ^ FC_XA, l ^ FC_XB, l ^ FC_XA ^ FC_XB share a row of a tile.

constant uint QT = 2;
constant uint KB = 32;
kernel void enc_attn(device const float *q [[buffer(0)]], device const float *k [[buffer(1)]],
                     device const float *v [[buffer(2)]], device float *o [[buffer(3)]],
                     constant EncAttnParams &p [[buffer(4)]], uint3 tg [[threadgroup_position_in_grid]],
                     uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                     uint l [[thread_index_in_simdgroup]]) {
  threadgroup float ks[KB * 68], vs[KB * 68];
  const uint T = p.n_tok, D = p.n_heads * 64;
  const ulong base = ulong(tg.z) * T * D + tg.y * 64;
  const uint q0 = min(tg.x * QT * 64 + sg * QT * 8, T - QT * 8);
  // Which column of an 8x8 tile this lane holds: read it from a ramp tile.
  if (tid < 64) ks[tid] = float(tid);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  simdgroup_float8x8 ramp;
  simdgroup_load(ramp, ks, 8);
  const uint col = uint(part(ramp).x) % 8;
  threadgroup_barrier(mem_flags::mem_threadgroup);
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
  for (uint t = 0; t < T; t += KB) {
    UR for (uint i = 0; i < 2; i++) {
      const uint e = tid + i * 256, r = e / 16, c = (e % 16) * 4;
      const bool ok = t + r < T;
      const ulong s = base + ulong(min(t + r, T - 1)) * D + c;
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
        if (t + KB > T) s[b] = select(float2(NEG), s[b], t + b * 8 + col + uint2(0, 1) < T);
        m = max(m, max(s[b].x, s[b].y));
      }
      m = max(m, simd_shuffle_xor(m, FC_XA));
      m = max(m, simd_shuffle_xor(m, FC_XB));
      const float nm = max(M[a], m), f = exp(M[a] - nm);
      float z = 0;
      UR for (uint b = 0; b < KB / 8; b++) {
        s[b] = exp(s[b] - nm);
        z += s[b].x + s[b].y;
        S[a][b] = tile(s[b]);
      }
      z += simd_shuffle_xor(z, FC_XA);
      z += simd_shuffle_xor(z, FC_XB);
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
