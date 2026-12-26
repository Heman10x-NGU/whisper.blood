// Encoder matmul: Y [n_rows, n_out] = X [n_rows, n_in] * W^T (+ bias, then gelu), any n_rows.
// Copied from llama.blood matmul_pre.metal: 64x64 output tiles, PRE_K = 32, 256 threads in 8
// simdgroups, padded threadgroup strides. The weight decoders are FP16 and FP32 (PLAN.md A).
// FC_BIAS and FC_GELU fuse the bias and the exact gelu into the store.

constant uint PRE_R = 64;       // rows of X per threadgroup
constant uint PRE_O = 64;       // output columns per threadgroup, matches enc_matmul.blood
constant uint PRE_K = 32;       // inputs per step
constant uint PRE_KS = 36;      // padded stride for xs (PRE_K + 4) to avoid bank conflicts
constant uint PRE_OS = 68;      // padded stride for ws (PRE_O + 4) to avoid bank conflicts
constant uint PRE_THREADS = 256;

// Loads 8 weights (j0 = 8 * part .. j0 + 7) of the PRE_K-slice starting at k as two float4.
struct PreF16 {
  static void load(const device uchar *row, uint k, uint part, thread float4 &a, thread float4 &b) {
    const device packed_half4 *p = (const device packed_half4 *)(row + 2 * (k + 8 * part));
    a = float4(half4(p[0]));
    b = float4(half4(p[1]));
  }
};

struct PreF32 {
  static void load(const device uchar *row, uint k, uint part, thread float4 &a, thread float4 &b) {
    const device packed_float4 *p = (const device packed_float4 *)(row + 4 * (k + 8 * part));
    a = float4(p[0]);
    b = float4(p[1]);
  }
};

// Writes the 8 weights into ws_col[j * PRE_OS] for j = 8 * part .. 8 * part + 7.
static inline void put_w(threadgroup float *ws_col, uint part, float4 a, float4 b) {
  const uint j0 = 8 * part;
  ws_col[(j0 + 0) * PRE_OS] = a.x;
  ws_col[(j0 + 1) * PRE_OS] = a.y;
  ws_col[(j0 + 2) * PRE_OS] = a.z;
  ws_col[(j0 + 3) * PRE_OS] = a.w;
  ws_col[(j0 + 4) * PRE_OS] = b.x;
  ws_col[(j0 + 5) * PRE_OS] = b.y;
  ws_col[(j0 + 6) * PRE_OS] = b.z;
  ws_col[(j0 + 7) * PRE_OS] = b.w;
}

template <typename Q>
[[max_total_threads_per_threadgroup(PRE_THREADS)]]
kernel void mm_enc(
    const device uchar *w [[buffer(0)]],
    const device float *x [[buffer(1)]],
    device float *y [[buffer(2)]],
    constant MmParams &p [[buffer(3)]],
    const device float *bias [[buffer(4)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    // 17.9 KB total; output staging reuses the same shared memory after the K loop.
    threadgroup union {
        struct {
            float xs[PRE_R * PRE_KS];
            float ws[PRE_K * PRE_OS];
        } k;
        float out[PRE_R * PRE_O];
    } smem;

    const uint o0 = tg.x * PRE_O, r0 = tg.y * PRE_R;
    // 256 threads: 64 output columns x 4 quarters of 8 weights each.
    const uint wo = tid / 4, part = tid & 3;
    const bool w_ok = o0 + wo < p.n_out;
    const device uchar *wrow = w + ulong(w_ok ? (o0 + wo) : 0u) * p.row_bytes;
    // 8 simdgroups cover 4x2 blocks of 16x32 each = 64x64 total.
    const uint sr = 16 * (sg / 2), so = 32 * (sg & 1);

    simdgroup_float8x8 acc[2][4];
    for (uint a = 0; a < 2; a++)
        for (uint c = 0; c < 4; c++) acc[a][c] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    // The next slice is loaded into registers while the current one is multiplied.
    // 512 float4 loads of X across 256 threads = 2 per thread.
    float4 xr[2], wv0 = 0.0f, wv1 = 0.0f;
    const uint xe0 = tid, xe1 = tid + PRE_THREADS;
    const uint xr0 = xe0 / (PRE_K / 4), xc0 = (xe0 % (PRE_K / 4)) * 4;
    const uint xr1 = xe1 / (PRE_K / 4), xc1 = (xe1 % (PRE_K / 4)) * 4;
    const bool x0_ok = r0 + xr0 < p.n_rows, x1_ok = r0 + xr1 < p.n_rows;
    const device float *x0 = x + ulong(x0_ok ? r0 + xr0 : 0u) * p.n_in + xc0;
    const device float *x1 = x + ulong(x1_ok ? r0 + xr1 : 0u) * p.n_in + xc1;
    xr[0] = x0_ok ? float4(*(const device packed_float4 *)x0) : float4(0.0f);
    xr[1] = x1_ok ? float4(*(const device packed_float4 *)x1) : float4(0.0f);
    if (w_ok) Q::load(wrow, 0, part, wv0, wv1);

    for (uint k = 0; k < p.n_in; k += PRE_K) {
        *(threadgroup float4 *)(smem.k.xs + xr0 * PRE_KS + xc0) = xr[0];
        *(threadgroup float4 *)(smem.k.xs + xr1 * PRE_KS + xc1) = xr[1];
        put_w(smem.k.ws + wo, part, wv0, wv1);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint kn = k + PRE_K;
        if (kn < p.n_in) {
            xr[0] = x0_ok ? float4(*(const device packed_float4 *)(x0 + kn)) : float4(0.0f);
            xr[1] = x1_ok ? float4(*(const device packed_float4 *)(x1 + kn)) : float4(0.0f);
            if (w_ok) Q::load(wrow, kn, part, wv0, wv1);
        }
        for (uint kk = 0; kk < PRE_K; kk += 8) {
            simdgroup_float8x8 xa[2], wb[4];
            for (uint a = 0; a < 2; a++) simdgroup_load(xa[a], smem.k.xs + (sr + 8 * a) * PRE_KS + kk, PRE_KS);
            for (uint c = 0; c < 4; c++) simdgroup_load(wb[c], smem.k.ws + kk * PRE_OS + so + 8 * c, PRE_OS);
            for (uint a = 0; a < 2; a++)
                for (uint c = 0; c < 4; c++) simdgroup_multiply_accumulate(acc[a][c], xa[a], wb[c], acc[a][c]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Stage the 64x64 output tile and write valid rows/columns, with bias and gelu.
    for (uint a = 0; a < 2; a++)
        for (uint c = 0; c < 4; c++)
            simdgroup_store(acc[a][c], smem.out + (sr + 8 * a) * PRE_O + so + 8 * c, PRE_O);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint e = tid; e < PRE_R * PRE_O; e += PRE_THREADS) {
        const uint r = e / PRE_O, c = e % PRE_O;
        if (r0 + r < p.n_rows && o0 + c < p.n_out) {
            float v = smem.out[e];
            if (FC_BIAS) v += bias[o0 + c];
            if (FC_GELU) v = gelu(v);
            y[ulong(r0 + r) * p.n_out + o0 + c] = v;
        }
    }
}

template [[host_name("mm_enc_f16")]] kernel void mm_enc<PreF16>(
    const device uchar *, const device float *, device float *, constant MmParams &, const device float *, uint2, uint, uint);
template [[host_name("mm_enc_f32")]] kernel void mm_enc<PreF32>(
    const device uchar *, const device float *, device float *, constant MmParams &, const device float *, uint2, uint, uint);
