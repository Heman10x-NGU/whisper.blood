// Encoder matmul: Y [n_rows, n_out] = X [n_rows, n_in] * W^T (+ bias, then gelu), any n_rows.
// Copied from llama.blood matmul_pre.metal: 64x64 output tiles, PRE_K = 32, 128 threads in 4
// simdgroups, padded threadgroup strides. The weight decoders are FP16 and FP32 (PLAN.md A).
// FC_BIAS and FC_GELU fuse the bias and the exact gelu into the store.

constant uint PRE_R = 64;       // rows of X per threadgroup
constant uint PRE_O = 64;       // output columns per threadgroup, matches enc_matmul.blood
constant uint PRE_K = 32;       // inputs per step
constant uint PRE_KS = 36;      // padded stride for xs (PRE_K + 4) to avoid bank conflicts
constant uint PRE_OS = 68;      // padded stride for ws (PRE_O + 4) to avoid bank conflicts
constant uint PRE_THREADS = 128;

// Weight tiles keep the file's precision: half weights stay half, and X stays float, so the
// products are the same as with float tiles. Loads 4 weights at column k of a row.
struct PreF16 {
  typedef half T;
  typedef simdgroup_half8x8 M;
  static half4 load(const device uchar *row, uint k) { return half4(*(const device packed_half4 *)(row + 2 * k)); }
};

struct PreF32 {
  typedef float T;
  typedef simdgroup_float8x8 M;
  static float4 load(const device uchar *row, uint k) { return float4(*(const device packed_float4 *)(row + 4 * k)); }
};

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
    typedef typename Q::T WT;
    typedef vec<WT, 4> W4;
    // Output staging reuses the tile memory after the K loop.
    threadgroup union {
        struct {
            float xs[PRE_R * PRE_KS];
            WT ws[PRE_K * PRE_OS];
        } k;
        float out[PRE_R * PRE_O];
    } smem;

    const uint o0 = tg.x * PRE_O, r0 = tg.y * PRE_R;
    // 4 simdgroups cover 2x2 blocks of 32x32 each = 64x64 total.
    const uint sr = 32 * (sg / 2), so = 32 * (sg & 1);
    simdgroup_float8x8 acc[4][4];
    UR for (uint a = 0; a < 4; a++)
        UR for (uint c = 0; c < 4; c++) acc[a][c] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint k = 0; k < p.n_in; k += PRE_K) {
        // 512 loads of 4 values for X and for W across 128 threads = 4 of each per thread.
        UR for (uint i = 0; i < 4; i++) {
            const uint e = tid + i * PRE_THREADS, r = e / (PRE_K / 4), c = (e % (PRE_K / 4)) * 4;
            const bool x_ok = r0 + r < p.n_rows, w_ok = o0 + r < p.n_out;
            const float4 xv = x_ok ? float4(*(const device packed_float4 *)(x + ulong(r0 + r) * p.n_in + k + c)) : float4(0);
            const W4 wv = w_ok ? Q::load(w + ulong(o0 + r) * p.row_bytes, k + c) : W4(0);
            *(threadgroup float4 *)(smem.k.xs + r * PRE_KS + c) = xv;
            smem.k.ws[(c + 0) * PRE_OS + r] = wv.x;
            smem.k.ws[(c + 1) * PRE_OS + r] = wv.y;
            smem.k.ws[(c + 2) * PRE_OS + r] = wv.z;
            smem.k.ws[(c + 3) * PRE_OS + r] = wv.w;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        UR for (uint kk = 0; kk < PRE_K; kk += 8) {
            simdgroup_float8x8 xa[4];
            typename Q::M wb[4];
            UR for (uint a = 0; a < 4; a++) simdgroup_load(xa[a], smem.k.xs + (sr + 8 * a) * PRE_KS + kk, PRE_KS);
            UR for (uint c = 0; c < 4; c++) simdgroup_load(wb[c], smem.k.ws + kk * PRE_OS + so + 8 * c, PRE_OS);
            UR for (uint a = 0; a < 4; a++)
                UR for (uint c = 0; c < 4; c++) simdgroup_multiply_accumulate(acc[a][c], xa[a], wb[c], acc[a][c]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Stage the 64x64 output tile and write valid rows/columns, with bias and gelu.
    UR for (uint a = 0; a < 4; a++)
        UR for (uint c = 0; c < 4; c++)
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
