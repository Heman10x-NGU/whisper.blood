// Audio kernels (PLAN.md 6.1). Frame t of the file covers samples 160t - 200 to 160t + 199. A
// negative index -i reads sample i (reflection); an index past the end reads 0.
// MelParams: first_frame is the file frame of row 0, n_frames the rows in this group, n_samples
// the samples in the file, and stride the row width of x (416).

// x [n_frames, 416]: 400 samples / 32768 and 16 zeros per row. energy[t]: the exact sum of
// squares of samples 160t to 160t + 159 (missing samples count 0). Threads (64, 4), groups
// (ceil(stride / 64), ceil(n_frames / 4)).
kernel void pcm_unfold(device const short *pcm [[buffer(0)]], device float *x [[buffer(1)]],
                       device ulong *energy [[buffer(2)]], constant MelParams &p [[buffer(3)]],
                       uint2 gid [[thread_position_in_grid]]) {
  const uint c = gid.x, f = gid.y;
  if (c >= p.stride || f >= p.n_frames) return;
  const uint t = p.first_frame + f;
  float v = 0.0f;
  if (c < 400) {
    const long i = long(160) * long(t) - 200 + long(c);
    const ulong s = ulong(i < 0 ? -i : i);
    if (s < p.n_samples) v = float(pcm[s]) / 32768.0f;
  }
  x[ulong(f) * p.stride + c] = v;
  if (c == 0) {
    ulong e = 0;
    for (uint k = 0; k < 160; k++) {
      const ulong s = ulong(t) * 160 + k;
      if (s < p.n_samples) {
        const long a = pcm[s];
        e += ulong(a * a);
      }
    }
    energy[t] = e;
  }
}

// One threadgroup of 128 threads per frame. spec [n_frames, 402]: 201 real parts, then 201
// imaginary parts. logmel[(first_frame + f) * 80 + m] = log10(max(filters[m] . power, 1e-10)),
// fmax[first_frame + f] = the largest of the 80.
kernel void mel_log(device const float *spec [[buffer(0)]], device const float *filters [[buffer(1)]],
                    device float *logmel [[buffer(2)]], device float *fmax [[buffer(3)]],
                    constant MelParams &p [[buffer(4)]], uint f [[threadgroup_position_in_grid]],
                    uint tid [[thread_index_in_threadgroup]]) {
  threadgroup float power[201];
  threadgroup float logs[80];
  if (f >= p.n_frames) return;
  device const float *row = spec + ulong(f) * 402;
  for (uint k = tid; k < 201; k += 128) {
    const float re = row[k], im = row[201 + k];
    power[k] = re * re + im * im;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const ulong t = ulong(p.first_frame) + f;
  if (tid < 80) {
    float s = 0.0f;
    for (uint k = 0; k < 201; k++) s += filters[tid * 201 + k] * power[k];
    const float l = precise::log10(max(s, 1e-10f));
    logmel[t * 80 + tid] = l;
    logs[tid] = l;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0) {
    float m = logs[0];
    for (uint i = 1; i < 80; i++) m = max(m, logs[i]);
    fmax[t] = m;
  }
}

// x1 [3000, stride] for conv1: column 3c + j holds the normalized mel (max(v, floor_log) + 4) / 4
// of channel c at window frame t + j - 1. Frames outside 0 to n_frames - 1 and columns past
// 3 * n_mels hold 0. logmel is [file frame, n_mels]. Threads (64, 4), groups (4, 750).
kernel void mel_window(device const float *logmel [[buffer(0)]], device float *x1 [[buffer(1)]],
                       constant WindowParams &p [[buffer(2)]], uint2 gid [[thread_position_in_grid]]) {
  const uint col = gid.x, t = gid.y;
  if (col >= p.stride || t >= 3000) return;
  float v = 0.0f;
  if (col < 3 * p.n_mels) {
    const uint c = col / 3, j = col % 3;
    const int s = int(t) + int(j) - 1;
    if (s >= 0 && s < int(p.n_frames)) {
      const float m = logmel[(ulong(p.first_frame) + ulong(s)) * p.n_mels + c];
      v = (max(m, p.floor_log) + 4.0f) / 4.0f;
    }
  }
  x1[ulong(t) * p.stride + col] = v;
}

// x2 [n_rows_out, 3 * n_ch] for a 3-tap convolution with step `step`: column 3c + j holds
// h[step * t + j - 1][c], or 0 outside the input. Threads (64, 4), groups
// (ceil(3 * n_ch / 64), ceil(n_rows_out / 4)).
kernel void unfold2(device const float *h [[buffer(0)]], device float *x2 [[buffer(1)]],
                    constant UnfoldParams &p [[buffer(2)]], uint2 gid [[thread_position_in_grid]]) {
  const uint col = gid.x, t = gid.y, w = 3 * p.n_ch;
  if (col >= w || t >= p.n_rows_out) return;
  const int s = int(p.step * t + col % 3) - 1;
  const float v = (s >= 0 && s < int(p.n_rows_in)) ? h[ulong(s) * p.n_ch + col / 3] : 0.0f;
  x2[ulong(t) * w + col] = v;
}
