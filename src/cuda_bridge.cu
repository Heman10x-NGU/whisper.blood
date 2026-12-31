// Linux CUDA implementation of the wb_* ABI. The Blood CLI is single-threaded.
// Dispatch immediately in order on the default stream; events delimit each batch.
#include <algorithm>
#include <cstdarg>
#include <cstdio>
#include <cstring>
#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <fcntl.h>
#include <memory>
#include <new>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
extern "C" {
#include "metal_bridge.h"
}
using U = uint32_t;
using H = uint64_t;
namespace {
char err[512];
int fail(const char *fmt, ...) {
  va_list ap;
  va_start(ap, fmt);
  vsnprintf(err, sizeof err, fmt, ap);
  va_end(ap);
  return -1;
}
#define CU(x)                                                                                                \
  do {                                                                                                       \
    auto rc = (x);                                                                                           \
    if (rc != cudaSuccess)                                                                                   \
      return fail("%s: %s", #x, cudaGetErrorString(rc));                                                     \
  } while (0)
#define BL(x)                                                                                                \
  do {                                                                                                       \
    auto rc = (x);                                                                                           \
    if (rc != CUBLAS_STATUS_SUCCESS)                                                                         \
      return fail("%s: cuBLAS %d", #x, int(rc));                                                             \
  } while (0)
struct Handle {
  virtual ~Handle() = default;
};
struct Buffer : Handle {
  void *p = nullptr;
  H size = 0;
  ~Buffer() {
    if (p)
      cudaFree(p);
  }
  bool has(H off, H len) { return off <= size && len <= size - off; }
  char *ptr(H off) { return (char *)p + off; }
};
struct Pipe : Handle {
  char name[48]{};
  bool bias = false, gelu = false;
};
struct Args {
  void *ptr[8];
  U p[8];
  template <class T> __host__ __device__ T *get(int i) const { return (T *)ptr[i]; }
  __host__ __device__ float *f(int i) const { return get<float>(i); }
  __host__ __device__ U *u(int i) const { return get<U>(i); }
};
// GPU data stays on device. Copies across the host boundary are synchronous.
struct Batch {
  Pipe *pipe = nullptr;
  Args arg{};
  cudaEvent_t start = nullptr, end = nullptr;
  ~Batch() {
    if (start)
      cudaEventDestroy(start);
    if (end)
      cudaEventDestroy(end);
  }
};
cublasHandle_t blas;
cudaEvent_t origin;
H total;
__global__ void lanes(Args a) {
  int i = 2 * threadIdx.x;
  a.f(0)[i] = a.f(1)[i];
  a.f(0)[i + 1] = a.f(1)[i + 1];
}
// One block per 10 ms frame. Frame energy must be exact: it determines the CPU's lane cuts.
__global__ void pcm(Args a) {
  U r = blockIdx.x, t = a.p[0] + r, i = threadIdx.x;
  auto samples = a.get<short>(0);
  for (U c = i; c < a.p[3]; c += blockDim.x) {
    long s = long(t) * 160 + c - 200;
    if (s < 0)
      s = -s;
    a.f(1)[r * a.p[3] + c] = c < 400 && s < a.p[2] ? samples[s] / 32768.f : 0.f;
  }
  if (i == 0) {
    H energy = 0;
    for (H j = H(t) * 160; j < H(t) * 160 + 160 && j < a.p[2]; j++) {
      long v = samples[j];
      energy += v * v;
    }
    a.get<H>(2)[t] = energy;
  }
}
__global__ void mel(Args a) {
  U i = threadIdx.x, t = blockIdx.x + a.p[0];
  __shared__ float pow[201], logs[80];
  auto x = a.f(0) + 402 * blockIdx.x;
  if (i < 201)
    pow[i] = x[i] * x[i] + x[201 + i] * x[201 + i];
  __syncthreads();
  if (i < 80) {
    float v = 0;
    for (int k = 0; k < 201; k++)
      v += a.f(1)[i * 201 + k] * pow[k];
    logs[i] = a.f(2)[t * 80 + i] = log10f(fmaxf(v, 1e-10f));
  }
  __syncthreads();
  if (!i) {
    float z = logs[0];
    for (int j = 1; j < 80; j++)
      z = fmaxf(z, logs[j]);
    a.f(3)[t] = z;
  }
}
// Pack three adjacent frames into each row for the two convolutions.
template <bool first> __global__ void unfold(Args a) {
  U r = blockIdx.x, d = a.p[2];
  U stride = first ? a.p[3] : 3 * d;
  for (U i = threadIdx.x; i < stride; i += blockDim.x) {
    int t = int(r * (first ? 1 : a.p[3]) + i % 3) - 1;
    float v = 0;
    if (i < 3 * d && t >= 0 && t < int(a.p[first ? 1 : 0])) {
      v = a.f(0)[(t + (first ? a.p[0] : 0)) * d + i / 3];
      if (first)
        v = 1.f + .25f * fmaxf(v, __uint_as_float(a.p[4]));
    }
    a.f(1)[r * stride + i] = v;
  }
}
// Metal multiplies half weights by float inputs. Split X into high and residual halves
// so the two tensor-core products recover most input precision with FP32 accumulation.
__global__ void to_half(const float *x, half *y, U n) {
  U i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) {
    y[i] = __float2half(x[i]);
    y[i + n] = __float2half(x[i] - __half2float(y[i]));
  }
}
__global__ void post(float *y, const float *b, U d, U n, bool gelu) {
  U i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n)
    return;
  float v = y[i] + (b ? b[i % d] : 0.f);
  y[i] = gelu ? 0.5f * v * erfcf(-0.70710678f * v) : v;
}
// Scratch is shared by operations on the ordered stream. Resize only on a new high water mark.
void *workspace;
size_t reserved;
int reserve(size_t n) {
  if (n > reserved) {
    if (n > 512ull * 1024 * 1024)
      return fail("workspace limit");
    if (workspace)
      CU(cudaFree(workspace));
    reserved = 0;
    workspace = nullptr;
    CU(cudaMalloc(&workspace, n));
    reserved = n;
  }
  return 0;
}
constexpr float one = 1, zero = 0;
int matmul(Args a, Pipe &op, bool fp32) {
  U k = a.p[0], m = a.p[1], n = a.p[2], pitch = a.p[3];
  if (fp32) {
    BL(cublasSgemm(blas, CUBLAS_OP_T, CUBLAS_OP_N, m, n, k, &one, a.f(0), pitch / 4, a.f(1), k, &zero, a.f(2),
                   m));
  } else {
    if (reserve(size_t(k) * n * 2 * sizeof(half)))
      return -1;
    to_half<<<(k * n + 255) / 256, 256>>>(a.f(1), (half *)workspace, k * n);
    CU(cudaGetLastError());
    BL(cublasGemmEx(blas, CUBLAS_OP_T, CUBLAS_OP_N, m, n, k, &one, a.ptr[0], CUDA_R_16F, pitch / 2, workspace,
                    CUDA_R_16F, k, &zero, a.ptr[2], CUDA_R_32F, m, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
    BL(cublasGemmEx(blas, CUBLAS_OP_T, CUBLAS_OP_N, m, n, k, &one, a.ptr[0], CUDA_R_16F, pitch / 2,
                    (half *)workspace + k * n, CUDA_R_16F, k, &one, a.ptr[2], CUDA_R_32F, m,
                    CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
  }
  if (op.bias || op.gelu)
    post<<<(m * n + 255) / 256, 256>>>(a.f(2), op.bias ? a.f(4) : nullptr, m, m * n, op.gelu);
  CU(cudaGetLastError());
  return 0;
}

// 256-thread block reductions. The second barrier permits immediate reuse of shared storage.
template <bool maximum = false> __device__ float reduce(float v) {
  __shared__ float partial[8];
  U t = threadIdx.x;
  for (int i = 16; i; i /= 2) {
    float u = __shfl_xor_sync(~0u, v, i);
    v = maximum ? fmaxf(u, v) : u + v;
  }
  if (!(t % 32))
    partial[t / 32] = v;
  __syncthreads();
  v = partial[t % 8];
  for (int i = 4; i; i /= 2) {
    float u = __shfl_xor_sync(~0u, v, i);
    v = maximum ? fmaxf(u, v) : u + v;
  }
  __syncthreads();
  return v;
}
__global__ void norm(Args a) {
  U r = blockIdx.x, d = a.p[1], t = threadIdx.x;
  float v[4], s = 0;
  for (U i = 0; i < 4; i++) {
    U c = t + i * 256;
    v[i] = c < d ? a.f(0)[r * d + c] + a.f(1)[(r % a.p[2]) * d + c] : 0;
    s += v[i];
  }
  float mean = reduce(s) / d;
  float var = 0;
  for (U i = 0; i < 4; i++)
    if (t + i * 256 < d) {
      float delta = v[i] - mean;
      var += delta * delta;
    }
  float inv = rsqrtf(reduce(var) / d + __uint_as_float(a.p[3]));
  for (U i = 0; i < 4; i++) {
    U c = t + i * 256;
    if (c < d) {
      a.f(4)[r * d + c] = v[i];
      a.f(5)[r * d + c] = (v[i] - mean) * inv * a.f(2)[c] + a.f(3)[c];
    }
  }
}
__global__ void softmax(float *data, U n) {
  auto x = data + blockIdx.x * n;
  float m = -1e30f;
  U t = threadIdx.x;
  for (U i = t; i < n; i += 256)
    m = fmaxf(m, x[i]);
  m = reduce<true>(m);
  float s = 0;
  for (U i = t; i < n; i += 256) {
    float y = expf(x[i] - m);
    x[i] = y;
    s += y;
  }
  s = 1.f / reduce(s);
  for (U i = t; i < n; i += 256)
    x[i] *= s;
}
// Each strided batch is a head. The original token-major layout has a 64-float head stride.
int enc_attn(Args a) {
  U n = a.p[0], h = a.p[1], d = h * 64;
  constexpr float scale = 0.125f;
  if (reserve(size_t(n) * n * h * sizeof(float)))
    return -1;
  auto scores = (float *)workspace;
  for (U w = 0; w < a.p[2]; w++) {
    size_t off = size_t(w) * n * d;
    BL(cublasSgemmStridedBatched(blas, CUBLAS_OP_T, CUBLAS_OP_N, n, n, 64, &scale, a.f(1) + off, d, 64,
                                 a.f(0) + off, d, 64, &zero, scores, n, n * n, h));
    softmax<<<h * n, 256>>>(scores, n);
    CU(cudaGetLastError());
    BL(cublasSgemmStridedBatched(blas, CUBLAS_OP_N, CUBLAS_OP_N, 64, n, n, &one, a.f(2) + off, d, 64, scores,
                                 n, n * n, &zero, a.f(3) + off, d, 64, h));
  }
  return 0;
}
__global__ void kv(Args a) {
  U r = blockIdx.x, s = r / a.p[1], t = a.u(3)[s] + r % a.p[1], d = a.p[2] * 64;
  if (t >= a.p[3]) {
    asm("trap;");
    return;
  }
  H base = H(a.u(2)[s]) * a.p[4] + t * 64;
  for (U c = threadIdx.x; c < d; c += 256)
    a.get<half>(1)[base + (c / 64) * a.p[3] * 64 + c % 64] = __float2half(a.f(0)[r * d + c]);
}
__global__ void embed(Args a, bool chained) {
  U d = a.p[0], r = blockIdx.x, token = a.u(0)[chained ? a.u(7)[r] : r], pos = a.u(1)[r];
  if (token >= 51864 || pos >= 448) {
    asm("trap;");
    return;
  }
  for (U c = threadIdx.x; c < d; c += 256) {
    a.f(4)[r * d + c] = __half2float(a.get<half>(2)[token * d + c]);
    a.f(5)[r * d + c] = a.f(3)[pos * d + c];
  }
}
// One block per active query and head. Eight warps compute different key positions.
__global__ void dec_attn(Args a) {
  extern __shared__ float z[];
  U r = blockIdx.y, h = blockIdx.x, n = a.u(6)[r], t = threadIdx.x, l = t % 32, w = t / 32;
  if (!n || n > a.p[1]) {
    asm("trap;");
    return;
  }
  H base = H(a.u(5)[r]) * a.p[2] + h * a.p[1] * 64, off = (r * a.p[0] + h) * 64;
  auto k = a.get<half>(1) + base, v = a.get<half>(2) + base;
  auto q = a.f(0) + off;
  float x = q[l] * .125f, y = q[l + 32] * .125f, m = -1e30f;
  for (U j = w; j < n; j += 8) {
    float p = x * __half2float(k[j * 64 + l]) + y * __half2float(k[j * 64 + l + 32]);
    for (int i = 16; i; i /= 2)
      p += __shfl_xor_sync(~0u, p, i);
    if (!l)
      z[j] = p;
    m = fmaxf(m, p);
  }
  m = reduce<true>(m);
  float s = 0;
  for (U j = t; j < n; j += 256) {
    float p = expf(z[j] - m);
    s += p;
    z[j] = p;
  }
  s = 1.f / reduce(s);
  __shared__ float partial[8][64];
  float u = 0, b = 0;
  for (U j = w; j < n; j += 8) {
    u += z[j] * __half2float(v[j * 64 + l]);
    b += z[j] * __half2float(v[j * 64 + l + 32]);
  }
  partial[w][l] = u;
  partial[w][l + 32] = b;
  __syncthreads();
  if (t < 64) {
    float value = 0;
    for (int j = 0; j < 8; j++)
      value += partial[j][t];
    a.f(3)[off + t] = s * value;
  }
}

struct Pick {
  U token;
  float logprob, no_speech, pad;
};
constexpr float neg = -1e30f;
// All IDs are < 2^24; negating the ID lets the reduction break ties in favor of the lowest.
__device__ U best(float &v, U id) {
  float m = reduce<true>(v);
  float x = reduce<true>(v == m && id != ~0u ? -float(id) : neg);
  v = m;
  return x == neg ? ~0u : U(-x);
}
template <bool text> __global__ void pick(Args a) {
  U r = blockIdx.x, n = a.p[0], t = threadIdx.x;
  auto x = a.f(0) + r * n;
  auto mask = a.u(text ? 1 : 2);
  uint4 range = text ? make_uint4(0, 50257, 0, 0) : a.get<uint4>(1)[r];
  float mt = neg, ms = neg, ma = neg;
  U it = ~0u, is = ~0u;
  for (U i = t; i < (text ? 50257 : n); i += 256) {
    float v = x[i];
    ma = fmaxf(ma, v);
    if (mask[i / 32] & (1u << (i % 32)))
      continue;
    if (text && a.p[2] && (i == 220 || i == 50256))
      continue;
    if (i >= range.x && i < range.y && v > mt) {
      mt = v;
      it = i;
    }
    if (i >= range.z && i < range.w && v > ms) {
      ms = v;
      is = i;
    }
  }
  it = best(mt, it);
  if (!text) {
    is = best(ms, is);
    ma = reduce<true>(ma);
  }
  float m = fmaxf(mt, ms), all = 0, ts = 0, tt = 0;
  for (U i = t; i < (text ? 50257 : n); i += 256) {
    float v = x[i];
    if (!text && a.p[2])
      all += expf(v - ma);
    if (mask[i / 32] & (1u << (i % 32)))
      continue;
    bool timestamp = i >= range.z && i < range.w;
    if (timestamp)
      ts += expf(v - ms);
    if (timestamp || (i >= range.x && i < range.y))
      tt += expf(v - m);
  }
  tt = reduce(tt);
  if (!text) {
    ts = reduce(ts);
    all = reduce(all);
  }
  if (!t) {
    Pick out{};
    U slot = r;
    if (text) {
      slot = a.u(5)[r];
      a.u(2)[slot] = it;
      out.token = it;
      out.logprob = -logf(tt);
    } else {
      float mass = is == ~0u ? neg : ms + logf(ts);
      bool choose = is != ~0u && mass > mt;
      out.token = choose ? is : it;
      out.logprob = choose ? ms - mass : mt - (m + logf(tt));
      out.no_speech = a.p[2] ? expf(x[a.p[3]] - ma) / all : 0;
    }
    a.get<Pick>(3)[slot] = out;
  }
}

int dispatch(Pipe &op, Args a) {
  auto name = op.name;
  if (!strcmp(name, "lane_map"))
    lanes<<<1, 32>>>(a);
  else if (!strcmp(name, "pcm_unfold"))
    pcm<<<a.p[1], 256>>>(a);
  else if (!strcmp(name, "mel_log"))
    mel<<<a.p[1], 256>>>(a);
  else if (!strcmp(name, "mel_window"))
    unfold<true><<<3000, 256>>>(a);
  else if (!strcmp(name, "unfold2"))
    unfold<false><<<a.p[1], 256>>>(a);
  else if (!strcmp(name, "mm_enc_f32"))
    return matmul(a, op, true);
  else if (!strcmp(name, "mm_enc_f16") || !strncmp(name, "mm_dec_f16_r", 12))
    return matmul(a, op, false);
  else if (!strcmp(name, "add_ln"))
    norm<<<a.p[0], 256>>>(a);
  else if (!strcmp(name, "enc_attn"))
    return enc_attn(a);
  else if (!strcmp(name, "kv_store"))
    kv<<<a.p[0], 256>>>(a);
  else if (!strcmp(name, "embed_slot") || !strcmp(name, "embed_tok"))
    embed<<<a.p[1], 256>>>(a, !strcmp(name, "embed_slot"));
  else if (!strcmp(name, "dec_attn"))
    dec_attn<<<dim3(a.p[0], a.p[3]), 256, 4 * a.p[1]>>>(a);
  else if (!strcmp(name, "pick"))
    pick<false><<<a.p[1], 256>>>(a);
  else if (!strcmp(name, "pick_text"))
    pick<true><<<a.p[1], 256>>>(a);
  else
    return fail("no CUDA dispatch for %s", name);
  auto rc = cudaGetLastError();
  if (rc)
    return fail("kernel %s: %s", name, cudaGetErrorString(rc));
  return 0;
}
} // namespace
// The CLI owns these handles; CUDA context, BLAS and high-water scratch live until process exit.
H wb_last_error(uint8_t *dst, size_t n) {
  n = std::min(n, strlen(err));
  if (n)
    memcpy(dst, err, n);
  return n;
}
int wb_device_open(H *dev, H *q) {
  CU(cudaSetDevice(0));
  size_t freeBytes;
  CU(cudaMemGetInfo(&freeBytes, &total));
  CU(cudaEventCreate(&origin));
  CU(cudaEventRecord(origin));
  if (!blas)
    BL(cublasCreate(&blas));
  *dev = *q = 1;
  return 0;
}
H wb_device_info(H, U what) {
  size_t freeBytes = 0, t = 0;
  if (what == 2)
    cudaMemGetInfo(&freeBytes, &t);
  return what < 2 ? total : what == 2 ? t - freeBytes : what == 5 ? getpagesize() : 0;
}
int wb_buffer_new(H, H len, H *out) {
  if (!len || len > total)
    return fail("invalid buffer size");
  auto b = new (std::nothrow) Buffer;
  if (!b)
    return fail("host allocation");
  auto rc = cudaMalloc(&b->p, len);
  if (rc) {
    delete b;
    return fail("cudaMalloc: %s", cudaGetErrorString(rc));
  } // Metal allocates zero-filled buffers. Encoder.zero and weight padding rely on it.
  rc = cudaMemset(b->p, 0, len);
  if (rc) {
    delete b;
    return fail("cudaMemset: %s", cudaGetErrorString(rc));
  }
  b->size = len;
  *out = (H)b;
  return 0;
}
int wb_buffer_read(H h, H off, uint8_t *d, size_t n) {
  auto b = (Buffer *)h;
  if (!b || !b->has(off, n))
    return fail("read out of range");
  if (n)
    CU(cudaMemcpy(d, b->ptr(off), n, cudaMemcpyDeviceToHost));
  return 0;
}
int wb_buffer_write(H h, H off, const uint8_t *s, size_t n) {
  auto b = (Buffer *)h;
  if (!b || !b->has(off, n))
    return fail("write out of range");
  if (n)
    CU(cudaMemcpy(b->ptr(off), s, n, cudaMemcpyHostToDevice));
  return 0;
}
int wb_buffer_copy(H s, H i, H d, H j, H n) {
  auto a = (Buffer *)s, b = (Buffer *)d;
  if (!a || !a->has(i, n))
    return fail("buffer copy: source range out of bounds");
  if (!b || !b->has(j, n))
    return fail("buffer copy: target range out of bounds");
  if (n)
    CU(cudaMemcpy(b->ptr(j), a->ptr(i), n, cudaMemcpyDeviceToDevice));
  return 0;
}
int wb_map_file(H dev, const uint8_t *src, size_t n, H *out, H *size) {
  char path[4096];
  if (!n || n >= sizeof path || memchr(src, 0, n))
    return fail("bad path");
  memcpy(path, src, n);
  path[n] = 0;
  int fd = open(path, O_RDONLY | O_CLOEXEC | O_NONBLOCK);
  if (fd < 0)
    return fail("cannot open input");
  struct stat st{};
  if (fstat(fd, &st) || !S_ISREG(st.st_mode) || st.st_size <= 0 || H(st.st_size) > total) {
    close(fd);
    return fail("invalid input file");
  }
  auto ptr = mmap(nullptr, st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
  close(fd);
  if (ptr == MAP_FAILED)
    return fail("mmap failed");
  *size = st.st_size;
  // One extra zero byte lets a valid zero-sample data chunk bind at end of file.
  int rc = wb_buffer_new(dev, *size + 1, out);
  if (!rc) {
    rc = wb_buffer_write(*out, 0, (uint8_t *)ptr, *size);
    if (rc)
      wb_release(*out);
  }
  munmap(ptr, *size);
  return rc;
}
int wb_library_new(H, H *lib) {
  *lib = 1;
  return 0;
}
int wb_pipeline_new(H, H, const uint8_t *name, size_t len, const U *c, size_t n, H *out) {
  if (len >= 48 || n < 2)
    return fail("bad pipeline");
  auto p = new (std::nothrow) Pipe;
  if (!p)
    return fail("host allocation");
  memcpy(p->name, name, len);
  p->bias = c[0];
  p->gelu = c[1];
  *out = (H)p;
  return 0;
}
H wb_pipeline_info(H, U what) { return what == 0 ? 1024 : what == 1 ? 32 : 0; }
int wb_residency_new(H, H, const H *, size_t, H *out) {
  *out = 0;
  return 0;
}
int wb_cb_begin(H, H *cb, H *enc) {
  std::unique_ptr<Batch> b(new (std::nothrow) Batch);
  if (!b)
    return fail("host allocation");
  CU(cudaEventCreate(&b->start));
  CU(cudaEventCreate(&b->end));
  CU(cudaEventRecord(b->start));
  *cb = *enc = (H)b.release();
  return 0;
}
int wb_enc_pipeline(H e, H p) {
  auto b = (Batch *)e;
  b->arg = {};
  b->pipe = (Pipe *)p;
  return 0;
}
int wb_enc_buffer(H e, U i, H h, H off) {
  auto b = (Buffer *)h;
  if (i >= 8 || !b || off >= b->size)
    return fail("invalid binding");
  ((Batch *)e)->arg.ptr[i] = b->ptr(off);
  return 0;
}
// The Blood encoders bind a single parameter record per dispatch.
int wb_enc_u32s(H e, U i, const U *p, size_t n) {
  if (i >= 8 || n > 8)
    return fail("invalid parameters");
  memcpy(((Batch *)e)->arg.p, p, n * 4);
  return 0;
}
int wb_enc_threadgroup_mem(H, U, H) { return 0; } // kernels specify their own shared memory
int wb_enc_dispatch(H e, U, U, U, U, U, U) {
  auto b = (Batch *)e;
  if (!b->pipe)
    return fail("no pipeline");
  return dispatch(*b->pipe, b->arg);
}
int wb_enc_barrier(H) { return 0; } // default stream is ordered
int wb_cb_commit(H cb, H) {
  CU(cudaEventRecord(((Batch *)cb)->end));
  return 0;
}
int wb_cb_wait(H cb, H *start, H *end) {
  std::unique_ptr<Batch> b((Batch *)cb);
  CU(cudaEventSynchronize(b->end));
  float a, span;
  CU(cudaEventElapsedTime(&a, origin, b->start));
  CU(cudaEventElapsedTime(&span, b->start, b->end));
  *start = H(a * 1e6);
  *end = *start + H(span * 1e6);
  return 0;
}
void wb_release(H h) {
  if (h <= 1)
    return;
  delete (Handle *)h;
}
