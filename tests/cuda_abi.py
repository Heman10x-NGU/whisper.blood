"""Exercise the reviewed CUDA ABI directly (run against your own trusted build)."""
import ctypes as c
import sys

lib = c.CDLL(sys.argv[1])
H = c.c_uint64
ref = c.byref

def message():
    text = c.create_string_buffer(512)
    lib.wb_last_error(text, c.c_size_t(len(text)))
    return text.value.decode()


def ok(code):
    if code:
        raise RuntimeError(message())


dev, queue, library, pipe, batch, enc, start, end = (H() for _ in range(8))
ok(lib.wb_device_open(ref(dev), ref(queue)))
ok(lib.wb_library_new(dev, ref(library)))
constants = (c.c_uint32 * 4)(0, 0, 1, 2)
ok(lib.wb_pipeline_new(dev, library, b'enc_attn', c.c_size_t(8), constants, c.c_size_t(4), ref(pipe)))
size = 16 * 64 * 4
q, k, v, out = buffers = [H() for _ in range(4)]
for buf in buffers:
    ok(lib.wb_buffer_new(dev, H(size), ref(buf)))
errors = []
for i, j, word in [(size, 0, 'source'), (0, size, 'target')]:
    if lib.wb_buffer_copy(q, H(i), k, H(j), H(4)) == 0 or word not in message():
        errors.append(word)
print('copy label failures:', errors, flush=True)
# Q = K = 0: attention must average V (row indices 0..15) to 7.5, even before the first matmul.
values = (c.c_float * 1024)(*(i // 64 for i in range(1024)))
ok(lib.wb_buffer_write(v, H(0), values, c.c_size_t(size)))
ok(lib.wb_cb_begin(queue, ref(batch), ref(enc)))
ok(lib.wb_enc_pipeline(enc, pipe))
for i, buf in enumerate(buffers):
    ok(lib.wb_enc_buffer(enc, i, buf, H(0)))
params = (c.c_uint32 * 4)(16, 1, 1, 0)
ok(lib.wb_enc_u32s(enc, 4, params, c.c_size_t(4)))
ok(lib.wb_enc_dispatch(enc, 1, 1, 1, 256, 1, 1))
ok(lib.wb_cb_commit(batch, enc))
ok(lib.wb_cb_wait(batch, ref(start), ref(end)))
ok(lib.wb_buffer_read(out, H(0), values, c.c_size_t(size)))
assert all(abs(y - 7.5) < 1e-5 for y in values)
assert end.value >= start.value and not errors
lib.wb_release.restype = None
for obj in [*buffers, pipe, library, queue, dev]:
    lib.wb_release(obj)
print('PASS: standalone attention, copy bounds, release')
