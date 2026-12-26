"""M0 kernel checks: kernel_cases.py [--only SUBSTRING]

For each case, writes inputs and DIR/params.bin to tests/fixtures/kernels/<case>/, runs
`./gate0_run kernel NAME DIR`, and compares DIR/out.bin with NumPy in FP64 (PLAN.md M0).
params.bin is little-endian u32 words; gate0/kernel_run.blood reads them:

  mm_enc_f16, mm_enc_f32, mm_dec_f16_r8, mm_dec_f16_r1:
      n_in, n_out, n_rows, row_bytes, bias, gelu
      w.bin (n_out rows, row_bytes apart), x.bin f32 [n_rows, n_in], b.bin f32 [n_out]
      -> out.bin f32 [n_rows, n_out]
  enc_attn:  n_tok, n_heads, n_win
      q.bin, k.bin, v.bin f32 [n_win, n_tok, 64 * n_heads] -> out.bin, same shape
  dec_attn:  n_heads, cap, n_layers, layer, n_slots, n_rows, threads
      q.bin f32 [n_rows, 64 * n_heads], k.bin and v.bin half [n_slots][n_layers][n_heads][cap][64],
      slot.bin u32 [n_rows], len.bin u32 [n_rows] -> out.bin f32 [n_rows, 64 * n_heads]
      The kernel binds layer `layer` at byte offset 2 * layer * n_heads * cap * 64.

Limit: every output value is finite and max_abs_err <= 1e-3. Output buffers start as NaN, and
cache entries a kernel must not read hold 100.0. Exit status 1 if any case fails.
"""
import os
import shutil
import subprocess
import sys
import zlib

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
FIX = os.path.join(HERE, "fixtures", "kernels")
RUN = os.path.join(ROOT, "gate0_run")
TOL = 1e-3
JUNK = 100.0

results = []
ONLY = sys.argv[sys.argv.index("--only") + 1] if "--only" in sys.argv else ""


def rng_for(name):
    return np.random.default_rng(zlib.crc32(name.encode()))


def put(d, name, arr):
    np.ascontiguousarray(arr).tofile(os.path.join(d, name))


def gelu(x):
    import torch
    return torch.nn.functional.gelu(torch.from_numpy(np.asarray(x, np.float64))).numpy()


def run(name, case, words, files, ref):
    if ONLY not in case:
        return
    d = os.path.join(FIX, case)
    shutil.rmtree(d, ignore_errors=True)
    os.makedirs(d)
    np.array(words, "<u4").tofile(os.path.join(d, "params.bin"))
    for k, v in files.items():
        put(d, k, v)
    r = subprocess.run([RUN, "kernel", name, d], capture_output=True, text=True)
    if r.returncode != 0:
        results.append((case, False, f"exit {r.returncode}: {(r.stdout + r.stderr).strip()[-400:]}"))
        print(f"FAIL {case}: {results[-1][2]}", flush=True)
        return
    out = np.fromfile(os.path.join(d, "out.bin"), "<f4")
    ref = np.asarray(ref, np.float64).ravel()
    if out.size != ref.size:
        ok, why = False, f"{out.size} values, expected {ref.size}"
    elif not np.isfinite(out).all():
        ok, why = False, f"{int((~np.isfinite(out)).sum())} non-finite values"
    else:
        err = float(np.abs(out - ref).max())
        ok, why = err <= TOL, f"max_abs_err {err:.3g}"
    results.append((case, ok, why))
    print(f"{'ok  ' if ok else 'FAIL'} {case}: {why}", flush=True)
    shutil.rmtree(d, ignore_errors=True)


def mm_case(name, n_in, n_out, n_rows, bias, act, pad=0):
    case = f"{name}_{n_in}x{n_out}_n{n_rows}_b{bias}g{act}" + (f"_pad{pad}" if pad else "")
    g = rng_for(case)
    f32 = name == "mm_enc_f32"
    w = (g.standard_normal((n_out, n_in)) / np.sqrt(n_in)).astype(np.float32 if f32 else np.float16)
    esize = 4 if f32 else 2
    row_bytes = n_in * esize + pad
    raw = np.zeros((n_out, row_bytes), np.uint8)
    raw[:, : n_in * esize] = w.view(np.uint8).reshape(n_out, n_in * esize)
    raw[:, n_in * esize :] = 0x55  # padding a kernel must not read
    x = g.standard_normal((n_rows, n_in)).astype(np.float32)
    b = g.standard_normal(n_out).astype(np.float32)
    y = x.astype(np.float64) @ w.astype(np.float64).T
    if bias:
        y = y + b
    if act:
        y = gelu(y)
    run(name, case, [n_in, n_out, n_rows, row_bytes, bias, act], {"w.bin": raw, "x.bin": x, "b.bin": b}, y)


def enc_attn_case(n_tok, n_heads, n_win):
    case = f"enc_attn_t{n_tok}_h{n_heads}_w{n_win}"
    g = rng_for(case)
    D = 64 * n_heads
    q, k, v = (g.standard_normal((3, n_win, n_tok, D)) * np.array([2.0, 2.0, 1.0])[:, None, None, None]).astype(np.float32)
    out = np.empty((n_win, n_tok, D))
    for w in range(n_win):
        for h in range(n_heads):
            s = slice(64 * h, 64 * h + 64)
            a = q[w, :, s].astype(np.float64) @ k[w, :, s].astype(np.float64).T / 8.0
            a = np.exp(a - a.max(1, keepdims=True))
            out[w, :, s] = (a / a.sum(1, keepdims=True)) @ v[w, :, s]
    run("enc_attn", case, [n_tok, n_heads, n_win], {"q.bin": q, "k.bin": k, "v.bin": v}, out)


def dec_attn_case(n_heads, cap, lens, threads, n_layers=2, layer=1, n_slots=8):
    B = len(lens)
    case = f"dec_attn_h{n_heads}_cap{cap}_t{threads}_B{B}_" + "-".join(map(str, lens))
    g = rng_for(case)
    D = 64 * n_heads
    slots = g.permutation(n_slots)[:B].astype(np.uint32)
    K = np.full((n_slots, n_layers, n_heads, cap, 64), JUNK, np.float16)
    V = np.full((n_slots, n_layers, n_heads, cap, 64), JUNK, np.float16)
    q = (2.0 * g.standard_normal((B, D))).astype(np.float32)
    out = np.empty((B, D))
    for r in range(B):
        n = lens[r]
        kr = (2.0 * g.standard_normal((n_heads, n, 64))).astype(np.float16)
        vr = g.standard_normal((n_heads, n, 64)).astype(np.float16)
        K[slots[r], layer, :, :n] = kr
        V[slots[r], layer, :, :n] = vr
        for h in range(n_heads):
            a = kr[h].astype(np.float64) @ q[r, 64 * h : 64 * h + 64].astype(np.float64) / 8.0
            a = np.exp(a - a.max())
            out[r, 64 * h : 64 * h + 64] = (a / a.sum()) @ vr[h].astype(np.float64)
    words = [n_heads, cap, n_layers, layer, n_slots, B, threads]
    files = {"q.bin": q, "k.bin": K, "v.bin": V, "slot.bin": slots, "len.bin": np.array(lens, np.uint32)}
    run("dec_attn", case, words, files, out)


def main():
    if not os.path.exists(RUN):
        sys.exit("build gate0_run first: blood build gate0.main --release -o gate0_run")
    cases = []
    for n in [1, 7, 64, 65, 1500, 3000]:
        cases.append(lambda n=n: mm_case("mm_enc_f16", 512, 2048, n, 1, 1))
    for n_in, n_out, bias, act, n, pad in [(512, 512, 1, 0, 1500, 0), (2048, 512, 1, 0, 1500, 0), (256, 512, 1, 1, 3000, 0),
                                           (1536, 512, 1, 1, 1500, 0), (2304, 768, 1, 1, 65, 0), (768, 768, 0, 0, 1500, 0),
                                           (512, 512, 0, 0, 65, 64), (768, 3072, 1, 1, 7, 0)]:
        cases.append(lambda a=(n_in, n_out, n, bias, act, pad): mm_case("mm_enc_f16", a[0], a[1], a[2], a[3], a[4], a[5]))
    for n in [1, 7, 65, 3000]:
        cases.append(lambda n=n: mm_case("mm_enc_f32", 416, 402, n, 0, 0))
    for t, h, w in [(32, 8, 1), (1472, 8, 1), (1500, 8, 1), (1500, 12, 1), (32, 8, 2)]:
        cases.append(lambda a=(t, h, w): enc_attn_case(*a))
    for name, rows in [("mm_dec_f16_r8", [1, 2, 7, 8]), ("mm_dec_f16_r1", [1])]:
        for n_in, n_out, bias, act in [(512, 512, 1, 0), (512, 2048, 1, 1), (2048, 512, 1, 0), (768, 3072, 1, 1), (512, 51864, 0, 0)]:
            for b in rows:
                if n_out == 51864 and b not in (1, 8):
                    continue
                cases.append(lambda a=(name, n_in, n_out, b, bias, act): mm_case(*a))
    for lens in [[1], [2], [31, 33], [224, 1, 2, 31, 33, 100, 7], [224, 200, 150, 31, 2, 1, 33, 64]]:
        cases.append(lambda l=lens: dec_attn_case(8, 256, l, 32))
    for lens in [[1500], [1, 2], [31, 33, 224], [1500, 1500, 1500, 1500, 1500, 1500, 1500, 1500], [1500, 1, 2, 31, 33, 224, 1499]]:
        cases.append(lambda l=lens: dec_attn_case(8, 1500, l, 256))
    cases.append(lambda: dec_attn_case(12, 1500, [1500, 7, 33], 256))
    cases.append(lambda: dec_attn_case(12, 256, [224, 1, 64], 32))
    for c in cases:
        c()
    bad = [r for r in results if not r[1]]
    print(f"{len(results) - len(bad)} of {len(results)} kernel cases passed")
    sys.exit(1 if bad or not results else 0)


if __name__ == "__main__":
    main()
