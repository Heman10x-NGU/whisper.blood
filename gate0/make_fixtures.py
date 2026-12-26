"""Gate 0 fixtures: make_fixtures.py DIR [--seed N]

Random weights in the shapes of base.en (d 512, 8 heads, 6 layers, MLP 2048, vocabulary 51,864),
with FP64 NumPy references. gate0/main.blood reads the same layout.

weights.bin holds each item at the next multiple of 256 bytes, in the order listed. Matrices are
FP16 [n_out][n_in], biases FP32 [n_out]. "W" is a matrix, "W b" a matrix then its bias.

enc/ (PLAN.md M0, "Encoder core": every matrix and the attention of one window)
  weights.bin: conv1 W b [512][256] (columns 240 to 255 are zero), conv2 W b [512][1536],
    6 layers of { q W b, k W, v W b, o W b, fc1 W b [2048][512], fc2 W b [512][2048] },
    then 6 decoder layers of { cross k W, cross v W b }
  x1.bin f32 [3000][256], x2.bin f32 [1500][1536], x.bin f32 [1500][512]
  Sequence, with a barrier after each group:
    c1 = gelu(x1 conv1 + b) | c2 = gelu(x2 conv2 + b) | per layer: q, k, v from x | a = attn(q, k, v)
    | O = a o + b | G = gelu(x fc1 + b) | Y = G fc2 + b | finally all 12 cross K and V from x
  ref.bin f32: c1, c2, then per layer O and Y, then per decoder layer K and V

dec/ (PLAN.md M0, "Decode core": 8 rows, 6 layers, self and cross attention, output matrix)
  weights.bin: 6 layers of { self q W b, self k W, self v W b, self o W b, cross q W b, cross o W b,
    fc1 W b, fc2 W b }, then the output matrix W [51864][512]
  x.bin f32 [8][512]; slot.bin u32 [8], a shuffled order; len.bin u32 [8] self lengths
  kc.bin, vc.bin half [8 slots][6][8][1500][64]; ks.bin, vs.bin half [8 slots][6][8][256][64]
  Sequence per layer, with a barrier after each group:
    sq, sk, sv from x | s = attn(sq, self cache, len) | SO = s so + b | cq from x
    | c = attn(cq, cross cache, 1500) | CO = c co + b | G = gelu(x fc1 + b) | Y = G fc2 + b
  then logits = x W. sk and sv are computed and not stored, as in the encoder test.
  ref.bin f32: per layer SO, CO, Y, then logits [8][51864]
"""
import argparse
import os

import numpy as np
import torch

D, H, L, FF, V, T, SELF_CAP = 512, 8, 6, 2048, 51864, 1500, 256
ROWS = 8


class Blob:
    def __init__(self):
        self.parts, self.off = [], 0

    def add(self, arr):
        b = np.ascontiguousarray(arr).view(np.uint8).ravel()
        pad = (-self.off) % 256
        self.parts.append(np.zeros(pad, np.uint8))
        self.parts.append(b)
        self.off += pad + b.size

    def save(self, path):
        np.concatenate(self.parts).tofile(path)


def gelu(x):
    return torch.nn.functional.gelu(torch.from_numpy(x)).numpy()


def mat(g, blob, n_out, n_in, bias=True, cols=None, scale=1.0):
    w = (scale * g.standard_normal((n_out, n_in)) / np.sqrt(cols or n_in)).astype(np.float16)
    if cols:
        w[:, cols:] = 0
    blob.add(w)
    b = None
    if bias:
        b = (0.1 * scale * g.standard_normal(n_out)).astype(np.float32)
        blob.add(b)
    return w.astype(np.float64), (b.astype(np.float64) if bias else 0.0)


def attn(q, k, v):
    out = np.empty_like(q)
    for h in range(q.shape[1] // 64):
        s = slice(64 * h, 64 * h + 64)
        a = q[:, s] @ k[:, s].T / 8.0
        a = np.exp(a - a.max(1, keepdims=True))
        out[:, s] = (a / a.sum(1, keepdims=True)) @ v[:, s]
    return out


def enc(d, g):
    os.makedirs(d, exist_ok=True)
    blob, refs = Blob(), []
    x1 = g.standard_normal((3000, 256)).astype(np.float32)
    x1[:, 240:] = 0
    x2 = g.standard_normal((1500, 1536)).astype(np.float32)
    x = g.standard_normal((T, D)).astype(np.float32)
    for name, a in [("x1.bin", x1), ("x2.bin", x2), ("x.bin", x)]:
        a.tofile(os.path.join(d, name))
    x1, x2, x = x1.astype(np.float64), x2.astype(np.float64), x.astype(np.float64)
    w, b = mat(g, blob, D, 256, cols=240)
    refs.append(gelu(x1 @ w.T + b))
    w, b = mat(g, blob, D, 1536)
    refs.append(gelu(x2 @ w.T + b))
    for _ in range(L):
        wq, bq = mat(g, blob, D, D, scale=4.0)  # so the softmax is not flat
        wk, _ = mat(g, blob, D, D, bias=False)
        wv, bv = mat(g, blob, D, D)
        wo, bo = mat(g, blob, D, D)
        w1, b1 = mat(g, blob, FF, D)
        w2, b2 = mat(g, blob, D, FF)
        a = attn((x @ wq.T + bq), x @ wk.T, x @ wv.T + bv)
        refs.append(a @ wo.T + bo)
        refs.append(gelu(x @ w1.T + b1) @ w2.T + b2)
    for _ in range(L):
        wk, _ = mat(g, blob, D, D, bias=False)
        wv, bv = mat(g, blob, D, D)
        refs.append(x @ wk.T)
        refs.append(x @ wv.T + bv)
    blob.save(os.path.join(d, "weights.bin"))
    np.concatenate([r.ravel() for r in refs]).astype(np.float32).tofile(os.path.join(d, "ref.bin"))


def dec(d, g):
    os.makedirs(d, exist_ok=True)
    blob, refs = Blob(), []
    x = g.standard_normal((ROWS, D)).astype(np.float32)
    slots = g.permutation(ROWS).astype(np.uint32)
    lens = np.array([1, 2, 31, 33, 100, 224, 150, 77], np.uint32)
    kc = (2.0 * g.standard_normal((ROWS, L, H, T, 64))).astype(np.float16)
    vc = g.standard_normal((ROWS, L, H, T, 64)).astype(np.float16)
    ks = np.full((ROWS, L, H, SELF_CAP, 64), 100.0, np.float16)
    vs = np.full((ROWS, L, H, SELF_CAP, 64), 100.0, np.float16)
    for r in range(ROWS):
        n = lens[r]
        ks[slots[r], :, :, :n] = (2.0 * g.standard_normal((L, H, n, 64))).astype(np.float16)
        vs[slots[r], :, :, :n] = g.standard_normal((L, H, n, 64)).astype(np.float16)
    for name, a in [("x.bin", x), ("slot.bin", slots), ("len.bin", lens), ("kc.bin", kc), ("vc.bin", vc), ("ks.bin", ks), ("vs.bin", vs)]:
        a.tofile(os.path.join(d, name))
    x = x.astype(np.float64)

    def cache_attn(q, K, V, l, n_of):
        out = np.empty_like(q)
        for r in range(ROWS):
            n = n_of(r)
            for h in range(H):
                s = slice(64 * h, 64 * h + 64)
                k = K[slots[r], l, h, :n].astype(np.float64)
                v = V[slots[r], l, h, :n].astype(np.float64)
                a = k @ q[r, s] / 8.0
                a = np.exp(a - a.max())
                out[r, s] = (a / a.sum()) @ v
        return out

    for l in range(L):
        wq, bq = mat(g, blob, D, D, scale=4.0)
        mat(g, blob, D, D, bias=False)
        mat(g, blob, D, D)
        wo, bo = mat(g, blob, D, D)
        wcq, bcq = mat(g, blob, D, D, scale=4.0)
        wco, bco = mat(g, blob, D, D)
        w1, b1 = mat(g, blob, FF, D)
        w2, b2 = mat(g, blob, D, FF)
        s = cache_attn(x @ wq.T + bq, ks, vs, l, lambda r: lens[r])
        refs.append(s @ wo.T + bo)
        c = cache_attn(x @ wcq.T + bcq, kc, vc, l, lambda r: T)
        refs.append(c @ wco.T + bco)
        refs.append(gelu(x @ w1.T + b1) @ w2.T + b2)
    w, _ = mat(g, blob, V, D, bias=False)
    refs.append(x @ w.T)
    blob.save(os.path.join(d, "weights.bin"))
    np.concatenate([r.ravel() for r in refs]).astype(np.float32).tofile(os.path.join(d, "ref.bin"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dir")
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    enc(os.path.join(a.dir, "enc"), np.random.default_rng(a.seed))
    dec(os.path.join(a.dir, "dec"), np.random.default_rng(a.seed + 1))


if __name__ == "__main__":
    main()
