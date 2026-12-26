"""M1 weight check: check_weights.py NAME [NAME...]   (NAME is base.en or small.en)

Runs `./gate0_run weights models/ggml-NAME.bin DIR`, which writes DIR/weights.bin (our whole GPU
weight buffer) and DIR/index.txt, one line per tensor:

    name type off row_len n_rows row_bytes      (type 0 is FP32, 1 is FP16; off in bytes)

The tensor is n_rows rows of row_len values, row_bytes apart. Every tensor of OpenAI's NAME.pt
must appear, in the same shape, with every value identical, and nothing else may appear except
"mel_filters" (must equal OpenAI's mel_filters.npz exactly) and "dft" (the 402 x 416 DFT matrix of
PLAN.md section 6.1, within 1.2e-7 of the FP64 formula). Exit 1 on any difference.
"""
import os
import shutil
import subprocess
import sys

import numpy as np
import torch
import whisper

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)


def dft64():
    n = np.arange(400)
    hann = 0.5 - 0.5 * np.cos(2 * np.pi * n / 400)
    m = np.zeros((402, 416))
    for k in range(201):
        ang = 2 * np.pi * ((k * n) % 400) / 400
        m[k, :400] = hann * np.cos(ang)
        m[201 + k, :400] = hann * np.sin(ang)
    return m


def check(name):
    d = os.path.join(HERE, "fixtures", "weights", name)
    shutil.rmtree(d, ignore_errors=True)
    os.makedirs(d)
    r = subprocess.run([os.path.join(ROOT, "gate0_run"), "weights", os.path.join(ROOT, "models", f"ggml-{name}.bin"), d],
                       capture_output=True, text=True)
    if r.returncode != 0:
        print(f"FAIL {name}: gate0_run weights exited {r.returncode}: {(r.stdout + r.stderr).strip()}")
        return False
    buf = np.fromfile(os.path.join(d, "weights.bin"), np.uint8)
    index = {}
    for line in open(os.path.join(d, "index.txt")):
        f = line.split()
        if f[0] in index:
            print(f"FAIL {name}: {f[0]} listed twice")
            return False
        index[f[0]] = tuple(int(x) for x in f[1:])

    def rows(key, n_rows_want, row_len_want):
        typ, off, row_len, n_rows, row_bytes = index[key]
        if (row_len, n_rows) != (row_len_want, n_rows_want):
            raise ValueError(f"{key}: shape {n_rows}x{row_len}, expected {n_rows_want}x{row_len_want}")
        dt = np.dtype("<f4") if typ == 0 else np.dtype("<f2")
        if off % 256 != 0:
            raise ValueError(f"{key}: offset {off} is not a multiple of 256")
        end = off + (n_rows - 1) * row_bytes + row_len * dt.itemsize
        if end > buf.size:
            raise ValueError(f"{key}: ends at {end}, past the buffer ({buf.size})")
        out = np.empty((n_rows, row_len), dt)
        for i in range(n_rows):
            out[i] = buf[off + i * row_bytes : off + i * row_bytes + row_len * dt.itemsize].view(dt)
        return typ, out

    sd = torch.load(os.path.join(ROOT, "models", f"{name}.pt"), map_location="cpu")["model_state_dict"]
    bad = 0
    for key, t in sd.items():
        if key not in index:
            print(f"  missing {key}")
            bad += 1
            continue
        ref = t.numpy()
        ref2 = ref.reshape(ref.shape[0], -1) if ref.ndim > 1 else ref.reshape(1, -1)
        try:
            typ, ours = rows(key, *ref2.shape)
        except ValueError as e:
            print(f"  {e}")
            bad += 1
            continue
        same = np.array_equal(ours.astype(np.float64), ref2.astype(np.float64)) and np.isfinite(ours).all()
        if typ == 1:
            same = same and np.array_equal(ours.view(np.uint16), ref2.view(np.uint16))
        if not same:
            print(f"  {key}: values differ (max {np.abs(ours.astype(np.float64) - ref2).max():.3g})")
            bad += 1
    extra = set(index) - set(sd) - {"mel_filters", "dft"}
    if extra:
        print(f"  unexpected entries: {sorted(extra)}")
        bad += 1
    try:
        _, filt = rows("mel_filters", 80, 201)
        if not np.array_equal(filt, whisper.audio.mel_filters("cpu", 80).numpy()):
            print("  mel_filters differ from OpenAI's mel_filters.npz")
            bad += 1
        _, dft = rows("dft", 402, 416)
        err = float(np.abs(dft.astype(np.float64) - dft64().astype(np.float32)).max())
        print(f"  dft max_abs_err {err:.3g} against FP64 rounded to FP32")
        if not err <= 1.2e-7:
            bad += 1
    except (KeyError, ValueError) as e:
        print(f"  {e}")
        bad += 1
    print(f"{'ok  ' if not bad else 'FAIL'} {name}: {len(sd)} tensors compared, {bad} problems", flush=True)
    shutil.rmtree(d, ignore_errors=True)
    return bad == 0


if __name__ == "__main__":
    ok = [check(n) for n in sys.argv[1:]]
    sys.exit(0 if ok and all(ok) else 1)
