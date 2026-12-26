"""Stage parity checks (PLAN.md section 8, "Numerical parity limits"):

  check_stage.py mel NAME      M2: jfk.wav, two long files, a 1 s file, and pure silence
  check_stage.py enc NAME...   M3: conv stem, encoder output, cross K and V, and the base.en speed gate
  check_stage.py dec NAME...   M4: decoder log-probabilities, fed and chain

Windows: jfk.wav frames 0 to 1100, 1284.wav frames 0 to 3000, and 260.wav frames 24000 to 27000.
References come from tests/ref_stages.py. The harness commands and their files:

  gate0_run mel MODEL WAV DIR
      -> DIR/logmel.bin f32 [F, 80] (log10, before normalizing), DIR/energy.bin u64 [F],
         DIR/mel.txt "n_frames F gmax_bits B gpu_ms X"
  gate0_run stage_enc MODEL WAV FIRST N DIR
      reads DIR/x1.bin f32 [3000, 256] (the reference mel window, unfolded for conv1) and
      DIR/xenc.bin f32 [1500, d] (the reference encoder output)
      -> DIR/x1_ours.bin: our own mel_window output for WAV frames FIRST to FIRST + N
         DIR/conv.bin f32 [1500, d] (gelu of conv2, before positions) and DIR/enc.bin f32 [1500, d]
             (after ln_post), both from DIR/x1.bin
         DIR/ck.bin, DIR/cv.bin f32 [L, 1500, d]: cross K and V from DIR/xenc.bin, before half
         DIR/ckh.bin, DIR/cvh.bin half [L, H, 1500, 64]: the cache slot that kv_store wrote
      prints "window_ms median X best Y": one full window from our mel (mel_window to the last
      kv_store), 25 runs, median and best GPU time of runs 6 to 25
  gate0_run stage_dec MODEL DIR fed|chain
      DIR/rows.txt, one line per row: "slot n_tokens" (fed) or "slot n_tokens WAV FIRST N" (chain)
      DIR/tokens.bin u32: each row's input tokens, in row order
      fed: DIR/ckh_in.bin, DIR/cvh_in.bin half [rows][L][H][1500][64], written into each row's slot
      chain: our own mel and encoder fill each row's slot
      All rows decode together, teacher-forced. -> DIR/logits_R.bin f32 [n_tokens, 51864] per row R

Limits: mel 1e-4 after normalizing, energies exact. Conv stem max 1e-3. Encoder output 99.9% within
1e-3, relative Frobenius error 2e-5, max 1e-2. Cross K and V max 1e-3, and the half cache equals our
f32 values rounded to half. Fed log-probabilities 99.9% within 1e-3 and max 3e-3; chain max 3e-2.
Speed gate (base.en): window median 50 ms or less; above 55 ms is BLOCKED. Exit 1 on any failure.
"""
import os
import re
import shutil
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import ref_stages as R  # noqa: E402

RUN = os.path.join(ROOT, "gate0_run")
WINDOWS = [("audio/jfk.wav", 0, 1100), ("audio/1284.wav", 0, 3000), ("audio/260.wav", 24000, 3000)]
MEL_FILES = ["audio/jfk.wav", "audio/1284.wav", "audio/260.wav", "audio/one_s.wav", "audio/silence.wav"]
VOCAB = 51864
results = []


def note(ok, text):
    results.append(ok)
    print(f"{'ok  ' if ok else 'FAIL'} {text}", flush=True)


def model_path(name):
    return os.path.join(ROOT, "models", f"ggml-{name}.bin")


def work(*parts):
    d = os.path.join(HERE, "fixtures", "stage", *parts)
    shutil.rmtree(d, ignore_errors=True)
    os.makedirs(d)
    return d


def gate0(*args):
    r = subprocess.run([RUN, *map(str, args)], capture_output=True, text=True)
    text = (r.stdout + r.stderr).strip()
    if r.returncode != 0:
        raise RuntimeError(f"gate0_run {' '.join(map(str, args))} exited {r.returncode}: {text[-600:]}")
    return text


def load(d, name, dtype, shape=None):
    a = np.fromfile(os.path.join(d, name), dtype)
    return a.reshape(shape) if shape is not None else a


def stats(ours, ref):
    """(max abs error, fraction within 1e-3, relative Frobenius error), or None if not finite."""
    if ours.shape != ref.shape or not np.isfinite(ours).all():
        return None
    d = np.abs(ours.astype(np.float64) - ref)
    return float(d.max()), float((d <= 1e-3).mean()), float(np.linalg.norm(d) / max(np.linalg.norm(ref), 1e-30))


def mel(name):
    for wav in MEL_FILES:
        d = work("mel", os.path.basename(wav))
        try:
            text = gate0("mel", model_path(name), os.path.join(ROOT, wav), d)
        except RuntimeError as e:
            note(False, f"mel {wav}: {e}")
            continue
        m = re.search(r"n_frames (\d+) gmax_bits (\d+) gpu_ms ([0-9.]+)", text)
        pcm = R.read_pcm(os.path.join(ROOT, wav))
        log, norm, gmax = R.mel64(pcm)
        n = len(pcm) // 160
        if not m or int(m.group(1)) != n:
            note(False, f"mel {wav}: expected n_frames {n}, got: {text}")
            continue
        g = float(np.array([int(m.group(2))], np.uint32).view(np.float32)[0])
        ours = load(d, "logmel.bin", "<f4", (n, 80))
        energy = load(d, "energy.bin", "<u8")
        ok_e = np.array_equal(energy.astype(np.int64), R.energy(pcm))
        ours_norm = (np.maximum(ours.astype(np.float64), g - 8.0) + 4.0) / 4.0
        s = stats(ours_norm, norm)
        ok = s is not None and s[0] <= 1e-4 and ok_e
        shown = "non-finite" if s is None else f"max_abs_err {s[0]:.3g}"
        note(ok, f"mel {wav}: {n} frames, {shown}, gmax ours {g:.6f} ref {gmax:.6f}, energies "
                 f"{'exact' if ok_e else 'DIFFER'}, gpu_ms {m.group(3)}")


def enc(name):
    for wav, first, n in WINDOWS:
        tag = f"enc {name} {os.path.basename(wav)}@{first}"
        w = R.Window(name, os.path.join(ROOT, wav), first, n)
        conv_ref, enc_ref = w.enc64()
        ck_ref, cv_ref = w.kv64()
        L, T, D = ck_ref.shape
        H = D // 64
        d = work("enc", name, f"{os.path.basename(wav)}_{first}")
        R.x1_of(w.mel()).tofile(os.path.join(d, "x1.bin"))
        enc_ref.astype(np.float32).tofile(os.path.join(d, "xenc.bin"))
        try:
            text = gate0("stage_enc", model_path(name), os.path.join(ROOT, wav), first, n, d)
        except RuntimeError as e:
            note(False, f"{tag}: {e}")
            continue
        pcm = R.read_pcm(os.path.join(ROOT, wav))
        _, norm, _ = R.mel64(pcm)
        mel_ref = np.zeros((80, R.WIN))
        mel_ref[:, :n] = norm[first : first + n].T
        s = stats(load(d, "x1_ours.bin", "<f4", (R.WIN, 256)), R.x1_of(mel_ref).astype(np.float64))
        note(s is not None and s[0] <= 1e-4, f"{tag} mel_window: {s and f'max_abs_err {s[0]:.3g}'}")
        s = stats(load(d, "conv.bin", "<f4", (T, D)), conv_ref)
        note(s is not None and s[0] <= 1e-3, f"{tag} conv stem: {s and f'max_abs_err {s[0]:.3g}'}")
        s = stats(load(d, "enc.bin", "<f4", (T, D)), enc_ref)
        ok = s is not None and s[1] >= 0.999 and s[2] <= 2e-5 and s[0] <= 1e-2
        note(ok, f"{tag} encoder output: {s and f'max {s[0]:.3g}, within 1e-3 {100 * s[1]:.3f}%, rel_frob {s[2]:.3g}'}")
        for kind, ref in [("k", ck_ref), ("v", cv_ref)]:
            ours = load(d, f"c{kind}.bin", "<f4", (L, T, D))
            s = stats(ours, ref)
            note(s is not None and s[0] <= 1e-3, f"{tag} cross {kind.upper()}: {s and f'max_abs_err {s[0]:.3g}'}")
            half = load(d, f"c{kind}h.bin", "<f2", (L, H, T, 64))
            same = np.array_equal(half.view(np.uint16), R.heads(ours, H).astype(np.float16).view(np.uint16))
            note(same, f"{tag} cross {kind.upper()} cache equals our values rounded to half")
        m = re.search(r"window_ms median ([0-9.]+) best ([0-9.]+)", text)
        if name == "base.en" and wav.endswith("1284.wav"):
            if not m:
                note(False, f"{tag} speed: no window_ms in output: {text[-300:]}")
            else:
                t = float(m.group(1))
                label = "PASS" if t <= 50 else ("TUNE" if t <= 55 else "BLOCKED")
                note(t <= 50, f"{tag} speed: window median {t:.2f} ms, best {m.group(2)} ms, gate 50 ms: {label}")
        elif m:
            print(f"     {tag}: window median {m.group(1)} ms, best {m.group(2)} ms", flush=True)


def dec_rows(name, mode, slots):
    tag = f"dec {name} {mode} rows {len(slots)} slots {slots}"
    wins = [R.Window(name, os.path.join(ROOT, wav), first, n) for wav, first, n in WINDOWS[: len(slots)]]
    d = work("dec", name, f"{mode}_{len(slots)}")
    lines, toks, ck, cv = [], [], [], []
    for w, slot, (wav, first, n) in zip(wins, slots, WINDOWS):
        t = w.inputs()
        toks += t
        lines.append(f"{slot} {len(t)}" + (f" {os.path.join(ROOT, wav)} {first} {n}" if mode == "chain" else ""))
        if mode == "fed":
            k, v = w.kv_half()
            ck.append(k)
            cv.append(v)
    open(os.path.join(d, "rows.txt"), "w").write("\n".join(lines) + "\n")
    np.array(toks, "<u4").tofile(os.path.join(d, "tokens.bin"))
    if mode == "fed":
        np.stack(ck).tofile(os.path.join(d, "ckh_in.bin"))
        np.stack(cv).tofile(os.path.join(d, "cvh_in.bin"))
    try:
        gate0("stage_dec", model_path(name), d, mode)
    except RuntimeError as e:
        note(False, f"{tag}: {e}")
        return
    for r, w in enumerate(wins):
        ref = w.lp_fed() if mode == "fed" else w.lp_chain()
        logits = load(d, f"logits_{r}.bin", "<f4")
        if logits.size != ref.size:
            note(False, f"{tag} row {r}: {logits.size} logits, expected {ref.size}")
            continue
        lp = logits.reshape(ref.shape).astype(np.float64)
        lp = lp - lp.max(1, keepdims=True)
        lp = lp - np.log(np.exp(lp).sum(1, keepdims=True))
        s = stats(lp, ref.astype(np.float64))
        if mode == "fed":
            ok = s is not None and s[1] >= 0.999 and s[0] <= 3e-3
        else:
            ok = s is not None and s[0] <= 3e-2
        note(ok, f"{tag} row {r} ({len(ref)} steps): {s and f'max {s[0]:.3g}, within 1e-3 {100 * s[1]:.3f}%'}")


def dec(name):
    dec_rows(name, "fed", [7])
    dec_rows(name, "fed", [5, 0, 3])
    dec_rows(name, "chain", [2, 6, 1])


def main():
    if len(sys.argv) < 3 or sys.argv[1] not in ("mel", "enc", "dec"):
        sys.exit(__doc__)
    if not os.path.exists(RUN):
        sys.exit("build gate0_run first")
    for name in sys.argv[2:]:
        {"mel": mel, "enc": enc, "dec": dec}[sys.argv[1]](name)
    print(f"{sum(results)} of {len(results)} stage checks passed")
    sys.exit(0 if results and all(results) else 1)


if __name__ == "__main__":
    main()
