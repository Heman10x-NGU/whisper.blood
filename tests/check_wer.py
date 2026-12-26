"""M5 accuracy and speed: check_wer.py NAME   (PLAN.md M5)

Runs `./whisper_blood transcribe models/ggml-NAME.bin audio/SPEAKER.wav` on the 5 full files, as
whole-process wall time, after one untimed warm-up run on jfk.wav. The WER of each engine uses
OpenAI's EnglishTextNormalizer on both sides, and counts errors over all 5 files together. The
reference's WER comes from tests/expected/lanes_NAME_SPEAKER.json.

Pass: our WER is within 0.3 points of the reference's. For base.en, the 5 files also take
13.0 s or less in total. Above 15.9 s is BLOCKED. Exit 1 on any failure.
"""
import json
import os
import subprocess
import sys
import time

import whisper
from whisper.normalizers import EnglishTextNormalizer

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
SPEAKERS = ["1284", "1320", "1995", "2094", "260"]


def edits(ref, hyp):
    prev = list(range(len(hyp) + 1))
    for i, r in enumerate(ref, 1):
        cur = [i] + [0] * len(hyp)
        for j, h in enumerate(hyp, 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (r != h))
        prev = cur
    return prev[-1]


def main():
    name = sys.argv[1]
    norm = EnglishTextNormalizer()
    tok = whisper.tokenizer.get_tokenizer(multilingual=False)
    model = os.path.join(ROOT, "models", f"ggml-{name}.bin")
    exe = os.path.join(ROOT, "whisper_blood")
    subprocess.run([exe, "transcribe", model, os.path.join(ROOT, "audio", "jfk.wav")], capture_output=True)
    total_t = 0.0
    words = err_ours = err_ref = 0
    ok = True
    for sp in SPEAKERS:
        wav = os.path.join(ROOT, "audio", f"{sp}.wav")
        t0 = time.perf_counter()
        r = subprocess.run([exe, "transcribe", model, wav], capture_output=True, text=True)
        dt = time.perf_counter() - t0
        if r.returncode != 0:
            print(f"FAIL {sp}: exit {r.returncode}: {r.stderr.strip()[-400:]}")
            ok = False
            continue
        total_t += dt
        truth = norm(open(os.path.join(ROOT, "audio", f"{sp}.txt")).read()).split()
        ours = norm(r.stdout).split()
        ref_json = json.load(open(os.path.join(HERE, "expected", f"lanes_{name}_{sp}.json")))
        ref = norm(" ".join(tok.decode([t for t in s[2]]) for s in ref_json["segments"])).split()
        eo, er = edits(truth, ours), edits(truth, ref)
        words += len(truth)
        err_ours += eo
        err_ref += er
        print(f"     {sp}: {dt:.2f} s, WER ours {100 * eo / len(truth):.2f}%, reference {100 * er / len(truth):.2f}%", flush=True)
    w_ours, w_ref = 100 * err_ours / max(words, 1), 100 * err_ref / max(words, 1)
    wer_ok = ok and abs(w_ours - w_ref) <= 0.3
    print(f"{'ok  ' if wer_ok else 'FAIL'} WER over {words} words: ours {w_ours:.2f}%, reference {w_ref:.2f}%, "
          f"difference {w_ours - w_ref:+.2f} points (limit 0.3)")
    speed_ok = True
    if name == "base.en":
        label = "PASS" if total_t <= 13.0 else ("TUNE" if total_t <= 15.9 else "BLOCKED")
        speed_ok = ok and total_t <= 13.0
        print(f"{'ok  ' if speed_ok else 'FAIL'} speed: 5 files in {total_t:.2f} s ({total_t / 5:.2f} s per file), "
              f"target 13.0 s: {label}")
    sys.exit(0 if wer_ok and speed_ok else 1)


if __name__ == "__main__":
    main()
