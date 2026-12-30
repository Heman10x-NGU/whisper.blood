"""Chunk mode gate: check_chunks.py NAME MODE [MODEL]   MODE is chunks or trim.

Accuracy may only get better: the WER over the 5 full files must be at or below the limit in LIMITS,
which is the default mode's own WER. Also: noise and silence print nothing, quiet speech is kept, and
`serve` answers like `transcribe`. Exit 1 on any failure.
"""
import array, os, random, subprocess, sys, tempfile, time, wave

import whisper
from whisper.normalizers import EnglishTextNormalizer

from check_wer import ROOT, SPEAKERS, edits

LIMITS = {"base.en": 3.41, "small.en": 2.52}
name, mode = sys.argv[1], sys.argv[2]
model = sys.argv[3] if len(sys.argv) > 3 else os.path.join(ROOT, "models", f"ggml-{name}{'-acft' if mode == 'trim' else ''}.bin")
exe = os.path.join(ROOT, "whisper_blood")
fails = 0


def note(ok, text):
    global fails
    fails += not ok
    print(("ok   " if ok else "FAIL ") + text)


def run(path):
    r = subprocess.run([exe, "transcribe", model, path, f"--{mode}"], capture_output=True, text=True)
    if r.returncode:
        note(False, f"{path}: exit {r.returncode}: {r.stderr.strip()[-300:]}")
    return r.stdout


def write(path, samples):
    w = wave.open(path, "wb")
    w.setnchannels(1); w.setsampwidth(2); w.setframerate(16000)
    w.writeframes(array.array("h", samples).tobytes()); w.close()


norm = EnglishTextNormalizer()
jfk = os.path.join(ROOT, "audio", "jfk.wav")
want = norm("And so my fellow Americans, ask not what your country can do for you, ask what you can do for your country.")
note(norm(run(jfk)) == want, "jfk.wav words")
with tempfile.TemporaryDirectory() as d:
    p = os.path.join(d, "x.wav")
    random.seed(1)
    for label, level in (("white noise 10", 10), ("white noise 300", 300), ("white noise 3000", 3000)):
        write(p, [int(max(-32768, min(32767, random.gauss(0, level)))) for _ in range(96000)])
        got = run(p)
        note(got == "", f"{label} prints nothing: {got[:40]!r}")
    pcm = array.array("h", wave.open(jfk).readframes(-1))
    write(p, [round(v / 500) for v in pcm])
    got = norm(run(p)).split()
    note(edits(want.split(), got) <= 3, f"jfk.wav at 1/500 volume (peak RMS under 32) is still transcribed ({len(got)} words)")
note(run(os.path.join(ROOT, "audio", "silence.wav")) == "", "silence.wav prints nothing")
serve = [exe, "serve", model] + (["--trim"] if mode == "trim" else [])
q = subprocess.run(serve, input=f"{jfk}\n/nope.wav\n{jfk}\n", capture_output=True, text=True).stdout.split("\n")
note(len(q) == 5 and q[0] == "ready" and q[1] == q[3] and norm(q[1][3:]) == want and q[2].startswith("err\t"), f"{' '.join(serve[1:2] + serve[3:])}: ready, ok, err, ok")
r = subprocess.run([exe, "serve", model, "--nope"], input="", capture_output=True, text=True)
note(r.returncode == 1 and "usage: whisper_blood serve MODEL [--trim]" in r.stderr, "serve rejects an unknown option")
errs = words = 0
total = 0.0
for sp in SPEAKERS:
    t0 = time.perf_counter()
    out = run(os.path.join(ROOT, "audio", f"{sp}.wav"))
    total += time.perf_counter() - t0
    truth = norm(open(os.path.join(ROOT, "audio", f"{sp}.txt")).read()).split()
    errs += edits(truth, norm(out).split())
    words += len(truth)
wer = 100 * errs / words
note(wer <= LIMITS[name], f"WER over {words} words: {wer:.2f}%, limit {LIMITS[name]}%")
print(f"     5 files in {total:.2f} s")
sys.exit(1 if fails else 0)
