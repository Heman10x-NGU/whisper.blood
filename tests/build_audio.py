"""Builds the test audio: build_audio.py LIBRISPEECH_TEST_CLEAN OUT_DIR

For speakers 1284, 1320, 1995, 2094, and 260, joins the FLAC files in sorted order until the next
one would pass 480 s, and converts with ffmpeg to 16 kHz mono 16-bit PCM (PLAN.md, M0 test data).
The transcripts, joined in the same order, are the ground truth. Also writes 240 s and 30 s cuts
of each file, a 1 s file, and a file of pure silence. Exit 1 if a hash differs from the plan.
"""
import glob
import hashlib
import os
import subprocess
import sys
import wave

SPEAKERS = {"1284": (62, "942234ce87f15fda"), "1320": (58, "1396febaf5cfd2d8"), "1995": (71, "c7a7487a46689101"),
            "2094": (59, "69ffac1df2645b72"), "260": (81, "5e99b0c4092c9d1d")}
LIMIT_S = 480.0
RATE = 16000


def sha16(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()[:16]


def duration(path):
    r = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", path],
                       capture_output=True, text=True, check=True)
    return float(r.stdout or 0)


def build(root, out, sp):
    flacs = sorted(glob.glob(f"{root}/{sp}/*/*.flac"))
    text = {}
    for t in glob.glob(f"{root}/{sp}/*/*.trans.txt"):
        for line in open(t):
            k, v = line.rstrip("\n").split(" ", 1)
            text[k] = v
    flacs = [f for f in flacs if os.path.basename(f)[:-5] in text and os.path.getsize(f) > 1000]
    use, total = [], 0.0
    for f in flacs:
        d = duration(f)
        if d <= 0:
            continue
        if total + d > LIMIT_S:
            break
        use.append(f)
        total += d
    lst = f"{out}/{sp}.lst"
    open(lst, "w").write("".join(f"file '{os.path.abspath(f)}'\n" for f in use))
    wav = f"{out}/{sp}.wav"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "concat", "-safe", "0", "-i", lst, "-ar", "16000", "-ac", "1",
                    "-c:a", "pcm_s16le", wav], check=True)
    open(f"{out}/{sp}.txt", "w").write(" ".join(text[os.path.basename(f)[:-5]] for f in use))
    os.remove(lst)
    return len(use), total


def cut(src, dst, seconds):
    r = wave.open(src)
    frames = r.readframes(int(seconds * RATE))
    w = wave.open(dst, "wb")
    w.setnchannels(1)
    w.setsampwidth(2)
    w.setframerate(RATE)
    w.writeframes(frames)
    w.close()


def main():
    root, out = sys.argv[1:3]
    os.makedirs(out, exist_ok=True)
    bad = 0
    for sp, (clips, want) in SPEAKERS.items():
        wav = f"{out}/{sp}.wav"
        if not (os.path.exists(wav) and sha16(wav) == want):
            n, total = build(root, out, sp)
            print(f"{sp}: {n} clips, {total:.1f} s", flush=True)
        got = sha16(wav)
        if got != want:
            print(f"FAILED: {wav} hash {got}, expected {want} ({clips} clips). Compare the clip count first.")
            bad += 1
        else:
            print(f"ok {wav} {got}")
        cut(wav, f"{out}/{sp}_240.wav", 240)
        cut(wav, f"{out}/{sp}_30.wav", 30)
    cut(f"{out}/jfk.wav", f"{out}/one_s.wav", 1)
    w = wave.open(f"{out}/silence.wav", "wb")
    w.setnchannels(1)
    w.setsampwidth(2)
    w.setframerate(RATE)
    w.writeframes(b"\0\0" * (5 * RATE))
    w.close()
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
