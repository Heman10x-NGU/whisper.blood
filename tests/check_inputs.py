"""M1 malformed-input check: check_inputs.py   (PLAN.md M1)

Each broken model goes to `./whisper_blood info FILE`, and each WAV to `./gate0_run wav FILE`,
which prints "data_off N n_samples M". A broken file must exit with status 1 (never a trap or a
crash) and print an error that contains the listed text. Good files must parse with the listed
data offset. Exit 1 if any case fails.
"""
import os
import shutil
import struct
import subprocess
import sys
import wave

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
D = os.path.join(HERE, "fixtures", "inputs")
FFMPEG = "ffmpeg -i INPUT -ar 16000 -ac 1 -c:a pcm_s16le OUTPUT.wav"
TENSORS_AT = 586235  # base.en: first tensor header
results = []


def write(name, data):
    p = os.path.join(D, name)
    open(p, "wb").write(data)
    return p


def expect_error(case, cmd, needle):
    r = subprocess.run(cmd, capture_output=True, text=True)
    text = (r.stdout + r.stderr).strip()
    ok = r.returncode == 1 and needle.lower() in text.lower()
    results.append(ok)
    print(f"{'ok  ' if ok else 'FAIL'} {case}: exit {r.returncode}: {text[-300:]}", flush=True)


def expect_wav(case, path, data_off):
    r = subprocess.run([os.path.join(ROOT, "gate0_run"), "wav", path], capture_output=True, text=True)
    text = (r.stdout + r.stderr).strip()
    n = (os.path.getsize(path) - data_off) // 2
    ok = r.returncode == 0 and f"data_off {data_off} n_samples {n}" in text
    results.append(ok)
    print(f"{'ok  ' if ok else 'FAIL'} {case}: {text} (expected data_off {data_off} n_samples {n})", flush=True)


def wav_bytes(channels=1, rate=16000, bits=16, fmt=1, n=1600, claim=None, extra=b""):
    data = bytes(n * channels * bits // 8)
    fmt_chunk = struct.pack("<HHIIHH", fmt, channels, rate, rate * channels * bits // 8, channels * bits // 8, bits)
    body = b"WAVE" + b"fmt " + struct.pack("<I", 16) + fmt_chunk + extra
    body += b"data" + struct.pack("<I", len(data) if claim is None else claim) + data
    return b"RIFF" + struct.pack("<I", len(body)) + body


def main():
    shutil.rmtree(D, ignore_errors=True)
    os.makedirs(D)
    info = [os.path.join(ROOT, "whisper_blood"), "info"]
    model = open(os.path.join(ROOT, "models", "ggml-base.en.bin"), "rb").read()

    expect_error("truncated model (in the vocabulary)", info + [write("trunc1.bin", model[:300000])], "truncated")
    expect_error("truncated model (in the tensors)", info + [write("trunc2.bin", model[:20000000])], "past the end")
    expect_error("wrong magic", info + [write("magic.bin", b"lmgg" + model[4:])], "magic")
    m = bytearray(model)
    m[4:8] = struct.pack("<i", 51865)
    expect_error("multilingual model", info + [write("multi.bin", bytes(m))], "multilingual")
    # The first tensor is decoder.positional_embedding: n_dims 2, name_len 28, type 0, dims 512 448.
    first = struct.unpack("<5i", model[TENSORS_AT : TENSORS_AT + 20])
    assert first == (2, 28, 0, 512, 448), first
    m = bytearray(model)
    m[TENSORS_AT + 16 : TENSORS_AT + 20] = struct.pack("<i", 448 * 100000)
    expect_error("tensor past the end of the file", info + [write("long.bin", bytes(m))], "past the end")
    m = bytearray(model)
    m[TENSORS_AT + 8 : TENSORS_AT + 12] = struct.pack("<i", 2)
    expect_error("unknown tensor type", info + [write("type.bin", bytes(m))], "type")
    second = model.index(b"encoder.positional_embedding")
    m = bytearray(model)
    m[second : second + 28] = b"decoder.positional_embedding"
    expect_error("duplicate tensor name", info + [write("dup.bin", bytes(m))], "duplicate")
    post = model.index(b"encoder.ln_post.bias")
    m = bytearray(model)
    m[post : post + 20] = b"encoder.ln_post.bia_"
    expect_error("missing tensor", info + [write("missing.bin", bytes(m))], "missing")
    expect_error("model file that does not exist", info + [os.path.join(D, "nope.bin")], "error")

    w = [os.path.join(ROOT, "gate0_run"), "wav"]
    expect_error("stereo WAV", w + [write("stereo.wav", wav_bytes(channels=2))], FFMPEG)
    expect_error("8 kHz WAV", w + [write("8k.wav", wav_bytes(rate=8000))], FFMPEG)
    expect_error("float WAV", w + [write("float.wav", wav_bytes(fmt=3, bits=32))], FFMPEG)
    expect_error("data chunk longer than the file", w + [write("claim.wav", wav_bytes(claim=1000000))], "data")
    expect_error("WAV with no data chunk", w + [write("nodata.wav", wav_bytes()[:36])], "data")
    expect_error("not a RIFF file", w + [write("junk.wav", b"hello world, not audio at all")], "RIFF")
    expect_wav("WAV with a 44-byte header", write("plain.wav", wav_bytes()), 44)
    lst = b"LIST" + struct.pack("<I", 26) + b"INFOISFT" + struct.pack("<I", 14) + b"Lavf62.3.100\0\0"
    expect_wav("WAV with a LIST chunk", write("list.wav", wav_bytes(extra=lst)), 78)
    odd = b"junk" + struct.pack("<I", 3) + b"abc\0"
    expect_wav("WAV with an odd-length chunk", write("odd.wav", wav_bytes(extra=odd)), 56)
    expect_wav("ffmpeg output (audio/1284.wav)", os.path.join(ROOT, "audio", "1284.wav"), 78)
    print(f"{sum(results)} of {len(results)} input cases passed")
    sys.exit(0 if all(results) else 1)


if __name__ == "__main__":
    main()
