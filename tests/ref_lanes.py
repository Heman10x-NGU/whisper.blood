"""Reference for the lanes algorithm: OpenAI's model and OpenAI's own decode(), our window schedule."""
import json, sys, wave
import numpy as np, torch, whisper

TB, EOT, WIN = 50363, 50256, 3000  # first timestamp token, end of text, frames per window


def cuts(pcm, max_lanes):
    n = len(pcm) // 160  # frames of 10 ms
    e = (pcm[: n * 160].astype(np.int64).reshape(n, 160) ** 2).sum(1)
    pad = np.concatenate([np.zeros(10, np.int64), e, np.zeros(9, np.int64)])
    smooth = np.convolve(pad, np.ones(20, np.int64), "valid")  # smooth[i] = sum of e[i-10 .. i+9]
    lanes = max(1, min(max_lanes, n // WIN))
    mids = [n * i // lanes for i in range(1, lanes)]
    return [0] + [m - 500 + int(np.argmin(smooth[m - 500 : m + 500])) for m in mids] + [n]


def apply_window(lane, size, r):
    """OpenAI's seek rule. Appends (start_s, end_s, tokens) segments and moves lane['seek']."""
    t, t0 = r.tokens, lane["seek"] * 0.01
    if r.no_speech_prob > 0.6 and r.avg_logprob < -1.0:
        lane["seek"] += size
        return
    ts = [x >= TB for x in t]
    single_end = ts[-2:] == [False, True]
    ends = [i for i in range(1, len(t)) if ts[i] and ts[i - 1]]
    if ends:
        if single_end: ends.append(len(t))
        a = 0
        for b in ends:
            part = t[a:b]
            lane["segments"].append((t0 + (part[0] - TB) * 0.02, t0 + (part[-1] - TB) * 0.02, [x for x in part if x < EOT]))
            a = b
        lane["seek"] += size if single_end else max((t[a - 1] - TB) * 2, 1)
    else:
        stamps = [x for x in t if x >= TB]
        dur = (stamps[-1] - TB) * 0.02 if stamps and stamps[-1] != TB else size * 0.01
        lane["segments"].append((t0, t0 + dur, [x for x in t if x < EOT]))
        lane["seek"] += size


def transcribe(model, pcm, max_lanes=8):
    mel = whisper.log_mel_spectrogram(torch.from_numpy(pcm.astype(np.float32) / 32768.0), 80, padding=480000)
    opt, c, windows = whisper.DecodingOptions(language="en", fp16=False), cuts(pcm, max_lanes), []
    lanes = [dict(id=i, seek=c[i], end=c[i + 1], segments=[]) for i in range(len(c) - 1)]
    while live := [l for l in lanes if l["seek"] < l["end"]]:  # one round
        spans = [(l["seek"], min(WIN, l["end"] - l["seek"])) for l in live]
        mels = torch.stack([whisper.pad_or_trim(mel[:, s : s + k], WIN) for s, k in spans])
        for l, (s, k), r in zip(live, spans, whisper.decode(model, mels, opt)):
            windows.append(dict(lane=l["id"], first_frame=s, n_frames=k, tokens=r.tokens, avg_logprob=r.avg_logprob, no_speech=r.no_speech_prob))
            apply_window(l, k, r)
    return windows, [s for l in lanes for s in l["segments"]]


if __name__ == "__main__":
    name, root, wav, out = sys.argv[1:5]
    model = whisper.load_model(name, device="cpu", download_root=root).float()
    pcm = np.frombuffer(wave.open(wav).readframes(-1), np.int16)
    windows, segments = transcribe(model, pcm)
    json.dump(dict(windows=windows, segments=segments), open(out, "w"))
