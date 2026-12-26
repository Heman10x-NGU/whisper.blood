"""Stage references (PLAN.md section 8, "Numerical parity limits"). Imported by the checkers.

- mel64: OpenAI's log_mel_spectrogram(audio, 80, padding=480000) redone in NumPy FP64.
- energy: the exact integer energy of each 10 ms frame.
- window32: OpenAI's own FP32 mel for one window, as ref_lanes.py builds it. Every "fed" stage
  starts from this, so all engines see the same input.
- enc64: the encoder in FP64, written out by hand because whisper's LayerNorm casts to FP32.
- Window.fp32: OpenAI's FP32 model on the CPU. Gives the greedy tokens, the cross-attention K and
  V rounded to half, log-probabilities from a decoder whose self and cross K and V are rounded to
  half ("fed"), and log-probabilities from OpenAI's own decoder with no rounding ("chain").

Results are cached under tests/fixtures/ref/. All arrays are row-major.
"""
import json
import os
import wave

import numpy as np
import torch
import torch.nn.functional as F
import whisper

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
CACHE = os.path.join(HERE, "fixtures", "ref")
SOT = 50257
WIN = 3000
_models = {}


def read_pcm(path):
    w = wave.open(path)
    assert w.getnchannels() == 1 and w.getsampwidth() == 2 and w.getframerate() == 16000, path
    return np.frombuffer(w.readframes(-1), np.int16)


def model(name, dtype=torch.float32):
    key = (name, dtype)
    if key not in _models:
        m = whisper.load_model(name, device="cpu", download_root=os.path.join(ROOT, "models"))
        _models[key] = m.to(dtype).eval()
    return _models[key]


def energy(pcm):
    n = len(pcm) // 160
    return (pcm[: n * 160].astype(np.int64).reshape(n, 160) ** 2).sum(1)


def mel64(pcm):
    """Returns (logmel [frames, 80], normalized [frames, 80], gmax) in FP64 for the first
    len(pcm) // 160 frames, with gmax taken over every frame OpenAI computes."""
    filters = whisper.audio.mel_filters("cpu", 80).numpy().astype(np.float64)
    audio = np.concatenate([pcm.astype(np.float64) / 32768.0, np.zeros(480000)])
    padded = np.pad(audio, 200, mode="reflect")
    n_all = len(audio) // 160  # torch.stft gives one more frame, and OpenAI drops it
    hann = 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(400) / 400)
    logs = np.empty((n_all, 80))
    for a in range(0, n_all, 4096):
        b = min(n_all, a + 4096)
        idx = 160 * np.arange(a, b)[:, None] + np.arange(400)[None, :]
        spec = np.fft.rfft(padded[idx] * hann, axis=1)
        power = spec.real ** 2 + spec.imag ** 2
        logs[a:b] = np.log10(np.maximum(power @ filters.T, 1e-10))
    gmax = logs.max()
    n = len(pcm) // 160
    log = logs[:n]
    return log, (np.maximum(log, gmax - 8.0) + 4.0) / 4.0, gmax


def window32(pcm, first, n_frames):
    """OpenAI's FP32 mel for one window, [80, 3000] float32, exactly as ref_lanes.py builds it."""
    mel = whisper.log_mel_spectrogram(torch.from_numpy(pcm.astype(np.float32) / 32768.0), 80, padding=480000)
    return whisper.pad_or_trim(mel[:, first : first + n_frames], WIN).numpy().astype(np.float32)


def x1_of(mel):
    """The conv1 input as our mel_window writes it: [3000, 256], column 3c + j = mel[c][t + j - 1]."""
    m = np.pad(mel.astype(np.float32), ((0, 0), (1, 1)))
    x = np.zeros((WIN, 256), np.float32)
    for j in range(3):
        x[:, j : 240 : 3] = m[:, j : j + WIN].T
    return x


def _ln(x, mod):
    return F.layer_norm(x, (x.shape[-1],), mod.weight.to(x.dtype), mod.bias.to(x.dtype), 1e-5)


def _lin(x, mod):
    return F.linear(x, mod.weight.to(x.dtype), None if mod.bias is None else mod.bias.to(x.dtype))


def _attn(q, k, v, n_head, causal=False):
    """softmax(q k / 8) v with 64-wide heads. q [T, D], k and v [S, D]."""
    T, D = q.shape
    q = q.view(T, n_head, 64).transpose(0, 1)
    k = k.view(-1, n_head, 64).transpose(0, 1)
    v = v.view(-1, n_head, 64).transpose(0, 1)
    s = (q @ k.transpose(1, 2)) / 8.0
    if causal:
        s = s + torch.full((T, T), float("-inf"), dtype=s.dtype).triu(1)
    return (torch.softmax(s, -1) @ v).transpose(0, 1).reshape(T, D)


@torch.no_grad()
def enc64(name, mel):
    """FP64 encoder on mel [80, 3000]. Returns (conv stem [1500, d], output [1500, d])."""
    m = model(name).encoder
    x = torch.from_numpy(mel.astype(np.float64))[None]
    x = F.gelu(F.conv1d(x, m.conv1.weight.double(), m.conv1.bias.double(), padding=1))
    x = F.gelu(F.conv1d(x, m.conv2.weight.double(), m.conv2.bias.double(), stride=2, padding=1))
    conv = x[0].T.contiguous()
    x = conv + m.positional_embedding.double()
    h = model(name).dims.n_audio_head
    for b in m.blocks:
        y = _ln(x, b.attn_ln)
        x = x + _lin(_attn(_lin(y, b.attn.query), _lin(y, b.attn.key), _lin(y, b.attn.value), h), b.attn.out)
        y = _ln(x, b.mlp_ln)
        x = x + _lin(F.gelu(_lin(y, b.mlp[0])), b.mlp[2])
    return conv.numpy(), _ln(x, m.ln_post).numpy()


@torch.no_grad()
def cross_kv(name, xa, dtype):
    """Cross-attention K and V of every decoder layer from encoder output xa [1500, d].
    Returns two arrays [L, 1500, d]."""
    x = torch.from_numpy(np.asarray(xa)).to(dtype)
    blocks = model(name).decoder.blocks
    k = torch.stack([_lin(x, b.cross_attn.key) for b in blocks])
    v = torch.stack([_lin(x, b.cross_attn.value) for b in blocks])
    return k.numpy(), v.numpy()


def heads(kv, n_head):
    """[L, 1500, d] to the cache layout [L, H, 1500, 64]."""
    L, T, D = kv.shape
    return np.ascontiguousarray(kv.reshape(L, T, n_head, 64).transpose(0, 2, 1, 3))


def _half(t):
    return t.half().float()


@torch.no_grad()
def decode_half(name, tokens, ck, cv):
    """FP32 decoder over the input tokens, with every self and cross K and V rounded to half.
    ck and cv are [L, H, 1500, 64] float16. Returns log-probabilities [T, n_vocab] float32."""
    m = model(name)
    d, h = m.decoder, m.dims.n_text_head
    t = torch.tensor(tokens)
    x = d.token_embedding.weight[t] + d.positional_embedding[: len(tokens)]
    for l, b in enumerate(d.blocks):
        y = _ln(x, b.attn_ln)
        k, v = _half(_lin(y, b.attn.key)), _half(_lin(y, b.attn.value))
        x = x + _lin(_attn(_lin(y, b.attn.query), k, v, h, causal=True), b.attn.out)
        y = _ln(x, b.cross_attn_ln)
        K = torch.from_numpy(ck[l].astype(np.float32)).transpose(0, 1).reshape(WIN // 2, -1)
        V = torch.from_numpy(cv[l].astype(np.float32)).transpose(0, 1).reshape(WIN // 2, -1)
        x = x + _lin(_attn(_lin(y, b.cross_attn.query), K, V, h), b.cross_attn.out)
        y = _ln(x, b.mlp_ln)
        x = x + _lin(F.gelu(_lin(y, b.mlp[0])), b.mlp[2])
    logits = _ln(x, d.ln) @ d.token_embedding.weight.T
    return torch.log_softmax(logits.double(), -1).float().numpy()


@torch.no_grad()
def decode_fp32(name, tokens, xa):
    """OpenAI's own FP32 decoder, no rounding. Returns log-probabilities [T, n_vocab] float32."""
    m = model(name)
    logits = m.decoder(torch.tensor([tokens]), torch.from_numpy(xa)[None])[0]
    return torch.log_softmax(logits.double(), -1).float().numpy()


class Window:
    """References for one window of one file, cached on disk."""

    def __init__(self, name, wav, first, n_frames):
        self.name, self.wav, self.first, self.n_frames = name, wav, first, n_frames
        base = os.path.splitext(os.path.basename(wav))[0]
        self.dir = os.path.join(CACHE, name, f"{base}_{first}_{n_frames}")
        os.makedirs(self.dir, exist_ok=True)

    def _get(self, key, make):
        path = os.path.join(self.dir, key + ".npy")
        if not os.path.exists(path):
            np.save(path + ".tmp.npy", make())
            os.replace(path + ".tmp.npy", path)
        return np.load(path)

    def mel(self):
        return self._get("mel", lambda: window32(read_pcm(self.wav), self.first, self.n_frames))

    def enc64(self):
        conv = self._get("conv64", lambda: enc64(self.name, self.mel())[0])
        return conv, self._get("enc64", lambda: enc64(self.name, self.mel())[1])

    def kv64(self):
        """Cross K and V in FP64 from the FP64 encoder output, [L, 1500, d] each."""
        return (self._get("ck64", lambda: cross_kv(self.name, self.enc64()[1], torch.float64)[0]),
                self._get("cv64", lambda: cross_kv(self.name, self.enc64()[1], torch.float64)[1]))

    def xa32(self):
        return self._get("xa32", lambda: model(self.name).encoder(torch.from_numpy(self.mel())[None])[0].detach().numpy())

    def greedy(self):
        """OpenAI's whisper.decode on this window: {tokens, avg_logprob, no_speech}."""
        path = os.path.join(self.dir, "greedy.json")
        if not os.path.exists(path):
            opt = whisper.DecodingOptions(language="en", fp16=False)
            r = whisper.decode(model(self.name), torch.from_numpy(self.mel()), opt)
            json.dump(dict(tokens=r.tokens, avg_logprob=r.avg_logprob, no_speech=r.no_speech_prob), open(path, "w"))
        return json.load(open(path))

    def inputs(self):
        """Teacher-forced decoder inputs: the start token, then OpenAI's greedy tokens."""
        return [SOT] + self.greedy()["tokens"]

    def kv_half(self):
        """Cross K and V from the FP32 encoder, rounded to half, in cache layout [L, H, 1500, 64]."""
        h = model(self.name).dims.n_text_head
        make = lambda i: heads(cross_kv(self.name, self.xa32(), torch.float32)[i], h).astype(np.float16)
        return self._get("ckh", lambda: make(0)), self._get("cvh", lambda: make(1))

    def lp_fed(self):
        return self._get("lp_fed", lambda: decode_half(self.name, self.inputs(), *self.kv_half()))

    def lp_chain(self):
        return self._get("lp_chain", lambda: decode_fp32(self.name, self.inputs(), self.xa32()))
