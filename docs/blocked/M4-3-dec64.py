import sys, numpy as np, torch, torch.nn.functional as F
sys.path.insert(0, 'tests'); import ref_stages as R
WIN = 3000
@torch.no_grad()
def decode_half64(name, tokens, ck, cv):
    m = R.model(name, torch.float64); d, h = m.decoder, m.dims.n_text_head
    hv = lambda t: t.half().double()
    t = torch.tensor(tokens)
    x = d.token_embedding.weight[t] + d.positional_embedding[: len(tokens)]
    for l, b in enumerate(d.blocks):
        y = R._ln(x, b.attn_ln)
        k, v = hv(R._lin(y, b.attn.key)), hv(R._lin(y, b.attn.value))
        x = x + R._lin(R._attn(R._lin(y, b.attn.query), k, v, h, causal=True), b.attn.out)
        y = R._ln(x, b.cross_attn_ln)
        K = torch.from_numpy(ck[l].astype(np.float64)).transpose(0, 1).reshape(WIN // 2, -1)
        V = torch.from_numpy(cv[l].astype(np.float64)).transpose(0, 1).reshape(WIN // 2, -1)
        x = x + R._lin(R._attn(R._lin(y, b.cross_attn.query), K, V, h), b.cross_attn.out)
        y = R._ln(x, b.mlp_ln)
        x = x + R._lin(F.gelu(R._lin(y, b.mlp[0])), b.mlp[2])
    logits = R._ln(x, d.ln) @ d.token_embedding.weight.T
    return torch.log_softmax(logits, -1).numpy()
def lpo(path, shape):
    lg = np.fromfile(path, '<f4').reshape(shape).astype(np.float64)
    lp = lg - lg.max(1, keepdims=True); return lp - np.log(np.exp(lp).sum(1, keepdims=True))
for name, wav, first, row in [("base.en", "audio/1284.wav", 0, 1), ("base.en", "audio/260.wav", 24000, 2), ("small.en", "audio/1284.wav", 0, 1)]:
    w = R.Window(name, wav, first, 3000)
    ref32 = w.lp_fed().astype(np.float64)
    ref64 = decode_half64(name, w.inputs(), *w.kv_half())
    ours = lpo(f'tests/fixtures/stage/dec/{name}/fed_3/logits_{row}.bin', ref32.shape)
    for tag, a in [("fp32 ref vs fp64", ref32), ("ours vs fp64", ours), ("ours vs fp32 ref", ours if False else None)]:
        if a is None: a = ours; b = ref32
        else: b = ref64
        e = np.abs(a - b)
        print(f"{name} {wav} {tag}: max {e.max():.4g}, within 1e-3 {100*(e<=1e-3).mean():.3f}%, worst step {int(e.max(1).argmax())}")
