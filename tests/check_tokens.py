"""Token checks.

  check_tokens.py greedy NAME...          M4 (PLAN.md M4)
  check_tokens.py lanes NAME WAV...       M5 (PLAN.md M5, "Token rule")

greedy runs `gate0_run greedy MODEL DIR`. DIR/rows.txt has one line per row, "slot WAV FIRST N".
Each window is encoded into its slot, then all rows decode greedily together. DIR/out.txt has one
line per row: "avg_logprob_bits no_speech_bits hit_limit TOKEN...", where the bits are the f32 as
a u32 and the tokens leave out the start and end tokens. It also prints
"step_ms median X best Y steps Z", the wall time of a step while every row is active.
  1. jfk.wav alone: tokens equal tests/expected/lanes_NAME_jfk.json exactly, avg_logprob within 1e-3.
  2. 8 copies of jfk.wav in slots 0 to 7: 8 identical token lists, equal to the expected ones.
  3. Two windows A and B in slots 3 and 5, then B and A in slots 3 and 5: the outputs swap exactly.
  4. base.en only: 8 rows of 8 different long-file windows. Step median 4.5 ms or less.

lanes runs `./whisper_blood transcribe MODEL WAV --json` for each WAV and compares with
tests/expected/lanes_NAME_BASE.json from tests/ref_lanes.py. The lanes and their cut points must
match exactly. Windows are compared lane by lane, in order. A window passes if all token IDs match.
It also passes if, at the first difference, the reference's two best choices are less than 0.02
apart in log-probability and ours is the second; the gap between "timestamp" and "text" in step 2
of pick counts as such a choice. At most 1 window in 20 may use this path, over all WAVs given.
After such a window, the rest of that lane is not compared. Exit 1 on any failure.
"""
import json
import os
import re
import shutil
import subprocess
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import ref_stages as R  # noqa: E402

RUN = os.path.join(ROOT, "gate0_run")
TB, EOT, LAST_TS, VOCAB = 50363, 50256, 51863, 51864
TIE = 0.02
SUPPRESS = [1, 2, 7, 8, 9, 10, 14, 25, 26, 27, 28, 29, 31, 58, 59, 60, 61, 62, 63, 90, 91, 92, 93, 357, 366, 438, 532, 685,
            705, 796, 930, 1058, 1220, 1267, 1279, 1303, 1343, 1377, 1391, 1635, 1782, 1875, 2162, 2361, 2488, 3467, 4008,
            4211, 4600, 4808, 5299, 5855, 6329, 7203, 9609, 9959, 10563, 10786, 11420, 11709, 11907, 13163, 13697, 13700,
            14808, 15306, 16410, 16791, 17992, 19203, 19510, 20724, 22305, 22935, 27007, 30109, 30420, 33409, 34949,
            40283, 40493, 40549, 47282, 49146, 50257, 50357, 50358, 50359, 50360, 50361, 50362]
LONG = [("audio/1284.wav", 0), ("audio/1284.wav", 9000), ("audio/1320.wav", 3000), ("audio/1995.wav", 12000),
        ("audio/2094.wav", 6000), ("audio/260.wav", 24000), ("audio/260.wav", 30000), ("audio/1320.wav", 42000)]
results = []


def note(ok, text):
    results.append(ok)
    print(f"{'ok  ' if ok else 'FAIL'} {text}", flush=True)


def expected(name, base):
    return json.load(open(os.path.join(HERE, "expected", f"lanes_{name}_{base}.json")))


def greedy_run(name, rows, tag):
    d = os.path.join(HERE, "fixtures", "greedy", name, tag)
    shutil.rmtree(d, ignore_errors=True)
    os.makedirs(d)
    open(os.path.join(d, "rows.txt"), "w").write("".join(f"{s} {os.path.join(ROOT, w)} {f} {n}\n" for s, w, f, n in rows))
    r = subprocess.run([RUN, "greedy", os.path.join(ROOT, "models", f"ggml-{name}.bin"), d], capture_output=True, text=True)
    text = (r.stdout + r.stderr).strip()
    if r.returncode != 0:
        raise RuntimeError(f"gate0_run greedy exited {r.returncode}: {text[-600:]}")
    out = []
    for line in open(os.path.join(d, "out.txt")):
        f = [int(x) for x in line.split()]
        lp, ns = np.array(f[:2], np.uint32).view(np.float32)
        out.append(dict(avg_logprob=float(lp), no_speech=float(ns), hit_limit=f[2], tokens=f[3:]))
    m = re.search(r"step_ms median ([0-9.]+) best ([0-9.]+) steps (\d+)", text)
    return out, (m.groups() if m else None)


def greedy(name):
    exp = expected(name, "jfk")["windows"][0]
    jfk = ("audio/jfk.wav", 0, 1100)
    try:
        out, _ = greedy_run(name, [(0, *jfk)], "one")
        o = out[0]
        ok = o["tokens"] == exp["tokens"] and abs(o["avg_logprob"] - exp["avg_logprob"]) <= 1e-3
        note(ok, f"greedy {name} jfk.wav: tokens {'match' if o['tokens'] == exp['tokens'] else o['tokens']}, "
                 f"avg_logprob {o['avg_logprob']:.4f} (expected {exp['avg_logprob']:.4f}), no_speech {o['no_speech']:.4f}")
        out, _ = greedy_run(name, [(s, *jfk) for s in range(8)], "eight")
        ok = len(out) == 8 and all(o["tokens"] == exp["tokens"] for o in out)
        note(ok, f"greedy {name} 8 copies of jfk.wav in slots 0 to 7 give 8 identical, expected token lists")
        a, b = ("audio/1284.wav", 0, 3000), ("audio/260.wav", 24000, 3000)
        one, _ = greedy_run(name, [(3, *a), (5, *b)], "ab")
        two, _ = greedy_run(name, [(3, *b), (5, *a)], "ba")
        ok = len(one) == 2 and len(two) == 2 and one[0]["tokens"] == two[1]["tokens"] and one[1]["tokens"] == two[0]["tokens"]
        ok = ok and one[0]["tokens"] != one[1]["tokens"]
        note(ok, f"greedy {name} swapping two windows between slots 3 and 5 swaps exactly their outputs")
        if name == "base.en":
            _, t = greedy_run(name, [(s, w, f, 3000) for s, (w, f) in enumerate(LONG)], "speed")
            if t is None:
                note(False, f"greedy {name} speed: no step_ms in output")
            else:
                ok = float(t[0]) <= 4.5
                note(ok, f"greedy {name} speed: 8-row step median {t[0]} ms, best {t[1]} ms over {t[2]} steps, gate 4.5 ms")
    except RuntimeError as e:
        note(False, f"greedy {name}: {e}")


def ranges(sampled):
    """PLAN.md section 6.2: (text_lo, text_hi, ts_lo, ts_hi) from the tokens sampled so far."""
    if not sampled:
        return 0, 0, TB, TB + 51
    stamps = [t for t in sampled if t >= TB]
    if sampled[-1] >= TB:
        if len(sampled) == 1 or sampled[-2] >= TB:
            return 0, TB, 0, 0
        return EOT, TB, sampled[-1], VOCAB
    return 0, TB, (stamps[-1] + 1) if stamps else TB, VOCAB


def tie_ok(name, wav, win, k, ours_tok):
    """True when, at step k of window `win`, the reference's two best choices are within TIE and
    ours is the second (PLAN.md M5)."""
    pcm = R.read_pcm(wav)
    mel = R.window32(pcm, win["first_frame"], win["n_frames"])
    m = R.model(name)
    with torch.no_grad():
        xa = m.encoder(torch.from_numpy(mel)[None])
        logits = m.decoder(torch.tensor([[R.SOT] + win["tokens"][:k]]), xa)[0, -1].double().numpy()
    logits[SUPPRESS] = -np.inf
    tlo, thi, slo, shi = ranges(win["tokens"][:k])
    text = np.full(VOCAB, -np.inf)
    text[tlo:thi] = logits[tlo:thi]
    ts = np.full(VOCAB, -np.inf)
    ts[slo:shi] = logits[slo:shi]
    ts_lse = np.logaddexp.reduce(ts)
    mt = text.max()
    ref_tok = win["tokens"][k] if k < len(win["tokens"]) else EOT
    ours_is_ts = ours_tok >= TB
    ref_is_ts = ref_tok >= TB
    if ours_is_ts != ref_is_ts:
        best_of_ours = int(np.argmax(ts if ours_is_ts else text))
        gap = abs(ts_lse - mt)
        return gap < TIE and best_of_ours == ours_tok, f"timestamp-text gap {gap:.4f}"
    cat = ts if ref_is_ts else text
    order = np.argsort(-cat, kind="stable")
    gap = cat[order[0]] - cat[order[1]]
    return gap < TIE and int(order[1]) == ours_tok and int(order[0]) == ref_tok, f"top-2 gap {gap:.4f}"


def lanes(name, wavs):
    compared = ties = 0
    for wav in wavs:
        base = os.path.splitext(os.path.basename(wav))[0]
        ref = expected(name, base)
        r = subprocess.run([os.path.join(ROOT, "whisper_blood"), "transcribe", os.path.join(ROOT, "models", f"ggml-{name}.bin"),
                            os.path.join(ROOT, wav), "--json"], capture_output=True, text=True)
        if r.returncode != 0:
            note(False, f"lanes {name} {wav}: exit {r.returncode}: {r.stderr.strip()[-400:]}")
            continue
        ours = json.loads(r.stdout)
        by_lane = lambda ws: {l: [w for w in ws if w["lane"] == l] for l in sorted({w["lane"] for w in ws})}
        rl, ol = by_lane(ref["windows"]), by_lane(ours["windows"])
        cuts_r = [rl[l][0]["first_frame"] for l in rl]
        cuts_o = [ol[l][0]["first_frame"] for l in ol]
        note(cuts_r == cuts_o, f"lanes {name} {wav}: cut points ours {cuts_o}, reference {cuts_r}")
        if cuts_r != cuts_o:
            continue
        bad = 0
        for l in rl:
            for i, w in enumerate(rl[l]):
                if i >= len(ol[l]):
                    print(f"     lane {l} window {i}: missing from our output")
                    bad += 1
                    break
                o = ol[l][i]
                compared += 1
                if (o["first_frame"], o["n_frames"]) != (w["first_frame"], w["n_frames"]):
                    print(f"     lane {l} window {i}: ours frames {o['first_frame']}+{o['n_frames']}, "
                          f"reference {w['first_frame']}+{w['n_frames']}")
                    bad += 1
                    break
                if o["tokens"] == w["tokens"]:
                    continue
                k = next((j for j, (a, b) in enumerate(zip(o["tokens"], w["tokens"])) if a != b),
                         min(len(o["tokens"]), len(w["tokens"])))
                ours_tok = o["tokens"][k] if k < len(o["tokens"]) else EOT
                ok, why = tie_ok(name, os.path.join(ROOT, wav), w, k, ours_tok)
                print(f"     lane {l} window {i} (frame {w['first_frame']}): first difference at token {k}, "
                      f"ours {ours_tok}, reference {w['tokens'][k] if k < len(w['tokens']) else EOT}, {why}: "
                      f"{'near tie, passes' if ok else 'NOT a near tie'}")
                if ok:
                    ties += 1
                else:
                    bad += 1
                break
            if len(ol[l]) > len(rl[l]) and all(a["tokens"] == b["tokens"] for a, b in zip(ol[l], rl[l])):
                print(f"     lane {l}: {len(ol[l])} windows, reference {len(rl[l])}")
                bad += 1
        note(bad == 0, f"lanes {name} {wav}: {len(ref['windows'])} reference windows, {bad} failures")
    note(ties * 20 <= compared, f"lanes {name}: {ties} near-tie windows of {compared} compared (at most 1 in 20)")


def main():
    if len(sys.argv) < 3 or sys.argv[1] not in ("greedy", "lanes"):
        sys.exit(__doc__)
    if sys.argv[1] == "greedy":
        for name in sys.argv[2:]:
            greedy(name)
    else:
        lanes(sys.argv[2], sys.argv[3:])
    print(f"{sum(results)} of {len(results)} token checks passed")
    sys.exit(0 if results and all(results) else 1)


if __name__ == "__main__":
    main()
