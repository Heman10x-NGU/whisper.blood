"""Benchmark of PLAN.md section 10.   bash tests/py.sh bench/run_bench.py [--quick] [--models a,b]

Engines on the same ggml weights (or the same OpenAI checkpoint) and the same WAV files:
whisper.blood, whisper.cpp v1.9.6 in greedy, parallel (-p 4), and default modes, and OpenAI
whisper on the CPU in FP32 and on the Apple GPU in FP16.

Full mode: 5 rounds on base.en and 3 on small.en, speakers 1284, 1995, 260, at 30 s, 240 s, and
full length (about 476 s). The engine order reverses each round, with a 5 s rest between runs.
Each round starts with whisper.cpp greedy on 1284_240.wav; a round more than 5% slower there than
the best round is discarded. Then WER once per engine on all 5 full files. --quick runs one round
of base.en on the 30 s files with a 1 s rest and no WER, as a smoke test.

The main number is whole-process wall time. For OpenAI whisper, `transcribe()` alone is also
kept. Raw results go to bench/results/MODE-UTC.json. Exit 1 if any run fails.
"""
import argparse
import json
import os
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
CLI_DIR = os.path.join(ROOT, "vendor", "whisper.cpp", "build", "bin")
CLI = os.path.join(CLI_DIR, "whisper-cli")
OURS = os.path.join(ROOT, "whisper_blood")
SPEAKERS = ["1284", "1995", "260"]
WER_SPEAKERS = ["1284", "1320", "1995", "2094", "260"]
CLASSES = {"30s": "_30", "240s": "_240", "full": ""}
ENGINES = ["whisper.blood", "whisper.cpp greedy", "whisper.cpp parallel", "whisper.cpp default",
           "openai cpu fp32", "openai mps fp16"]


def audio(name: str) -> str:
    return os.path.join(ROOT, "audio", f"{name}.wav")


def command(engine: str, model: str, wav: str, out: str) -> list[str]:
    ggml = os.path.join(ROOT, "models", f"ggml-{model}.bin")
    cpp = [CLI, "-m", ggml, "-f", wav, "-t", "4", "-np", "-otxt", "-of", out]
    if engine == "whisper.blood":
        return [OURS, "transcribe", ggml, wav]
    if engine == "whisper.cpp greedy":
        return cpp + ["-bs", "1", "-bo", "1", "-nf", "-mc", "0"]
    if engine == "whisper.cpp parallel":
        return cpp + ["-bs", "1", "-bo", "1", "-nf", "-mc", "0", "-p", "4"]
    if engine == "whisper.cpp default":
        return cpp
    device = "cpu" if "cpu" in engine else "mps"
    return [sys.executable, os.path.abspath(__file__), "--openai-worker", model, device, wav, out + ".json"]


def run(engine: str, model: str, wav: str) -> dict:
    """One run under /usr/bin/time -l: wall time, peak memory, exit code, and the text."""
    with tempfile.TemporaryDirectory() as tmp:
        out = os.path.join(tmp, "out")
        cmd = command(engine, model, wav, out)
        t0 = time.perf_counter()
        r = subprocess.run(["/usr/bin/time", "-l"] + cmd, capture_output=True, text=True)
        wall = time.perf_counter() - t0
        rss = re.search(r"(\d+)\s+maximum resident set size", r.stderr)
        res = {"engine": engine, "model": model, "file": os.path.basename(wav), "wall_s": round(wall, 4),
               "peak_rss_bytes": int(rss.group(1)) if rss else None, "exit": r.returncode, "text": ""}
        if r.returncode != 0:
            res["error"] = r.stderr.strip()[-500:]
        elif engine == "whisper.blood":
            res["text"] = r.stdout
        elif engine.startswith("whisper.cpp"):
            res["text"] = open(out + ".txt").read()
        else:
            w = json.load(open(out + ".json"))
            res["text"], res["transcribe_s"] = w["text"], round(w["transcribe_s"], 4)
        return res


def openai_worker(model: str, device: str, wav: str, out: str) -> None:
    import wave

    import numpy as np
    import whisper

    m = whisper.load_model(model, device=device, download_root=os.path.join(ROOT, "models"))
    pcm = np.frombuffer(wave.open(wav).readframes(-1), np.int16).astype(np.float32) / 32768.0
    t0 = time.perf_counter()
    r = whisper.transcribe(m, pcm, temperature=0.0, condition_on_previous_text=False, language="en",
                           fp16=device != "cpu")
    json.dump({"text": r["text"], "transcribe_s": time.perf_counter() - t0}, open(out, "w"))


def sh(cmd: list[str]) -> str:
    return subprocess.run(cmd, capture_output=True, text=True).stdout.strip()


def machine() -> dict:
    return {"cpu": sh(["sysctl", "-n", "machdep.cpu.brand_string"]), "memory_bytes": int(sh(["sysctl", "-n", "hw.memsize"])),
            "macos": sh(["sw_vers", "-productVersion"]), "power": sh(["pmset", "-g", "batt"]).splitlines()[0:1]}


def state() -> dict:
    return {"utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "load": os.getloadavg(),
            "therm": " | ".join(l.strip() for l in sh(["pmset", "-g", "therm"]).splitlines() if l.strip())}


def cli_size() -> dict:
    """whisper-cli plus every non-system library it loads, following @rpath."""
    seen, todo = {}, [CLI]
    while todo:
        path = os.path.realpath(todo.pop())
        if path in seen:
            continue
        seen[path] = os.path.getsize(path)
        for line in sh(["otool", "-L", path]).splitlines()[1:]:
            dep = line.strip().split(" ")[0]
            if dep.startswith("@rpath/"):
                todo.append(os.path.join(CLI_DIR, dep[len("@rpath/"):]))
    return {"bytes": sum(seen.values()), "files": {os.path.basename(k): v for k, v in sorted(seen.items())}}


def python_size() -> int:
    """Every site-packages folder on this interpreter's import path, plus the interpreter's own files."""
    roots = {os.path.realpath(p) for p in sys.path if p.endswith("site-packages") and os.path.isdir(p)}
    roots.add(os.path.realpath(sys.base_prefix))
    total, seen = 0, set()
    for root in roots:
        for d, _, files in os.walk(root):
            for f in files:
                p = os.path.join(d, f)
                st = os.lstat(p)
                if not os.path.islink(p) and (st.st_dev, st.st_ino) not in seen:
                    seen.add((st.st_dev, st.st_ino))
                    total += st.st_size
    return total


def startup(engines: list[str], warm: int, rest: float) -> dict:
    """jfk.wav with base.en: the first launch of a fresh copy of our binary, then warm launches."""
    out = {}
    with tempfile.TemporaryDirectory() as tmp:
        fresh = os.path.join(tmp, "whisper_blood")
        shutil.copy2(OURS, fresh)
        ggml = os.path.join(ROOT, "models", "ggml-base.en.bin")
        t0 = time.perf_counter()
        r = subprocess.run([fresh, "transcribe", ggml, audio("jfk")], capture_output=True)
        out["whisper.blood first launch of a fresh copy"] = {"wall_s": round(time.perf_counter() - t0, 4), "exit": r.returncode}
    for e in engines:
        runs = []
        for _ in range(warm):
            runs.append(run(e, "base.en", audio("jfk")))
            time.sleep(rest)
        walls = [x["wall_s"] for x in runs]
        out[e] = {"median_s": statistics.median(walls), "min_s": min(walls), "max_s": max(walls), "runs": walls,
                  "failed": sum(x["exit"] != 0 for x in runs)}
    return out


def wer(model: str, engines: list[str], rest: float) -> dict:
    import whisper.normalizers

    norm = whisper.normalizers.EnglishTextNormalizer()
    out = {}
    for e in engines:
        words = errors = 0
        per = {}
        for sp in WER_SPEAKERS:
            r = run(e, model, audio(sp))
            truth = norm(open(os.path.join(ROOT, "audio", f"{sp}.txt")).read()).split()
            hyp = norm(r["text"]).split()
            n = edits(truth, hyp)
            words, errors = words + len(truth), errors + n
            per[sp] = {"wer_pct": round(100 * n / len(truth), 3), "wall_s": r["wall_s"], "exit": r["exit"]}
            print(f"  WER {model} {e} {sp}: {per[sp]['wer_pct']:.2f}% ({r['wall_s']:.2f} s)", flush=True)
            time.sleep(rest)
        out[e] = {"wer_pct": round(100 * errors / max(words, 1), 3), "words": words, "files": per}
    return out


def edits(ref: list[str], hyp: list[str]) -> int:
    prev = list(range(len(hyp) + 1))
    for i, r in enumerate(ref, 1):
        cur = [i] + [0] * len(hyp)
        for j, h in enumerate(hyp, 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (r != h))
        prev = cur
    return prev[-1]


def bench_model(model: str, rounds: int, classes: list[str], engines: list[str], rest: float, canary: str) -> dict:
    res = []
    for k in range(rounds):
        st = state()
        print(f"{model} round {k + 1} of {rounds}: load {st['load'][0]:.2f}, {st['therm']}", flush=True)
        c = run("whisper.cpp greedy", model, audio(canary))
        time.sleep(rest)
        order = engines if k % 2 == 0 else engines[::-1]
        runs = []
        for e in order:
            for cl in classes:
                for sp in SPEAKERS:
                    r = run(e, model, audio(sp + CLASSES[cl]))
                    r["class"] = cl
                    r.pop("text")
                    runs.append(r)
                    print(f"  {e:22s} {r['file']:14s} {r['wall_s']:7.2f} s" + (f"  FAILED: {r.get('error', '')[-200:]}" if r["exit"] else ""), flush=True)
                    time.sleep(rest)
        res.append({"round": k + 1, "state": st, "canary_s": c["wall_s"], "canary_exit": c["exit"], "runs": runs})
    best = min(r["canary_s"] for r in res)
    for r in res:
        r["kept"] = r["canary_s"] <= 1.05 * best
    return {"rounds": res, "discarded": sum(not r["kept"] for r in res), "summary": summary(res, classes, engines)}


def summary(rounds: list[dict], classes: list[str], engines: list[str]) -> dict:
    """Per engine and file class: the median and range over kept rounds of the total over the 3 files."""
    kept = [r for r in rounds if r["kept"]]
    out = {}
    for cl in classes:
        out[cl] = {}
        for e in engines:
            totals = [sum(x["wall_s"] for x in r["runs"] if x["engine"] == e and x["class"] == cl) for r in kept]
            rss = [x["peak_rss_bytes"] for r in kept for x in r["runs"] if x["engine"] == e and x["class"] == cl and x["peak_rss_bytes"]]
            inner = [sum(x.get("transcribe_s", 0) for x in r["runs"] if x["engine"] == e and x["class"] == cl) for r in kept]
            out[cl][e] = {"median_s": round(statistics.median(totals), 3), "min_s": round(min(totals), 3), "max_s": round(max(totals), 3),
                          "peak_rss_mb": round(max(rss) / 2**20, 1) if rss else None}
            if e.startswith("openai"):
                out[cl][e]["transcribe_only_median_s"] = round(statistics.median(inner), 3)
        ours = out[cl]["whisper.blood"]["median_s"]
        for e in engines[1:]:
            out[cl][e]["times_slower_than_whisper_blood"] = round(out[cl][e]["median_s"] / ours, 2)
    return out


def print_summary(model: str, b: dict, w: dict | None) -> None:
    print(f"\n{model}: {len(b['rounds']) - b['discarded']} rounds kept, {b['discarded']} discarded (canary more than 5% slow)")
    for cl, rows in b["summary"].items():
        print(f"  {cl} files, total of 3 (median, range, x whisper.blood, peak MB" + (", WER" if w and cl == "full" else "") + ")")
        for e, s in rows.items():
            x = s.get("times_slower_than_whisper_blood", 1.0)
            extra = f", transcribe() {s['transcribe_only_median_s']:.2f} s" if "transcribe_only_median_s" in s else ""
            wer_s = f", WER {w[e]['wer_pct']:.2f}%" if w and cl == "full" else ""
            print(f"    {e:22s} {s['median_s']:7.2f} s  [{s['min_s']:.2f}, {s['max_s']:.2f}]  {x:5.2f}x  {s['peak_rss_mb']} MB{extra}{wer_s}")


def save(report: dict) -> str:
    os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
    path = os.path.join(HERE, "results", f"{report['mode']}-{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}.json")
    json.dump(report, open(path, "w"), indent=1)
    print(f"\nraw results: {os.path.relpath(path, ROOT)}")
    return path


def main() -> None:
    if len(sys.argv) > 1 and sys.argv[1] == "--openai-worker":
        openai_worker(*sys.argv[2:6])
        return
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--models", default="base.en,small.en")
    ap.add_argument("--skip-wer", action="store_true")
    ap.add_argument("--wer-only", action="store_true", help="only the WER pass, for a run split in two")
    a = ap.parse_args()
    quick = a.quick
    models = ["base.en"] if quick else a.models.split(",")
    rest = 1.0 if quick else 5.0
    classes = ["30s"] if quick else list(CLASSES)
    for p in (OURS, CLI):
        if not os.path.exists(p):
            sys.exit(f"missing {p}: build it first (README.md)")
    report = {"mode": "quick" if quick else "full", "machine": machine(), "start": state(),
              "binary_size": {"whisper_blood_bytes": os.path.getsize(OURS), "whisper_cli": cli_size(),
                              "python_site_packages_bytes": python_size()}}
    print(f"binary size: whisper_blood {report['binary_size']['whisper_blood_bytes']:,} bytes, whisper-cli with libraries "
          f"{report['binary_size']['whisper_cli']['bytes']:,} bytes, Python packages {report['binary_size']['python_site_packages_bytes']:,} bytes", flush=True)
    if a.wer_only:
        report["mode"] = "wer"
        report["models"] = {m: {"wer": wer(m, ENGINES, rest)} for m in models}
        for m, r in report["models"].items():
            for e, w in r["wer"].items():
                print(f"{m} {e}: WER {w['wer_pct']:.2f}% over {w['words']} words")
        report["end"] = state()
        save(report)
        failed = sum(f["exit"] != 0 for r in report["models"].values() for w in r["wer"].values() for f in w["files"].values())
        print(f"{'ok  ' if failed == 0 else 'FAIL'} {failed} failed runs")
        sys.exit(1 if failed else 0)
    report["startup"] = startup(ENGINES, 3 if quick else 10, rest)
    for e, s in report["startup"].items():
        print(f"startup {e}: " + (f"{s['wall_s']:.3f} s" if "wall_s" in s else f"median {s['median_s']:.3f} s [{s['min_s']:.3f}, {s['max_s']:.3f}]"), flush=True)
    report["models"] = {}
    for m in models:
        rounds = 1 if quick else (5 if m == "base.en" else 3)
        b = bench_model(m, rounds, classes, ENGINES, rest, "1284_30" if quick else "1284_240")
        w = None if quick or a.skip_wer else wer(m, ENGINES, rest)
        report["models"][m] = {"bench": b, "wer": w}
        print_summary(m, b, w)
    report["end"] = state()
    path = save(report)
    failed = sum(r["exit"] != 0 for mm in report["models"].values() for rd in mm["bench"]["rounds"] for r in rd["runs"])
    failed += sum(s.get("failed", 0) + int((s.get("exit") or 0) != 0) for s in report["startup"].values())
    print(f"{'ok  ' if failed == 0 else 'FAIL'} {failed} failed runs")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
