"""Gate 0 checker: check.py [--seed N]. Run from the repo root. (PLAN.md M0)

Runs `gate0_run enc` and `gate0_run dec` 5 times each with 2 s between runs. Each run does 25
steps, fills the output with NaN before the last one, and prints the median GPU time of steps
6 to 25. The score is the lowest median. Both need max_abs_err <= 1e-3 against FP64 NumPy.

  enc: PASS at 40 ms or less, TUNE up to 48 ms, STOP above
  dec: PASS at 3.7 ms or less, TUNE up to 5 ms, STOP above

Exit 0 only when both print PASS. The machine load and thermal state are printed first.
"""
import argparse
import os
import re
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RUNS = 5
ERR_LIMIT = 1e-3
LIMITS = {"enc": (40.0, 48.0), "dec": (3.7, 5.0)}


def fixtures(seed):
    d = os.path.join(HERE, "data", f"seed_{seed}")
    done = os.path.join(d, "done")
    if not os.path.exists(done):
        print(f"building fixtures in {d}", flush=True)
        subprocess.run([sys.executable, os.path.join(HERE, "make_fixtures.py"), d, "--seed", str(seed)], check=True)
        open(done, "w").close()
    return d


def machine_state():
    load = subprocess.run(["uptime"], capture_output=True, text=True).stdout.strip()
    therm = subprocess.run(["pmset", "-g", "therm"], capture_output=True, text=True).stdout.strip().replace("\n", " | ")
    print(f"machine: {load}")
    print(f"thermal: {therm}", flush=True)


def run(cmd):
    """Runs the harness RUNS times. Returns (lowest median, last output) or (None, error text)."""
    medians = []
    text = ""
    for i in range(RUNS):
        if i:
            time.sleep(2)
        r = subprocess.run(cmd, capture_output=True, text=True)
        text = (r.stdout + r.stderr).strip()
        m = re.search(r"median_ms ([0-9.]+) best_ms ([0-9.]+)", text)
        if r.returncode != 0 or not m:
            return None, f"{' '.join(cmd)} exited {r.returncode}: {text}"
        print(f"  run {i + 1}: {m.group(0)}", flush=True)
        medians.append(float(m.group(1)))
    return min(medians), text


def max_err(out_path, ref_path):
    out = np.fromfile(out_path, "<f4")
    ref = np.fromfile(ref_path, "<f4")
    if out.shape != ref.shape:
        return float("inf"), f"size {out.size} floats, expected {ref.size}"
    if not np.isfinite(out).all():
        return float("inf"), f"{int((~np.isfinite(out)).sum())} non-finite values"
    return float(np.abs(out.astype(np.float64) - ref).max()), ""


def verdict(name, score, err):
    good, tune = LIMITS[name]
    if score is None or not (np.isfinite(err) and err <= ERR_LIMIT) or score > tune:
        return "STOP"
    return "PASS" if score <= good else "TUNE"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    d = fixtures(a.seed)
    machine_state()
    out_dir = os.path.join(HERE, "out")
    os.makedirs(out_dir, exist_ok=True)
    results = {}
    for name in ["enc", "dec"]:
        print(f"{name}:", flush=True)
        out = os.path.join(out_dir, f"{name}.bin")
        if os.path.exists(out):
            os.remove(out)
        score, text = run(["./gate0_run", name, os.path.join(d, name), out])
        if score is None:
            print(f"  error: {text}")
            err = float("inf")
        else:
            err, why = max_err(out, os.path.join(d, name, "ref.bin"))
            if why:
                print(f"  output: {why}")
        results[name] = verdict(name, score, err)
        shown = "none" if score is None else f"{score:.3f}"
        print(f"{name} max_abs_err {err:.3g} score_ms {shown} {results[name]}", flush=True)
    sys.exit(0 if all(v == "PASS" for v in results.values()) else 1)


if __name__ == "__main__":
    main()
