"""Offline wall time and strict token comparison against the checked-in OpenAI references."""
import json
from pathlib import Path
import statistics
import subprocess
import sys
import time


def windows(doc):
    result = {}
    for item in doc['windows']:
        key = item['lane'], item['first_frame'], item['n_frames']
        if key in result or not isinstance(item['tokens'], list):
            raise ValueError(f'invalid window: {key}')
        result[key] = item['tokens']
    if not result:
        raise ValueError('no windows')
    return result


def main(cli, model, audio):
    ids = ['1284', '1995', '260']
    expected = Path(__file__).resolve().parent / 'expected'

    def run(speaker, *flags):
        start = time.monotonic()
        result = subprocess.run([cli, 'transcribe', model, str(Path(audio) / (speaker + '.wav')), *flags],
                                capture_output=True, check=True, timeout=120)
        seconds = time.monotonic() - start
        if not result.stdout.strip():
            raise RuntimeError('empty transcript: ' + speaker)
        return seconds, result.stdout

    run(ids[0])  # prime caches
    totals = []
    for i in range(3):
        times = {s: run(s)[0] for s in ids[i:] + ids[:i]}
        totals.append(sum(times.values()))
        print('seconds', times, 'total', totals[-1], flush=True)
    print('median seconds', statistics.median(totals))
    matched = total = 0
    for speaker in ids:
        ref = windows(json.loads((expected / f'lanes_base.en_{speaker}.json').read_text()))
        got = windows(json.loads(run(speaker, '--json')[1]))
        if got.keys() != ref.keys():
            raise ValueError('lane or frame boundaries differ for ' + speaker)
        different = [key for key in ref if got[key] != ref[key]]
        print(speaker, 'differing windows:', different)
        matched += len(ref) - len(different)
        total += len(ref)
    print('exact token windows:', matched, '/', total)
    return int(matched != total)


if __name__ == '__main__':
    sys.exit(main(*sys.argv[1:]))
