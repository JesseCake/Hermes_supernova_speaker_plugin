#!/usr/bin/env python3
"""Tune voice ID on your own recordings.

Put 16 kHz mono WAVs named ``<person>_<anything>.wav`` in one folder, at least two per person,
ideally recorded through different speakers (e.g. jesse_kitchen.wav, jesse_studio.wav). Each file
is held out in turn: the person is enrolled from their other files with the plugin's own enrolment
code, then short clips of the held-out file are identified with its matching code. Optional
``--stranger`` WAVs (voices that are not enrolled) show how strangers score.

    python3 scripts/eval_voiceid.py ~/recordings --stranger someone_else.wav

Prints, for a grid of threshold/margin settings, how many clips are identified correctly, left
unknown, or given to the wrong person, and how many stranger clips would be accepted as someone.
"""

from __future__ import annotations

import argparse
import collections
import importlib.util
import sys
import wave
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve().parent.parent
_spec = importlib.util.spec_from_file_location("voiceid", _HERE / "voiceid.py")
voiceid = importlib.util.module_from_spec(_spec)
sys.modules["voiceid"] = voiceid  # dataclasses look their module up while the class is built
_spec.loader.exec_module(voiceid)

SR = voiceid.SAMPLE_RATE


def load(path: Path) -> np.ndarray:
    with wave.open(str(path)) as w:
        sr, ch, raw = w.getframerate(), w.getnchannels(), w.readframes(w.getnframes())
    x = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    if ch > 1:
        x = x.reshape(-1, ch).mean(axis=1)
    if sr != SR:
        x = np.interp(np.linspace(0, len(x) - 1, int(len(x) * SR / sr)), np.arange(len(x)), x)
    return x.astype(np.float32)


def clips(x: np.ndarray, seconds: float) -> list[np.ndarray]:
    n = int(seconds * SR)
    return [x[i:i + n] for i in range(0, len(x) - n + 1, n) if voiceid.speech_seconds(x[i:i + n]) >= seconds * 0.4]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder", type=Path)
    ap.add_argument("--stranger", type=Path, nargs="*", default=[])
    ap.add_argument("--model-path", default=None, help="use this .onnx instead of downloading the model")
    ap.add_argument("--lengths", default="0.8,1,1.5,2,3")
    args = ap.parse_args()

    files = collections.defaultdict(list)
    for f in sorted(args.folder.glob("*.wav")):
        if "_" in f.stem:
            files[f.stem.split("_", 1)[0].lower()].append(f)
    files = {p: fs for p, fs in files.items() if len(fs) >= 2}
    if len(files) < 1:
        print("need at least two <person>_*.wav files for one person", file=sys.stderr)
        return 1
    audio = {f: load(f) for fs in files.values() for f in fs}
    vid = voiceid.VoiceID(Path("/nonexistent"), model_path=args.model_path)
    lengths = [float(s) for s in args.lengths.split(",")]
    print(f"people: {', '.join(f'{p} ({len(fs)} files)' for p, fs in files.items())}")

    results = collections.defaultdict(list)  # length -> [(true, top_id, score, margin)]
    stranger_results = collections.defaultdict(list)
    for held_person, held_files in files.items():
        for held in held_files:
            people = []
            for p, fs in files.items():
                prints = vid.enrol_prints([audio[f] for f in fs if f != held])
                people.append(voiceid.Person(p, p, vid.model, prints))
            for length in lengths:
                for c in clips(audio[held], length):
                    _, cand = voiceid.best_match(vid.embed(c), people, 0.0, 0.0)
                    results[length].append((held_person, cand.person_id, cand.score, cand.margin))
    everyone = [voiceid.Person(p, p, vid.model, vid.enrol_prints([audio[f] for f in fs]))
                for p, fs in files.items()]
    for s in args.stranger:
        x = load(s)
        for length in lengths:
            for c in clips(x, length):
                _, cand = voiceid.best_match(vid.embed(c), everyone, 0.0, 0.0)
                stranger_results[length].append((cand.score, cand.margin))

    print("\nraw scores (correct clips): length  n  score p5/p50  margin p5/p50  | wrong-top clips")
    for length in lengths:
        r = results[length]
        ok = [x for x in r if x[0] == x[1]]
        s = np.array([x[2] for x in ok]); m = np.array([x[3] for x in ok])
        print(f"  {length:4.1f}s {len(r):4d}  {np.percentile(s, 5):.3f}/{np.median(s):.3f}  "
              f"{np.percentile(m, 5):.3f}/{np.median(m):.3f}  | {len(r) - len(ok)}")
        if stranger_results[length]:
            st = np.array(stranger_results[length])
            print(f"        stranger n={len(st)} score max {st[:, 0].max():.3f} p95 {np.percentile(st[:, 0], 95):.3f}")

    print("\nsettings grid (all lengths pooled): threshold margin -> correct / unknown / WRONG | strangers accepted")
    pooled = [x for length in lengths for x in results[length]]
    strangers = [x for length in lengths for x in stranger_results[length]]
    for th in (0.25, 0.3, 0.35, 0.4, 0.45):
        for mg in (0.05, 0.08, 0.1, 0.15):
            acc = [x for x in pooled if x[2] >= th and x[3] >= mg]
            wrong = sum(1 for x in acc if x[0] != x[1])
            sa = sum(1 for s, m in strangers if s >= th and m >= mg)
            print(f"  {th:.2f} {mg:.2f} -> {len(acc) - wrong:4d} / {len(pooled) - len(acc):4d} / {wrong:3d}"
                  f"  | {sa}/{len(strangers)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
