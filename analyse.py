"""Turn the raw run files into the numbers and figures the README quotes.

Everything printed here is computed from results/*.json at the moment it runs.
No figure in the repository carries a number that was typed by hand.
"""
import json
import sys
from itertools import combinations
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
RES = ROOT / "results"
ARMS = ("naive", "handtuned", "coverage", "learned")
DOMAINS = ("breast", "nerve", "fetal")
SEEDS = (0, 1, 2)


def load(arm, seed):
    p = RES / (f"{arm}.json" if seed == 0 else f"{arm}_s{seed}.json")
    return json.loads(p.read_text())["final"] if p.exists() else None


def per_arm():
    out = {}
    for a in ARMS:
        runs = [load(a, s) for s in SEEDS]
        runs = [r for r in runs if r]
        if runs:
            out[a] = {"n": len(runs),
                      "mean": np.mean([r["mean"] for r in runs]),
                      "std": np.std([r["mean"] for r in runs], ddof=1) if len(runs) > 1 else float("nan"),
                      "runs": [r["mean"] for r in runs],
                      **{d: np.mean([r[d] for r in runs]) for d in DOMAINS}}
    return out


def main():
    stats = per_arm()
    print("=" * 72)
    print("MEAN DICE ON REAL DATA, ACROSS SEEDS  (trained on synthetic only)")
    print("=" * 72)
    print(f"{'arm':12s} {'n':>2s} {'mean':>7s} {'std':>7s}   "
          f"{'breast':>7s} {'nerve':>7s} {'fetal':>7s}   per-seed")
    for a, s in sorted(stats.items(), key=lambda kv: -kv[1]["mean"]):
        runs = "  ".join(f"{v:.3f}" for v in s["runs"])
        print(f"{a:12s} {s['n']:2d} {s['mean']:7.3f} {s['std']:7.3f}   "
              f"{s['breast']:7.3f} {s['nerve']:7.3f} {s['fetal']:7.3f}   {runs}")

    print("\n" + "=" * 72)
    print("PAIRED DIFFERENCES BETWEEN ARMS (same seeds), mean +/- std")
    print("=" * 72)
    for a, b in combinations([x for x in ARMS if stats.get(x, {}).get("n", 0) == 3], 2):
        d = np.array(stats[a]["runs"]) - np.array(stats[b]["runs"])
        sd = d.std(ddof=1)
        verdict = "within noise" if abs(d.mean()) < sd else "larger than spread"
        print(f"  {a:10s} - {b:10s}  {d.mean():+.3f} +/- {sd:.3f}   "
              f"[{', '.join(f'{x:+.3f}' for x in d)}]  {verdict}")

    print("\n" + "=" * 72)
    print("WHAT A SINGLE SEED WOULD HAVE CONCLUDED")
    print("=" * 72)
    for s in SEEDS:
        row = {a: load(a, s) for a in ("naive", "handtuned", "coverage")}
        if not all(row.values()):
            continue
        best = max(row, key=lambda a: row[a]["mean"])
        worst = min(row, key=lambda a: row[a]["mean"])
        print(f"  seed {s}: best = {best:10s} ({row[best]['mean']:.3f}), "
              f"worst = {worst:10s} ({row[worst]['mean']:.3f}), "
              f"gap {row[best]['mean'] - row[worst]['mean']:.3f}")

    print("\n" + "=" * 72)
    print("ABLATIONS  (one seed each, against handtuned seed 0)")
    print("=" * 72)
    base = load("handtuned", 0)["mean"]
    print(f"  {'full physics':22s} {base:.3f}")
    for k, label in [("abl_speckle", "no speckle"), ("abl_atten", "no attenuation"),
                     ("abl_shadow", "no shadowing"), ("abl_psf", "no PSF")]:
        p = RES / f"{k}.json"
        if p.exists():
            v = json.loads(p.read_text())["final"]["mean"]
            print(f"  {label:22s} {v:.3f}   ({v - base:+.3f})")
    return stats


if __name__ == "__main__":
    main()
