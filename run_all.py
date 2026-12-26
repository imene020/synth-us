"""Run the whole experiment, a chunk at a time.

Each call trains until its time budget runs out, checkpoints, and exits.
Call it again to carry on. When every run has finished it prints the table.
"""
import json, sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from synthus.train import train, save, ROOT

STEPS = 1200
# Seed 0 for everything, plus two more seeds for the four arms that are being
# compared. One run per arm turned out to say very little: the evaluation
# bounces by about 0.05 Dice between checkpoints of a single run, which is the
# same size as the gaps between arms. Replicates are what make the comparison
# mean anything.
RUNS = [
    ("naive",       "naive",     (), 0),
    ("handtuned",   "handtuned", (), 0),
    ("learned",     "learned",   (), 0),
    ("coverage",    "coverage",  (), 0),
    ("abl_speckle", "handtuned", ("speckle",), 0),
    ("abl_atten",   "handtuned", ("atten",), 0),
    ("abl_shadow",  "handtuned", ("shadow",), 0),
    ("abl_psf",     "handtuned", ("psf",), 0),
] + [(f"{a}_s{s}", a, (), s)
     for s in (1, 2)
     for a in ("naive", "handtuned", "coverage")]


def main(budget=540):
    res, ck = ROOT / "results", ROOT / "ckpt"
    res.mkdir(exist_ok=True); ck.mkdir(exist_ok=True)
    t0 = time.time()
    for name, arm, ablate, seed in RUNS:
        if (res / f"{name}.json").exists():
            continue
        left = budget - (time.time() - t0)
        if left < 90:
            print(f"out of budget before {name}; call again"); return 1
        print(f"== {name} ==")
        out, _, done = train(arm, steps=STEPS, ablate=ablate, seed=seed, eval_every=200,
                             ckpt=ck / f"{name}.pt", max_seconds=left)
        if not done:
            print("call again to continue"); return 1
        save(out, name)
        print(f"   saved {name}: mean Dice {out['final']['mean']:.3f}")
    table(res)
    return 0


def table(res):
    rows = []
    for name, _, _, _ in RUNS:
        p = res / f"{name}.json"
        if p.exists():
            f = json.loads(p.read_text())["final"]
            rows.append((name, f["breast"], f["nerve"], f["fetal"], f["mean"]))
    print("\n" + "=" * 62)
    print(f"{'run':14s} {'breast':>9s} {'nerve':>9s} {'fetal':>9s} {'mean':>9s}")
    print("-" * 62)
    for r in rows:
        print(f"{r[0]:14s} {r[1]:9.3f} {r[2]:9.3f} {r[3]:9.3f} {r[4]:9.3f}")
    print("=" * 62)


if __name__ == "__main__":
    sys.exit(main(int(sys.argv[1]) if len(sys.argv) > 1 else 540))
