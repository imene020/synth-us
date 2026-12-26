"""Build every figure in figures/ from results/ and data/. No hand-typed numbers."""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyse import load, per_arm, ARMS, DOMAINS, SEEDS, RES, ROOT
from synthus.labelmaps import batch
from synthus.randomise import render, LearnedRandomiser

FIG = ROOT / "figures"
FIG.mkdir(exist_ok=True)
C = {"naive": "#4878CF", "handtuned": "#EE854A", "coverage": "#6ACC64",
     "learned": "#D65F5F"}


def fig_samples():
    """Real images beside what each arm trains on."""
    lr = LearnedRandomiser()
    rng = np.random.default_rng(4)
    lab, msk = batch(rng, 4)
    rows = [("real breast", np.load(ROOT / "data/real_breast.npz")["images"][:4] / 255.),
            ("real nerve", np.load(ROOT / "data/real_nerve.npz")["images"][:4] / 255.),
            ("real fetal", np.load(ROOT / "data/real_fetal.npz")["images"][:4] / 255.)]
    for arm in ("naive", "handtuned", "coverage"):
        torch.manual_seed(3)
        rows.append((arm, render(lab, arm, lr)[:, 0].detach().numpy()))
    fig, ax = plt.subplots(len(rows), 4, figsize=(7.2, 1.8 * len(rows)))
    for r, (name, ims) in enumerate(rows):
        for c in range(4):
            ax[r, c].imshow(ims[c], cmap="gray", vmin=0, vmax=1)
            ax[r, c].set_xticks([]); ax[r, c].set_yticks([])
        ax[r, 0].set_ylabel(name, fontsize=8, rotation=0, ha="right", va="center")
    fig.suptitle("Real B-mode (top) and the synthetic images each arm trains on",
                 fontsize=10)
    fig.tight_layout()
    fig.savefig(FIG / "samples.png", dpi=130); plt.close(fig)


def fig_seeds():
    """The headline: per-seed scores, and why one seed proves nothing."""
    stats = per_arm()
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 3.8))

    arms = [a for a in ARMS if a in stats]
    for i, a in enumerate(arms):
        runs = stats[a]["runs"]
        a1.scatter([i] * len(runs), runs, s=55, color=C[a], zorder=3, label=None)
        a1.hlines(stats[a]["mean"], i - .26, i + .26, color=C[a], lw=2.5, zorder=4)
        if len(runs) > 1:
            a1.vlines(i, min(runs), max(runs), color=C[a], lw=1, alpha=.5)
    a1.set_xticks(range(len(arms)))
    a1.set_xticklabels([a + ("\n(1 seed)" if stats[a]["n"] == 1 else "") for a in arms],
                       fontsize=9)
    a1.set_ylabel("Dice on real data")
    a1.set_title("Every seed, every arm\n(bar = mean)", fontsize=10)
    a1.grid(axis="y", alpha=.3)

    width = 0.26
    for j, a in enumerate(["naive", "handtuned", "coverage"]):
        vals = [load(a, s)["mean"] for s in SEEDS]
        a2.bar(np.arange(len(SEEDS)) + (j - 1) * width, vals, width,
               color=C[a], label=a)
    for s in SEEDS:
        row = {a: load(a, s)["mean"] for a in ["naive", "handtuned", "coverage"]}
        best = max(row, key=row.get)
        a2.text(s, max(row.values()) + .012, f"best:\n{best}", ha="center",
                fontsize=7.5, color=C[best], fontweight="bold")
    a2.set_xticks(range(len(SEEDS)))
    a2.set_xticklabels([f"seed {s}" for s in SEEDS])
    a2.set_ylim(0, 0.62)
    a2.set_ylabel("Dice on real data")
    a2.set_title("A different arm wins on each seed", fontsize=10)
    a2.legend(fontsize=8, loc="lower right", ncol=3, framealpha=.9)
    a2.grid(axis="y", alpha=.3)
    fig.tight_layout()
    fig.savefig(FIG / "seeds.png", dpi=130); plt.close(fig)


def fig_curves():
    fig, ax = plt.subplots(1, len(DOMAINS) + 1, figsize=(13, 3.2))
    for a in ARMS:
        for s in SEEDS:
            p = RES / (f"{a}.json" if s == 0 else f"{a}_s{s}.json")
            if not p.exists():
                continue
            h = json.loads(p.read_text())["history"]
            st = [x["step"] for x in h]
            for i, d in enumerate(DOMAINS + ("mean",)):
                ax[i].plot(st, [x[d] for x in h], color=C[a], alpha=.75,
                           lw=1.4, label=a if s == 0 else None)
    for i, d in enumerate(DOMAINS + ("mean",)):
        ax[i].set_title(d, fontsize=10); ax[i].set_xlabel("step")
        ax[i].grid(alpha=.3)
    ax[0].set_ylabel("Dice (EMA weights)")
    ax[-1].legend(fontsize=8)
    fig.suptitle("Transfer to real data during training, all seeds", fontsize=10)
    fig.tight_layout()
    fig.savefig(FIG / "curves.png", dpi=130); plt.close(fig)


def fig_ablation():
    base = load("handtuned", 0)["mean"]
    items = [("no\nspeckle", "abl_speckle"), ("no\nattenuation", "abl_atten"),
             ("no\nshadowing", "abl_shadow"), ("no\nPSF", "abl_psf")]
    names, vals = [], []
    for label, k in items:
        p = RES / f"{k}.json"
        if p.exists():
            names.append(label); vals.append(json.loads(p.read_text())["final"]["mean"])
    fig, ax = plt.subplots(figsize=(6, 3.4))
    cols = ["#BBBBBB" if v >= base - .03 else "#D65F5F" for v in vals]
    ax.bar(names, vals, color=cols)
    ax.axhline(base, color="#EE854A", lw=2, ls="--",
               label=f"full physics ({base:.3f})")
    ax.set_ylabel("Dice on real data")
    ax.set_title("Which parts of the forward model matter (one seed each)",
                 fontsize=10)
    ax.legend(fontsize=8); ax.grid(axis="y", alpha=.3)
    fig.tight_layout()
    fig.savefig(FIG / "ablation.png", dpi=130); plt.close(fig)


def fig_calibration():
    """Speckle statistics of the simulator against real B-mode."""
    import torch.nn.functional as F

    def hp(img, sig=4.0):
        r = int(3 * sig)
        x = torch.arange(-r, r + 1, dtype=img.dtype)
        k = torch.exp(-0.5 * (x / sig) ** 2); k = k / k.sum()
        y = img.unsqueeze(1)
        y = F.conv2d(F.pad(y, (r, r, 0, 0), mode="reflect"), k.view(1, 1, 1, -1))
        y = F.conv2d(F.pad(y, (0, 0, r, r), mode="reflect"), k.view(1, 1, -1, 1))
        return img - y[:, 0]

    def st(img):
        x = hp(img); x = x - x.mean()
        return (x.std().item(),
                (x[:, :, :-1] * x[:, :, 1:]).mean().item() / x.var().item(),
                (x[:, :-1, :] * x[:, 1:, :]).mean().item() / x.var().item())

    real = torch.tensor(np.concatenate(
        [np.load(ROOT / f"data/real_{d}.npz")["images"].astype(np.float32) / 255.
         for d in DOMAINS]))
    lr = LearnedRandomiser(); rng = np.random.default_rng(1)
    lab, _ = batch(rng, 24)
    sets = [("real", st(real))]
    for arm in ("naive", "handtuned", "coverage"):
        torch.manual_seed(0)
        sets.append((arm, st(render(lab, arm, lr)[:, 0].detach())))

    labels = ["speckle sd", "autocorr lateral", "autocorr axial"]
    fig, ax = plt.subplots(1, 3, figsize=(10, 3.1))
    for i in range(3):
        for j, (n, v) in enumerate(sets):
            ax[i].bar(j, v[i], color="#333333" if n == "real" else C.get(n, "#999"))
        ax[i].axhline(sets[0][1][i], color="#333333", ls="--", lw=1, alpha=.6)
        ax[i].set_xticks(range(len(sets)))
        ax[i].set_xticklabels([n for n, _ in sets], fontsize=8, rotation=20)
        ax[i].set_title(labels[i], fontsize=10); ax[i].grid(axis="y", alpha=.3)
    fig.suptitle("Speckle statistics after removing large-scale structure "
                 "(dashed = real)", fontsize=10)
    fig.tight_layout()
    fig.savefig(FIG / "calibration.png", dpi=130); plt.close(fig)


if __name__ == "__main__":
    fig_samples(); fig_seeds(); fig_curves(); fig_ablation(); fig_calibration()
    print("wrote:", ", ".join(sorted(p.name for p in FIG.glob("*.png"))))
