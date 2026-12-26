"""Train one arm and evaluate it on the three real domains.

Every arm is trained on synthetic images only. No real segmentation label is
ever used for training or for model selection -- that is the whole claim, and
the code is arranged so it cannot quietly stop being true: real masks are
loaded only inside evaluate().

The learned arm additionally sees real images *without* their labels, and uses
them only to shape the randomisation distribution, by matching feature
statistics. That is what the differentiable simulator buys: the gradient of a
distribution-matching loss can reach the physics parameters.
"""
import json
import time
from pathlib import Path

import numpy as np
import torch

from .labelmaps import batch
from .randomise import render, LearnedRandomiser
from .unet import UNet, dice_bce, dice_score

DOMAINS = ("breast", "nerve", "fetal")
ROOT = Path(__file__).resolve().parent.parent


def load_real(root=None):
    root = Path(root or ROOT) / "data"
    out = {}
    for d in DOMAINS:
        z = np.load(root / f"real_{d}.npz")
        out[d] = (torch.tensor(z["images"].astype(np.float32) / 255.).unsqueeze(1),
                  torch.tensor((z["masks"] > 0).astype(np.float32)).unsqueeze(1))
    return out


def mmd(x, y, scales=(1.0, 2.0, 4.0)):
    """Gaussian-kernel MMD between two sets of feature vectors."""
    def k(a, b):
        d = torch.cdist(a, b) ** 2
        med = d.detach().median().clamp_min(1e-6)
        return sum(torch.exp(-d / (s * med)) for s in scales) / len(scales)
    return k(x, x).mean() + k(y, y).mean() - 2 * k(x, y).mean()


@torch.no_grad()
def evaluate(net, real, device="cpu", bs=32):
    """Dice on each real domain. Real masks appear here and nowhere else."""
    net.eval()
    out = {}
    for d, (img, msk) in real.items():
        s = []
        for i in range(0, len(img), bs):
            logits = net(img[i:i + bs].to(device))
            s.append(dice_score(logits, msk[i:i + bs].to(device)))
        out[d] = torch.cat(s).mean().item()
    out["mean"] = float(np.mean([out[d] for d in DOMAINS]))
    net.train()
    return out


def train(arm, steps=2000, bs=16, base=16, seed=0, ablate=(), lr=1e-3,
          mmd_weight=1.0, eval_every=250, log=print, device="cpu",
          ckpt=None, max_seconds=None):
    """Train one arm. With ckpt set, the run resumes from and saves to that
    file, so a long run survives being cut into several short sessions:
    returns (result, net, done) where done is False if the time budget ran out
    before the last step."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    torch.set_num_threads(2)

    net = UNet(base).to(device)
    opt = torch.optim.Adam(net.parameters(), lr)
    # Evaluate an exponential moving average of the weights, not the live ones.
    # Single checkpoints of these runs swing by ~0.2 Dice between evaluations
    # 200 steps apart -- far more than the differences between arms -- because
    # every batch is a different simulated domain. The EMA averages that away
    # and is what makes the arms comparable at all.
    ema = UNet(base).to(device)
    ema.load_state_dict(net.state_dict())
    for p in ema.parameters():
        p.requires_grad_(False)
    ema_decay = 0.995
    randomiser = LearnedRandomiser().to(device) if arm == "learned" else None
    opt_r = torch.optim.Adam(randomiser.parameters(), 5e-3) if randomiser else None

    real = load_real()
    # the learned arm may use real IMAGES, never real masks
    real_pool = torch.cat([real[d][0] for d in DOMAINS])

    history, start = [], 1
    if ckpt is not None and Path(ckpt).exists():
        st = torch.load(ckpt, weights_only=False)
        net.load_state_dict(st["net"]); opt.load_state_dict(st["opt"])
        ema.load_state_dict(st["ema"])
        if randomiser is not None:
            randomiser.load_state_dict(st["rand"]); opt_r.load_state_dict(st["opt_r"])
        history, start = st["history"], st["step"] + 1
        rng.bit_generator.state = st["rng"]
        torch.set_rng_state(st["torch_rng"])
        log(f"  resumed {arm} at step {start - 1}")

    t0 = time.time()
    for step in range(start, steps + 1):
        lab, msk = batch(rng, bs)
        lab, msk = lab.to(device), msk.unsqueeze(1).float().to(device)

        if arm == "learned":
            img = render(lab, "learned", randomiser, device, ablate=ablate)
            idx = torch.randint(len(real_pool), (bs,), generator=None)
            # Extract features with the net in eval mode. In train mode these
            # two extra forward passes would update the BatchNorm running
            # statistics three times per step, once of them on REAL images,
            # which quietly corrupts the statistics the model is evaluated
            # with. Gradients still reach the randomiser through the simulator.
            net.eval()
            with torch.no_grad():
                f_real, _ = net.features(real_pool[idx].to(device))
            f_syn, _ = net.features(img)
            loss_mmd = mmd_weight * mmd(f_syn.mean(dim=(2, 3)),
                                        f_real.mean(dim=(2, 3)))
            opt_r.zero_grad(); opt.zero_grad()
            loss_mmd.backward()
            opt_r.step()                      # only the randomiser moves here
            net.train()
            img = img.detach()
        else:
            with torch.no_grad():
                img = render(lab, arm, None, device, ablate=ablate)
            loss_mmd = torch.zeros(())

        opt.zero_grad()
        loss = dice_bce(net(img), msk)
        loss.backward()
        opt.step()

        with torch.no_grad():
            d = min(ema_decay, (step + 1) / (step + 10))   # warm up the average
            for pe, pn in zip(ema.parameters(), net.parameters()):
                pe.mul_(d).add_(pn.detach(), alpha=1 - d)
            for be, bn in zip(ema.buffers(), net.buffers()):
                be.copy_(bn)

        if step % eval_every == 0 or step == steps:
            sc = evaluate(ema, real, device)
            sc["live"] = round(evaluate(net, real, device)["mean"], 4)
            sc.update(step=step, loss=round(loss.item(), 4),
                      mmd=round(float(loss_mmd.detach()), 5),
                      width=round(float(randomiser.entropy_proxy().detach()), 4) if randomiser else None,
                      mins=round((time.time() - t0) / 60, 1))
            history.append(sc)
            log(f"  [{arm}{'/' + '+'.join(ablate) if ablate else ''}] "
                f"step {step:5d}  loss {sc['loss']:.3f}  "
                f"breast {sc['breast']:.3f} nerve {sc['nerve']:.3f} "
                f"fetal {sc['fetal']:.3f}  mean {sc['mean']:.3f}  "
                f"({sc['mins']:.1f} min)")

            if ckpt is not None:
                torch.save({"net": net.state_dict(), "ema": ema.state_dict(),
                            "opt": opt.state_dict(),
                            "rand": randomiser.state_dict() if randomiser else None,
                            "opt_r": opt_r.state_dict() if opt_r else None,
                            "history": history, "step": step,
                            "rng": rng.bit_generator.state,
                            "torch_rng": torch.get_rng_state()}, ckpt)
            if max_seconds and time.time() - t0 > max_seconds and step < steps:
                log(f"  [{arm}] budget reached at step {step}, checkpointed")
                return None, net, False

    result = {"arm": arm, "ablate": list(ablate), "seed": seed, "steps": steps,
              "ema_decay": ema_decay,
              "final": history[-1], "history": history,
              "params": sum(p.numel() for p in net.parameters())}
    if arm == "learned":
        result["learned_params"] = {
            k: [round(float(x), 3) for x in torch.atleast_1d(v).flatten()]
            for k, v in randomiser.sample(device).items()}
    return result, ema, True


def save(result, name, outdir=None):
    outdir = Path(outdir or ROOT) / "results"
    outdir.mkdir(exist_ok=True)
    (outdir / f"{name}.json").write_text(json.dumps(result, indent=2))
    return outdir / f"{name}.json"
