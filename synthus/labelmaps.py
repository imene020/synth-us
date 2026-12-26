"""Random anatomy label maps -- the input to the forward model.

No real image is involved. We draw plausible layered anatomy with a target
structure in it, exactly as SynthSeg draws label maps before rendering them,
and the segmentation task is to recover the target.

Tissue labels
  0 background / subcutaneous fat
  1 upper layer (dermis, fascia)
  2 muscle or parenchyma
  3 TARGET structure (lesion, nerve bundle, fetal skull) <- what we segment
  4 anechoic fluid (cyst, vessel, amniotic fluid)
"""
import numpy as np
import torch

N_TISSUE = 5
TARGET = 3


def _smooth(rng, h, w, scale):
    """Low-frequency random field, for wobbly interfaces."""
    small = rng.standard_normal((max(2, h // scale), max(2, w // scale)))
    t = torch.tensor(small, dtype=torch.float32)[None, None]
    up = torch.nn.functional.interpolate(
        t, size=(h, w), mode="bilinear", align_corners=False)
    return up[0, 0].numpy()


def _blob(rng, h, w, cy, cx, ry, rx, roughness=0.35):
    """A closed, irregular star-shaped region -- lesion, nerve, skull."""
    yy, xx = np.mgrid[0:h, 0:w]
    dy, dx = (yy - cy) / max(ry, 1e-3), (xx - cx) / max(rx, 1e-3)
    r = np.sqrt(dy ** 2 + dx ** 2) + 1e-6
    theta = np.arctan2(dy, dx)
    wob = np.zeros_like(theta)
    for k in range(1, 5):
        wob += rng.uniform(-roughness, roughness) / k * np.sin(
            k * theta + rng.uniform(0, 2 * np.pi))
    return r < (1.0 + wob)


def make_labelmap(rng, h=128, w=128):
    """One random anatomy. Returns int64 (h, w)."""
    lab = np.zeros((h, w), dtype=np.int64)

    # layered tissue with wobbly, sloping interfaces
    n_layers = rng.integers(2, 4)
    edges = np.sort(rng.uniform(0.08, 0.75, size=n_layers))
    for i, e in enumerate(edges):
        iface = e * h + _smooth(rng, h, w, rng.integers(8, 32)) * rng.uniform(2, 9)
        yy = np.mgrid[0:h, 0:w][0]
        lab[yy > iface] = min(i + 1, 2)

    # the target structure
    ry = rng.uniform(0.07, 0.24) * h
    rx = ry * rng.uniform(0.6, 2.0)
    cy = rng.uniform(0.25, 0.80) * h
    cx = rng.uniform(0.22, 0.78) * w
    lab[_blob(rng, h, w, cy, cx, ry, rx, rng.uniform(0.15, 0.5))] = TARGET

    # sometimes fluid: a cyst, a vessel, or amniotic fluid above the target
    if rng.random() < 0.45:
        fy = rng.uniform(0.1, 0.9) * h
        fx = rng.uniform(0.1, 0.9) * w
        fr = rng.uniform(0.04, 0.13) * h
        m = _blob(rng, h, w, fy, fx, fr, fr * rng.uniform(0.7, 1.8), 0.25)
        m &= lab != TARGET          # fluid must not eat the target
        lab[m] = 4

    # distractors: other bright structures that are NOT the target, so the
    # network cannot simply learn "find the brightest blob"
    for _ in range(rng.integers(0, 3)):
        dy_ = rng.uniform(0.1, 0.9) * h
        dx_ = rng.uniform(0.1, 0.9) * w
        dr = rng.uniform(0.03, 0.10) * h
        m = _blob(rng, h, w, dy_, dx_, dr, dr * rng.uniform(0.6, 2.2), 0.3)
        m &= lab != TARGET
        lab[m] = rng.integers(1, 3)

    return lab


def batch(rng, n, h=128, w=128):
    """(n, h, w) long labels and (n, h, w) float target masks."""
    maps = np.stack([make_labelmap(rng, h, w) for _ in range(n)])
    labels = torch.from_numpy(maps)
    masks = (labels == TARGET).float()
    return labels, masks
