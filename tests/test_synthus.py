"""Tests for the parts that would fail silently if they broke.

Run with:  python -m pytest tests -q
"""
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from synthus.labelmaps import batch, make_labelmap, N_TISSUE, TARGET
from synthus.simulator import simulate, default_params, depth_varying_blur
from synthus.randomise import (render, sample_hand, LearnedRandomiser, HAND,
                               COVERAGE, _separate_target)
from synthus.unet import UNet, dice_score, dice_bce


# ---------------------------------------------------------------- label maps
def test_labelmap_shape_and_classes():
    rng = np.random.default_rng(0)
    lab = make_labelmap(rng)
    assert lab.shape == (128, 128)
    assert lab.min() >= 0 and lab.max() < N_TISSUE


def test_batch_mask_matches_target_label():
    rng = np.random.default_rng(1)
    lab, msk = batch(rng, 6)
    assert lab.shape == (6, 128, 128) and msk.shape == (6, 128, 128)
    assert torch.equal(msk.bool(), lab == TARGET)


def test_target_is_usually_present():
    rng = np.random.default_rng(2)
    _, msk = batch(rng, 24)
    present = (msk.flatten(1).sum(1) > 20).float().mean()
    assert present > 0.8, f"target missing from too many maps ({present:.2f})"


# ----------------------------------------------------------------- simulator
def test_simulate_range_and_shape():
    rng = np.random.default_rng(0)
    lab, _ = batch(rng, 4)
    img = simulate(lab, default_params(N_TISSUE))
    assert img.shape == (4, 128, 128)
    assert img.min() >= 0 and img.max() <= 1
    assert torch.isfinite(img).all()


def test_simulator_is_differentiable_in_its_parameters():
    """The whole premise: gradients must reach the physics parameters."""
    rng = np.random.default_rng(0)
    lab, _ = batch(rng, 2)
    p = default_params(N_TISSUE)
    for v in p.values():
        v.requires_grad_(True)
    simulate(lab, p).mean().backward()
    for k, v in p.items():
        assert v.grad is not None, f"no gradient for {k}"
        assert torch.isfinite(v.grad).all(), f"non-finite gradient for {k}"
    assert any(v.grad.abs().sum() > 0 for v in p.values())


def test_speckle_parameter_spans_smooth_to_rayleigh():
    """speckle=0 must be smoother than speckle=1, measured not assumed."""
    rng = np.random.default_rng(3)
    lab, _ = batch(rng, 8)

    def roughness(s):
        p = default_params(N_TISSUE)
        p["speckle"] = torch.tensor(s)
        torch.manual_seed(0)
        img = simulate(lab, p)
        x = img - img.mean()
        return 1 - (x[:, :, :-1] * x[:, :, 1:]).mean().item() / x.var().item()

    assert roughness(1.0) > roughness(0.0)


def test_speckle_default_matches_explicit_one():
    """Omitting the key must behave exactly as speckle=1.0."""
    rng = np.random.default_rng(4)
    lab, _ = batch(rng, 3)
    p = default_params(N_TISSUE)
    torch.manual_seed(7); a = simulate(lab, p)
    p["speckle"] = torch.tensor(1.0)
    torch.manual_seed(7); b = simulate(lab, p)
    assert torch.allclose(a, b, atol=1e-6)


def test_ablations_each_change_the_image():
    rng = np.random.default_rng(5)
    lab, _ = batch(rng, 4)
    p = default_params(N_TISSUE)
    torch.manual_seed(0); base = simulate(lab, p)
    for a in ("speckle", "atten", "shadow", "psf"):
        torch.manual_seed(0)
        got = simulate(lab, p, ablate=(a,))
        assert not torch.allclose(base, got, atol=1e-4), f"ablating {a} changed nothing"


def test_per_image_parameters_give_per_image_variety():
    """One draw per batch was the bug that made every gradient step see one
    domain; per-image draws must actually produce different images."""
    rng = np.random.default_rng(6)
    lab, _ = batch(rng, 8)
    p = sample_hand(8)
    assert p["amp"].shape == (8, N_TISSUE)
    img = simulate(lab, p)
    means = img.mean(dim=(1, 2))
    assert means.std() > 0.02, "per-image parameters produced near-identical images"


def test_blur_widens_with_depth():
    x = torch.zeros(1, 128, 128)
    x[0, ::8, ::8] = 1.0
    y = depth_varying_blur(x, torch.tensor(1.0), torch.tensor(0.8), torch.tensor(5.0))
    near = y[0, :32].std().item()
    far = y[0, 96:].std().item()
    assert far < near, "far field should be blurrier than the near field"


# ---------------------------------------------------------------- randomiser
def test_target_separated_from_surround():
    """Without this the target is invisible and the task unlearnable."""
    amp = torch.full((16, N_TISSUE), 0.5)
    out = _separate_target(amp, torch.rand(16), torch.rand(16))
    others = torch.cat([out[:, :TARGET], out[:, TARGET + 1:]], 1).mean(1)
    assert ((out[:, TARGET] - others).abs() > 0.2).all()


def test_each_arm_renders_valid_images():
    rng = np.random.default_rng(7)
    lab, _ = batch(rng, 4)
    lr = LearnedRandomiser()
    for arm in ("naive", "handtuned", "coverage", "learned"):
        img = render(lab, arm, lr)
        assert img.shape == (4, 1, 128, 128), arm
        assert torch.isfinite(img).all() and img.min() >= 0 and img.max() <= 1, arm


def test_gradient_reaches_learned_randomiser():
    rng = np.random.default_rng(8)
    lab, _ = batch(rng, 4)
    lr = LearnedRandomiser()
    render(lab, "learned", lr).mean().backward()
    total = sum(p.grad.abs().sum().item() for p in lr.parameters() if p.grad is not None)
    assert total > 0, "learned randomisation cannot learn: no gradient"


def test_coverage_range_includes_smooth_images():
    assert "speckle" in COVERAGE and COVERAGE["speckle"][0] == 0.0
    assert "speckle" not in HAND


# --------------------------------------------------------------------- model
def test_unet_roundtrip():
    net = UNet(8)
    out = net(torch.randn(2, 1, 128, 128))
    assert out.shape == (2, 1, 128, 128)


def test_dice_perfect_and_empty_cases():
    t = torch.zeros(2, 1, 8, 8); t[:, :, 2:5, 2:5] = 1
    big = torch.where(t > 0, 20.0, -20.0)
    assert dice_score(big, t).mean() > 0.99
    # empty prediction on an empty mask scores 1, not 0
    empty = torch.zeros(1, 1, 8, 8)
    assert dice_score(torch.full((1, 1, 8, 8), -20.0), empty).item() == 1.0


def test_loss_decreases_on_a_fixed_batch():
    torch.manual_seed(0)
    net = UNet(8)
    opt = torch.optim.Adam(net.parameters(), 3e-3)
    x = torch.randn(4, 1, 64, 64)
    y = (torch.rand(4, 1, 64, 64) > 0.7).float()
    first = None
    for i in range(25):
        opt.zero_grad(); l = dice_bce(net(x), y); l.backward(); opt.step()
        if i == 0:
            first = l.item()
    assert l.item() < first


# ------------------------------------------------------------------ real data
@pytest.mark.skipif(not (Path(__file__).resolve().parent.parent / "data").exists(),
                    reason="run extract.py first")
def test_real_data_is_sane():
    root = Path(__file__).resolve().parent.parent / "data"
    for d in ("breast", "nerve", "fetal"):
        z = np.load(root / f"real_{d}.npz")
        img, msk = z["images"], z["masks"]
        assert img.shape[1:] == (128, 128) and img.dtype == np.uint8
        assert len(img) == len(msk)
        cov = (msk > 0).mean()
        assert 0.001 < cov < 0.6, f"{d} mask coverage {cov:.3f} looks wrong"
