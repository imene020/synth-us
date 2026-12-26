"""Domain-randomisation distributions over the simulator's parameters.

Three arms, which is the experiment:

  naive   SynthSeg transplanted to ultrasound unchanged: a random mean
          intensity per tissue, a smooth bias field, blur, Gaussian noise.
          No speckle, no attenuation, no shadowing, no log compression.

  handtuned   the physics simulator, with ranges picked by hand from what
          B-mode images look like. This is what a careful person does today.

  learned the same simulator, but the *distribution* the parameters are drawn
          from is itself parameterised and optimised by gradient descent
          through the forward model. This is what "differentiable domain
          randomisation" buys you, and it is the point of the project.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .labelmaps import N_TISSUE, TARGET
from .simulator import simulate, _gather

# Minimum echogenicity gap between the target and the tissue around it.
# Without this, uniform per-tissue amplitudes let the target land on almost
# the same brightness as its surround: measured per-image contrast came out
# at 0.12 against a speckle standard deviation of 0.24, so the structure was
# invisible and the task unlearnable. A real lesion is visible precisely
# because it is darker or brighter than what surrounds it. The sign is random
# -- hypoechoic and hyperechoic targets are both common -- so the network
# cannot simply learn "the target is the dark blob".
GAP = (0.25, 0.70)


def _separate_target(amp, u_sign, u_mag):
    """Push the target's amplitude away from its surround. Works on a single
    (n_tissue,) draw or on a per-image batch of them, (B, n_tissue)."""
    flat = amp.dim() == 1
    a = amp.unsqueeze(0) if flat else amp
    others = torch.cat([a[:, :TARGET], a[:, TARGET + 1:]], 1).mean(1)
    margin = GAP[0] + (GAP[1] - GAP[0]) * u_mag.reshape(-1)
    sign = torch.where(u_sign.reshape(-1) > 0.5, 1.0, -1.0)
    new = (others + sign * margin).clamp(0.03, 1.0).unsqueeze(1)
    out = torch.cat([a[:, :TARGET], new, a[:, TARGET + 1:]], 1)
    return out.squeeze(0) if flat else out

# Ranges for the hand-tuned arm.
#
# These are NOT eyeballed. Picking them by eye gave a simulator whose speckle
# autocorrelation was 0.89 lateral / 0.77 axial against 0.98 / 0.93 for real
# B-mode at this resolution -- far too grainy, because downsampling a real
# scan to 128x128 averages the fine speckle away. The four texture parameters
# below are centred on a grid search that matched the pooled mean, standard
# deviation and lag-1 autocorrelation of all 650 real images
# (psf_ax 2.0, psf_lat_near 3.5, psf_lat_far 5.0, atten_gain 5.0,
#  dyn_range 30 -> mean 0.26 sd 0.24 ac 0.97/0.93, against real 0.30 / 0.22 /
#  0.98 / 0.93), with width left around each for randomisation to work in.
HAND = {
    "amp": (0.05, 1.0),
    "dens": (0.15, 0.95),
    "atten": (0.2, 2.2),
    "atten_gain": (3.0, 7.0),
    "psf_ax": (1.4, 2.8),
    "psf_lat_near": (2.4, 4.6),
    "psf_lat_far": (4.5, 8.0),
    "tgc": (0.65, 1.15),
    "dyn_range": (22.0, 42.0),
    "noise_floor": (0.0, 0.06),
}
PER_TISSUE = ("amp", "dens", "atten")
# The PSF cannot vary per image cheaply (the kernel radius is an integer), so
# each batch carries this many distinct beams rather than one.
PSF_KEYS = ("psf_ax", "psf_lat_near", "psf_lat_far")
PSF_GROUPS = 4


# The fix implied by the speckle ablation. Always-on fully developed speckle
# turned out to be what hurt: it makes every synthetic image maximally grainy,
# while real B-mode spans a wide range of speckle strength. Here the diffuse
# fraction is randomised across its whole range instead, so the training
# distribution covers smooth and grainy images alike.
COVERAGE = dict(HAND, speckle=(0.0, 1.0))


def sample_hand(batch_size, device="cpu", generator=None, ranges=None):
    """Draw a parameter set PER IMAGE, uniform inside the given ranges, so one
    gradient step sees batch_size different simulated scanners rather than one."""
    B = batch_size
    out = {}
    for k, (lo, hi) in (ranges or HAND).items():
        if k in PSF_KEYS:
            g = min(PSF_GROUPS, B)
            u = torch.rand((g,), device=device, generator=generator)
            u = u.repeat_interleave(-(-B // g))[:B]
        else:
            shape = (B, N_TISSUE) if k in PER_TISSUE else (B,)
            u = torch.rand(shape, device=device, generator=generator)
        out[k] = lo + (hi - lo) * u
    out["amp"] = _separate_target(
        out["amp"],
        torch.rand((B,), device=device, generator=generator),
        torch.rand((B,), device=device, generator=generator))
    return out


class LearnedRandomiser(nn.Module):
    """A learnable distribution over the simulator's parameters.

    Each parameter gets a logit-space centre and width. Sampling uses the
    reparameterisation trick so gradients flow back from the segmentation
    loss, through the rendered image, into the shape of the distribution.
    """

    def __init__(self):
        super().__init__()
        self.centre = nn.ParameterDict()
        self.log_width = nn.ParameterDict()
        for k in HAND:
            shape = (N_TISSUE,) if k in PER_TISSUE else (1,)
            self.centre[k] = nn.Parameter(torch.zeros(shape))        # 0 -> mid-range
            self.log_width[k] = nn.Parameter(torch.zeros(shape))     # 1 -> full range

    def sample(self, device="cpu", batch_size=1):
        out = {}
        B = batch_size
        for k, (lo, hi) in HAND.items():
            c = torch.sigmoid(self.centre[k]).unsqueeze(0)
            w = torch.sigmoid(self.log_width[k]).unsqueeze(0)
            u = torch.rand((B,) + tuple(c.shape[1:]), device=c.device)
            # a window of relative width w centred on c, clipped to [0, 1]
            half = 0.5 * w
            lo_k = (c - half).clamp(0, 1)
            hi_k = (c + half).clamp(0, 1)
            frac = lo_k + (hi_k - lo_k) * u
            v = lo + (hi - lo) * frac
            out[k] = v if k in PER_TISSUE else v.reshape(-1)
        dev = out["amp"].device
        out["amp"] = _separate_target(
            out["amp"], torch.rand((B,), device=dev), torch.rand((B,), device=dev))
        return out

    def entropy_proxy(self):
        """Mean relative width -- how much variety the distribution still has."""
        return torch.stack(
            [torch.sigmoid(self.log_width[k]).mean() for k in HAND]).mean()


def render(labels, mode, randomiser=None, device="cpu", generator=None, ablate=()):
    """labels (B,H,W) long -> images (B,1,H,W) float, by the chosen arm."""
    if mode == "naive":
        return _render_naive(labels, device, generator).unsqueeze(1)
    if mode == "handtuned":
        p = sample_hand(labels.shape[0], device, generator)
    elif mode == "coverage":
        p = sample_hand(labels.shape[0], device, generator, COVERAGE)
    elif mode == "learned":
        p = randomiser.sample(device, labels.shape[0])
    else:
        raise ValueError(mode)
    return simulate(labels, p, generator, ablate).unsqueeze(1)


def _render_naive(labels, device, generator):
    """SynthSeg's generative model, unchanged: what you get without the physics."""
    B, H, W = labels.shape
    means = torch.rand(B, N_TISSUE, device=device, generator=generator)
    # Same target/surround separation as the physics arms, so the three arms
    # face a task of equal difficulty and differ only in image formation.
    means = _separate_target(means,
                             torch.rand((B,), device=device, generator=generator),
                             torch.rand((B,), device=device, generator=generator))
    sds = 0.05 + 0.20 * torch.rand(B, N_TISSUE, device=device, generator=generator)
    img = _gather(means, labels) + _gather(sds, labels) * torch.randn(
        B, H, W, device=device, generator=generator)

    # smooth multiplicative bias field
    small = torch.randn(B, 1, 8, 8, device=device, generator=generator)
    bias = F.interpolate(small, size=(H, W), mode="bilinear", align_corners=False)
    img = img * (1 + 0.3 * bias[:, 0])

    # one isotropic blur
    sigma = 0.6 + 1.6 * torch.rand(1, device=device, generator=generator)
    r = max(1, int(3 * float(sigma)))
    x = torch.arange(-r, r + 1, device=device, dtype=img.dtype)
    k = torch.exp(-0.5 * (x / sigma) ** 2)
    k = k / k.sum()
    img = F.conv2d(F.pad(img.unsqueeze(1), (r, r, 0, 0), mode="reflect"),
                   k.view(1, 1, 1, -1))
    img = F.conv2d(F.pad(img, (0, 0, r, r), mode="reflect"), k.view(1, 1, -1, 1))
    img = img[:, 0] + 0.03 * torch.randn(B, H, W, device=device, generator=generator)
    lo = img.amin(dim=(1, 2), keepdim=True)
    hi = img.amax(dim=(1, 2), keepdim=True)
    return ((img - lo) / (hi - lo).clamp_min(1e-8)).clamp(0, 1)
