"""A differentiable B-mode ultrasound forward model, in PyTorch.

Everything here is differentiable with respect to the acquisition parameters,
which is the whole point: it lets the domain-randomisation distribution be
*learned* by gradient descent instead of hand-tuned.

The forward model, in the order the physics happens:

  1. scattering      tissue label -> local scatterer amplitude and density
  2. attenuation     exp(-2 a f z), depth-dependent, per tissue
  3. shadowing       cumulative along the beam: strong reflectors cast shadows,
                     fluid lets sound through and brightens what is behind it
  4. beam / PSF      separable anisotropic Gaussian, widening with depth
  5. envelope        magnitude of the complex echo (Rayleigh speckle)
  6. TGC             time-gain compensation, an operator-set depth ramp
  7. log compression intensity -> displayed dB, with a dynamic range

Shapes are (B, H, W) throughout, with H the axial (depth) axis and W lateral.
"""
import math

import torch
import torch.nn.functional as F

EPS = 1e-8


def _gauss_kernel(sigma, radius, device, dtype):
    """1-D Gaussian, normalised, differentiable in sigma."""
    x = torch.arange(-radius, radius + 1, device=device, dtype=dtype)
    k = torch.exp(-0.5 * (x / sigma.clamp_min(1e-3)) ** 2)
    return k / k.sum().clamp_min(EPS)


def depth_varying_blur(x, sigma_ax, sigma_lat_near, sigma_lat_far, n_bands=4):
    """Separable Gaussian blur whose lateral width grows with depth.

    The real beam is narrow at the focus and broad away from it; a single
    kernel cannot express that. We blur the whole image at a few lateral
    widths and blend the results along depth, which stays differentiable and
    costs a handful of convolutions instead of one kernel per row.
    """
    B, H, W = x.shape
    dev, dt = x.device, x.dtype
    r_ax = max(1, int(math.ceil(3 * float(sigma_ax.detach()))))
    k_ax = _gauss_kernel(sigma_ax, r_ax, dev, dt).view(1, 1, -1, 1)
    y = F.conv2d(F.pad(x.unsqueeze(1), (0, 0, r_ax, r_ax), mode="reflect"), k_ax)

    depth = torch.linspace(0, 1, H, device=dev, dtype=dt).view(1, 1, H, 1)
    out = torch.zeros_like(y)
    weight = torch.zeros_like(depth)
    for i in range(n_bands):
        t = i / max(1, n_bands - 1)
        sig = sigma_lat_near + (sigma_lat_far - sigma_lat_near) * t
        r = max(1, int(math.ceil(3 * float(sig.detach()))))
        k = _gauss_kernel(sig, r, dev, dt).view(1, 1, 1, -1)
        band = F.conv2d(F.pad(y, (r, r, 0, 0), mode="reflect"), k)
        # triangular blend between band centres
        w = (1 - (depth - t).abs() * max(1, n_bands - 1)).clamp_min(0)
        out = out + band * w
        weight = weight + w
    return (out / weight.clamp_min(EPS)).squeeze(1)


def _blur_grouped(x, ax, ln, lf):
    """depth_varying_blur with sigmas that may vary across the batch.

    The Gaussian radius has to be a Python int, so a sigma cannot vary per
    image without one convolution per image. Instead the batch carries a few
    distinct beams and each group is blurred once. Indexing the parameter
    tensors (rather than the deduplicated values) keeps the gradient path to
    the PSF widths intact, which the learned arm depends on.
    """
    if ax.dim() == 0:
        return depth_varying_blur(x, ax, ln, lf)
    key = torch.stack([ax.detach(), ln.detach(), lf.detach()], 1)
    _, inv = torch.unique(key, dim=0, return_inverse=True)
    parts, idxs = [], []
    for g in range(int(inv.max()) + 1):
        m = (inv == g).nonzero(as_tuple=True)[0]
        i0 = m[0]
        parts.append(depth_varying_blur(x[m], ax[i0], ln[i0], lf[i0]))
        idxs.append(m)
    return torch.zeros_like(x).index_copy(0, torch.cat(idxs), torch.cat(parts))


def _gather(p, labels):
    """Per-tissue parameter -> per-pixel map.

    Accepts (n_tissue,), one setting shared by the batch, or (B, n_tissue),
    a separate draw per image. Per-image draws matter more than they look:
    with one draw per batch, every image in a gradient step comes from the
    same simulated scanner, so each step sees exactly one domain and the
    gradient is correspondingly noisy.
    """
    if p.dim() == 1:
        return p[labels]
    B, H, W = labels.shape
    return torch.gather(p, 1, labels.reshape(B, -1)).reshape(B, H, W)


def _bc(v):
    """Global parameter -> broadcastable over (B, H, W)."""
    v = torch.as_tensor(v)
    return v.reshape(-1, 1, 1) if v.dim() == 1 and v.numel() > 1 else v.reshape(())


def simulate(labels, params, generator=None, ablate=()):
    """Render synthetic B-mode images from integer tissue label maps.

    labels : (B, H, W) long, values indexing into the per-tissue parameters
    params : dict of tensors; per-tissue entries have shape (n_tissue,) and
             global entries are scalars. All are differentiable.
    ablate : any of "speckle", "atten", "shadow", "psf" -- switches that
             component off, so its contribution can be measured.

    Returns (B, H, W) float in [0, 1], the displayed B-mode image.
    """
    B, H, W = labels.shape
    dev, dt = labels.device, params["amp"].dtype

    amp = _gather(params["amp"], labels)     # scatterer amplitude per tissue
    dens = _gather(params["dens"], labels)   # scatterer density per tissue
    atten = _gather(params["atten"], labels) # attenuation coefficient per tissue

    # 1. sub-resolution scatterers: Gaussian field modulated by density, so a
    #    fully developed speckle pattern falls out of the envelope step below.
    #    "speckle" sets the diffuse fraction: the split between a coherent
    #    (deterministic) and a diffuse (random) scattering component, which is
    #    the Rician model. 1.0 is fully developed Rayleigh speckle, 0.0 is a
    #    smooth coherent image, and the values between are the partially
    #    developed speckle you actually see once a scanner has applied
    #    compounding, harmonic imaging or speckle reduction -- or once an image
    #    has simply been downsampled. Defaults to 1.0, so a params dict without
    #    the key behaves exactly as before.
    s = params.get("speckle")
    s = torch.ones((), device=dev, dtype=dt) if s is None else _bc(s).clamp(0, 1)
    if "speckle" in ablate:
        s = torch.zeros((), device=dev, dtype=dt)
    noise = torch.randn(B, H, W, device=dev, dtype=dt, generator=generator)
    noise_q = torch.randn(B, H, W, device=dev, dtype=dt, generator=generator)
    sparse = torch.rand(B, H, W, device=dev, dtype=dt, generator=generator)
    mask = (sparse < dens.clamp(0, 1)).to(dt)
    coherent = amp * dens.clamp(0, 1).sqrt() * (1 - s)
    diffuse = amp * mask * s
    scat = coherent + diffuse * noise
    scat_q = diffuse * noise_q

    # 2 + 3. attenuation and shadowing accumulate down each A-line. Shadowing
    #    is what makes the accumulation depend on the tissues *above* a pixel;
    #    removing it leaves a plain depth ramp that is the same across the image.
    depth_step = atten / H
    cum = torch.cumsum(depth_step, dim=1)
    if "shadow" in ablate:
        cum = cum.mean(dim=2, keepdim=True).expand_as(cum)
    gain = torch.zeros((), device=dev, dtype=dt) if "atten" in ablate \
        else _bc(params["atten_gain"]).clamp_min(0)
    decay = torch.exp(-gain * cum)
    scat, scat_q = scat * decay, scat_q * decay

    # 4. beam: the point spread function.
    if "psf" in ablate:
        field, field_q = scat, scat_q
    else:
        psf = (params["psf_ax"], params["psf_lat_near"], params["psf_lat_far"])
        field = _blur_grouped(scat, *psf)
        field_q = _blur_grouped(scat_q, *psf)

    # 5. envelope detection. The quadrature component of a blurred Gaussian
    #    scatterer field is an independent draw with the same statistics, so
    #    the magnitude is Rayleigh-distributed -- real ultrasound speckle.
    env = torch.sqrt(field ** 2 + field_q ** 2 + EPS)

    # 6. time-gain compensation. The operator sets TGC to flatten the image,
    #    so it must undo the *actual* accumulated attenuation rather than ride
    #    on a free-standing ramp -- otherwise everything below mid-depth goes
    #    black and no anatomy survives. tgc is the fraction compensated:
    #    1.0 is a perfectly set machine, below is under-gained at depth, above
    #    over-gained. Operators get this wrong in both directions, which is
    #    one of the real domain shifts this is meant to cover.
    profile = cum.mean(dim=2, keepdim=True)          # (B, H, 1) mean depth ramp
    env = env * torch.exp(_bc(params["tgc"]).clamp(0, 1.5) * gain * profile)

    # 7. log compression into the displayed dynamic range.
    db = 20.0 * torch.log10(env + EPS)
    lo = db.amax(dim=(1, 2), keepdim=True) - _bc(params["dyn_range"]).clamp_min(5.0)
    hi = db.amax(dim=(1, 2), keepdim=True)
    img = ((db - lo) / (hi - lo).clamp_min(EPS)).clamp(0, 1)

    img = img + _bc(params["noise_floor"]).clamp_min(0) * torch.randn(
        B, H, W, device=dev, dtype=dt, generator=generator)
    return img.clamp(0, 1)


def default_params(n_tissue, device="cpu", dtype=torch.float32):
    """Physically plausible starting point, before any randomisation."""
    t = lambda v: torch.tensor(v, device=device, dtype=dtype)
    return {
        "amp": t([0.15, 0.6, 1.0, 0.35, 0.05][:n_tissue] + [0.5] * max(0, n_tissue - 5)),
        "dens": t([0.5, 0.7, 0.9, 0.6, 0.1][:n_tissue] + [0.6] * max(0, n_tissue - 5)),
        "atten": t([0.8, 1.2, 1.6, 1.0, 0.1][:n_tissue] + [1.0] * max(0, n_tissue - 5)),
        "atten_gain": t(2.5),
        "psf_ax": t(1.1),
        "psf_lat_near": t(1.4),
        "psf_lat_far": t(3.2),
        "tgc": t(0.9),
        "dyn_range": t(55.0),
        "noise_floor": t(0.02),
    }
