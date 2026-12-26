# SynthUS — differentiable domain randomisation for ultrasound

Does a physically grounded, **differentiable** B-mode simulator make a better
domain-randomisation prior than SynthSeg's deliberately unrealistic Gaussian
model? I built the simulator, calibrated it against real ultrasound, trained
segmentation networks on synthetic images only, and measured transfer to three
real datasets.

**The short answer is no — and the more useful finding is that the experiment
most people would run cannot tell the difference.** Across three seeds, the
gap between the best and worst randomisation strategy is smaller than the gap
between two seeds of the same strategy. A single-seed comparison, which is what
this kind of study usually reports, would have supported three mutually
contradictory conclusions depending on which seed I happened to run.

```
arm         n    mean     std    breast   nerve   fetal   per-seed
coverage    3   0.389   0.036     0.373   0.061   0.733   0.349  0.399  0.419
naive       3   0.380   0.085     0.349   0.068   0.721   0.441  0.282  0.415
handtuned   3   0.328   0.054     0.331   0.048   0.605   0.372  0.345  0.267
learned     1   0.256     ---      0.254   0.027   0.488   0.256
```

Dice on real data. Every network was trained on synthetic images alone and
never saw a real segmentation label.

![per-seed results](figures/seeds.png)

Paired across shared seeds, every difference sits inside its own spread:

```
naive     - handtuned   +0.052 +/- 0.107    [+0.070, -0.062, +0.149]
naive     - coverage    -0.009 +/- 0.105    [+0.093, -0.117, -0.004]
handtuned - coverage    -0.061 +/- 0.088    [+0.023, -0.054, -0.152]
```

And the point about single seeds, which is the result I would defend hardest:

```
seed 0:  best = naive      (0.441),  worst = coverage   (0.349),  gap 0.093
seed 1:  best = coverage   (0.399),  worst = naive      (0.282),  gap 0.117
seed 2:  best = coverage   (0.419),  worst = handtuned  (0.267),  gap 0.152
```

Each of those gaps is the size that gets reported as an improvement.

## Why ultrasound breaks SynthSeg

SynthSeg trains on images rendered from label maps with a random Gaussian
intensity per label, so the network never sees a fixed contrast and transfers
to modalities it was never trained on. The generative model is wrong on
purpose, and in MRI that is fine, because MRI contrast really is roughly
piecewise-constant per tissue.

Ultrasound is not. A B-mode image is speckle: the interference pattern of
sub-resolution scatterers, shaped by a depth-varying point spread function,
attenuated with depth, shadowed by whatever lies above, and log-compressed into
a display range. None of that is in a per-label Gaussian. The obvious move is
to put the physics in, and because the simulator is differentiable, to *learn*
the randomisation distribution rather than hand-tune it.

That is what this repository tests.

## The forward model

`synthus/simulator.py` is a differentiable B-mode forward model in PyTorch:

1. **scattering** — per-tissue amplitude and density, as a coherent plus a
   diffuse component (the Rician model), so the diffuse fraction controls
   whether speckle is fully developed or absent
2. **attenuation** — accumulated along each A-line, per tissue
3. **shadowing** — the same accumulation, which is what makes a pixel depend on
   the tissue *above* it
4. **beam** — separable anisotropic Gaussian PSF that widens with depth
5. **envelope** — magnitude of the complex echo, giving Rayleigh speckle
6. **TGC** — operator gain, modelled as the *fraction* of the real attenuation
   compensated, so the image stays readable at depth
7. **log compression** into a displayed dynamic range

Every step is differentiable with respect to its parameters, verified by a test
that backpropagates to each one.

### Calibration, not eyeballing

Picking the ranges by eye produced speckle with lateral/axial autocorrelation
0.89 / 0.77 against 0.98 / 0.93 for real B-mode. Matching that directly was a
trap: real images score high partly because of large-scale anatomy, not fine
texture. Removing structure with a high-pass filter first gives the real
speckle statistics as sd 0.099, autocorrelation 0.89 lateral and 0.67 axial —
anisotropic, as it should be, since axial resolution beats lateral.

A grid search over the PSF against those statistics lands at
`psf_ax 2.2, psf_lat_near 3.6, psf_lat_far 6.5`, giving sd 0.095 and
autocorrelation 0.88 / 0.68. The hand-tuned ranges are centred there.

![calibration](figures/calibration.png)

## The arms

All four train the same U-Net (482k parameters) on synthetic images only.

| arm | what it is |
|---|---|
| `naive` | SynthSeg's model transplanted unchanged: random Gaussian intensity per label, bias field, blur, noise |
| `handtuned` | the physics simulator, ranges centred on the calibration above |
| `learned` | the same simulator, with the randomisation distribution optimised by gradient descent through the forward model |
| `coverage` | the same simulator with the diffuse fraction randomised over its whole range, including nearly zero |

![samples](figures/samples.png)

The `learned` arm uses real images **without their labels**, and only to shape
the distribution: it matches feature statistics (MMD) between rendered and real
batches, and that gradient updates the physics parameters alone. Real masks are
loaded in exactly one function, `evaluate()`.

## Data

650 real images with masks, at 128x128, from three public datasets: 250 breast
(BUSI), 200 nerve (Kaggle ultrasound nerve segmentation) and 200 fetal head.
`extract.py` downloads and normalises them.

## What actually mattered

Two implementation details dominated everything the physics did.

**One parameter draw per batch.** Drawing a single parameter set per batch
means every image in a gradient step comes from the same simulated scanner, so
each step sees exactly one domain. Moving to per-image draws is the single
biggest change in the repository.

**Evaluating a raw checkpoint.** Before weight averaging, consecutive
evaluations 200 steps apart swung by up to 0.24 Dice — larger than any effect
being measured. One ablation read 0.076 at step 1250 and 0.315 at step 1500.
Evaluating an EMA of the weights turned the curves monotonic.

The first version of this experiment had both problems, and its conclusions
were different. Those runs are kept in `results_perbatch/` rather than deleted,
because the contrast is the most useful thing here: the same code, the same
data, two defensible-looking sets of numbers.

![training curves](figures/curves.png)

## Ablations

One seed each, against the full physics model at 0.372 — so read these as
indicative, not as the +/- 0.09 precision the main table lacks.

```
full physics        0.372
no speckle          0.370   (-0.001)
no attenuation      0.180   (-0.192)
no shadowing        0.168   (-0.203)
no PSF              0.386   (+0.015)
```

![ablation](figures/ablation.png)

Attenuation and shadowing carry the model; speckle and the PSF cost nothing to
remove. That is an awkward result for the premise: the two components that make
ultrasound *look* like ultrasound are the two the network does not need, while
the two that encode where energy goes are the two it does.

## Why the learned arm did not work

The gradient path is real — a test backpropagates from a rendered image to
every physics parameter, and it is non-zero. But the distribution barely moved:
over 1200 steps the centres drifted less than a third of their range
(`psf_ax` 2.10 to 1.86, `psf_lat_far` 6.25 to 5.23, `dyn_range` 32.0 to 26.4),
the sampling widths *grew* slightly rather than collapsing (0.55 to 0.58), and
the MMD did not trend down (0.044 to 0.034 with swings either side, including
negative values from the unbiased estimator).

So this is not "learned randomisation fails". It is that a 16-sample MMD
estimate is too noisy a signal to move a 30-parameter distribution in this
budget. Fixing that means a larger effective batch for the statistic, a
lower-variance divergence, or far more steps — not a different conclusion about
differentiable simulation.

One earlier run is worth recording: under the per-batch pipeline, the learned
PSF converged to `psf_ax 2.0, psf_lat_near 4.1, psf_lat_far 6.7`, close to the
`2.2 / 3.6 / 6.5` found independently by statistical calibration. Gradient
descent through the simulator recovered beam parameters from unlabelled images
alone. That part works; it just did not help downstream.

## Honest limitations

- **Three seeds is not enough.** It is enough to show the differences are not
  resolved, which is the claim I make, and not enough to resolve them.
- **Ablations are single-seed** and should not be over-read.
- **The label maps are generic blobs**, while the real targets are a breast
  lesion, a brachial plexus and a fetal skull ring. Nerve Dice never exceeds
  0.10 in any arm, which says the shape prior — not the appearance model — is
  the binding constraint on that domain. Testing that is the obvious next
  experiment and I have not run it.
- 128x128, a 482k-parameter U-Net and 1200 steps, all set by a 2-core CPU
  budget. Absolute Dice would be higher with more; I would not expect the
  ordering to change, but I have not shown that.
- The simulator is 2-D and has no refraction, reverberation or motion.

## What I would do next

1. Match the label-map generator to each target's shape statistics and re-run.
   If nerve Dice moves and the appearance arms still tie, the shape prior is
   confirmed as the bottleneck.
2. Replace the MMD estimator with something lower-variance, and give the
   randomiser many more steps than the network.
3. Ten seeds on the two surviving arms, which is what it would take to resolve
   a 0.05 difference at this variance.

## Reproducing

```bash
pip install torch numpy pillow matplotlib pytest
python extract.py          # downloads and normalises the three real datasets
python run_all.py 600      # trains everything, resumably; re-run until it prints the table
python analyse.py          # the statistics quoted above
python figures.py          # every figure in figures/
python -m pytest tests -q  # 18 tests
```

`run_all.py` checkpoints after every evaluation and resumes where it stopped,
so the whole experiment survives being run in short sessions.

## Layout

```
synthus/simulator.py   differentiable B-mode forward model
synthus/labelmaps.py   random anatomy, with distractor structures
synthus/randomise.py   the four randomisation strategies
synthus/unet.py        the network and losses
synthus/train.py       training, EMA, evaluation on real data
extract.py             real data download and normalisation
run_all.py             the experiment, resumable
analyse.py             statistics
figures.py             figures
tests/                 18 tests
results/               one JSON per run
results_perbatch/      the earlier, noisier pipeline, kept for contrast
```

Imene Guizani — imenguizeni020@gmail.com
