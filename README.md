# Constraint checker `C(y, f)` for Lunar Lander

A small, self-contained checker that reads a lander's pose off an image and reports, as a signed margin,
whether the image agrees with a claimed physical state. It runs on pixels, so it gives the same answer for
a real frame and a generated one, which is what lets a generated result be verified rather than asserted.

Given an image `y` (real or decoded) and a physical vector `f = (x, y, theta)`, it segments the lander,
reads its pose `(x̂, ŷ, θ̂)`, and returns one margin per axis:

```
C(y, f) = [ eps_x - |x̂ - x| ,  eps_y - |ŷ - y| ,  eps_theta - |θ̂ - theta| ]
```

Each component is `>= 0` when that axis matches `f` within tolerance, and negative by the amount it is
violated. `C(y, f) >= 0` on every axis means the image shows the lander where `f` says it is.

## What is inside

| reader | reads | how |
|---|---|---|
| position | centroid `(x̂, ŷ)` | segmentation mask of the lander |
| tilt | angle `θ̂` | geometric: principal axis for the tilt line, third-moment skew over the lander's trapezoid (narrow head, wide feet) to resolve the 180-degree head/feet ambiguity. No network, so no train/test domain shift |

Two extra physical constraints are also provided, separate from the pose-agreement `C(y, f)`:
`above_ground` (lander bottom above the terrain line) and `on_pad` (feet within the landing-pad span).

Everything is `numpy` + `scipy`. There is no model, no torch, and no project config to import.

## Install and run

**New here? Read [`walkthrough.ipynb`](walkthrough.ipynb)** first. It is pre-rendered (outputs and figures
embedded), so it reads top to bottom on GitHub with nothing to run, and it is the guided tour of everything
below.

```bash
pip install -r requirements.txt
python demo.py            # run C(y, f) on one sample frame (a satisfied case and a deliberately violated one)
python benchmark.py       # extraction error vs ground truth on held-out frames, writes figures/accuracy.png
python seam_analysis.py   # characterize the 180-degree tilt-flip failure mode, writes figures/seam_analysis.png
```

All three run on the committed `sample/` out of the box. To rebuild the samples from a dataset:

```bash
python make_sample.py --data /path/to/episodes              # representative sample  -> sample/frames.npz
python make_sample.py --data /path/to/episodes --stratify   # tilt-stress sample     -> sample/seam_frames.npz
```

## Using it in your own pipeline

A complete example in three steps: calibrate the tilt reader once, get the position units right, then call
`check`. See `demo.py` for a runnable version.

**1. Calibrate the tilt reader once.** The geometric reader has two conventions it cannot guess (which
principal axis is the head-feet line, and which side the head is on); `calibrate` picks them from a handful
of frames whose true angle is known. Build masks with `lander_mask` and pass the matching true angles in
radians:

```python
import checker
reader = checker.TiltReader()
masks = [checker.lander_mask(im) for im in labeled_frames]       # a few dozen frames is plenty
reader.calibrate([m for m in masks if m is not None],
                 [th for th, m in zip(true_theta_rad, masks) if m is not None])
```

If you only need position, skip this and pass `tilt_reader=None`; the theta margin is simply omitted.

**2. Get the position units right.** This is the one integration gotcha. `C(y, f)` compares `f`'s x, y
directly to the lander's centroid, which is measured in PIXELS, so `f`'s position must be in pixels too.
The tilt part of `f` is always in radians.

- If the target is already a pixel location, pass it as is.
- If the target is in world / simulator units, fit the linear pixel-to-world map once on labeled frames
  (centroid versus true x, y) and convert. `benchmark.py` shows that fit (`_linfit`), as
  `centroid_x ~ slope * world_x + intercept`.

**3. Call the checker.**

```python
res = checker.check(img, f=(x_px, y_px, theta_rad), tilt_reader=reader,
                    eps_px=4.0, eps_deg=12.0)        # tolerances: how close still counts as satisfied
res["pose"]       # {'x':.., 'y':.., 'theta':.., 'overall':..} signed margins, >= 0 = within tolerance
res["satisfied"]  # {'pose': bool, 'above_ground': bool, 'on_pad': bool}
```

A margin is the tolerance minus the error, so `>= 0` means that axis is within tolerance and a negative
value is how far it is off; `res["pose"]["overall"]` is the worst axis. `img` is HxWx3, uint8 or float,
channels-last or channels-first (the checker normalizes it). For the raw measurements without the margins,
use `checker.parse(img, reader)`.

**Tilt is plain radians**, both the `theta` you pass in `f` and the `theta` the reader returns. No
`(cos, sin)` encoding is used or required, so this drops straight into a raw-radian pipeline. Angle
comparisons use circular distance internally, so a target near +/-180 is matched correctly across the wrap.

## Replacing your own checker

To swap an existing pose-constraint check for this one:

- **Same domain (Lunar Lander frames): it is a drop-in.** Import `checker`, calibrate the reader once (see
  above), and replace each "is this pose satisfied" call with `checker.check(img, f, tilt_reader=reader)`,
  reading `res["satisfied"]["pose"]` for a boolean or `res["pose"]` for the per-axis margins.
- **Another domain (not Lunar Lander): swap one function.** The segmentation (`purple_mask`) is the only
  environment-specific piece; replace it and every reader and the checker downstream are unchanged.

The interface to map your call sites onto:

| | what | format |
|---|---|---|
| input | the image to verify | HxWx3, uint8 or float |
| input | the target pose `f` | `(x_px, y_px, theta_rad)`, position in PIXELS (see the units note above) |
| output | `res["pose"]` | per-axis signed margins `{x, y, theta, overall}`, `>= 0` = within tolerance |
| output | `res["satisfied"]` | booleans `{pose, above_ground, on_pad}` |

**Scope.** This is a verifier: it reads the pose off the pixels and reports signed margins. It is not a
differentiable loss and not a corrector, so it replaces a "does this image satisfy the constraint?" check,
not a guidance or optimization step.

## Accuracy

Measured on held-out frames drawn at random across all episodes (the tilt reader's convention and the
pixel-to-world position fit are calibrated on a disjoint half, so the reported error is not fit on the same
frames it is scored on). Reproduce with `python benchmark.py`.

| quantity | error | coverage |
|---|---|---|
| x | 0.001 world units (0.06 px centroid consistency) | 100% |
| y | 0.001 world units (0.07 px centroid consistency) | 100% |
| theta | 1.8 deg median (reader noise floor 2.2 deg) | 100% |
| 180-deg head/feet flips | 0% on this sample | |

The error is scatter, not a consistent offset: the mean signed error (bias) is near zero on every axis
(tilt about -0.5 degrees, x and y essentially zero), so the few-degree tilt number is spread around the
truth, not a fixed lean. `benchmark.py` prints the bias next to each magnitude.

Error by tilt magnitude stays near the floor across the full range:

| \|true theta\| | median error | n |
|---|---|---|
| 0 to 15 deg | 1.5 deg | 36 |
| 15 to 30 deg | 1.9 deg | 16 |
| 30 to 60 deg | 1.9 deg | 18 |
| 60 to 180 deg | 1.8 deg | 13 |

![accuracy](figures/accuracy.png)

The sample is drawn uniformly across episodes and frames, which gives broader tilt coverage than the raw
frame distribution (where the upright start dominates). That is deliberate: it stresses the tilt reader
across its range rather than scoring it mostly on easy upright frames.

## The 180-degree seam (the one failure mode)

The geometric reader fixes the tilt LINE from the principal axis, then decides which end is the head from
the trapezoid skew (narrow head, wide feet). The only way it fails is a 180-degree head/feet flip:
extracted = true +/- 180. Run `python seam_analysis.py` to characterize it (it uses the committed,
tilt-stratified `sample/seam_frames.npz`, which reaches full inversion; add `--data <dir>` to scan the
full dataset instead).

Two different "180-degree" effects are easy to confuse, and only one of them is this failure:

- The **wrap** is a representation issue: +179 and -179 degrees are the same orientation 2 degrees apart,
  but a raw angle treats them as 358 apart. This checker compares angles with circular distance (the same
  idea as a `(cos, sin)` encoding), so +179 read against a -179 target scores as 2 degrees, not 358. The
  wrap is already handled, and tilt is still reported and compared as plain radians.
- The **flip** is a measurement error and is the failure below: the reader picks the wrong END as the head,
  so it reports the true angle plus or minus 180. A `(cos, sin)` encoding does NOT fix this, because it
  faithfully represents whatever angle it is given, including a flipped one. Only correctly deciding which
  end is the head fixes it, which is the trapezoid-skew step.

- The flips are clean head/feet swaps: every flipped point sits on the +/-180 line, and the tilt line
  itself is read well throughout (non-flip error stays around 2 degrees across the full range). Only the
  end decision flips, not the angle.
- The driver is tilt. Flips are near zero below 60 degrees (the range the decoder renders, and where about
  95% of the data lives) and rise to a few percent past 90 degrees, where the up/down asymmetry the skew
  relies on is weakest. On the full dataset the overall flip rate is about 0.9%.
- The committed seam sample is tilt-balanced by design (capped per band), so the figure's overall rate
  and per-band rates run higher and noisier than the real-data rates above; it is a stress set for the
  failure mode, not a representative sample.
- It is not clearly worst at full inversion: the 150 to 180 degree band shows no flips in either run,
  though that band is too sparse to call safe.
- Mask size is a mild co-factor (flipped frames have somewhat smaller masks), so a small or terrain-merged
  lander adds noise to the skew, but tilt dominates.

![180-degree seam](figures/seam_analysis.png)

## Files

```
walkthrough.ipynb   pre-rendered guided tour (start here); imports the modules below, no duplicated logic
checker.py          the checker: segmentation, position + tilt readers, C(y, f), extra constraints
demo.py             run C(y, f) on one sample frame
benchmark.py        extraction error vs ground truth + the accuracy figure (run() is importable)
seam_analysis.py    characterize the 180-degree tilt-flip failure mode + its figure (run() is importable)
make_sample.py      rebuild the samples from a dataset (default: random per episode; --stratify: tilt-stress)
build_walkthrough.py  regenerate walkthrough.ipynb (needs jupyter; the committed notebook is pre-run)
sample/             labeled frames so every script runs with no data setup (frames.npz + seam_frames.npz)
figures/            the accuracy and seam figures
```

## Context

Built as the verification component of a physically interpretable world model for Gymnasium
`LunarLander-v3` (the 4-Principles PIWM line, arXiv:2503.02143). The checker `C(y, f)` is the verifiable
half of constrained generation: a corrector proposes a latent, the decoder renders it, and `C` confirms on
the pixels that the rendered lander matches the commanded physical state.
