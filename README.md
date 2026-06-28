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

```bash
pip install -r requirements.txt
python demo.py        # run C(y, f) on one sample frame (a satisfied case and a deliberately violated one)
python benchmark.py   # extraction error vs ground truth on held-out frames, writes figures/accuracy.png
```

Both run on the committed `sample/frames.npz` out of the box. To rebuild the sample from a dataset:

```bash
python make_sample.py --data /path/to/episodes   # or set PIWM_DATA_ROOT
```

## Use it on a new frame

```python
import checker

# one-time: calibrate the geometric tilt reader on a few labeled masks (picks the axis/head convention)
reader = checker.TiltReader()
reader.calibrate(list_of_masks, list_of_true_thetas_rad)

# img: HxWx3 uint8 (or float). f: the physical vector the latent claims.
res = checker.check(img, f=(x, y, theta_rad), tilt_reader=reader)
print(res["pose"])        # {'x': ..., 'y': ..., 'theta': ..., 'overall': ...}  signed margins
print(res["satisfied"])   # {'pose': bool, 'above_ground': bool, 'on_pad': bool}
```

`checker.pose(img, f, ...)` returns the per-axis `C(y, f)` margins directly; `checker.parse(img, reader)`
returns the raw measurements (centroid, theta, feet, terrain profile, pad span).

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
extracted = true +/- 180. Run `python seam_analysis.py --data /path/to/episodes` to characterize it.

- The flips are clean head/feet swaps: every flipped point sits on the +/-180 line, and the tilt line
  itself is read well throughout (non-flip error stays 1.8 to 2.3 degrees across the full range). Only the
  end decision flips, not the angle.
- The driver is tilt. Flip rate rises from 0.3% below 30 degrees to about 4% in the 90 to 150 degree band,
  where the up/down asymmetry the skew relies on is weakest. It is rare overall (0.9%) and near zero below
  60 degrees, where about 95% of the data lives.
- It is not worst at full inversion: the 150 to 180 degree band showed no flips, though that band is too
  sparse (n=43) to call safe.
- Mask size is a mild co-factor (flipped frames median 74 purple pixels versus 92), so a small or
  terrain-merged lander adds noise to the skew, but tilt dominates.

![180-degree seam](figures/seam_analysis.png)

## Porting beyond Lunar Lander

Only one function is specific to this environment: `purple_mask`, the lander color segmentation. Replace it
with SAM, an instance segmentation mask, or a motion mask, and every reader and the checker downstream are
unchanged. The tilt reader's trapezoid disambiguation assumes an object with a heavier end (here, splayed
feet); a different object needs a different head/feet cue, which `TiltReader.calibrate` selects from the
candidates against labeled examples.

## Files

```
checker.py       the checker: segmentation, position + tilt readers, C(y, f), extra constraints
demo.py          run C(y, f) on one sample frame
benchmark.py     extraction error vs ground truth + the accuracy figure
make_sample.py   rebuild sample/frames.npz from a dataset (truly random frames per episode)
sample/          a small set of labeled frames so demo and benchmark run with no data setup
figures/         the accuracy figure
```

## Context

Built as the verification component of a physically interpretable world model for Gymnasium
`LunarLander-v3` (the 4-Principles PIWM line, arXiv:2503.02143). The checker `C(y, f)` is the verifiable
half of constrained generation: a corrector proposes a latent, the decoder renders it, and `C` confirms on
the pixels that the rendered lander matches the commanded physical state.
