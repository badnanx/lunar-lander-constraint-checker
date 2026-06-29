# Constraint checker C(y, f): a short report

## Summary

- The checker reads a lander's pose (x, y, tilt) off an image and reports, per axis, whether the image
  matches a claimed pose f, as a signed margin (>= 0 within tolerance, negative by the amount it is off).
- It runs on pixels, so it gives the same answer on a real frame and a generated one, which is what lets a
  generated result be verified rather than asserted.
- Accuracy on held-out on-screen frames: position to about a pixel, tilt to a 1.8 degree median at 100%
  coverage, with no consistent bias.
- One failure mode: a 180-degree head/feet flip at high tilt. It is rare (about 0.9% on the data, near
  zero below 60 degrees) and is pictured below.

## What it does

Given an image y and a physical vector f = (x, y, theta), C(y, f) returns one signed margin per axis:

```
C(y, f) = [ eps - |x_hat - x| ,  eps - |y_hat - y| ,  eps - |theta_hat - theta| ]
```

It is built from two readers: a position reader (the lander's centroid from the segmentation mask) and a
geometric tilt reader (the principal axis of the mask for the tilt line, then the third-moment skew over
the lander's trapezoid, narrow head and wide feet, to resolve the 180-degree head/feet ambiguity). It is
numpy and scipy, no model; the core is one file, `checker.py`.

## Accuracy

Measured against ground truth on held-out frames where the lander is fully on-screen; clipped or
off-screen landers are excluded, because a clipped lander has a wrong centroid and a distorted shape, so
the numbers below describe the on-screen case only. The tilt convention and the pixel-to-world position
fit are calibrated on a disjoint half, so nothing is scored on the frames it was tuned on.

| quantity | error |
|---|---|
| x, y | about 0.1 px (0.001 world units) |
| tilt | 1.8 deg median (reader floor 2.2 deg) |
| 180-deg flips | 0% on this sample |

Coverage is 100%: the checker found and read the lander in every one of these frames. The error is
scatter, not a consistent offset: the mean signed error (bias) is near zero on every axis, so the
few-degree tilt number is spread around the truth, not a fixed lean.

![accuracy](figures/accuracy.png)

## Where the tilt reader fails

The reader fixes the tilt LINE from the mask's principal axis, then decides which END is the head from the
trapezoid skew (narrow head, wide splayed feet). The one failure is a 180-degree flip: the skew picks the
wrong end, so the read angle is the true angle plus or minus 180. It is rare (about 0.9% overall) and near
zero below 60 degrees of tilt, and it concentrates on small, near-ground, high-tilt landers, where the
up/down asymmetry the reader relies on is weakest. The tilt LINE stays accurate throughout; only the end
decision flips, which is why the failures land cleanly on plus or minus 180.

![tilt reader failures](figures/tilt_failures.png)

The flip is detectable and correctable with any weak prior (temporal continuity between frames, or a rough
orientation guess), and it occurs only at tilts past the range the decoder renders, so it does not arise
when checking generated frames. Full characterization: `seam_analysis.py`.
