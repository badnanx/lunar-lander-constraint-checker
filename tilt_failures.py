"""Render figures/tilt_failures.png: a gallery of the frames where the geometric tilt reader fails.

The reader's one failure mode is the 180-degree head/feet flip: it calls the wrong END the head, so it
reports the angle off by 180. This finds the actual flip cases in the committed tilt-stress sample and
shows each frame with the read direction drawn as an arrow (pointing at the end the reader wrongly called
the head). The failures cluster on small, near-ground, high-tilt landers, where the narrow-head / wide-feet
asymmetry the reader relies on is weakest.
"""
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import checker

STATE_TH = 4
HERE = os.path.dirname(os.path.abspath(__file__))


def head_vector(mask, axis, head_skew_sign):
    """The head unit vector the reader chose (math coords), for drawing the read direction."""
    major, minor, _ = checker.principal_axes(mask)
    e = major if axis == "major" else minor
    mx, my = checker._math_coords(mask)
    s = np.sign(float(np.mean((mx * e[0] + my * e[1]) ** 3))) or 1.0
    return e * s * head_skew_sign


def main():
    d = np.load(os.path.join(HERE, "sample", "seam_frames.npz"), allow_pickle=True)
    imgs, states = d["imgs"], d["states"]

    masks = [checker.lander_mask(im) for im in imgs]
    reader = checker.TiltReader()
    reader.calibrate([m for m in masks if m is not None],
                     [s[STATE_TH] for s, m in zip(states, masks) if m is not None])

    fails = []
    for im, m, s in zip(imgs, masks, states):
        if m is None:
            continue
        true_d = float(np.degrees(s[STATE_TH]))
        read_d = float(np.degrees(reader(m)))
        if checker.circ_err_deg(np.radians(read_d), np.radians(true_d)) > 90:
            fails.append((im, m, true_d, read_d))
    fails.sort(key=lambda f: abs(f[2]))                  # spread of tilt magnitudes

    n = min(6, len(fails))
    pick = [fails[i] for i in np.linspace(0, len(fails) - 1, n).round().astype(int)] if fails else []
    fig, axes = plt.subplots(2, 3, figsize=(13, 7))
    for ax in axes.flat:
        ax.axis("off")
    for ax, (im, m, true_d, read_d) in zip(axes.flat, pick):
        ax.imshow(im)
        ys, xs = np.where(m); cx, cy = xs.mean(), ys.mean()
        hv = head_vector(m, reader.axis, reader.head_skew_sign)
        L = 0.6 * (xs.max() - xs.min() + ys.max() - ys.min())
        ax.arrow(cx, cy, L * hv[0], -L * hv[1], color="red", width=0.8, head_width=4,
                 length_includes_head=True)
        ax.set_title(f"true {true_d:+.0f}deg,  read {read_d:+.0f}deg", fontsize=14, color="#c00")
    fig.suptitle("Where the tilt reader fails: 180-degree head/feet flips\n"
                 "red arrow = the end the reader wrongly called the head (it should point the other way)",
                 fontsize=15)
    os.makedirs(os.path.join(HERE, "figures"), exist_ok=True)
    out = os.path.join(HERE, "figures", "tilt_failures.png")
    fig.tight_layout(rect=[0, 0, 1, 0.92])
    fig.savefig(out, dpi=130, bbox_inches="tight"); plt.close(fig)
    print(f"wrote {out}  ({len(fails)} flip cases found in the sample, showing {n})")


if __name__ == "__main__":
    main()
