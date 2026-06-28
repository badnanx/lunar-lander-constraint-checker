"""Minimal demo: run the constraint checker C(y, f) on one sample frame.

Shows C(y, f) reading the lander pose off the pixels and returning per-axis signed margins, first for an
f that matches the frame (all axes satisfied) and then for an f with a deliberate 8-pixel x error (the x
margin goes negative, the others stay satisfied). This is the whole point: a pose claim is checked against
the image, not asserted.
"""
import os

import numpy as np

import checker

HERE = os.path.dirname(os.path.abspath(__file__))
STATE_TH = 4


def fmt(p):
    return (f"x={p['x']:+5.1f}  y={p['y']:+5.1f}  theta={p.get('theta', float('nan')):+5.1f}   "
            f"-> {'SATISFIED' if p['overall'] >= 0 else 'VIOLATED'} (overall {p['overall']:+.1f})")


def main():
    d = np.load(os.path.join(HERE, "sample", "frames.npz"), allow_pickle=True)
    imgs, states = d["imgs"], d["states"]

    # calibrate the geometric tilt reader on the labeled sample (one-time, picks axis + head side)
    masks = [checker.lander_mask(im) for im in imgs]
    reader = checker.TiltReader()
    reader.calibrate([m for m in masks if m is not None],
                     [s[STATE_TH] for s, m in zip(states, masks) if m is not None])

    i = 0
    img = imgs[i]
    info = checker.parse(img, reader)
    cx, cy = info["centroid"]
    th = info["theta"]
    print(f"frame {i}: lander read at  centroid=({cx:.1f},{cy:.1f}) px,  tilt={np.degrees(th):+.0f} deg\n")

    f_ok = (cx, cy, th)                       # f matches what the image shows
    f_bad = (cx + 8.0, cy, th)                # f claims the lander is 8 px to the right of where it is
    print("C(y, f) with f matching the frame:")
    print("   ", fmt(checker.pose(img, f_ok, info, reader)))
    print("\nC(y, f) with f wrong by 8 px in x:")
    print("   ", fmt(checker.pose(img, f_bad, info, reader)))

    full = checker.check(img, f=f_ok, tilt_reader=reader)
    print(f"\nextra physical constraints: above_ground={full['above_ground']:+.1f}  on_pad={full['on_pad']:+.1f}")


if __name__ == "__main__":
    main()
