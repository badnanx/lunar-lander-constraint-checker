"""Analyze the geometric tilt reader's 180-degree failure mode (the 'seam').

Background: the reader fixes the lander's tilt LINE from the mask's principal axis, then decides which
end is the HEAD from the trapezoid skew (narrow head, wide splayed feet). The one way it fails is a
180-degree flip: the skew picks the wrong end, so extracted = true +/- 180.

Two distinct '180' effects, kept separate:
  - the FLIP: a reader error (wrong head end). Counted here as circular error > 90 deg.
  - the WRAP: +179 and -179 deg are 2 deg apart but sit at opposite ends of the axis; that is the
    circular seam of the angle itself, not an error. The circular error metric handles it.

What this does: read the tilt on many frames across the full tilt range, measure the flip rate by tilt
band, and render real flip cases so the failures can be eyeballed.

Data source:
  - default        : runs on the committed sample/seam_frames.npz (a tilt-stratified stress set that
                     reaches full inversion), so it works with no setup.
  - --data <dir>   : instead scans the full dataset (keeps every large-tilt frame, subsamples the dense
                     low-tilt ones), for the higher-count version behind the README numbers.
"""
import argparse
import glob
import math
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import checker

STATE_TH = 4
HERE = os.path.dirname(os.path.abspath(__file__))
SEAM_NPZ = os.path.join(HERE, "sample", "seam_frames.npz")


def head_vector(mask, axis, head_skew_sign):
    """Recompute the head unit vector the reader used, so the chosen head end can be drawn as an arrow.
    Mirrors the body of checker.measure_theta."""
    major, minor, _ = checker.principal_axes(mask)
    e = major if axis == "major" else minor
    mx, my = checker._math_coords(mask)
    proj = mx * e[0] + my * e[1]                       # pixels projected onto the tilt axis
    s = np.sign(float(np.mean(proj ** 3))) or 1.0      # which way the long (feet) tail points
    return e * s * head_skew_sign                      # head = opposite end, with the calibrated sign


def fit_set(data, rng):
    """Masks + true thetas to calibrate the reader's convention on (axis + head side)."""
    if data:                                           # sample a few frames from 60 random episodes
        masks, ths = [], []
        for path in rng.permutation(sorted(glob.glob(os.path.join(data, "*.npz"))))[:60]:
            with np.load(path) as d:
                I, S = d["imgs"], d["states"]
            for t in rng.permutation(len(I))[:6]:
                if checker.fully_visible(I[t]):
                    m = checker.lander_mask(I[t])
                    if m is not None:
                        masks.append(m); ths.append(float(S[t, STATE_TH]))
        return masks, ths
    d = np.load(SEAM_NPZ, allow_pickle=True)           # calibrate on a random subset of the committed sample
    I, S = d["imgs"], d["states"]
    idx = rng.choice(len(I), size=min(len(I), 150), replace=False)
    masks = [checker.lander_mask(I[i]) for i in idx]
    return [m for m in masks if m is not None], [float(S[i, STATE_TH]) for i, m in zip(idx, masks) if m is not None]


def frames(data, rng):
    """Yield (img, true_theta_rad) for the analysis pass, from --data or the committed sample."""
    if data:
        for path in sorted(glob.glob(os.path.join(data, "*.npz"))):
            with np.load(path) as d:
                I, S = d["imgs"], d["states"]
            for t in range(len(I)):
                if not checker.fully_visible(I[t]):
                    continue
                td = float(S[t, STATE_TH])
                if abs(math.degrees(td)) < 60 and rng.random() > 0.2:   # keep all large tilts, thin the rest
                    continue
                yield I[t], td
    else:
        d = np.load(SEAM_NPZ, allow_pickle=True)
        I, S = d["imgs"], d["states"]
        for i in range(len(I)):
            yield I[i], float(S[i, STATE_TH])


def run(data=None, seed=0):
    """Run the seam analysis (committed sample by default, or scan `data`), print the table, save the figure."""
    rng = np.random.default_rng(seed)

    # 1) calibrate the reader's two conventions, then read tilt on every analysis frame
    reader = checker.TiltReader()
    cal = reader.calibrate(*fit_set(data, rng))
    true_d, hat_d, npix_d, examples = [], [], [], []   # examples = collected flip cases (img, mask, ...)
    for img, td in frames(data, rng):
        m = checker.lander_mask(img)
        if m is None:
            continue
        hd = math.degrees(reader(m))                   # extracted tilt (deg)
        true_d.append(math.degrees(td)); hat_d.append(hd); npix_d.append(int(m.sum()))
        if checker.circ_err_deg(math.radians(hd), td) > 90:   # this frame flipped
            examples.append((img, m, math.degrees(td), hd, True))

    # 2) per-frame circular error, and the flip flag (error past 90 deg = wrong head end)
    true_d, hat_d, npix = np.array(true_d), np.array(hat_d), np.array(npix_d)
    err = np.array([checker.circ_err_deg(math.radians(h), math.radians(t)) for h, t in zip(hat_d, true_d)])
    flip = err > 90
    ad = np.abs(true_d)                                 # |true tilt| in degrees
    bands = [("0-30", ad <= 30), ("30-60", (ad > 30) & (ad <= 60)), ("60-90", (ad > 60) & (ad <= 90)),
             ("90-120", (ad > 90) & (ad <= 120)), ("120-150", (ad > 120) & (ad <= 150)),
             ("150-180", ad > 150)]

    # 3) print the table
    print(f"source: {'scan of ' + data if data else 'committed seam sample'}")
    print(f"calibration: {cal}")
    print(f"scanned {len(true_d)} frames\n")
    print(f"  {'|theta| band':>14} {'n':>5} {'flip rate':>10} {'median err (no flip)':>22}")
    for name, mb in bands:
        if mb.sum():
            nf = ~flip & mb                            # the non-flipped frames in this band
            med = np.median(err[nf]) if nf.sum() else float("nan")
            print(f"  {name:>14} {int(mb.sum()):>5} {np.mean(flip[mb])*100:>8.1f}% {med:>20.1f} deg")
    print(f"\n  overall flip rate: {np.mean(flip)*100:.1f}%   "
          f"(past 120 deg: {np.mean(flip[ad>120])*100:.1f}% of {int((ad>120).sum())} frames)")
    print(f"  mask size (purple px): flips median {np.median(npix[flip]) if flip.any() else float('nan'):.0f}  "
          f"vs  non-flips median {np.median(npix[~flip]):.0f}   (smaller mask = a mild co-factor)")

    # 4) figure: (top-left) extracted-vs-true scatter, (top-right) flip rate by band, (bottom) flip cases
    fig = plt.figure(figsize=(13, 7.5))
    gs = fig.add_gridspec(2, 2, height_ratios=[1, 1.1])
    a1 = fig.add_subplot(gs[0, 0]); a2 = fig.add_subplot(gs[0, 1])

    a1.plot([-180, 180], [-180, 180], color="#ccc", lw=1, zorder=0)        # y=x: a correct read
    a1.plot([-180, 180], [0, 360], color="#f3c", lw=0.8, ls=":", zorder=0)  # +180 line: a flipped read
    a1.plot([-180, 180], [-360, 0], color="#f3c", lw=0.8, ls=":", zorder=0)  # -180 line: a flipped read
    a1.scatter(true_d[~flip], hat_d[~flip], s=14, c="#2a6", label="ok (on y=x)")
    a1.scatter(true_d[flip], hat_d[flip], s=26, c="#d33", marker="x", label="180-deg flip")
    a1.set_xlim(-185, 185); a1.set_ylim(-185, 185); a1.set_aspect("equal")
    a1.set_xlabel("true tilt (deg)"); a1.set_ylabel("extracted tilt (deg)")
    a1.set_title("Extracted vs true: flips (red) sit on the dotted +/-180 lines"); a1.legend(fontsize=8)
    a1.grid(alpha=0.2)

    names = [n for n, m in bands if m.sum()]
    rates = [np.mean(flip[m]) * 100 for n, m in bands if m.sum()]
    ns = [int(m.sum()) for n, m in bands if m.sum()]
    a2.bar(names, rates, color=["#5a3d8a" if r == 0 else "#d33" for r in rates])
    for i, (r, nv) in enumerate(zip(rates, ns)):
        a2.text(i, r + 0.5, f"{r:.0f}%\nn={nv}", ha="center", va="bottom", fontsize=8)
    a2.set_xlabel("|true tilt| band (deg)"); a2.set_ylabel("180-deg flip rate (%)")
    a2.set_title("Flips rise with tilt, peak near 90-150 deg"); a2.set_ylim(0, max(rates + [5]) * 1.3)

    # bottom row: actual flip cases, with the arrow showing the (wrong) end the reader called the head
    picks = [examples[i] for i in rng.choice(len(examples), size=min(6, len(examples)), replace=False)] \
        if examples else []
    k = max(1, len(picks))
    for j in range(len(picks)):
        ax = fig.add_subplot(2, k, k + j + 1)
        img, m, td, hd, fl = picks[j]
        ax.imshow(img); ax.set_xticks([]); ax.set_yticks([])
        ys, xs = np.where(m); cx, cy = xs.mean(), ys.mean()
        hv = head_vector(m, reader.axis, reader.head_skew_sign)
        L = 0.5 * (xs.max() - xs.min() + ys.max() - ys.min())               # arrow length ~ lander size
        ax.arrow(cx, cy, L * hv[0], -L * hv[1], color="red", width=0.6, head_width=3,
                 length_includes_head=True)                                  # points at the WRONG head end
        ax.set_title(f"true {td:+.0f}, read {hd:+.0f}\nFLIP", fontsize=8, color="#d33")
    fig.suptitle("The 180-degree seam: where the geometric tilt reader's head/feet disambiguation fails\n"
                 "(arrow = the end the reader called the HEAD; these are all flips)", fontsize=12)
    os.makedirs(os.path.join(HERE, "figures"), exist_ok=True)
    out = os.path.join(HERE, "figures", "seam_analysis.png")
    fig.tight_layout(rect=[0, 0, 1, 0.94]); fig.savefig(out, dpi=120, bbox_inches="tight"); plt.close(fig)
    print(f"\nwrote {out}")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=None, help="scan this dataset dir instead of the committed seam sample")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    run(data=args.data, seed=args.seed)


if __name__ == "__main__":
    main()
