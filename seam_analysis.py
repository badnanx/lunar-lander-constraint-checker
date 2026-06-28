"""Analyze the geometric tilt reader's 180-degree failure mode (the 'seam').

The reader fixes the lander's tilt LINE from the mask's principal axis, then decides which end is the
HEAD from the third-moment skew (the trapezoid: narrow head, wide splayed feet). The one way this fails
is a 180-degree flip: the skew picks the wrong end, so extracted = true +/- 180. The flip is expected to
concentrate near +/-180 (upside down), where the up/down shape asymmetry the reader relies on is weakest.

Two distinct '180' effects, kept separate:
  - the FLIP: a reader error (wrong head end). Counted here as circular error > 90 deg.
  - the WRAP: +179 and -179 deg are 2 deg apart but sit at opposite ends of the axis; that is the
    circular seam of the angle itself, not an error. The circular error metric handles it.

This scans a dataset for the rare large-tilt frames (keeps every frame past 60 deg, subsamples the dense
low-tilt frames), measures the flip rate by tilt band, and renders the near-seam landers so the failures
can be eyeballed. Point it at the data with PIWM_DATA_ROOT or --data.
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


def head_vector(mask, axis, head_skew_sign):
    """Recompute the head unit vector (math coords) the reader used, for drawing."""
    major, minor, _ = checker.principal_axes(mask)
    e = major if axis == "major" else minor
    mx, my = checker._math_coords(mask)
    proj = mx * e[0] + my * e[1]
    s = np.sign(float(np.mean(proj ** 3))) or 1.0
    return e * s * head_skew_sign


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.environ.get("PIWM_DATA_ROOT"))
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    if not args.data:
        raise SystemExit("set --data or PIWM_DATA_ROOT")
    rng = np.random.default_rng(args.seed)
    files = sorted(glob.glob(os.path.join(args.data, "*.npz")))

    # 1) calibrate the reader on a random representative fit set (mixed tilts)
    fit_masks, fit_th = [], []
    for path in rng.permutation(files)[:60]:
        with np.load(path) as d:
            I, S = d["imgs"], d["states"]
        for t in rng.permutation(len(I))[:6]:
            if checker.fully_visible(I[t]):
                m = checker.lander_mask(I[t])
                if m is not None:
                    fit_masks.append(m); fit_th.append(float(S[t, STATE_TH]))
    reader = checker.TiltReader()
    cal = reader.calibrate(fit_masks, fit_th)

    # 2) scan: keep EVERY frame past 60 deg, subsample the dense low-tilt frames
    true_d, hat_d, npix_d, examples = [], [], [], []   # examples: (img, mask, true_deg, hat_deg, flip)
    for path in files:
        with np.load(path) as d:
            I, S = d["imgs"], d["states"]
        for t in range(len(I)):
            if not checker.fully_visible(I[t]):
                continue
            td = math.degrees(float(S[t, STATE_TH]))
            if abs(td) < 60 and rng.random() > 0.2:    # subsample easy frames
                continue
            m = checker.lander_mask(I[t])
            if m is None:
                continue
            hd = math.degrees(reader(m))
            true_d.append(td); hat_d.append(hd); npix_d.append(int(m.sum()))
            if checker.circ_err_deg(math.radians(hd), math.radians(td)) > 90:   # collect the actual flips
                examples.append((I[t], m, td, hd, True))

    true_d, hat_d = np.array(true_d), np.array(hat_d)
    err = np.array([checker.circ_err_deg(math.radians(h), math.radians(t)) for h, t in zip(hat_d, true_d)])
    flip = err > 90
    ad = np.abs(true_d)
    bands = [("0-30", ad <= 30), ("30-60", (ad > 30) & (ad <= 60)), ("60-90", (ad > 60) & (ad <= 90)),
             ("90-120", (ad > 90) & (ad <= 120)), ("120-150", (ad > 120) & (ad <= 150)),
             ("150-180", ad > 150)]

    print(f"calibration: {cal}")
    print(f"scanned {len(true_d)} frames (every frame past 60 deg + 20% of the rest)\n")
    print(f"  {'|theta| band':>14} {'n':>5} {'flip rate':>10} {'median err (no flip)':>22}")
    for name, mb in bands:
        if mb.sum():
            nf = ~flip & mb
            med = np.median(err[nf]) if nf.sum() else float("nan")
            print(f"  {name:>14} {int(mb.sum()):>5} {np.mean(flip[mb])*100:>8.1f}% {med:>20.1f} deg")
    print(f"\n  overall flip rate: {np.mean(flip)*100:.1f}%   "
          f"(past 120 deg: {np.mean(flip[ad>120])*100:.1f}% of {int((ad>120).sum())} frames)")
    npix = np.array(npix_d)
    print(f"  mask size (purple px): flips median {np.median(npix[flip]):.0f}  vs  "
          f"non-flips median {np.median(npix[~flip]):.0f}   "
          f"(smaller/degraded mask is a co-factor if flips are much smaller)")

    # 3) figure
    fig = plt.figure(figsize=(13, 7.5))
    gs = fig.add_gridspec(2, 2, height_ratios=[1, 1.1])
    a1 = fig.add_subplot(gs[0, 0]); a2 = fig.add_subplot(gs[0, 1])

    a1.plot([-180, 180], [-180, 180], color="#ccc", lw=1, zorder=0)
    a1.plot([-180, 180], [0, 360], color="#f3c", lw=0.8, ls=":", zorder=0)      # +180 flip line
    a1.plot([-180, 180], [-360, 0], color="#f3c", lw=0.8, ls=":", zorder=0)     # -180 flip line
    a1.scatter(true_d[~flip], hat_d[~flip], s=14, c="#2a6", label="ok (on y=x)")
    a1.scatter(true_d[flip], hat_d[flip], s=26, c="#d33", marker="x", label="180-deg flip")
    a1.set_xlim(-185, 185); a1.set_ylim(-185, 185); a1.set_aspect("equal")
    a1.set_xlabel("true tilt (deg)"); a1.set_ylabel("extracted tilt (deg)")
    a1.set_title("Extracted vs true: flips (red) sit on the dotted +/-180 lines"); a1.legend(fontsize=8)
    a1.grid(alpha=0.2)

    names = [n for n, m in bands if m.sum()]
    rates = [np.mean(flip[m]) * 100 for n, m in bands if m.sum()]
    ns = [int(m.sum()) for n, m in bands if m.sum()]
    bars = a2.bar(names, rates, color=["#5a3d8a" if r == 0 else "#d33" for r in rates])
    for i, (r, nv) in enumerate(zip(rates, ns)):
        a2.text(i, r + 0.5, f"{r:.0f}%\nn={nv}", ha="center", va="bottom", fontsize=8)
    a2.set_xlabel("|true tilt| band (deg)"); a2.set_ylabel("180-deg flip rate (%)")
    a2.set_title("Flips rise with tilt, peak at 90-150 deg (150-180 sparse, n=43)")
    a2.set_ylim(0, max(rates + [5]) * 1.3)

    # bottom: actual FLIP cases with the reader's (wrong) head arrow
    picks = [examples[i] for i in rng.choice(len(examples), size=min(6, len(examples)), replace=False)] \
        if examples else []
    k = max(1, len(picks))
    for j in range(len(picks)):
        ax = fig.add_subplot(2, k, k + j + 1)
        img, m, td, hd, fl = picks[j]
        ax.imshow(img); ax.set_xticks([]); ax.set_yticks([])
        ys, xs = np.where(m); cx, cy = xs.mean(), ys.mean()
        hv = head_vector(m, reader.axis, reader.head_skew_sign)
        L = 0.5 * (xs.max() - xs.min() + ys.max() - ys.min())
        ax.arrow(cx, cy, L * hv[0], -L * hv[1], color="red" if fl else "lime",
                 width=0.6, head_width=3, length_includes_head=True)         # arrow -> chosen head
        ax.set_title(f"true {td:+.0f}, read {hd:+.0f}\n{'FLIP' if fl else 'ok'}",
                     fontsize=8, color="#d33" if fl else "#161")
    fig.suptitle("The 180-degree seam: where the geometric tilt reader's head/feet disambiguation fails\n"
                 "(arrow = the end the reader called the HEAD; red = a 180-degree flip)", fontsize=12)
    os.makedirs(os.path.join(HERE, "figures"), exist_ok=True)
    out = os.path.join(HERE, "figures", "seam_analysis.png")
    fig.tight_layout(rect=[0, 0, 1, 0.94]); fig.savefig(out, dpi=120, bbox_inches="tight"); plt.close(fig)
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
