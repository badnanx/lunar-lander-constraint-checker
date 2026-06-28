"""Measure the checker's extraction error against ground truth on the sample frames, and save a figure.

The tilt reader's two discrete choices and the pixel->world position fit are calibrated on a random FIT
half and the errors are reported on the held-out EVAL half, so the reported accuracy is not fit on the
same frames it is measured on. Reports per-axis position error (world units) and tilt error (degrees),
coverage, the 180-degree head/feet flip rate, and a breakdown by tilt magnitude.
"""
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import checker

STATE_X, STATE_Y, STATE_TH = 0, 1, 4
HERE = os.path.dirname(os.path.abspath(__file__))


def _linfit(a, b):
    """Least-squares b ~ s*a + i; return (slope, intercept)."""
    s, i = np.polyfit(a, b, 1)
    return float(s), float(i)


def main():
    d = np.load(os.path.join(HERE, "sample", "frames.npz"), allow_pickle=True)
    imgs, states = d["imgs"], d["states"]
    xs_true, ys_true = states[:, STATE_X], states[:, STATE_Y]
    th_true = states[:, STATE_TH]
    n = len(imgs)

    rng = np.random.default_rng(0)
    perm = rng.permutation(n)
    fit, ev = perm[: n // 2], perm[n // 2:]            # disjoint fit / eval split

    # --- calibrate the tilt reader on the FIT frames only
    fit_masks = [checker.lander_mask(imgs[i]) for i in fit]
    reader = checker.TiltReader()
    cal = reader.calibrate([m for m in fit_masks if m is not None],
                           [th_true[i] for i, m in zip(fit, fit_masks) if m is not None])

    # --- parse all frames once
    info = [checker.parse(imgs[i], reader) for i in range(n)]
    cx = np.array([o["centroid"][0] if o["centroid"] else np.nan for o in info])
    cy = np.array([o["centroid"][1] if o["centroid"] else np.nan for o in info])
    th_hat = np.array([o["theta"] if o["theta"] is not None else np.nan for o in info])

    # --- pixel->world position fit on FIT, applied to EVAL
    ax, bx = _linfit(xs_true[fit], cx[fit])           # cx ~ ax*x + bx
    ay, by = _linfit(ys_true[fit], cy[fit])
    x_hat_world = (cx - bx) / ax
    y_hat_world = (cy - by) / ay

    found = ~np.isnan(cx[ev])
    coverage = float(found.mean())
    x_err = np.abs(x_hat_world[ev] - xs_true[ev])
    y_err = np.abs(y_hat_world[ev] - ys_true[ev])
    # tilt error in degrees, circular
    def cerr(p, t):
        return abs(np.degrees(np.arctan2(np.sin(p - t), np.cos(p - t))))
    th_err = np.array([cerr(th_hat[i], th_true[i]) for i in ev])
    px_res_x = np.abs(cx[ev] - (ax * xs_true[ev] + bx))   # centroid consistency in pixels
    px_res_y = np.abs(cy[ev] - (ay * ys_true[ev] + by))

    abdeg = np.degrees(np.abs(th_true[ev]))
    bands = {"0-15": abdeg <= 15, "15-30": (abdeg > 15) & (abdeg <= 30),
             "30-60": (abdeg > 30) & (abdeg <= 60), "60-180": abdeg > 60}

    print(f"calibration (fit on {len(fit)} frames): {cal}")
    print(f"evaluated on {len(ev)} held-out frames | coverage {coverage*100:.0f}%\n")
    print(f"  x     : {np.median(x_err):.3f} world units  ({np.median(px_res_x):.2f} px centroid consistency)")
    print(f"  y     : {np.median(y_err):.3f} world units  ({np.median(px_res_y):.2f} px centroid consistency)")
    print(f"  theta : {np.median(th_err):.1f} deg median   (reader floor {cal['median_err_deg']:.1f} deg)")
    print(f"  180-deg head/feet flips (err>90 deg): {np.mean(th_err > 90)*100:.1f}%\n")
    print(f"  {'|theta| band':>14} {'median err':>11} {'flip rate':>10} {'n':>4}")
    for name, m in bands.items():
        if m.sum():
            print(f"  {name:>14} {np.median(th_err[m]):>9.1f} deg {np.mean(th_err[m]>90)*100:>8.1f}% {int(m.sum()):>4}")

    # --- figure
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.4))
    flip = th_err > 90
    a1.plot([-180, 180], [-180, 180], color="#bbb", lw=1, zorder=0)
    a1.scatter(np.degrees(th_true[ev])[~flip], np.degrees(th_hat[ev])[~flip], s=18, c="#2a6", label="ok")
    a1.scatter(np.degrees(th_true[ev])[flip], np.degrees(th_hat[ev])[flip], s=22, c="#d33", marker="x",
               label="180-deg flip")
    a1.set_xlabel("true tilt (deg)"); a1.set_ylabel("extracted tilt (deg)")
    a1.set_title(f"Extracted vs true tilt  (median {np.median(th_err):.1f} deg, {len(ev)} held-out frames)")
    a1.legend(fontsize=8); a1.set_aspect("equal"); a1.grid(alpha=0.2)

    names = [k for k, m in bands.items() if m.sum()]
    meds = [np.median(th_err[bands[k]]) for k in names]
    ns = [int(bands[k].sum()) for k in names]
    a2.bar(names, meds, color="#5a3d8a")
    for i, (mv, nv) in enumerate(zip(meds, ns)):
        a2.text(i, mv + 0.1, f"{mv:.1f}°\nn={nv}", ha="center", va="bottom", fontsize=8)
    a2.set_xlabel("|true tilt| band (deg)"); a2.set_ylabel("median tilt error (deg)")
    a2.set_title("Tilt error stays near the floor across the range")
    a2.set_ylim(0, max(meds) * 1.6 + 1)
    fig.suptitle("Constraint checker C(y, f): extraction accuracy on random held-out Lunar Lander frames",
                 fontsize=11)
    os.makedirs(os.path.join(HERE, "figures"), exist_ok=True)
    out = os.path.join(HERE, "figures", "accuracy.png")
    fig.tight_layout(rect=[0, 0, 1, 0.95]); fig.savefig(out, dpi=130, bbox_inches="tight"); plt.close(fig)
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
