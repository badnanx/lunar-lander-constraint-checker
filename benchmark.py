"""Measure the checker's extraction error against ground truth on the sample frames, and save a figure.

Method, so the numbers are trustworthy: the sample frames are split into a random FIT half and a
disjoint EVAL half. The tilt reader's convention and the pixel->world position mapping are fit on the
FIT half only, and every error is reported on the EVAL half. So nothing is scored on the frames it was
tuned on. Reports each axis's error magnitude and its bias (the mean signed error, which separates a
consistent offset from random scatter), coverage, the 180-degree flip rate, and a breakdown by tilt
magnitude.

Why a pixel->world fit: the readers measure the lander's centroid in PIXELS, but the ground-truth state
gives x, y in the simulator's WORLD units. A straight line maps one to the other (it is very nearly
linear), so fitting that line lets the pixel reading be compared to the true world coordinate.
"""
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import checker

STATE_X, STATE_Y, STATE_TH = 0, 1, 4   # columns of the LunarLander state vector
HERE = os.path.dirname(os.path.abspath(__file__))


def _linfit(a, b):
    """Fit a straight line b ~ slope*a + intercept by least squares; return (slope, intercept).
    Used to map a true world coordinate to the centroid pixel it should land at."""
    s, i = np.polyfit(a, b, 1)
    return float(s), float(i)


def run(seed=0):
    """Compute the accuracy on the committed sample, print the table, save the figure, return its path."""
    d = np.load(os.path.join(HERE, "sample", "frames.npz"), allow_pickle=True)
    imgs, states = d["imgs"], d["states"]
    xs_true, ys_true = states[:, STATE_X], states[:, STATE_Y]   # ground-truth position (world units)
    th_true = states[:, STATE_TH]                               # ground-truth tilt (radians)
    n = len(imgs)

    # split the frames into a fit half and a disjoint eval half (this is the no-leakage guarantee)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n)
    fit, ev = perm[: n // 2], perm[n // 2:]

    # --- calibrate the tilt reader's convention on the FIT frames only
    fit_masks = [checker.lander_mask(imgs[i]) for i in fit]
    reader = checker.TiltReader()
    cal = reader.calibrate([m for m in fit_masks if m is not None],
                           [th_true[i] for i, m in zip(fit, fit_masks) if m is not None])

    # --- read every frame once: centroid (cx, cy) in pixels and tilt theta_hat in radians (nan if not found)
    info = [checker.parse(imgs[i], reader) for i in range(n)]
    cx = np.array([o["centroid"][0] if o["centroid"] else np.nan for o in info])
    cy = np.array([o["centroid"][1] if o["centroid"] else np.nan for o in info])
    th_hat = np.array([o["theta"] if o["theta"] is not None else np.nan for o in info])

    # --- fit the pixel<->world position mapping on FIT, then invert it to read world coords on EVAL
    ax, bx = _linfit(xs_true[fit], cx[fit])           # centroid_x ~ ax*world_x + bx
    ay, by = _linfit(ys_true[fit], cy[fit])           # centroid_y ~ ay*world_y + by
    x_hat_world = (cx - bx) / ax                       # invert: pixel centroid -> estimated world x
    y_hat_world = (cy - by) / ay

    found = ~np.isnan(cx[ev])                          # was the lander detected at all?
    coverage = float(found.mean())
    # signed error: its MEAN is the bias (a consistent offset), its absolute value the magnitude
    x_signed = x_hat_world[ev] - xs_true[ev]
    y_signed = y_hat_world[ev] - ys_true[ev]
    x_err, y_err = np.abs(x_signed), np.abs(y_signed)

    def csigned(p, t):                                 # signed circular tilt error in deg (handles the +/-180 wrap)
        return np.degrees(np.arctan2(np.sin(p - t), np.cos(p - t)))
    th_signed = np.array([csigned(th_hat[i], th_true[i]) for i in ev])
    th_err = np.abs(th_signed)
    noflip = th_err <= 90                              # flips are +/-180; exclude them to measure the read's bias
    px_res_x = np.abs(cx[ev] - (ax * xs_true[ev] + bx))   # how tightly the centroid tracks the line, in pixels
    px_res_y = np.abs(cy[ev] - (ay * ys_true[ev] + by))

    # group the eval frames by tilt magnitude to see if accuracy holds at large tilt
    abdeg = np.degrees(np.abs(th_true[ev]))
    bands = {"0-15": abdeg <= 15, "15-30": (abdeg > 15) & (abdeg <= 30),
             "30-60": (abdeg > 30) & (abdeg <= 60), "60-180": abdeg > 60}

    print(f"calibration (fit on {len(fit)} frames): {cal}")
    print(f"evaluated on {len(ev)} held-out frames | coverage {coverage*100:.0f}%")
    print(f"  (bias = mean signed error: near 0 means random scatter, not a consistent offset)\n")
    print(f"  x     : median |err| {np.median(x_err):.3f}  bias {np.mean(x_signed):+.3f}  world units  "
          f"({np.median(px_res_x):.2f} px consistency)")
    print(f"  y     : median |err| {np.median(y_err):.3f}  bias {np.mean(y_signed):+.3f}  world units  "
          f"({np.median(px_res_y):.2f} px consistency)")
    print(f"  theta : median |err| {np.median(th_err):.1f}  bias {np.mean(th_signed[noflip]):+.1f}  "
          f"scatter(std) {np.std(th_signed[noflip]):.1f}  deg   (reader floor {cal['median_err_deg']:.1f})")
    print(f"  180-deg head/feet flips (err>90 deg): {np.mean(th_err > 90)*100:.1f}%\n")
    print(f"  {'|theta| band':>14} {'median err':>11} {'flip rate':>10} {'n':>4}")
    for name, m in bands.items():
        if m.sum():
            print(f"  {name:>14} {np.median(th_err[m]):>9.1f} deg {np.mean(th_err[m]>90)*100:>8.1f}% {int(m.sum()):>4}")

    # --- figure: (left) extracted vs true tilt, (right) median tilt error by tilt band
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.4))
    flip = th_err > 90
    a1.plot([-180, 180], [-180, 180], color="#bbb", lw=1, zorder=0)        # y=x = a perfect read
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
    return out


def main():
    run()


if __name__ == "__main__":
    main()
