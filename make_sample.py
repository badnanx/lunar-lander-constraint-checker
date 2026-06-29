"""Build the labeled sample frames that the demo, benchmark, and seam analysis run on.

Two sampling modes, both seeded, both avoiding the trap that the first frames of an episode are all
top-of-screen and upright (which would flatter the readers):

  default      a few RANDOM fully-visible frames from EVERY episode. Representative-ish coverage, used
               by demo.py and benchmark.py.  ->  sample/frames.npz
  --stratify   a tilt-STRATIFIED set with up to --cap frames per |theta| band, so it deliberately
               includes the rare near-inverted frames the 180-degree seam analysis needs. This is a
               stress set for one failure mode, NOT a representative sample.  ->  sample/seam_frames.npz

Each kept frame stores its image and its ground-truth physical state (x, y, theta). Point it at the
dataset with PIWM_DATA_ROOT or --data; it ships no data itself.
"""
import argparse
import glob
import os

import numpy as np

import checker

STATE_X, STATE_Y, STATE_TH = 0, 1, 4   # LunarLander state = [x, y, vx, vy, theta, omega, leg1, leg2]
HERE = os.path.dirname(os.path.abspath(__file__))
# |theta| bands in degrees used by --stratify (the last band reaches full inversion)
BANDS = [(0, 15), (15, 30), (30, 60), (60, 90), (90, 120), (120, 180)]


def choose_default(files, rng, per_episode):
    """Random visible frames per episode. Returns a list of (path, frame_index)."""
    chosen = []
    for path in files:                                   # every episode contributes
        with np.load(path) as d:
            I = d["imgs"]
        vis = [t for t in range(len(I)) if checker.fully_visible(I[t])]
        if not vis:
            continue
        take = rng.choice(vis, size=min(per_episode, len(vis)), replace=False)   # random frames, not first-N
        chosen += [(path, int(t)) for t in take]
    return chosen


def choose_stratified(files, rng, cap):
    """Up to `cap` random frames per |theta| band, pooled across all episodes. Returns (path, frame_index)."""
    # pass 1: index every visible frame's tilt (cheap, stores no images)
    index = []                                           # (path, frame_index, |theta_deg|)
    for path in files:
        with np.load(path) as d:
            I, S = d["imgs"], d["states"]
        for t in range(len(I)):
            if checker.fully_visible(I[t]):
                index.append((path, t, abs(np.degrees(float(S[t, STATE_TH])))))
    # pass 2: for each band, randomly keep up to `cap` of the frames that fall in it
    chosen = []
    for lo, hi in BANDS:
        band = [(p, t) for p, t, a in index if lo <= a < hi]
        if not band:
            continue
        take = rng.choice(len(band), size=min(cap, len(band)), replace=False)
        chosen += [band[i] for i in take]
    return chosen


def load_frames(chosen):
    """Load the chosen (path, frame_index) frames, opening each episode file only once."""
    by_file = {}
    for path, t in chosen:
        by_file.setdefault(path, []).append(t)
    imgs, states, srcs = [], [], []
    for path, ts in by_file.items():
        with np.load(path) as d:
            I, S = d["imgs"], d["states"]
        for t in ts:
            imgs.append(I[t].copy()); states.append(S[t].copy())
            srcs.append(f"{os.path.basename(path)}#{t}")
    return np.stack(imgs).astype(np.uint8), np.stack(states).astype(np.float32), srcs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.environ.get("PIWM_DATA_ROOT"),
                    help="directory of episode .npz files (each with 'imgs' and 'states'); or set PIWM_DATA_ROOT")
    ap.add_argument("--stratify", action="store_true", help="tilt-stratified stress set for the seam analysis")
    ap.add_argument("--per_episode", type=int, default=3, help="(default mode) random frames per episode")
    ap.add_argument("--cap", type=int, default=40, help="(--stratify) max frames per |theta| band")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None, help="output .npz (defaults by mode)")
    args = ap.parse_args()
    if not args.data:
        raise SystemExit("set --data or PIWM_DATA_ROOT to the episode directory")

    files = sorted(glob.glob(os.path.join(args.data, "*.npz")))
    if not files:
        raise SystemExit(f"no .npz episodes under {args.data}")
    rng = np.random.default_rng(args.seed)

    if args.stratify:
        chosen = choose_stratified(files, rng, args.cap)
        out = args.out or os.path.join(HERE, "sample", "seam_frames.npz")
    else:
        chosen = choose_default(files, rng, args.per_episode)
        out = args.out or os.path.join(HERE, "sample", "frames.npz")

    imgs, states, srcs = load_frames(chosen)
    th = np.degrees(states[:, STATE_TH])
    os.makedirs(os.path.dirname(out), exist_ok=True)
    np.savez_compressed(out, imgs=imgs, states=states, src=np.array(srcs))
    n_ep = len(set(s.split('#')[0] for s in srcs))
    print(f"wrote {out}: {len(imgs)} frames from {n_ep} episodes ({imgs.shape[1]}x{imgs.shape[2]})")
    print(f"  tilt spread: |theta|<=15 deg {np.mean(np.abs(th)<=15)*100:.0f}%, "
          f"15-45 {np.mean((np.abs(th)>15)&(np.abs(th)<=45))*100:.0f}%, >45 {np.mean(np.abs(th)>45)*100:.0f}%  "
          f"(min {th.min():+.0f}, max {th.max():+.0f})")


if __name__ == "__main__":
    main()
