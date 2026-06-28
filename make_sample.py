"""Build sample/frames.npz: a small, TRULY RANDOM set of labeled Lunar Lander frames so the demo and
benchmark run out of the box.

Sampling is deliberately unbiased: a fixed number of RANDOM fully-visible frames is drawn from EVERY
episode, never the first frames of an episode (those are all top-of-screen and upright, which would make
the reader look better than it is) and never the same episode over and over. Each kept frame stores its
image and its ground-truth physical state (x, y, theta).

Point it at the dataset with PIWM_DATA_ROOT or --data; it does not ship any data itself.
"""
import argparse
import glob
import os

import numpy as np

import checker

STATE_X, STATE_Y, STATE_TH = 0, 1, 4   # LunarLander state = [x, y, vx, vy, theta, omega, leg1, leg2]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.environ.get("PIWM_DATA_ROOT"),
                    help="directory of episode .npz files (each with 'imgs' and 'states'); or set PIWM_DATA_ROOT")
    ap.add_argument("--per_episode", type=int, default=2, help="random visible frames to take per episode")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=os.path.join(os.path.dirname(__file__), "sample", "frames.npz"))
    args = ap.parse_args()
    if not args.data:
        raise SystemExit("set --data or PIWM_DATA_ROOT to the episode directory")

    files = sorted(glob.glob(os.path.join(args.data, "*.npz")))
    if not files:
        raise SystemExit(f"no .npz episodes under {args.data}")
    rng = np.random.default_rng(args.seed)

    imgs, states, srcs = [], [], []
    for path in files:                                   # every episode contributes
        with np.load(path) as d:
            I, S = d["imgs"], d["states"]
        vis = [t for t in range(len(I)) if checker.fully_visible(I[t])]
        if not vis:
            continue
        take = rng.choice(vis, size=min(args.per_episode, len(vis)), replace=False)  # random frames, not first-N
        for t in take:
            imgs.append(I[int(t)].copy())
            states.append(S[int(t)].copy())
            srcs.append(f"{os.path.basename(path)}#{int(t)}")

    imgs = np.stack(imgs).astype(np.uint8)
    states = np.stack(states).astype(np.float32)
    th = np.degrees(states[:, STATE_TH])
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    np.savez_compressed(args.out, imgs=imgs, states=states, src=np.array(srcs))
    print(f"wrote {args.out}: {len(imgs)} frames from {len(set(s.split('#')[0] for s in srcs))} episodes "
          f"({imgs.shape[1]}x{imgs.shape[2]})")
    print(f"  tilt spread: |theta|<=15 deg {np.mean(np.abs(th)<=15)*100:.0f}%, "
          f"15-45 {np.mean((np.abs(th)>15)&(np.abs(th)<=45))*100:.0f}%, >45 {np.mean(np.abs(th)>45)*100:.0f}%  "
          f"(min {th.min():+.0f}, max {th.max():+.0f})")


if __name__ == "__main__":
    main()
