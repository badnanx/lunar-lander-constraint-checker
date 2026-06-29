"""Build (and pre-execute) walkthrough.ipynb: a guided tour of the constraint checker for a stranger.

It imports the same `checker`, `benchmark`, and `seam_analysis` the .py files use (no duplicated logic),
runs them on the committed sample, and embeds the outputs and figures inline so the notebook reads
top-to-bottom on GitHub with nothing to run.
"""
import os

import nbformat as nbf
from nbformat.v4 import new_notebook, new_markdown_cell, new_code_cell

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "walkthrough.ipynb")
cells = []
md = lambda s: cells.append(new_markdown_cell(s))
co = lambda s: cells.append(new_code_cell(s))

md("""# Constraint checker `C(y, f)`: a walkthrough

This notebook shows what the checker does, end to end, on real frames. It reads a lander's pose (x, y,
tilt) straight off the pixels of an image, then checks whether the image matches a **claimed** pose `f`,
returning a signed margin per axis: `>= 0` means that axis agrees within tolerance, negative means it is
off by that much.

Because it works on pixels, it gives the same answer for a real frame and a generated one, which is what
lets a generated result be verified instead of trusted. Everything here runs on the committed sample, with
no data setup. The library itself is `checker.py` (numpy + scipy, no model).""")

md("""## 1. Read the pose, then check it against a claim

Calibrate the geometric tilt reader once on a few labeled frames, read the pose off one frame, and run
`C(y, f)` for a claim that matches (satisfied) and one that is deliberately wrong (violated).""")

co('''import numpy as np
import checker

# a few labeled sample frames: image + true (x, y, theta)
d = np.load("sample/frames.npz", allow_pickle=True)
imgs, states = d["imgs"], d["states"]

# calibrate the tilt reader once (it picks its angle convention from labeled examples)
masks = [checker.lander_mask(im) for im in imgs]
reader = checker.TiltReader()
reader.calibrate([m for m in masks if m is not None],
                 [s[4] for s, m in zip(states, masks) if m is not None])   # state[4] = true theta (radians)

# read the pose off one frame
img = imgs[0]
info = checker.parse(img, reader)
cx, cy = info["centroid"]; th = info["theta"]
print(f"read from the pixels:  centroid=({cx:.1f}, {cy:.1f}) px,  tilt={np.degrees(th):+.0f} deg\\n")

# C(y, f): does the image match a claimed pose f?  margins are >= 0 when within tolerance
print("f matches the frame:")
print("  ", checker.pose(img, (cx, cy, th), info, reader))
print("\\nf claims the lander is 8 px to the RIGHT of where it is:")
print("  ", checker.pose(img, (cx + 8.0, cy, th), info, reader))''')

md("""The first call passes on every axis. The second moves `f`'s x by 8 pixels, and the `x` margin goes
negative while `y` and `theta` stay positive: the checker localizes *which* part of the claim is wrong,
rather than giving a single pass/fail.""")

md("""## 2. How accurate is the reader?

Measured against ground truth, with the tilt convention and the pixel-to-world position fit calibrated on a
disjoint half of the frames, so nothing is scored on the frames it was tuned on. `benchmark.run()` prints
the numbers and renders the figure.""")

co('''import benchmark
from IPython.display import Image
Image(data=open(benchmark.run(), "rb").read())   # run, then embed the rendered figure inline''')

md("""Position lands within about a pixel and tilt within roughly 2 degrees, on every in-screen frame. The
**bias** (mean signed error) is near zero, so that couple of degrees is scatter around the truth, not a
consistent lean.""")

md("""## 3. The one failure mode: the 180-degree seam

The tilt reader can pick the wrong **end** as the head and report the angle off by 180 degrees.
`seam_analysis.run()` characterizes when. It uses a tilt-stress sample that reaches full inversion, so its
overall flip rate reads higher than the ~0.9% on the real data, where near-upright frames dominate.""")

co('''import seam_analysis
Image(data=open(seam_analysis.run(), "rb").read())''')

md("""Two different "180-degree" effects, only one of which is this failure:

- the **wrap** (a representation issue): +179 and -179 degrees are the same orientation 2 degrees apart.
  The checker compares angles with circular distance (the same idea as a `(cos, sin)` encoding), so this is
  already handled, and tilt is still reported as plain radians.
- the **flip** (a measurement error): the wrong head end. A `(cos, sin)` encoding cannot fix this, only
  measuring the correct end can. It is near zero below 60 degrees of tilt and the tilt *line* stays
  accurate throughout; only the end decision flips, which is why the flips land cleanly on +/-180.""")

md('''## 4. Use it in your own code

```python
import checker

reader = checker.TiltReader()
reader.calibrate(list_of_masks, list_of_true_thetas_rad)   # once, on labeled frames

res = checker.check(img, f=(x_px, y_px, theta_rad), tilt_reader=reader)
res["satisfied"]   # {'pose': bool, 'above_ground': bool, 'on_pad': bool}
res["pose"]        # per-axis signed margins {x, y, theta, overall}
```

`f`'s position is in **pixels** (it is compared to the lander's pixel centroid): pass pixels, or fit a
pixel-to-world map once (see the README and `benchmark.py`). Tilt is plain radians. For a different domain,
the only environment-specific piece to swap is `purple_mask`, the segmentation.

The library is `checker.py`; this notebook is just the guided tour. Full details are in the README.''')

nb = new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3"},
                                         "language_info": {"name": "python"}})
executed = False
try:
    from nbclient import NotebookClient
    NotebookClient(nb, timeout=1200, kernel_name="python3",
                   resources={"metadata": {"path": HERE}}).execute()
    executed = True
except Exception as e:
    print(f"(execution skipped: {type(e).__name__}: {e})")
with open(OUT, "w") as f:
    nbf.write(nb, f)
print(f"wrote {OUT}  (executed={executed})")
