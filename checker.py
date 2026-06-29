"""Constraint checker C(y, f) for a Lunar Lander frame.

Self-contained, numpy + scipy only. No torch, no project config, no model.

What it does
------------
Given an image y (real or generated) and a physical vector f = (x, y, theta), it segments the
lander, reads its pose (x_hat, y_hat, theta_hat) off the pixels, and returns a per-axis signed
margin against f:

    C(y, f) = [ eps_x - |x_hat - x| ,  eps_y - |y_hat - y| ,  eps_theta - |theta_hat - theta| ]

Each component is >= 0 when that axis agrees with f within tolerance, < 0 by the amount it is
violated. Because it runs on pixels, "satisfied" means the same thing for a real frame and a
decoded one, which is what lets a generated result be checked rather than asserted.

The three readers (the segmentation S that extracts the pose):
  - position : the lander's centroid (x_hat, y_hat) from the segmentation mask.
  - tilt     : the angle theta_hat from the mask geometry (a training-free geometric reader that
               resolves the 180-degree head/feet ambiguity from the lander's trapezoid shape).
Two extra physical constraints are also provided, separate from the pose-agreement C(y, f):
  - above_ground : the lander bottom stays above the terrain surface.
  - on_pad       : the feet sit within the landing-pad span.

Segmentation here uses the Lunar Lander color key (the lander is purple). On a general robot this
one function is what you would swap for SAM / instance segmentation / a motion mask; everything
downstream is unchanged.

How to read this file (top to bottom):
  1. _to_hwc01        normalize whatever image you pass into a standard float array.
  2. purple_mask      find the lander pixels (the one color-specific step).
  3. the tilt reader  read the lander's angle from the SHAPE of those pixels (the dense math).
  4. scene readers    find the terrain line, the pad, the feet.
  5. C(y, f) + extras  turn the measurements into signed margins.
"""
import math

import numpy as np
from scipy import ndimage

# ===================================================================== image -> float HWC [0,1]
def _to_hwc01(img):
    """Accept HxWx3 or 3xHxW, uint8 or float, return float32 HxWx3 in [0,1].

    Images arrive in different shapes (channels-first vs channels-last) and ranges (0-255 vs 0-1).
    This makes everything downstream see one format: height x width x 3, float, in [0, 1]."""
    a = np.asarray(img)
    if a.ndim == 3 and a.shape[0] == 3 and a.shape[2] != 3:   # channels-first (3,H,W) -> channels-last (H,W,3)
        a = np.transpose(a, (1, 2, 0))
    a = a.astype(np.float32)
    return a / 255.0 if a.max() > 1.5 else a                  # scale 0-255 down to 0-1 if needed


# ===================================================================== segmentation (the swappable part)
PURPLE_BIAS = 0.051   # 13/255: blue channel must beat red and green by this much to count as "purple"
PURPLE_MIN = 0.10     # and blue must be at least this bright, so dark background noise is rejected


def purple_mask(img):
    """Boolean HxW mask: True where a pixel is the purple lander, False elsewhere.

    The lander is the only purple thing in the frame, so "blue clearly dominates red and green" picks
    it out. This is the ONLY color-specific step; replace it with SAM / a motion mask for a
    non-color-keyed domain and every reader below works unchanged."""
    im = _to_hwc01(img)
    r, g, b = im[..., 0], im[..., 1], im[..., 2]
    return (b > r + PURPLE_BIAS) & (b > g + PURPLE_BIAS) & (b > PURPLE_MIN)


def largest_component(mask):
    """Keep only the biggest connected blob of True pixels, dropping flame specks / stray pixels.

    The engine flame and stray pixels can also read as purple-ish; the real lander is the largest
    connected region, so label every separate blob and keep the one with the most pixels. None if empty."""
    mask = np.asarray(mask, dtype=bool)
    if mask.sum() == 0:
        return None
    labels, n = ndimage.label(mask)               # tag each separate blob 1..n
    if n <= 1:
        return mask
    sizes = ndimage.sum(mask, labels, range(1, n + 1))   # pixel count per blob
    return labels == (1 + int(np.argmax(sizes)))         # keep the biggest blob only


def lander_mask(img):
    """Bool HxW mask of the lander (body + legs) as one connected region, or None if not found."""
    return largest_component(purple_mask(img))


def fully_visible(img, min_pixels=30):
    """True if the lander is fully on-screen: enough purple pixels AND its bounding box touches no
    image edge. A lander clipped at an edge has a wrong centroid and a distorted shape, so the
    benchmark and the sampler skip those frames."""
    m = purple_mask(img)
    if m.sum() < min_pixels:                       # too few purple pixels: lander absent or tiny
        return False
    ys, xs = np.where(m)
    H, W = m.shape
    return bool(xs.min() > 0 and xs.max() < W - 1 and ys.min() > 0 and ys.max() < H - 1)   # no edge touch


# ===================================================================== geometric tilt reader
# Idea: read the lander's tilt straight from the SHAPE of its pixels, with no network.
#   1. Treat the lander's pixels as a scatter of points (a "point cloud"), so direction has meaning.
#   2. The direction the lander's pixels are most stretched (the principal axis) is its long axis, which
#      is the tilt LINE. A line has no "up" end, so this gives the angle only up to 180 degrees.
#   3. To pick which end is the HEAD, use that the lander is a trapezoid: narrow head, wide splayed
#      feet. Project the pixels onto the axis and look at the skew (a lopsidedness measure): the
#      heavier, longer tail is the feet end, so the head is the opposite end. That breaks the tie.
# Two conventions are not obvious in advance (is the long axis the MAJOR or MINOR principal axis for
# this sprite, and does the head sit on the +skew or -skew side), so TiltReader.calibrate picks them
# by matching known angles on real frames, rather than guessing.

def _math_coords(mask):
    """The lander's pixels as centered points in MATH coordinates (x to the right, y UP). Returns (mx, my).

    np.where gives image coordinates where the row index grows DOWNWARD. Math/trig expects y to grow
    upward, so y is flipped. Both are centered on the lander's centroid so the points sit about the origin."""
    ys, xs = np.where(mask)                        # ys = rows, xs = columns of every lander pixel
    mx = xs.astype(np.float64) - xs.mean()         # x measured from the centroid
    my = -(ys.astype(np.float64) - ys.mean())      # y from the centroid, flipped (image row grows down)
    return mx, my


def principal_axes(mask):
    """The two principal directions of the lander's pixels, from their 2nd-order moments (this is PCA).

    Returns (major_unit, minor_unit, aspect):
      major  = unit vector along the direction the lander is MOST stretched (its long axis).
      minor  = unit vector perpendicular to it (the short axis).
      aspect = how elongated the lander is (1.0 = round, larger = more cigar-shaped). Near 1 the long
               axis is ill-defined, which is when the tilt line gets unstable."""
    mx, my = _math_coords(mask)
    cov = np.cov(np.stack([mx, my]))               # 2x2 covariance of the lander's (x, y) pixels
    vals, vecs = np.linalg.eigh(cov)               # eigenvectors = principal dirs; eigenvalues ascending
    minor, major = vecs[:, 0], vecs[:, 1]          # smallest-spread dir = minor, largest-spread dir = major
    aspect = math.sqrt(max(vals[1], 1e-9) / max(vals[0], 1e-9))   # ratio of spreads = elongation
    return major, minor, aspect


def _theta_from_head(head_unit):
    """Convert a head-direction unit vector (in math coords) to a tilt angle in radians.

    Convention: head pointing straight up (0, 1) gives 0; tilting the head to the LEFT gives positive
    theta (counter-clockwise). atan2(-hx, hy) implements exactly that."""
    hx, hy = float(head_unit[0]), float(head_unit[1])
    return math.atan2(-hx, hy)


def measure_theta(mask, axis="major", head_skew_sign=1):
    """Geometric tilt of one mask, following the 1-2-3 idea above. Returns dict(theta_rad, aspect, npix).

    `axis` chooses whether the lander's long head-feet axis is the major or minor principal axis;
    `head_skew_sign` chooses which skew side the head is on. Both are set by calibration, not guessed."""
    mask = largest_component(mask)                 # reduce to the single lander region
    if mask is None or mask.sum() < 8:             # too few pixels to have a trustworthy shape
        return dict(theta=None, aspect=float("nan"), npix=0 if mask is None else int(mask.sum()))
    major, minor, aspect = principal_axes(mask)    # the lander's two principal directions
    e = major if axis == "major" else minor        # the chosen tilt LINE (head-feet axis)
    mx, my = _math_coords(mask)
    proj = mx * e[0] + my * e[1]                   # signed position of each pixel ALONG that axis
    skew = float(np.mean(proj ** 3))               # 3rd moment: sign tells which way the long tail points
    s = np.sign(skew) if skew != 0 else 1.0        # the feet tail points the +s direction along the axis
    head = e * s * head_skew_sign                  # head = the opposite end (calibration sets the exact sign)
    return dict(theta=_theta_from_head(head), aspect=aspect, npix=int(mask.sum()))


def circ_err_deg(pred, true):
    """Angular error in degrees that is correct across the +/-180 wrap (so +179 and -179 are 2 deg apart,
    not 358). Done by taking the angle of the difference on the unit circle."""
    return abs(math.degrees(math.atan2(math.sin(pred - true), math.cos(pred - true))))


class TiltReader:
    """A geometric tilt reader whose two conventions have been calibrated: call it on a mask -> theta (rad).

    The reader has two discrete choices it cannot know in advance (head/feet on the MAJOR or MINOR
    axis, head on the +skew or -skew side). calibrate(masks, thetas) tries all four combinations and
    keeps the one with the lowest median error against known tilts, storing that error as the noise floor.
    """

    def __init__(self, axis="major", head_skew_sign=1):
        self.axis = axis                           # which principal axis is the head-feet line
        self.head_skew_sign = head_skew_sign       # which skew side is the head
        self.floor_deg = None                      # the reader's own median error after calibration

    def __call__(self, mask):
        return measure_theta(mask, self.axis, self.head_skew_sign)["theta"]

    def calibrate(self, masks, thetas):
        """Pick (axis, head_skew_sign) by matching known angles: validate the reader against ground
        truth, then report its noise floor. `masks` are bool HxW; `thetas` are the true tilts (radians)."""
        thetas = np.asarray([float(t) for t in thetas])
        results = []
        for axis in ("major", "minor"):            # try both axis choices
            for hs in (1, -1):                     # and both head-side choices
                # error of THIS convention on every labeled mask (skip masks too small to read)
                errs = [circ_err_deg(measure_theta(mk, axis, hs)["theta"], th)
                        for mk, th in zip(masks, thetas)
                        if measure_theta(mk, axis, hs)["theta"] is not None]
                if errs:
                    results.append((float(np.median(errs)), axis, hs, len(errs)))
        results.sort()                             # lowest median error first
        self.floor_deg, self.axis, self.head_skew_sign, _ = results[0]   # adopt the best convention
        return dict(axis=self.axis, head_skew_sign=self.head_skew_sign,
                    median_err_deg=round(self.floor_deg, 2))


# ===================================================================== scene readers (terrain, pad, feet)
def terrain_profile(img, white=0.6, spread=0.18):
    """For each image column, the row of the TOP of the terrain (the ground surface), or nan if that
    column has no terrain. Terrain is the white ground: bright (high max channel) and low-saturation
    (the channels are close together, unlike colored pixels). Smaller row = higher on the screen."""
    im = _to_hwc01(img); r, g, b = im[..., 0], im[..., 1], im[..., 2]
    mx = np.maximum(np.maximum(r, g), b); mn = np.minimum(np.minimum(r, g), b)
    tm = (mx > white) & ((mx - mn) < spread)       # bright AND nearly gray = white terrain
    H, W = tm.shape
    prof = np.full(W, np.nan)
    cols = np.where(tm.any(0))[0]                  # columns that contain any terrain
    for x in cols:
        prof[x] = float(np.where(tm[:, x])[0].min())   # topmost terrain row in this column
    return prof


def pad_span(img, ythresh=0.45):
    """The landing pad's x-extent (x0, x1) from the two yellow flags, or None if there are not two.

    Yellow = red and green high, blue low. Find the columns with yellow, group neighbouring columns
    into clusters (each flag is one cluster), and the pad spans between the two flag clusters."""
    im = _to_hwc01(img); r, g, b = im[..., 0], im[..., 1], im[..., 2]
    ym = (r > ythresh) & (g > ythresh) & (b < 0.4)
    cols = np.where(ym.any(0))[0]                  # columns containing yellow
    if cols.size == 0:
        return None
    groups, cur = [], [cols[0]]                    # split the yellow columns into contiguous clusters
    for cprev, c in zip(cols[:-1], cols[1:]):
        if c - cprev <= 2:                         # close to the previous column -> same flag
            cur.append(c)
        else:                                      # a gap -> start a new flag cluster
            groups.append(cur); cur = [c]
    groups.append(cur)
    centers = [float(np.mean(g)) for g in groups]  # the center column of each flag
    return (min(centers), max(centers)) if len(centers) >= 2 else None


def _feet_from_mask(mask, k=4):
    """Centroid of the bottom ~15% of the lander's pixels: an estimate of where the feet/legs are."""
    ys, xs = np.where(mask)
    if ys.size < k:
        return None
    low = np.argsort(-ys)[:max(k, int(0.15 * ys.size))]   # the lowest (largest-row) pixels
    return float(xs[low].mean()), float(ys[low].mean())


def parse(img, tilt_reader=None):
    """Read everything a constraint needs from one frame, once, into a dict. Pass a calibrated
    tilt_reader to get theta; without one, theta is None (position-only constraints still work)."""
    m = lander_mask(img)
    out = {"lander_mask": m, "n_lander": 0 if m is None else int(m.sum())}
    if m is not None and m.sum() >= 8:             # lander found and big enough to measure
        ys, xs = np.where(m)
        out["centroid"] = (float(xs.mean()), float(ys.mean()))                 # (x_hat, y_hat) in pixels
        out["bbox"] = (int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max()))   # x0,y0,x1,y1
        out["bottom_y"] = float(ys.max())                                      # lowest lander row
        out["feet"] = _feet_from_mask(m)
        out["theta"] = tilt_reader(m) if tilt_reader is not None else None      # theta_hat (radians)
    else:                                          # no usable lander: leave the pose fields empty
        out.update(centroid=None, bbox=None, bottom_y=None, feet=None, theta=None)
    out["terrain_profile"] = terrain_profile(img)
    out["pad_span"] = pad_span(img)
    return out


# ===================================================================== the constraint checker C(y, f)
def pose(img, f, info=None, tilt_reader=None, eps_px=4.0, eps_deg=12.0):
    """C(y, f): read the lander pose off the image and compare it PER AXIS to the physical vector
    f = (x, y[, theta_rad]). Each margin is the tolerance minus the error, so >= 0 means that axis
    agrees within tolerance and < 0 means it is off by that much:
        x     = eps_px  - |x_hat - x|
        y     = eps_px  - |y_hat - y|
        theta = eps_deg - |circular(theta_hat - theta)|     (only if f has theta and a reader is given)
        overall = the worst (minimum) of the present axes.
    Position units are whatever f's x, y are in (pixels if f is a pixel target). `pos` is the combined
    straight-line position margin, kept for convenience; `rendered` is False if no lander was found."""
    info = info or parse(img, tilt_reader)         # reuse a parse if given, else compute one
    if info["centroid"] is None:                   # nothing drawn: every axis maximally violated
        return {"x": -np.inf, "y": -np.inf, "theta": -np.inf, "pos": -np.inf,
                "overall": -np.inf, "rendered": False}
    cx, cy = info["centroid"]
    out = {"rendered": True}
    out["x"] = float(eps_px - abs(cx - f[0]))      # how far inside the x tolerance (negative = outside)
    out["y"] = float(eps_px - abs(cy - f[1]))      # how far inside the y tolerance
    out["pos"] = float(eps_px - np.hypot(cx - f[0], cy - f[1]))   # combined (Euclidean) position margin
    if len(f) >= 3 and info["theta"] is not None:  # only check tilt if f specifies it and theta was read
        out["theta"] = float(eps_deg - circ_err_deg(info["theta"], f[2]))
    out["overall"] = float(min(v for k, v in out.items() if k in ("x", "y", "theta")))   # worst axis
    return out


def above_ground(img, info=None, slack_px=1.0):
    """Signed margin that the lander's bottom stays above the terrain under it. >= 0 means above ground.

    Compare the lander's bottom row to the highest terrain point under the lander's columns. On screen,
    a SMALLER row number is HIGHER up, so (surface_row - bottom_row) is positive when the lander sits
    above the surface. `slack_px` is a small tolerance."""
    info = info or parse(img)
    if info["bbox"] is None:
        return -np.inf
    x0, _, x1, y1 = info["bbox"]                    # lander's left, bottom (y1) and right columns
    prof = info["terrain_profile"][x0:x1 + 1]       # terrain surface rows under the lander's width
    prof = prof[np.isfinite(prof)]
    if prof.size == 0:
        return np.inf                               # no terrain beneath the lander -> trivially above
    return float((float(prof.min()) - y1) + slack_px)   # min row = highest terrain peak (worst case)


def on_pad(img, info=None, margin_px=0.0):
    """Signed margin that the lander's feet sit horizontally within the landing-pad span. >= 0 = over the pad.

    Returns the distance from the feet to the NEARER pad edge: positive when the feet x is between the
    two flags, negative (how far outside) otherwise."""
    info = info or parse(img)
    if info["feet"] is None or info["pad_span"] is None:
        return -np.inf
    fx, _ = info["feet"]; x0, x1 = info["pad_span"]
    return float(min(fx - x0, x1 - fx) + margin_px)    # min(dist-to-left-edge, dist-to-right-edge)


def check(img, f=None, tilt_reader=None, eps_px=4.0, eps_deg=12.0, slack_px=1.0, margin_px=0.0):
    """One-call bundle: parse the frame once and evaluate everything. Returns the raw measurements, the
    C(y, f) pose margins (if f is given), the two extra physical constraints, and a satisfied/violated
    boolean for each. Pass `f = (x, y[, theta])` for the pose check; omit it to get only the extras."""
    info = parse(img, tilt_reader)                 # segment + read the pose once, share it everywhere
    res = {"measured": {k: info[k] for k in ("centroid", "theta", "bottom_y", "feet", "pad_span")}}
    if f is not None:
        res["pose"] = pose(img, f, info, tilt_reader, eps_px=eps_px, eps_deg=eps_deg)   # C(y, f)
    res["above_ground"] = above_ground(img, info, slack_px=slack_px)                    # extra constraint
    res["on_pad"] = on_pad(img, info, margin_px=margin_px)                              # extra constraint
    # a constraint is satisfied when its margin (the dict's "overall", or the bare number) is >= 0
    res["satisfied"] = {k: (v["overall"] if isinstance(v, dict) else v) >= 0
                        for k, v in res.items() if k in ("pose", "above_ground", "on_pad")}
    return res
