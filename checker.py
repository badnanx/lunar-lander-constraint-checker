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
"""
import math

import numpy as np
from scipy import ndimage

# ----------------------------------------------------------------- image -> float HWC [0,1]
def _to_hwc01(img):
    """Accept HxWx3 or 3xHxW, uint8 or float, return float32 HxWx3 in [0,1]."""
    a = np.asarray(img)
    if a.ndim == 3 and a.shape[0] == 3 and a.shape[2] != 3:   # CHW -> HWC
        a = np.transpose(a, (1, 2, 0))
    a = a.astype(np.float32)
    return a / 255.0 if a.max() > 1.5 else a


# ----------------------------------------------------------------- segmentation (the swappable part)
PURPLE_BIAS = 0.051   # 13/255: blue must beat red and green by this much
PURPLE_MIN = 0.10     # minimum blue to reject dark noise


def purple_mask(img):
    """Boolean HxW mask of the purple lander pixels. This is the ONLY color-specific step; replace
    it with SAM / a motion mask for a non-color-keyed domain and the rest is unchanged."""
    im = _to_hwc01(img)
    r, g, b = im[..., 0], im[..., 1], im[..., 2]
    return (b > r + PURPLE_BIAS) & (b > g + PURPLE_BIAS) & (b > PURPLE_MIN)


def largest_component(mask):
    """Keep only the biggest blob, dropping flame specks / stray pixels. None if empty."""
    mask = np.asarray(mask, dtype=bool)
    if mask.sum() == 0:
        return None
    labels, n = ndimage.label(mask)
    if n <= 1:
        return mask
    sizes = ndimage.sum(mask, labels, range(1, n + 1))
    return labels == (1 + int(np.argmax(sizes)))


def lander_mask(img):
    """Bool HxW largest purple component (the lander body + legs), or None."""
    return largest_component(purple_mask(img))


def fully_visible(img, min_pixels=30):
    """True if the lander is fully on-screen: at least min_pixels purple and its bounding box touches
    no image edge (a clipped lander reads a wrong centroid / tilt, so the benchmark skips those)."""
    m = purple_mask(img)
    if m.sum() < min_pixels:
        return False
    ys, xs = np.where(m)
    H, W = m.shape
    return bool(xs.min() > 0 and xs.max() < W - 1 and ys.min() > 0 and ys.max() < H - 1)


# ----------------------------------------------------------------- geometric tilt reader
def _math_coords(mask):
    """Centered pixel cloud in MATH coords (x right, y UP). Returns (mx, my)."""
    ys, xs = np.where(mask)
    mx = xs.astype(np.float64) - xs.mean()
    my = -(ys.astype(np.float64) - ys.mean())   # image row grows downward -> flip
    return mx, my


def principal_axes(mask):
    """(major_unit, minor_unit, aspect) from 2nd-order central moments (PCA of the pixel cloud)."""
    mx, my = _math_coords(mask)
    cov = np.cov(np.stack([mx, my]))
    vals, vecs = np.linalg.eigh(cov)             # ascending eigenvalues
    minor, major = vecs[:, 0], vecs[:, 1]
    aspect = math.sqrt(max(vals[1], 1e-9) / max(vals[0], 1e-9))
    return major, minor, aspect


def _theta_from_head(head_unit):
    """Head unit vector (math coords) -> tilt in radians. upright (0,1) -> 0; +CCW = head leans left."""
    hx, hy = float(head_unit[0]), float(head_unit[1])
    return math.atan2(-hx, hy)


def measure_theta(mask, axis="major", head_skew_sign=1):
    """Geometric tilt of one mask. The principal axis gives the tilt line; the 3rd-order moment (skew)
    along it points to the heavier end, which the lander's trapezoid (narrow head, wide feet) makes the
    head, resolving the 180-degree ambiguity. Returns dict(theta_rad, aspect, npix)."""
    mask = largest_component(mask)
    if mask is None or mask.sum() < 8:
        return dict(theta=None, aspect=float("nan"), npix=0 if mask is None else int(mask.sum()))
    major, minor, aspect = principal_axes(mask)
    e = major if axis == "major" else minor
    mx, my = _math_coords(mask)
    proj = mx * e[0] + my * e[1]
    skew = float(np.mean(proj ** 3))
    s = np.sign(skew) if skew != 0 else 1.0
    head = e * s * head_skew_sign
    return dict(theta=_theta_from_head(head), aspect=aspect, npix=int(mask.sum()))


def circ_err_deg(pred, true):
    """Circular angular error in degrees, robust to the +-180 seam."""
    return abs(math.degrees(math.atan2(math.sin(pred - true), math.cos(pred - true))))


class TiltReader:
    """Calibrated geometric tilt reader: mask -> theta (radians).

    Two discrete choices (head/feet on the MAJOR or MINOR axis, head on the +skew or -skew side) are
    not guessed; calibrate(masks, thetas) picks the pair with lowest median error against known tilts
    and stores that error as the reader's noise floor.
    """

    def __init__(self, axis="major", head_skew_sign=1):
        self.axis = axis
        self.head_skew_sign = head_skew_sign
        self.floor_deg = None

    def __call__(self, mask):
        return measure_theta(mask, self.axis, self.head_skew_sign)["theta"]

    def calibrate(self, masks, thetas):
        thetas = np.asarray([float(t) for t in thetas])
        results = []
        for axis in ("major", "minor"):
            for hs in (1, -1):
                errs = [circ_err_deg(measure_theta(mk, axis, hs)["theta"], th)
                        for mk, th in zip(masks, thetas)
                        if measure_theta(mk, axis, hs)["theta"] is not None]
                if errs:
                    results.append((float(np.median(errs)), axis, hs, len(errs)))
        results.sort()
        self.floor_deg, self.axis, self.head_skew_sign, _ = results[0]
        return dict(axis=self.axis, head_skew_sign=self.head_skew_sign,
                    median_err_deg=round(self.floor_deg, 2))


# ----------------------------------------------------------------- scene readers
def terrain_profile(img, white=0.6, spread=0.18):
    """Per-column ground surface row (topmost terrain pixel); nan where a column has no terrain."""
    im = _to_hwc01(img); r, g, b = im[..., 0], im[..., 1], im[..., 2]
    mx = np.maximum(np.maximum(r, g), b); mn = np.minimum(np.minimum(r, g), b)
    tm = (mx > white) & ((mx - mn) < spread)        # bright + low-saturation = white terrain
    H, W = tm.shape
    prof = np.full(W, np.nan)
    cols = np.where(tm.any(0))[0]
    for x in cols:
        prof[x] = float(np.where(tm[:, x])[0].min())
    return prof


def pad_span(img, ythresh=0.45):
    """Landing-pad x-span between the two yellow flags (x0, x1), or None if there are not two flags."""
    im = _to_hwc01(img); r, g, b = im[..., 0], im[..., 1], im[..., 2]
    ym = (r > ythresh) & (g > ythresh) & (b < 0.4)
    cols = np.where(ym.any(0))[0]
    if cols.size == 0:
        return None
    groups, cur = [], [cols[0]]
    for cprev, c in zip(cols[:-1], cols[1:]):
        if c - cprev <= 2:
            cur.append(c)
        else:
            groups.append(cur); cur = [c]
    groups.append(cur)
    centers = [float(np.mean(g)) for g in groups]
    return (min(centers), max(centers)) if len(centers) >= 2 else None


def _feet_from_mask(mask, k=4):
    """Centroid of the bottom ~15% of lander pixels (the feet/legs)."""
    ys, xs = np.where(mask)
    if ys.size < k:
        return None
    low = np.argsort(-ys)[:max(k, int(0.15 * ys.size))]
    return float(xs[low].mean()), float(ys[low].mean())


def parse(img, tilt_reader=None):
    """Read everything a constraint needs from one frame -> dict. tilt_reader optional (theta=None if absent)."""
    m = lander_mask(img)
    out = {"lander_mask": m, "n_lander": 0 if m is None else int(m.sum())}
    if m is not None and m.sum() >= 8:
        ys, xs = np.where(m)
        out["centroid"] = (float(xs.mean()), float(ys.mean()))
        out["bbox"] = (int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max()))
        out["bottom_y"] = float(ys.max())
        out["feet"] = _feet_from_mask(m)
        out["theta"] = tilt_reader(m) if tilt_reader is not None else None
    else:
        out.update(centroid=None, bbox=None, bottom_y=None, feet=None, theta=None)
    out["terrain_profile"] = terrain_profile(img)
    out["pad_span"] = pad_span(img)
    return out


# ----------------------------------------------------------------- the constraint checker C(y, f)
def pose(img, f, info=None, tilt_reader=None, eps_px=4.0, eps_deg=12.0):
    """C(y, f): segment the frame, read the lander pose, compare PER AXIS to the physical vector
    f = (x, y[, theta_rad]). Returns signed margins (>=0 satisfied):
        x     = eps_px  - |x_hat - x|
        y     = eps_px  - |y_hat - y|
        theta = eps_deg - |circular(theta_hat - theta)|     (if f has theta and a reader is given)
        overall = min over the present axes.
    Position units are whatever f's x, y are in (pixels if f is a pixel target). `pos` is the
    Euclidean position margin, kept for convenience."""
    info = info or parse(img, tilt_reader)
    if info["centroid"] is None:
        return {"x": -np.inf, "y": -np.inf, "theta": -np.inf, "pos": -np.inf,
                "overall": -np.inf, "rendered": False}
    cx, cy = info["centroid"]
    out = {"rendered": True}
    out["x"] = float(eps_px - abs(cx - f[0]))
    out["y"] = float(eps_px - abs(cy - f[1]))
    out["pos"] = float(eps_px - np.hypot(cx - f[0], cy - f[1]))
    if len(f) >= 3 and info["theta"] is not None:
        out["theta"] = float(eps_deg - circ_err_deg(info["theta"], f[2]))
    out["overall"] = float(min(v for k, v in out.items() if k in ("x", "y", "theta")))
    return out


def above_ground(img, info=None, slack_px=1.0):
    """Margin that the lander bottom stays above the ground line under the lander's columns. >=0 = above."""
    info = info or parse(img)
    if info["bbox"] is None:
        return -np.inf
    x0, _, x1, y1 = info["bbox"]
    prof = info["terrain_profile"][x0:x1 + 1]
    prof = prof[np.isfinite(prof)]
    if prof.size == 0:
        return np.inf                                # no terrain under the lander -> trivially above
    return float((float(prof.min()) - y1) + slack_px)


def on_pad(img, info=None, margin_px=0.0):
    """Margin that the lander's feet x sit within the landing-pad span. >=0 = feet over the pad."""
    info = info or parse(img)
    if info["feet"] is None or info["pad_span"] is None:
        return -np.inf
    fx, _ = info["feet"]; x0, x1 = info["pad_span"]
    return float(min(fx - x0, x1 - fx) + margin_px)


def check(img, f=None, tilt_reader=None, eps_px=4.0, eps_deg=12.0, slack_px=1.0, margin_px=0.0):
    """Parse once, evaluate everything, return margins + booleans + measurements.
    `f = (x, y[, theta])` is the physical vector for C(y, f); omit it to get only the extra constraints."""
    info = parse(img, tilt_reader)
    res = {"measured": {k: info[k] for k in ("centroid", "theta", "bottom_y", "feet", "pad_span")}}
    if f is not None:
        res["pose"] = pose(img, f, info, tilt_reader, eps_px=eps_px, eps_deg=eps_deg)   # C(y, f)
    res["above_ground"] = above_ground(img, info, slack_px=slack_px)                    # extra
    res["on_pad"] = on_pad(img, info, margin_px=margin_px)                              # extra
    res["satisfied"] = {k: (v["overall"] if isinstance(v, dict) else v) >= 0
                        for k, v in res.items() if k in ("pose", "above_ground", "on_pad")}
    return res
