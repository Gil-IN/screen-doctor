"""Turn straightened photos into a list of classified defects."""
from dataclasses import dataclass, asdict
import cv2
import numpy as np

BGR = ("blue", "green", "red")


@dataclass
class Defect:
    kind: str     # dead_pixel, dead_subpixel, stuck_pixel, dead_row, dead_column, stuck_row,
                  # stuck_column, crack
    x: int
    y: int
    w: int
    h: int
    detail: str = ""

    def as_dict(self):
        return asdict(self)


def flatten(channel, iterations=6):
    """Divide by a smooth brightness model, so a healthy cell is about 1.

    Vignetting is smooth, so a 2-D quadratic describes it. Defects are outliers:
    fit, drop cells far below the fit, repeat.
    """
    h, w = channel.shape
    y, x = np.mgrid[-1:1:h * 1j, -1:1:w * 1j]
    A = np.stack([np.ones_like(x), x, y, x * y, x * x, y * y], -1).reshape(-1, 6)
    v = channel.astype(np.float64).ravel()
    keep = v > 0.5 * np.percentile(v, 90)
    model = np.full_like(v, max(np.percentile(v, 90), 1))
    for _ in range(iterations):
        if keep.sum() < 50:
            break
        model = np.maximum(A @ np.linalg.lstsq(A[keep], v[keep], rcond=None)[0], 1)
        keep = np.abs(v / model - 1) < 0.2
    return (v / model).reshape(h, w)


def _lines(mask, axis, coverage=0.75):
    """Rows (axis=1) or columns (axis=0) that are defective nearly end to end."""
    # A wide crack also fills neighbours; a broken conductor stands out from them.
    frac = mask.mean(axis)
    near = np.minimum(np.roll(frac, 2), np.roll(frac, -2))
    return np.flatnonzero((frac > coverage) & (near < 0.5))


def _pull_lines(mask, detail, out, kind="dead"):
    mask = mask.copy()
    rows, cols = _lines(mask, 1), _lines(mask, 0)
    h, w = mask.shape
    for r in rows:
        out.append(Defect(f"{kind}_row", 0, int(r), w, 1, detail))
    for c in cols:
        out.append(Defect(f"{kind}_column", int(c), 0, 1, h, detail))
    # Erase each line, but keep it where it passes through a crack; otherwise
    # one crack would be cut into two.
    for r in rows:
        mask[r] = mask[max(r - 1, 0)] & mask[min(r + 1, h - 1)]
    for c in cols:
        mask[:, c] = mask[:, max(c - 1, 0)] & mask[:, min(c + 1, w - 1)]
    return mask


def detect(cells, dark=0.6, lit=0.35, max_pixel_area=4):
    """cells maps pattern name -> straightened BGR image. "white" is required.

    dark: a cell below this fraction of its expected brightness is not lighting.
    lit:  a cell above this fraction of full brightness on black is stuck on.
    """
    white = cells["white"]
    h, w = white.shape[:2]
    # Use the matching colour photo per channel when we have it.
    off = np.stack([flatten(cells.get(n, white)[..., c]) < dark for c, n in enumerate(BGR)], -1)
    on = np.zeros_like(off)
    if "black" in cells:
        full = np.array([np.median(cells.get(n, white)[..., c]) for c, n in enumerate(BGR)])
        glow = cells["black"].astype(float)
        on = (glow - np.median(glow, (0, 1))) / np.maximum(full, 1) > lit

    defects, damage = [], np.zeros((h, w), bool)
    # A line stuck on also lights up where it crosses a crack. Restore the crack
    # there from both sides, and ignore the line's blur in the cells beside it.
    for c, name in enumerate(BGR):
        first = len(defects)
        on[..., c] = _pull_lines(on[..., c], name, defects, "stuck")
        for d in defects[first:]:
            m, i = (off[..., c], d.y) if d.kind == "stuck_row" else (off[..., c].T, d.x)
            m[i] = m[max(i - 1, 0)] & m[min(i + 1, len(m) - 1)]
            glow = on[..., c] if d.kind == "stuck_row" else on[..., c].T
            glow[max(i - 1, 0):i + 2] = False
    dead = _pull_lines(off.all(-1), "dark", defects)
    n, lab, stat, _ = cv2.connectedComponentsWithStats(dead.astype(np.uint8), connectivity=8)
    for i in range(1, n):
        x, y, bw, bh, area = (int(v) for v in stat[i])
        if area > max_pixel_area:
            defects.append(Defect("crack", x, y, bw, bh, f"{area} cells"))
            damage |= lab == i
        else:
            defects.append(Defect("dead_pixel", x, y, bw, bh))

    # Only some colours missing. Cells touching a dead region are just its edge.
    near_dead = cv2.dilate(off.all(-1).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    _colour_spots(off & ~near_dead[..., None], "dead_subpixel", max_pixel_area, defects)
    _colour_spots(on, "stuck_pixel", max_pixel_area, defects)
    return defects, damage


def _colour_spots(state, kind, max_area, out):
    n, lab, stat, _ = cv2.connectedComponentsWithStats(state.any(-1).astype(np.uint8),
                                                       connectivity=8)
    for i in range(1, n):
        x, y, w, h, area = (int(v) for v in stat[i])
        if area > max_area:
            continue
        chans = state[lab == i].any(0)
        out.append(Defect(kind, x, y, w, h, "+".join(n for n, c in zip(BGR, chans) if c)))


def largest_rectangle(bad):
    """Largest axis-aligned rectangle without bad cells, as x, y, w, h.

    Keeps a histogram of clear cells above each row and solves "largest
    rectangle under a histogram" with a stack: O(rows * columns).
    """
    h, w = bad.shape
    height, best = np.zeros(w + 1, int), (0, 0, 0, 0)
    for y in range(h):
        height[:w] = np.where(bad[y], 0, height[:w] + 1)
        stack = []
        for x in range(w + 1):
            start = x
            while stack and stack[-1][1] >= height[x]:
                start, tall = stack.pop()
                if tall * (x - start) > best[2] * best[3]:
                    best = (start, y - int(tall) + 1, x - start, int(tall))
            stack.append((start, height[x]))
    return best
