"""A fake broken screen and a fake camera, so every answer is known."""
import cv2
import numpy as np
from .detect import Defect
from .patterns import solid


def random_defects(rng, w, h, pixels=6, subpixels=4, stuck=4, lines=2, cracks=1,
                   stuck_lines=1):
    """Return (defects, off, on): off/on are per-cell, per-channel masks."""
    off, on = np.zeros((h, w, 3), bool), np.zeros((h, w, 3), bool)
    truth, used = [], np.zeros((h, w), np.uint8)

    def free_spot():
        for _ in range(1000):
            x, y = int(rng.integers(4, w - 4)), int(rng.integers(4, h - 4))
            if not used[y - 3:y + 4, x - 3:x + 4].any():
                used[y, x] = 1
                return x, y
        raise RuntimeError("screen is too crowded")

    for _ in range(cracks):
        m, p = np.zeros((h, w), np.uint8), rng.uniform([.2 * w, .2 * h], [.8 * w, .8 * h])
        start = p.copy()
        for _ in range(int(rng.integers(3, 6))):          # arms from the impact point
            p, ang = start.copy(), rng.uniform(0, 2 * np.pi)
            for _ in range(int(rng.integers(3, 7))):
                q = p + rng.uniform(6, 16) * np.array([np.cos(ang), np.sin(ang)])
                cv2.line(m, tuple(int(v) for v in p), tuple(int(v) for v in q), 1,
                         int(rng.integers(2, 5)))
                p, ang = q, ang + rng.normal(0, .4)
        off[m > 0] = True
        used |= m
        x, y, bw, bh = cv2.boundingRect(m)
        truth.append(Defect("crack", x, y, bw, bh))
    for i in range(lines):
        if i % 2:
            y = int(rng.integers(5, h - 5)); off[y] = True; used[y] = 1
            truth.append(Defect("dead_row", 0, y, w, 1))
        else:
            x = int(rng.integers(5, w - 5)); off[:, x] = True; used[:, x] = 1
            truth.append(Defect("dead_column", x, 0, 1, h))
    for i in range(stuck_lines):
        c = int(rng.integers(3))
        if i % 2:
            y = int(rng.integers(5, h - 5)); on[y, :, c] = True; used[y] = 1
            truth.append(Defect("stuck_row", 0, y, w, 1))
        else:
            x = int(rng.integers(5, w - 5)); on[:, x, c] = True; used[:, x] = 1
            truth.append(Defect("stuck_column", x, 0, 1, h))
    for _ in range(pixels):
        x, y = free_spot(); off[y, x] = True
        truth.append(Defect("dead_pixel", x, y, 1, 1))
    for kind, count, state in (("dead_subpixel", subpixels, off), ("stuck_pixel", stuck, on)):
        for _ in range(count):
            x, y = free_spot(); state[y, x, int(rng.integers(3))] = True
            truth.append(Defect(kind, x, y, 1, 1))
    return truth, off, on


def panel_light(pattern, off, on, up=12):
    """Light leaving the panel: R, G, B stripes with dark gaps in every pixel."""
    level = np.where(on, 255, np.where(off, 0, pattern)).astype(np.float32)
    level = np.maximum(level, 3)                          # LCD backlight leakage
    big = level.repeat(up, 0).repeat(up, 1)
    h, w = pattern.shape[:2]
    cell = np.zeros((up, up, 3), np.float32)
    third = up // 3
    for stripe, c in enumerate((2, 1, 0)):                # red, green, blue left to right
        cell[1:up - 1, stripe * third:(stripe + 1) * third - 1, c] = 1
    return big * np.tile(cell, (h, w, 1)) / cell.mean((0, 1)).max()


def photograph(light, rng, pixels_per_cell=4.3, up=12, tilt=0.03, noise=3.0, exposure=0.75,
               corners=None):
    """Perspective, lens blur, vignetting, sensor noise and 8-bit rounding."""
    H, W = light.shape[:2]
    k = pixels_per_cell / up
    w, h = W * k, H * k
    m = 0.08 * w
    if corners is None:
        jitter = rng.uniform(-tilt, tilt, (4, 2)) * w
        corners = np.array([[m, m], [m + w, m], [m + w, m + h], [m, m + h]]) + jitter
    corners = np.asarray(corners, np.float32)
    size = (int(w + 2 * m), int(h + 2 * m))
    # Each sensor pixel integrates over its area, so blur before sampling.
    light = cv2.GaussianBlur(light, (0, 0), 0.5 / k)
    src = np.array([[0, 0], [W, 0], [W, H], [0, H]], np.float32) - 0.5
    img = cv2.warpPerspective(light, cv2.getPerspectiveTransform(src, corners), size,
                              flags=cv2.INTER_LINEAR, borderValue=(4, 4, 4))
    y, x = np.mgrid[-1:1:size[1] * 1j, -1:1:size[0] * 1j]
    img *= (exposure * (1 - 0.2 * (x * x + y * y)))[..., None]
    img += rng.normal(0, noise, img.shape)
    return np.clip(np.rint(img), 0, 255).astype(np.uint8), corners


def scene(seed=0, w=240, h=135, names=("white", "black", "red", "green", "blue"),
          defects=None, **camera):
    """Photos of one broken screen from a fixed camera. Returns photos, truth, corners."""
    rng = np.random.default_rng(seed)
    truth, off, on = random_defects(rng, w, h, **(defects or {}))
    photos, corners = {}, None
    for n in names:
        photos[n], corners = photograph(panel_light(solid(n, w, h), off, on), rng,
                                        corners=corners, **camera)
    return photos, truth, corners
