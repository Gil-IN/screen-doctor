"""photos -> straighten -> average per cell -> detect -> report.

Averaging over exactly one cell already cancels the pixel grid, because the
grid's period is the cell. The Fourier notch filter is optional here: it has to
guess the peaks and also removes a little of the defects (see README, Results).
"""
import json
import cv2
import numpy as np
from .detect import detect, largest_rectangle
from .fourier import remove_grid
from .geometry import find_screen, rectify

COLOUR = {"dead_pixel": (0, 0, 255), "dead_subpixel": (0, 140, 255), "stuck_pixel": (255, 0, 200),
          "dead_row": (255, 120, 0), "dead_column": (255, 120, 0),
          "stuck_row": (200, 0, 120), "stuck_column": (200, 0, 120), "crack": (40, 40, 200)}


def analyse(photos, panel_size, corners=None, fourier=False, **options):
    if corners is None:
        corners = find_screen(photos["white"])
    if fourier:
        photos = {n: remove_grid(p) for n, p in photos.items()}
    cells = {n: rectify(p, corners, panel_size) for n, p in photos.items()}
    defects, damage = detect(cells, **options)
    # Work area: stay a little away from cracks, tolerate single pixels and lines.
    margin = max(1, panel_size[0] // 200)
    unsafe = cv2.dilate(damage.astype(np.uint8), np.ones((2 * margin + 1,) * 2, np.uint8)) > 0
    counts = {}
    for d in defects:
        counts[d.kind] = counts.get(d.kind, 0) + 1
    rect = largest_rectangle(unsafe)
    return {
        "grid": list(panel_size),
        "corners": np.asarray(corners).round(2).tolist(),
        "counts": counts,
        "cracked_percent": round(100 * float(damage.mean()), 2),
        "work_area": dict(zip("xywh", (int(v) for v in rect))),
        "work_area_percent": round(100 * rect[2] * rect[3] / damage.size, 1),
        "defects": [d.as_dict() for d in defects],
    }, cells, damage


def draw_map(result, cells, damage, scale=4):
    w, h = result["grid"]
    img = cv2.resize(cells["white"], (w * scale, h * scale), interpolation=cv2.INTER_NEAREST)
    red = cv2.resize(damage.astype(np.uint8), (w * scale, h * scale),
                     interpolation=cv2.INTER_NEAREST) > 0
    img[red] = (0.4 * img[red] + 0.6 * np.array(COLOUR["crack"])).astype(np.uint8)
    for d in result["defects"]:
        x, y, bw, bh = (d[k] * scale for k in "xywh")
        if d["kind"].endswith(("_row", "_column")):
            cv2.rectangle(img, (x, y), (x + bw - 1, y + bh - 1), COLOUR[d["kind"]], -1)
        elif d["kind"] != "crack":
            cv2.circle(img, (x + bw // 2, y + bh // 2), 3 * scale, COLOUR[d["kind"]], 2, cv2.LINE_AA)
    x, y, rw, rh = (result["work_area"][k] * scale for k in "xywh")
    cv2.rectangle(img, (x + 1, y + 1), (x + rw - 2, y + rh - 2), (60, 170, 0), 3)
    return img


def save_json(result, path):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
