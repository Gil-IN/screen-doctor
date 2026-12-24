"""Real, hand-held photos: align them to each other, then let them vote.

The simulator keeps the camera still. A person does not, so every photo has its
own corners. Rough corners bring each photo close; the cracks themselves, which
are the same in all photos, then finish the alignment (cv2.findTransformECC).
"""
import cv2
import numpy as np
from .detect import BGR, flatten, largest_rectangle

PANEL = (1920, 1080)
GRID = (480, 270)
WORK = (960, 540)


def _crack_signal(flat, bright):
    """Smooth map of local contrast. Cracks are dark on colours, bright on black."""
    g = cv2.resize(flat.max(2), WORK, interpolation=cv2.INTER_AREA)
    g = cv2.GaussianBlur(g.astype(np.float32), (0, 0), 2)
    around = cv2.medianBlur(g.astype(np.uint8), 151).astype(np.float32) + 5
    c = (g / around - 1) * (1 if bright else -1)
    return cv2.GaussianBlur(np.clip(c, 0, .6), (0, 0), 1.5)


def align(photos, corners):
    """Return {name: 1920x1080 image} in the white photo's frame, and match scores."""
    W, H = PANEL
    dst = np.array([[0, 0], [W, 0], [W, H], [0, H]], np.float32) - .5
    warp = lambda im, M: cv2.warpPerspective(im, M, PANEL, flags=cv2.INTER_LINEAR)
    M = {n: cv2.getPerspectiveTransform(np.array(corners[n], np.float32), dst) for n in photos}
    flat = {n: warp(p, M[n]) for n, p in photos.items()}
    ref = _crack_signal(flat["white"], False)
    S = np.diag([W / WORK[0], H / WORK[1], 1])
    score = {"white": 1.0}
    for n in photos:
        if n == "white":
            continue
        score[n], A = cv2.findTransformECC(
            ref, _crack_signal(flat[n], n == "black"), np.eye(3, dtype=np.float32),
            cv2.MOTION_HOMOGRAPHY, (3, 300, 1e-6), None, 5)
        flat[n] = warp(photos[n], np.linalg.inv(S @ A @ np.linalg.inv(S)) @ M[n])
    return flat, {n: round(float(s), 3) for n, s in score.items()}


def main_channel(name, image):
    return image[..., BGR.index(name)] if name in BGR else image.min(2)


def overexposed(name, image):
    """Clipped photos hide faint damage, so they must not vote."""
    return float((main_channel(name, image) >= 250).mean()) > 0.2


def line_scores(channel, bright=False, blocks=16):
    """How strongly each row differs from its neighbours along its whole length.

    A broken line can be thinner than a camera pixel and invisible at any single
    point. Combining N samples along it raises signal over noise by about sqrt(N).
    The median over blocks insists that the line runs across the entire screen.
    """
    c = channel.astype(np.float32)
    # Median over a vertical window, computed on a few block averages.
    parts = np.stack([p.mean(1) for p in np.array_split(c, blocks, axis=1)], 1)
    pad = np.pad(parts, ((10, 10), (0, 0)), mode="reflect")
    local = np.median(np.lib.stride_tricks.sliding_window_view(pad, 21, axis=0), -1)
    d = (parts / np.maximum(local, 1) - 1) * (1 if bright else -1)
    d = np.maximum(d, np.maximum(np.roll(d, 1, 0), np.roll(d, -1, 0)))    # slight tilt
    s = np.median(d, 1)
    noise = 1.4826 * np.median(np.abs(s - np.median(s))) + 1e-6
    return (s - np.median(s)) / noise


def find_lines(flat, names, axis, z=15, votes=2, tol=4):
    """Rows (axis=0) or columns (axis=1) seen in at least `votes` photos."""
    hits = []
    for n in names:
        ch = main_channel(n, flat[n]) if n != "black" else flat[n].max(2)
        s = line_scores(ch if axis == 0 else ch.T, n == "black")
        s[:12] = s[-12:] = 0                                    # bezel
        for i in np.flatnonzero(s > z):
            if s[i] == s[max(i - 3, 0):i + 4].max():
                hits.append((int(i), n, float(s[i])))
    groups = []
    for h in sorted(hits):
        if groups and h[0] - groups[-1][0][0] <= tol:
            groups[-1].append(h)
        else:
            groups.append([h])
    return [{"position": int(np.median([h[0] for h in g])), "photos": sorted({h[1] for h in g}),
             "strength": round(max(h[2] for h in g), 1)}
            for g in groups if len({h[1] for h in g}) >= votes]


def _big(mask, area):
    n, lab, st, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    return np.isin(lab, 1 + np.flatnonzero(st[1:, cv2.CC_STAT_AREA] >= area))


def analyse_handheld(photos, corners, dark=0.6):
    flat, score = align(photos, corners)
    cells = {n: cv2.resize(f, GRID, interpolation=cv2.INTER_AREA) for n, f in flat.items()}
    skipped = [n for n in flat if n != "black" and overexposed(n, flat[n])]
    voters = [n for n in flat if n != "black" and n not in skipped]
    masks = {n: flatten(main_channel(n, cells[n])) < dark for n in voters}
    agree = {}
    for i, a in enumerate(voters):
        for b in voters[i + 1:]:
            agree[f"{a}/{b}"] = round(float((masks[a] & masks[b]).sum()
                                            / max((masks[a] | masks[b]).sum(), 1)), 3)
    voted = sum(m.astype(int) for m in masks.values()) * 2 > len(voters)

    # The outer cells mix screen and bezel when a corner is slightly off.
    inside = np.zeros_like(voted)
    inside[3:-3, 3:-3] = True
    voted &= inside

    rows = find_lines(flat, voters + ["black"] * ("black" in flat), 0)
    cols = find_lines(flat, voters + ["black"] * ("black" in flat), 1)

    # Glass cracks that leak backlight show only on the black photo.
    leak = np.zeros_like(voted)
    if "black" in flat:
        g = cells["black"].max(2)
        glow = g.astype(float) / (cv2.medianBlur(g, 31).astype(float) + 5) - 1 > 0.2
        for r in rows:
            y = r["position"] * GRID[1] // PANEL[1]
            glow[max(y - 1, 0):y + 2] = False
        leak = _big(glow & inside, 25)

    # Specks right next to a crack belong to it. Lone specks are listed apart.
    near = cv2.dilate((_big(voted, 5) | leak).astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
    damage, lone = voted & near, voted & ~near
    spots = cv2.connectedComponentsWithStats(lone.astype(np.uint8), connectivity=8)[3][1:]

    def area(bad):
        bad = cv2.dilate(bad.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        r = largest_rectangle(bad)
        k = PANEL[0] // GRID[0]
        return {"pixels": dict(zip("xywh", (int(v) * k for v in r))),
                "percent": round(100 * r[2] * r[3] / bad.size, 1)}

    result = {
        "alignment": score, "voting_photos": voters, "overexposed_photos": skipped,
        "agreement_iou": agree,
        "damaged_percent": round(100 * float(damage.mean()), 2),
        "damaged_or_glowing_percent": round(100 * float((damage | leak).mean()), 2),
        "rows": rows, "columns": cols,
        "lone_spots": [[int(x * 4 + 2), int(y * 4 + 2)] for x, y in spots],
        "work_area_bright_content": area(damage),
        "work_area_any_content": area(damage | leak),
    }
    return result, flat, damage, leak


def draw(result, flat, damage, leak):
    img = cv2.addWeighted(flat["white"], .8, np.full_like(flat["white"], 255), .2, 0)
    up = lambda m: cv2.resize(m.astype(np.uint8), PANEL, interpolation=cv2.INTER_NEAREST) > 0
    for mask, colour in ((leak & ~damage, (230, 120, 0)), (damage, (40, 40, 200))):
        m = up(mask)
        img[m] = (.35 * img[m] + .65 * np.array(colour)).astype(np.uint8)
    for r in result["rows"]:
        cv2.line(img, (0, r["position"]), (PANEL[0], r["position"]), (200, 0, 200), 2)
    for c in result["columns"]:
        cv2.line(img, (c["position"], 0), (c["position"], PANEL[1]), (200, 0, 200), 2)
    for x, y in result["lone_spots"]:
        cv2.circle(img, (x, y), 14, (0, 140, 255), 3, cv2.LINE_AA)
    for key, colour in (("work_area_bright_content", (60, 170, 0)),
                        ("work_area_any_content", (150, 90, 0))):
        x, y, w, h = (result[key]["pixels"][k] for k in "xywh")
        cv2.rectangle(img, (x + 3, y + 3), (x + w - 4, y + h - 4), colour, 6)
    return img
