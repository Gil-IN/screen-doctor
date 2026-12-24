"""Score the detector on simulated screens whose defects are known."""
from .pipeline import analyse
from .simulate import scene

KINDS = ("dead_pixel", "dead_subpixel", "stuck_pixel", "dead_row", "dead_column",
         "stuck_row", "stuck_column", "crack")


def match(truth, found, tol=1.5):
    """Greedy one-to-one matching. Returns {kind: [hits, missed, false_alarms]}."""
    score = {}
    for kind in KINDS:
        t = [d for d in truth if d.kind == kind]
        f = [d for d in found if d["kind"] == kind]
        hits = 0
        for d in t:
            for g in f:
                if kind == "crack":
                    ox = min(d.x + d.w, g["x"] + g["w"]) - max(d.x, g["x"])
                    oy = min(d.y + d.h, g["y"] + g["h"]) - max(d.y, g["y"])
                    inter = max(ox, 0) * max(oy, 0)
                    ok = inter / (d.w * d.h + g["w"] * g["h"] - inter) > 0.5
                else:
                    ok = (abs(d.x + d.w / 2 - g["x"] - g["w"] / 2) <= tol
                          and abs(d.y + d.h / 2 - g["y"] - g["h"] / 2) <= tol)
                if ok:
                    f.remove(g)
                    hits += 1
                    break
        score[kind] = [hits, len(t) - hits, len(f)]
    return score


def add(total, score):
    for k, v in score.items():
        total[k] = [a + b for a, b in zip(total[k], v)]


def evaluate(scenes=10, fourier=False, seed=1000, **camera):
    total = {k: [0, 0, 0] for k in KINDS}
    failed = 0
    for s in range(scenes):
        photos, truth, _ = scene(seed + s, **camera)
        try:
            found = analyse(photos, (240, 135), fourier=fourier)[0]["defects"]
        except ValueError:              # screen outline not found
            failed, found = failed + 1, []
        add(total, match(truth, found))
    return total, failed


def summary(total):
    hit, miss, false = (sum(v[i] for v in total.values()) for i in range(3))
    return hit / max(hit + miss, 1), hit / max(hit + false, 1)
