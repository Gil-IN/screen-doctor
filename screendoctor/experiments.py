"""The four experiments behind the design. Writes graphs and experiments.json."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from .detect import detect
from .evaluate import KINDS, add, evaluate, match, summary
from .geometry import find_screen, rectify
from .handheld import line_scores
from .simulate import scene

BLUE, ORANGE, GREY = "#2a78d6", "#eb6834", "#8a8984"
PANEL = (240, 135)


def distance(scenes, seed=26000):
    """How far away can the camera be, and does the Fourier filter help?"""
    out = {"pixels_per_cell": [1.5, 1.75, 2.0, 2.25, 2.5, 3.0, 3.5, 4.0, 5.0]}
    for key, fourier in (("averaging", False), ("fourier", True)):
        out[key] = [[round(v, 4) for v in summary(evaluate(scenes, fourier, seed, pixels_per_cell=d)[0])]
                    for d in out["pixels_per_cell"]]
    return out


def _score(items, dark=0.6):
    total = {k: [0, 0, 0] for k in KINDS}
    for cells, truth in items:
        add(total, match(truth, [d.as_dict() for d in detect(cells, dark=dark)[0]]))
    return total


def threshold(scenes, seed=27000, distance=2.0, noise=8.0):
    """Trade missed defects against false alarms, in deliberately poor photos."""
    items = []
    for s in range(scenes):
        photos, truth, _ = scene(seed + s, pixels_per_cell=distance, noise=noise)
        c = find_screen(photos["white"])
        items.append(({n: rectify(p, c, PANEL) for n, p in photos.items()}, truth))
    dark = [round(float(d), 2) for d in np.arange(0.3, 0.91, 0.05)]
    return {"dark": dark, "recall_precision": [[round(v, 4) for v in summary(_score(items, d))]
                                               for d in dark]}


def corner_error(scenes, seed=28000):
    """How exactly must the screen corners be known?"""
    errors, hits = [0, 1, 2, 3, 4, 5, 6, 8], []
    shots = [scene(seed + s) for s in range(scenes)]
    for e in errors:
        items = []
        for photos, truth, corners in shots:
            c = corners.copy()
            c[2] += e / np.sqrt(2)                     # move one corner diagonally
            items.append(({n: rectify(p, c, PANEL) for n, p in photos.items()}, truth))
        h, m, _ = _score(items)["dead_pixel"]
        hits.append(round(h / (h + m), 4))
    return {"error_camera_pixels": errors, "dead_pixel_recall": hits}


def faint_line(trials=60, seed=9000):
    """A line at half the noise of one sample: how long must it be to stand out?"""
    rng = np.random.default_rng(seed)
    lengths, score, found = [64, 128, 256, 512, 1024, 2048, 4096], [], []
    for n in lengths:
        z = []
        for _ in range(trials):
            img = 150 + rng.normal(0, 10, (120, n))
            img[60] -= 5
            z.append(line_scores(img)[59:62].max())
        score.append(round(float(np.median(z)), 2))
        found.append(round(float(np.mean(np.array(z) > 15)), 3))
    # Expected: a * sqrt(N) - b. The offset b is the price of taking the best of
    # three neighbouring rows (tolerance to tilt), which also lifts plain noise.
    a, b = np.polyfit(np.sqrt(lengths[2:]), score[2:], 1)
    return {"length": lengths, "median_score": score, "found_share": found,
            "fit_a": round(float(a), 3), "fit_b": round(float(-b), 2)}


def _axes(title, x, y):
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.set_title(title, loc="left", fontsize=12)
    ax.set_xlabel(x); ax.set_ylabel(y)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#e5e4e0"); ax.set_axisbelow(True)
    return fig, ax


def _save(fig, path):
    fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)


def run_all(folder, scenes=10):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    r = {"scenes": scenes, "distance": distance(scenes), "threshold": threshold(scenes),
         "corner_error": corner_error(scenes), "faint_line": faint_line()}
    (folder / "experiments.json").write_text(json.dumps(r, indent=1))

    d = r["distance"]
    fig, ax = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    for i, name in enumerate(("Recall: defects found", "Precision: reports that are real")):
        for key, colour, label in (("averaging", BLUE, "cell averaging"),
                                   ("fourier", ORANGE, "Fourier notch first")):
            ax[i].plot(d["pixels_per_cell"], [100 * v[i] for v in d[key]], "o-", color=colour,
                       lw=2, ms=5, label=label)
        ax[i].axvline(2, color=GREY, ls="--", lw=1)
        ax[i].text(2.05, 3, "2 samples per cell", color=GREY, fontsize=9)
        ax[i].set_title(name, loc="left", fontsize=12); ax[i].set_ylim(0, 103)
        ax[i].set_xlabel("camera pixels per screen cell (right = closer)")
        ax[i].spines[["top", "right"]].set_visible(False); ax[i].grid(axis="y", color="#e5e4e0")
    ax[0].set_ylabel("%"); ax[1].legend(frameon=False, loc="lower right", bbox_to_anchor=(1, .12))
    _save(fig, folder / "exp_distance.png")

    t = r["threshold"]
    fig, ax = _axes("Detection threshold, poor photos", "threshold (share of expected brightness)", "%")
    v = 100 * np.array(t["recall_precision"])
    ax.plot(t["dark"], v[:, 0], "o-", color=BLUE, lw=2, ms=5, label="recall")
    ax.plot(t["dark"], v[:, 1], "o-", color=ORANGE, lw=2, ms=5, label="precision")
    ax.axvline(.6, color=GREY, ls="--", lw=1); ax.text(.605, 3, "default", color=GREY, fontsize=9)
    ax.set_ylim(0, 103); ax.legend(frameon=False)
    _save(fig, folder / "exp_threshold.png")

    c = r["corner_error"]
    fig, ax = _axes("One corner in the wrong place", "corner error (camera pixels; one cell = 4.3)",
                    "dead pixels found (%)")
    ax.plot(c["error_camera_pixels"], 100 * np.array(c["dead_pixel_recall"]), "o-", color=BLUE, lw=2, ms=5)
    ax.set_ylim(0, 103)
    _save(fig, folder / "exp_corner.png")

    f = r["faint_line"]
    fig, ax = _axes("A line hidden in noise emerges with length", "samples along the line",
                    "score (noise units)")
    n = np.array(f["length"])
    ax.loglog(n, f["median_score"], "o-", color=BLUE, lw=2, ms=5, label="measured")
    ax.loglog(n[2:], f["fit_a"] * np.sqrt(n[2:]) - f["fit_b"], "--", color=GREY,
              label=f"{f['fit_a']:.2f} x sqrt(N) - {f['fit_b']:.1f}")
    ax.axhline(15, color=ORANGE, lw=1); ax.text(n[0], 15.7, "detection level", color=ORANGE, fontsize=9)
    ax.set_xticks(n, [str(x) for x in n]); ax.set_yticks([2, 4, 8, 16, 32], ["2", "4", "8", "16", "32"])
    ax.minorticks_off(); ax.legend(frameon=False, loc="lower right")
    _save(fig, folder / "exp_line.png")
    return r
