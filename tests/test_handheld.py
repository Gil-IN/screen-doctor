import json
from pathlib import Path
import cv2
import numpy as np
from screendoctor.handheld import align, analyse_handheld, line_scores
from screendoctor.patterns import solid
from screendoctor.simulate import panel_light, photograph, random_defects

EXAMPLE = Path(__file__).parent.parent / "examples/broken-laptop"


def test_faint_line_is_found_only_by_combining_along_it():
    rng = np.random.default_rng(0)
    img = 150 + rng.normal(0, 10, (300, 800))
    img[140] -= 5                                      # half the noise of one sample
    assert line_scores(img).argmax() in (139, 140, 141)
    img[140] += 5
    assert line_scores(img)[20:-20].max() < 8


def test_moved_camera_photos_are_aligned():
    rng = np.random.default_rng(4)
    _, off, on = random_defects(rng, 240, 135, pixels=0, subpixels=0, stuck=0, lines=2, cracks=3,
                                stuck_lines=0)
    photos, true = {}, {}
    for n in ("white", "red", "green"):
        photos[n], true[n] = photograph(panel_light(solid(n, 240, 135), off, on), rng, tilt=.04)
    rough = {n: c + rng.uniform(-5, 5, (4, 2)) for n, c in true.items()}
    rough["white"] = true["white"]
    flat, _ = align(photos, {n: c.tolist() for n, c in rough.items()})
    truth = cv2.resize(off.all(-1).astype(np.uint8), (1920, 1080), interpolation=0) > 0
    for n, c in (("red", 2), ("green", 1)):
        ch = cv2.GaussianBlur(flat[n][..., c], (0, 0), 3)
        dark = ch < .5 * np.median(ch)
        assert (dark & truth).sum() / (dark | truth).sum() > .75


def test_real_broken_screen():
    photos = {n: cv2.imread(str(EXAMPLE / f"{n}.jpg")) for n in ("white", "black", "red", "green", "blue")}
    r, *_ = analyse_handheld(photos, json.loads((EXAMPLE / "corners.json").read_text()))
    assert r["overexposed_photos"] == ["blue"]
    assert len(r["rows"]) == 2
    assert min(r["agreement_iou"].values()) > .5
