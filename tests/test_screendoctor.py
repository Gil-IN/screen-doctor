import cv2
import numpy as np
import pytest
from screendoctor.cli import main
from screendoctor.detect import detect, largest_rectangle
from screendoctor.evaluate import evaluate, summary
from screendoctor.fourier import remove_grid
from screendoctor.geometry import find_screen
from screendoctor.simulate import scene

NONE = dict(pixels=0, subpixels=0, stuck=0, lines=0, cracks=0, stuck_lines=0)


def test_notch_removes_grid_but_keeps_a_spot():
    y, x = np.mgrid[:400, :500]
    clean = np.full((400, 500), 128.0)
    cv2.circle(clean, (250, 200), 12, 30, -1)
    photo = np.clip(clean + 40 * np.sin(2 * np.pi * x / 4.3) + 40 * np.sin(2 * np.pi * y / 3.1), 0, 255)
    out = remove_grid(photo.astype(np.uint8)).astype(float)
    inner = np.s_[60:-60, 60:-60]
    assert (out - clean)[inner].std() < 0.15 * (photo - clean)[inner].std()
    assert out[200, 250] < 50


def test_screen_corners_within_one_camera_pixel():
    photos, _, corners = scene(3)
    assert np.abs(find_screen(photos["white"]) - corners).max() < 1


def test_healthy_screen_reports_nothing():
    from screendoctor.pipeline import analyse
    photos, _, _ = scene(1, defects=NONE)
    result, _, _ = analyse(photos, (240, 135))
    assert result["defects"] == [] and result["work_area_percent"] == 100


def test_line_through_a_crack_does_not_split_it():
    white = np.full((60, 80, 3), 200, np.uint8)
    white[20:40, 30:50] = 0
    white[:, 40] = 0
    defects, _ = detect({"white": white})
    assert sorted(d.kind for d in defects) == ["crack", "dead_column"]


def test_stuck_line_through_a_crack():
    white, black = np.full((60, 80, 3), 200, np.uint8), np.zeros((60, 80, 3), np.uint8)
    white[20:40, 30:50] = 0
    white[:, 40, 2] = black[:, 40, 2] = 200
    defects, _ = detect({"white": white, "black": black})
    assert sorted(d.kind for d in defects) == ["crack", "stuck_column"]


def test_largest_rectangle_matches_brute_force():
    rng = np.random.default_rng(0)
    for _ in range(30):
        bad = rng.random((7, 9)) < 0.2
        best = max((h * w for y in range(7) for x in range(9) for h in range(1, 8 - y)
                    for w in range(1, 10 - x) if not bad[y:y + h, x:x + w].any()), default=0)
        x, y, w, h = largest_rectangle(bad)
        assert w * h == best and not bad[y:y + h, x:x + w].any()


def test_accuracy_on_unseen_screens():
    recall, precision = summary(evaluate(4, seed=77)[0])
    assert recall > 0.95 and precision > 0.95


def test_command_line(tmp_path):
    main(["simulate", str(tmp_path / "p")])
    main(["analyse", str(tmp_path / "p"), "--out", str(tmp_path / "r")])
    assert (tmp_path / "r/map.png").exists() and (tmp_path / "r/report.json").exists()
    with pytest.raises(SystemExit):
        main(["analyse", str(tmp_path)])
