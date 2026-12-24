import argparse
import json
from pathlib import Path
import cv2
from . import evaluate as ev
from .fourier import draw_spectra, remove_grid
from .handheld import analyse_handheld, draw
from .patterns import COLOURS, write_patterns
from .pipeline import analyse, draw_map, save_json
from .simulate import scene


def size(text):
    w, h = text.lower().split("x")
    return int(w), int(h)


def load_photos(folder, same_size=True):
    photos = {}
    for name in COLOURS:
        for ext in ("png", "jpg", "jpeg"):
            p = Path(folder) / f"{name}.{ext}"
            if p.exists():
                photos[name] = cv2.imread(str(p))
                break
    if "white" not in photos:
        raise SystemExit(f"{folder} needs at least white.jpg or white.png")
    if same_size and len({p.shape for p in photos.values()}) > 1:
        raise SystemExit("all photos must have the same size (do not move or rotate the camera)")
    return photos


def main(argv=None):
    ap = argparse.ArgumentParser(prog="screendoctor", description="Find and classify display defects from photos.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("patterns", help="write the test patterns and a full-screen viewer")
    p.add_argument("folder"); p.add_argument("--size", type=size, default=(1920, 1080))
    p = sub.add_parser("simulate", help="write photos of a fake broken screen")
    p.add_argument("folder"); p.add_argument("--seed", type=int, default=0)
    p = sub.add_parser("analyse", help="find defects in photos named white.jpg, black.jpg, ...")
    p.add_argument("folder")
    p.add_argument("--grid", type=size, default=(240, 135),
                   help="cells across x down; use at most a third of the photo width")
    p.add_argument("--corners", type=float, nargs=8, metavar="N",
                   help="screen corners x y: top-left, top-right, bottom-right, bottom-left")
    p.add_argument("--fourier", action="store_true",
                   help="notch-filter the photos first (for comparison; usually worse)")
    p.add_argument("--out", default="report")
    p = sub.add_parser("handheld", help="combine real photos taken without a tripod")
    p.add_argument("folder", help="needs corners.json with rough screen corners per photo")
    p.add_argument("--out", default="report")
    p = sub.add_parser("evaluate", help="measure accuracy on simulated screens")
    p.add_argument("--scenes", type=int, default=10)
    p.add_argument("--seed", type=int, default=20000)
    p.add_argument("--distance", type=float, default=4.3, metavar="PX",
                   help="camera pixels per screen cell; smaller means farther away")
    p.add_argument("--noise", type=float, default=3.0)
    p = sub.add_parser("clean", help="remove the pixel grid and moire from one photo")
    p.add_argument("photo"); p.add_argument("out")
    p.add_argument("--spectrum", metavar="PNG", help="also save the spectrum before and after")
    p = sub.add_parser("experiments", help="rerun the experiments and draw their graphs")
    p.add_argument("--out", default="docs/images")
    p.add_argument("--scenes", type=int, default=10)
    a = ap.parse_args(argv)

    if a.cmd == "patterns":
        write_patterns(a.folder, *a.size)
        print(f"open {a.folder}/show.html on the screen you want to test")
    elif a.cmd == "simulate":
        Path(a.folder).mkdir(parents=True, exist_ok=True)
        for name, photo in scene(a.seed)[0].items():
            cv2.imwrite(f"{a.folder}/{name}.png", photo)
        print(f"wrote 5 photos to {a.folder}")
    elif a.cmd == "analyse":
        corners = None if a.corners is None else list(zip(a.corners[::2], a.corners[1::2]))
        try:
            result, cells, damage = analyse(load_photos(a.folder), a.grid, corners, a.fourier)
        except ValueError as e:
            raise SystemExit(f"error: {e} (--corners)")
        Path(a.out).mkdir(parents=True, exist_ok=True)
        save_json(result, f"{a.out}/report.json")
        cv2.imwrite(f"{a.out}/map.png", draw_map(result, cells, damage))
        print("defects:", result["counts"] or "none")
        print(f"cracked: {result['cracked_percent']}%   "
              f"largest clean work area: {result['work_area_percent']}%")
        print(f"see {a.out}/map.png and {a.out}/report.json")
    elif a.cmd == "handheld":
        file = Path(a.folder) / "corners.json"
        if not file.exists():
            raise SystemExit(f"{file} is missing (see examples/broken-laptop)")
        corners = json.loads(file.read_text())
        photos = load_photos(a.folder, same_size=False)
        missing = set(photos) - set(corners)
        if missing:
            raise SystemExit(f"{file} has no corners for: {', '.join(sorted(missing))}")
        result, *layers = analyse_handheld(photos, corners)
        Path(a.out).mkdir(parents=True, exist_ok=True)
        save_json(result, f"{a.out}/report.json")
        cv2.imwrite(f"{a.out}/map.png", draw(result, *layers))
        for k in ("alignment", "agreement_iou", "overexposed_photos", "damaged_percent",
                  "damaged_or_glowing_percent"):
            print(f"{k}: {result[k]}")
        print("broken rows:", [r["position"] for r in result["rows"]],
              " broken columns:", [c["position"] for c in result["columns"]])
        print("largest clean area:", result["work_area_bright_content"])
        print(f"see {a.out}/map.png and {a.out}/report.json")
    elif a.cmd == "experiments":
        from .experiments import run_all              # needs matplotlib
        run_all(a.out, a.scenes)
    elif a.cmd == "clean":
        photo = cv2.imread(a.photo)
        if photo is None:
            raise SystemExit(f"cannot read {a.photo}")
        out, log_mag, gain = remove_grid(photo, return_spectra=True)
        cv2.imwrite(a.out, out)
        if a.spectrum:
            cv2.imwrite(a.spectrum, draw_spectra(log_mag, gain))
    else:
        for label, on in (("cell averaging", False), ("Fourier notch + averaging", True)):
            total, failed = ev.evaluate(a.scenes, on, a.seed, pixels_per_cell=a.distance,
                                        noise=a.noise)
            r, p = ev.summary(total)
            print(f"\n{label}: recall {r:.1%}, precision {p:.1%}, screens not found {failed}")
            for k, (h, m, f) in total.items():
                print(f"  {k:14s} found {h:3d}/{h + m:<3d}  false alarms {f}")


if __name__ == "__main__":
    main()
