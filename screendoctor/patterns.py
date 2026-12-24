"""Test patterns: what the screen shows while we photograph it."""
from pathlib import Path
import cv2
import numpy as np

# OpenCV stores colours as B, G, R.
COLOURS = {
    "white": (255, 255, 255),
    "black": (0, 0, 0),
    "red": (0, 0, 255),
    "green": (0, 255, 0),
    "blue": (255, 0, 0),
}

VIEWER = """<!doctype html><meta charset="utf-8"><title>screen-doctor patterns</title>
<style>html,body{margin:0;height:100%;cursor:none}
#t{position:fixed;inset:0;display:grid;place-content:center;font:20px system-ui;background:#fff;color:#222;text-align:center;cursor:default}</style>
<div id="t"><p>Click to go full screen.<br>Space or click: next colour. Esc: leave.<br>
Order: white, black, red, green, blue</p></div>
<script>
const c=["#fff","#000","#f00","#0f0","#00f"];let i=-1;
function next(){if(i<0){document.documentElement.requestFullscreen?.();document.getElementById("t").remove()}
i=(i+1)%c.length;document.body.style.background=c[i]}
addEventListener("click",next);addEventListener("keydown",e=>{if(e.code==="Space"){e.preventDefault();next()}});
</script>"""


def solid(name, width, height):
    return np.full((height, width, 3), COLOURS[name], np.uint8)


def write_patterns(folder, width, height):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    for name in COLOURS:
        cv2.imwrite(str(folder / f"{name}.png"), solid(name, width, height))
    (folder / "show.html").write_text(VIEWER, encoding="utf-8")
