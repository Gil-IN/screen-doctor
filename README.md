# screen-doctor

Photograph a screen, get a map of its defects: dead and stuck pixels, broken
rows and columns, cracks, and the largest clean rectangle you can still work in.

[מדריך לימוד בעברית](docs/guide.he.md)

![Simulated photo and the resulting map](docs/images/simulated.png)

*Left: simulated photo. Right: result. Red is dead, orange a dead subpixel,
purple stuck on, blue a broken line, green the largest clean work area.*

It started with a real broken laptop screen. Here is that screen, mapped from
five hand-held photos:

![Damage map of a real cracked screen](docs/images/broken-laptop.jpg)

*Red: dead on bright content. Blue: cracks that leak backlight, visible on dark
content. Purple: broken rows and columns. Green: largest area without red.
Dark blue: largest area without either.*

## Try it

```
pip install -e .[dev]
screendoctor simulate photos          # photos of a fake broken screen
screendoctor analyse photos           # writes report/map.png, report/report.json
pytest
```

The real screen above:

```
screendoctor handheld examples/broken-laptop
```

## Test your own screen

1. `screendoctor patterns patterns`, then open `patterns/show.html` on that screen.
2. Fix the camera in place, in a dark room. Lock focus and exposure, and make
   sure white is not overexposed.
3. Photograph white, black, red, green and blue without moving the camera.
   Name the files `white.jpg`, `black.jpg` and so on.
4. `screendoctor analyse folder --grid 480x270`

Only white is required, but stuck pixels need black. Keep at least 3 camera
pixels per grid cell.

No tripod? Put rough screen corners for each photo in `corners.json` (see
`examples/broken-laptop`) and use `screendoctor handheld folder`. It aligns the
photos by their cracks.

## How it works

1. **Find the screen** in the white photo and fit a line to each edge.
2. **Straighten** the perspective with a homography.
3. **Average** each cell. This cancels the pixel grid.
4. **Flatten** the lighting by fitting a smooth surface that ignores outliers.
5. **Classify** by colour (off on white, on on black) and shape (dot, line, blob).
6. **Find the work area** with the largest-rectangle-in-a-histogram algorithm.

## Results

Measured on 20 simulated screens per row (340 defects), with
`screendoctor evaluate --scenes 20 --distance N`.

| Camera pixels per cell | Averaging: recall / precision | Fourier notch first: recall / precision |
|---|---|---|
| 4.3 | 100.0% / 98.6% | 99.1% / 89.4% |
| 2.7 | 100.0% / 98.6% | 96.5% / 50.5% |
| 1.7 | 83.5% / 71.7% | 53.8% / 12.3% |

**The Fourier filter made detection worse.** I expected it to help. But once the
photo is straightened, the grid's period is known exactly, and averaging over one
period cancels it. The notch filter has to guess where the peaks are, and it
removes part of each defect along with them.

It is still the right tool when the grid is unknown and a person will look at the
picture. That is `screendoctor clean photo.jpg out.png`:

![Close-up before and after the notch filter](docs/images/clean.png)

Below 2 samples per cell both methods fall apart, as the sampling theorem predicts.

### On the real screen

There is no ground truth, so the check is whether separate photos agree. Overlap
(IoU) of the damage found in each pair: white/red 0.82, red/green 0.63,
white/green 0.60. The blue photo is overexposed and gets no vote.

- Two broken rows show in all four usable photos, and three broken columns in at
  least two. They are thinner than a grid cell, and an earlier version missed the
  row. Combining samples along the whole line brings them out of the noise.
- Several cracks show only on black, where they leak backlight. A white test
  alone would call that part of the screen clean.

## Limits

- The accuracy figures come from a simulator, which is kinder than a real camera.
- The line threshold was tuned on the same real photos it is shown on. It needs
  testing on another screen.
- On the black photo, room reflections can look like glowing cracks. Shoot in the dark.
- Hand-held mode maps damage. It does not classify single pixels.
- The camera's colour filters are assumed not to mix red, green and blue. Phones
  do mix them: the red pattern was photographed as orange.
