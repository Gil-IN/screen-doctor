# screen-doctor

Photograph a screen, get a map of its defects: dead and stuck pixels, broken
rows and columns, cracks, and the largest clean rectangle you can still work in.

[מדריך לימוד בעברית](docs/guide.he.md)

![Simulated photo and the resulting map](docs/images/simulated.png)

*Left: simulated photo. Right: result. Red is dead, orange a dead subpixel,
purple stuck on, blue a broken line, green the largest clean work area.*

It started with a real broken laptop screen. Here is that screen, from one photo:

![Real cracked screen and its damage map](docs/images/real.png)

## Try it

```
pip install -e .[dev]
screendoctor simulate photos          # photos of a fake broken screen
screendoctor analyse photos           # writes report/map.png, report/report.json
pytest
```

The real photo above:

```
screendoctor analyse examples/real --grid 480x180 --corners 15 40 1980 70 1955 745 15 745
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

## Limits

- The accuracy figures come from a simulator, which is kinder than a real camera.
  The real photo has no ground truth, so it is a demonstration, not a measurement.
- In the real photo, the thin line across the screen is missed because it is much
  narrower than a cell, and speckled crack edges are reported as separate pixels.
- The camera's colour filters are assumed not to mix red, green and blue.
