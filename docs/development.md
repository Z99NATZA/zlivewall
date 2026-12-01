# Development

## Setup

```bash
# ---------- bash ---------- #

# Python dependencies and local output directory
python3 -m venv --system-site-packages .venv
.venv/bin/python -m pip install -r requirements.txt
mkdir -p output

# Inspect one pose before rendering the full loop
.venv/bin/python animate.py --character bianca frame 2.1 output/preview.png

# Render the full loop or a smaller preview
.venv/bin/python animate.py --character bianca encode output/bianca-live-v4.mp4
.venv/bin/python animate.py --character bianca encode output/preview.mp4 --preview
```

```text
Environment
==========
Run commands from the repository root. The project was tested on Ubuntu with
Python 3.14 and FFmpeg. The virtual environment can use Pycairo from the system.
If pip compiles Pycairo, install the Cairo development headers and pkg-config.

Output
----------
The encoder produces looping H.264 MP4 videos for compatible wallpaper apps
and media players. Bianca v4 renders at 1920×1080, 60 FPS, and 12.8 seconds.
Preview mode renders at 960×540 and 24 FPS. Bianca is the default character.
The frame command takes a time in seconds. Use a fresh MP4 destination for each
encode because FFmpeg runs with -n. Git ignores local renders and previews.
The Live Wallpaper link in the README opens output/, which lists the full MP4.
```

[Python dependencies](../requirements.txt)

## Project files

| File | Responsibility |
|---|---|
| [`animate.py`](../animate.py) | Character registry and the `build`, `frame`, and `encode` commands |
| [`engine/layers.py`](../engine/layers.py) | Image I/O, cutout transforms, and alpha compositing |
| [`engine/mattes.py`](../engine/mattes.py) | SVG rasterization and reconstruction of hidden image areas |
| [`engine/render.py`](../engine/render.py) | FFmpeg input and MP4 encoding |
| [`characters/bianca/settings.py`](../characters/bianca/settings.py) | Source dimensions, FPS, loop duration, and layer order |
| [`characters/bianca/rig.svg`](../characters/bianca/rig.svg) | Cutout and background repair paths |
| [`characters/bianca/build.py`](../characters/bianca/build.py) | Cutout generation and texture reconstruction for Bianca |
| [`characters/bianca/motion.py`](../characters/bianca/motion.py) | Pivots, breathing, hair, blinks, and contact occlusion |

```text
Coordinates
==========
source_size is (width, height). frame(time) takes seconds and returns a BGR
uint8 array with shape (height, width, 3). Bianca's source is 1672×941 pixels.
SVG paths, Cutout.rigid() pivots, and Cutout.region() bounds use source-image
coordinates, with x increasing to the right and y increasing downward.

Layers
----------
layers/positions.json maps cutout names to top-left [x, y] offsets on the
padded canvas. Bianca uses 36 pixels on each side. load_cutouts() converts
straight-alpha BGRA PNGs to premultiplied alpha.
Animation.posed_cutouts() yields layers from back to front. compose() draws
them over background.png and crops off the padding. At the crown-to-arm
contact, occlude_crown() uses the posed arm alpha to attenuate the crown's
premultiplied colors and alpha.

SVG
----------
The rasterizer supports absolute M, L, C, Q, and Z commands and
fill-rule="evenodd". Bianca's scene-* paths identify residual pixels to
remove from the background during the build.
```

## Edit Bianca

```bash
# ---------- bash ---------- #

# Rebuild cutouts after editing rig.svg or build.py
.venv/bin/python animate.py --character bianca build

# Rebuild the eye motion data from a Bianca v3 render
.venv/bin/python -m characters.bianca.build_blink_reference /path/to/bianca-live-v3.mp4
```

```text
Cutout edges
==========
For a clipped edge, exposed background, or color from another layer, compare
rig.svg and build.py with the source illustration and the affected frame.
The build command overwrites generated PNGs and positions.json. For direct PNG
edits, run frame or encode with the edited cutouts already in layers/.

Contact and occlusion
----------
Inspect motion.py when an edge breaks during overlap. Check the reported frame
and the pose that exposes the most hidden area. Bianca's crown and raised arm,
and her hair behind the lower-left bird wing, are examples in the current rig.

Blinks
----------
BlinkTrack applies blink-v3.npz around the eyes before positioning the head.
Rebuild the data when the blink reference changes. The root-level
build_blink_reference.py launches the same builder.
```

[Source image](../characters/bianca/assets/bianca_03.png) · [Prepared cutouts](../characters/bianca/layers/)

## Add a character

```text
Character package
==========
Create characters/<name>/ with the source image, cutouts, source dimensions,
and pivots. Define the layer order from the illustration, including elements
behind the character and any foreground pieces. Keep image-specific repairs
and motion in the character package. Use engine.layers and engine.mattes for
shared compositing and mask operations.

Entry points
----------
Export build_layers() and Animation from the package. Animation provides
source_size, duration, fps, and frame(time). Register the package in CHARACTERS
in animate.py. Select it with --character <name> and check build and frame
before encoding the loop.
```

## Checks

```bash
# ---------- bash ---------- #

# Verify the full Bianca render metadata and decode every frame
ffprobe -v error -select_streams v:0 \
  -show_entries stream=width,height,r_frame_rate,nb_frames:format=duration \
  -of json output/bianca-live-v4.mp4
ffmpeg -v error -xerror -i output/bianca-live-v4.mp4 -f null -
```

| Change | Check |
|---|---|
| Pose or texture | Compare the updated pose with the source image and the pre-edit render at the same timestamp. For Bianca, sample `0`, `2.133`, `6.4`, `8.6`, and `10.667` seconds. |
| Seam | Inspect the poses that expose the most area beneath the moving pieces. Check that details move with the correct layer and that the filled texture meets its surroundings. |
| Loop | Compare renderer frames at `0` and `duration`, then watch the MP4 wrap from its last frame to its first. |
| Refactor | Render with the same dependencies and FFmpeg version, then use `cmp` against the pre-edit MP4. |
| Full Bianca v4 output | Check 1920×1080, 60 FPS, 768 frames, and 12.8 seconds. |

[Docs format guide](docs-format-guide.md)
