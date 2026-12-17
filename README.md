# Portrait Plotter

Take a photo (or a live webcam shot) of a face and turn it into a pen-plotter drawing.

**Camera / photo → find the face → remove the background → vectorize in a style you choose →
optimized G-code for a GRBL pen plotter** (or a sand table). It runs as a small local web app on
your own computer; nothing is uploaded anywhere.

* Four drawing styles: **Edge sketch**, **Hatching**, **Contour map** and **Single-line TSP art**
  (one unbroken line, ideal when the pen can't lift).
* Live preview of exactly what will be plotted, including the connecting lines.
* Works with a plotter that has **no pen lift**: strokes are ordered to keep the connecting
  lines short.
* Exports plain G-code (`G0`/`G1`) for GRBL 1.1, which you send with
  [Universal G-Code Sender](https://winder.github.io/ugs_website/).

## Quick start (macOS or Linux)

You need **Python 3.9 – 3.13** ([python.org](https://www.python.org/downloads/)) and an internet
connection for the first run. Then:

```bash
git clone <this repository's URL>
cd <the folder it created>
./start.command
```

On a Mac you can also double-click `start.command` in Finder (if macOS blocks it, right-click →
Open).

The first run takes a few minutes: it creates a private Python environment (`.venv`), installs the
dependencies and downloads two model files (about 170 MB, checked against a checksum). Later runs
start in seconds. Your browser opens at <http://127.0.0.1:8765>.

The first time you use the webcam, your browser (or macOS) asks for camera permission.

> **Windows:** the app itself is plain Python and should run, but the one-step script is for
> macOS/Linux. Use `py -m venv .venv`, `.venv\Scripts\pip install -r requirements.txt`, then
> `.venv\Scripts\python -m portrait_plotter`.

### Optional: a Mac app icon

After the first run, `launcher/build.sh` builds **Portrait Plotter.app** in this folder. Double-click
it to start the server and open the page; quit it (Cmd-Q) to stop. It points at this folder, so
re-run `launcher/build.sh` if you move the project. Drag it into Applications if you like.

## Using it

1. **Photo** – use the browser camera (3-second countdown), a camera attached to the computer
   running the app, drop in a picture, or try the built-in sample portrait.
2. **Subject** – choose the face, frame shape and zoom. **Face only** drops the shoulders;
   **Remove background** controls the cut-out. The *Subject* tab shows what is kept.
3. **Tone** – local contrast, brightness, gamma, smoothing. **Reset tone to defaults** puts it back.
4. **Style** – pick a style; its sliders appear below. Edge sketch and Contour map can also draw a
   **jawline**.
5. **Path cleanup** – simplify lines, drop specks, re-order strokes, and (for plotters with no
   pen lift) skip specks that would need long connecting lines.
6. **Machine & paper** – work area (default 350 × 350 mm), margin, **scale %**, offsets, pen
   width, feed rate and pen-lift mode. Set the work area to match your plotter.
7. **Download G-code** (or **SVG**).

Settings are remembered between runs in `data/settings.json` (delete it to reset everything).

### Pen lift or not

* **None** (default): all strokes are chained into one continuous line, and the connecting
  segments **are drawn** (pink in the preview). Single-line TSP and Contour map suit this best.
* **Servo** (`M3 S…` on GRBL's spindle PWM) or **Z axis**: the pen lifts between strokes. The up and
  down commands are placeholders – edit them to match your mechanism and test with the pen removed.

## Plotting with Universal G-Code Sender

[Universal G-Code Sender](https://winder.github.io/ugs_website/) (UGS) is a free program that sends
G-code files to a GRBL controller over USB.
[Download it here](https://winder.github.io/ugs_website/download/) (pick your operating system; the
packages include Java), and see its own
[guide to connecting](https://github.com/winder/Universal-G-Code-Sender/wiki/Connecting-the-Controller)
if you get stuck.

### 1. Connect

1. Power the plotter, plug its USB cable into the computer and start UGS.
2. In the toolbar at the top set:
   * **Firmware:** `GRBL`
   * **Port:** the plotter's port (see below)
   * **Baud rate:** `115200`
3. Click the **connect** (plug) button. The console should print a Grbl 1.1 welcome line and the
   status should read **Idle**. If it says **Alarm**, clear it with the **Unlock** (`$X`) button
   after making sure nothing is in the way.

Port names: macOS `/dev/tty.usbserial-…` or `/dev/tty.usbmodem-…` · Linux `/dev/ttyUSB0` or
`/dev/ttyACM0` (you may need to add your user to the `dialout` group) · Windows `COM3`, `COM4`, …
If no port appears, the controller board probably needs a USB driver (boards with a CH340 chip
often do) – install it and re-plug.

### 2. Set the starting point (work zero)

The G-code assumes **X0 Y0 is the lower-left corner of your paper**.

1. Use UGS's jog controls to move the pen to the lower-left corner of the paper.
2. Click **Reset zero** for X and Y (the work position then reads 0, 0).

Do this every time you change the paper or restart the plotter.

### 3. Load and check the file

1. In Portrait Plotter click **Download G-code**.
2. In UGS use **File → Open** (or drag the file in). The visualizer shows the toolpath from your
   zero point. Make sure it sits inside your plotter's travel.
3. Before the first real plot, **run it with no pen** (or the pen raised) and watch the machine
   stay on the paper.

### 4. Plot

Put the pen on the paper, click **Send** (▶) and watch. **Pause** and **Stop** are in the same
toolbar. If something looks wrong, stop and reduce **Scale %** or the work size in Portrait Plotter.

### Good to know

* With **no pen lift**, the pen is down the whole time, including the move to the starting point.
  Untick **Return to X0 Y0 at the end** (in *Machine & paper*) so there is no line back to the corner.
* Start gently: a lower **Draw feed** (try 1000 mm/min) gives cleaner lines if the pen holder
  flexes. GRBL's own speed limits (`$110`, `$111`) still apply.
* Type `$$` in the UGS console to see GRBL's settings. `$130` and `$131` are the maximum X and Y
  travel; make sure they are at least as big as the work area you set here. Portrait Plotter warns
  you if the drawing extends outside the work area, but it does not clip it.

## Troubleshooting

| Problem | What to try |
|---|---|
| The model download fails | Check your connection and run `./start.command` again; the app still works without the models, with weaker face detection and background removal. |
| Face not found / wrong face chosen | Raise the camera to eye level and face it. The green box should cover your whole face. |
| Background shows up in the drawing | Download of the segmentation model may have failed (see above); check the *Subject* tab. |
| Camera does not start | Allow camera access for your browser (macOS: System Settings → Privacy & Security → Camera). |
| Port 8765 is in use | `./start.command --port 9000` |
| Start over | Delete `data/settings.json` (settings) and/or `.venv` (the Python environment) and run again. |

## How it works

| module | role |
|---|---|
| `subject.py` | face detection (YuNet; Haar fallback), crop, background removal (U²-Net human segmentation; GrabCut fallback), jawline |
| `prep.py` | tone: CLAHE, contrast, gamma, blur |
| `styles/` | vectorizers; add one by subclassing `Style` and calling `register()` |
| `optimize.py` | simplify, drop specks, order strokes, join touching ends |
| `gcode.py` | pixel → mm layout, bounds checks, GRBL G-code |
| `preview.py` | SVG of exactly what will be plotted |
| `capture.py` | server-side camera access (add new input sources here) |
| `pipeline.py` | cached stages – a slider tweak only redoes the affected stages |
| `models.py` | finds and downloads the model files |
| `server.py`, `static/index.html` | FastAPI backend + the web page |

Development: `pip install -r requirements-dev.txt` and `python -m pytest`.
Run on another computer (e.g. a Raspberry Pi) with `--host 0.0.0.0`; browsers only allow their own
camera on `localhost`, so from another machine upload a photo or use the camera on the computer
running the app.

## Not done yet

* Sending G-code to the plotter from this app (use UGS for now).
* Colour / multi-pen layers.
* A plot-animation preview.

## License

[MIT](LICENSE). The models are downloaded from their own projects and keep their licenses:
[YuNet](https://github.com/opencv/opencv_zoo) (MIT) and
[U²-Net](https://github.com/xuebinqin/U-2-Net) (Apache-2.0). Universal G-Code Sender is a separate
program (GPL-3.0) and is not included.
