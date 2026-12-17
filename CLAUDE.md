# Portrait Plotter - project notes for Claude

Python app: camera/photo -> face + background removal -> vector style -> GRBL G-code for a
homemade pen plotter. Local web GUI (FastAPI + one static HTML page). See README.md for layout and
run steps; `python -m pytest` runs the tests (22 pass). `./start.command` sets up the venv,
dependencies and models and starts the app (this is what end users run).

## The owner's hardware and goals
- Controller: GRBL 1.1 (build `1.1.20211229011`, `1:OPT:PHS MSG`, machine "7ZX"). G-code is sent with
  Universal G-Code Sender; streaming from this app is a *later* feature.
- **No pen lift yet** (they plan to build one: servo on spindle PWM `M3 S..` or a Z axis).
  So the default is `pen_control="none"`: strokes are chained into one continuous line and the
  connecting segments ARE drawn. Keep that mode first-class.
- Also considering a **sand table** (stick/ball instead of a pen, same G-code, hardware handled by
  the owner). Continuous-line styles (TSP, contours, zigzag hatching) matter for this.
- Work area default 350 x 350 mm (the owner's choice);
  so the GUI has work size, margin, scale % and offsets.
- Single colour now; colour/multi-pen later. A plan is an ordered list of strokes - layers with a
  pen id are the intended extension.
- Testing starts on a Mac laptop (built-in webcam, selectable source), later a Raspberry Pi: keep
  dependencies light (onnxruntime, not torch) and ARM-friendly.
- The user wants the vectorization style chosen in the GUI.

## Architecture rules
- Stages are cached in `pipeline.py` (subject -> tone -> style -> optimize). Cache keys chain, so a
  slider only re-runs later stages. Keep new settings inside the right stage's key.
- Styles live in `styles/`; subclass `Style`, declare `Param`s, call `register()`. The GUI builds its
  controls from the specs - no front-end change needed for a new style.
- Image coordinates are pixels, y down. `gcode.Layout` maps to machine mm (origin lower-left, y up).
  Style params are in mm, using `mm_per_px` from the layout, so changing scale re-renders styles.
- `opencv-python-headless` must stay `<5` (5.x removed `CascadeClassifier`).
- Models are in `models/`; the app downloads missing ones at start-up (`models.ensure_all`, pinned
  SHA-256, certifi for TLS). `models/*.onnx` is gitignored. Face detection is YuNet, with Haar fallback.
- `data/settings.json` stores the last-used GUI settings; it is gitignored. Delete it to reset.

## Known issues / next steps
1. Browser webcam capture works on the owner's Mac. Server-side `capture.py` (camera on the plotter
   computer) is still untested on real hardware.
2. (Mostly done) TSP style now stretches tone contrast and adds points along facial features
   (`feature_points` in `tsp_art.py`) so the single line traces eyes, brows and mouth. Could still
   tune on real webcam shots.
3. (Partly done) No-lift connectors: `optimize.improve_order` (2-opt + or-opt over stroke order and
   direction) and `prune_detours` (skip specks that cost > N x their length in connectors) cut
   Edge sketch connectors by ~20%. What remains is real distance between separate features; only
   a pen lift removes it. Untried: route connectors along already-drawn lines.
4. Serial streaming to GRBL (send line, wait for `ok`, handle `?` status and alarms), as a separate
   module from `gcode.py`. Needs `pyserial` (already in requirements).
5. Preview "simulate plot" animation; more styles (flow-field lines, stipple dots for lift machines).
6. Servo/Z defaults in `config.PEN_PRESETS` (`M3 S300` up / `M3 S600` down) are placeholders -
   confirm with the owner's mechanism before they run anything.
7. Safety: G-code assumes work zero at the lower-left of the paper. Bounds are warned about in the
   GUI but not clipped; do not change that silently.

## Test material
`skimage.data.astronaut()` (a public-domain NASA portrait) is the built-in sample ("Sample portrait"
in the GUI) and what the tests use.
