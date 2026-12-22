# Custom hand models and contoured bands: design

Date: 2026-12-22
Status: approved by the owner, 2026-12-22
Builds on: `2026-12-18-holder-generator-design.md` (the holder generator)
and `2026-12-19-strap-openings-design.md` (strap openings).
Scope: level 2 (the holder generator) only. Level 1's eating-movement
simulation, solver, search and video tracking are untouched.

## 1. Intent

Level 2 currently builds every holder around level 1's capsule hand: a flat
rounded palm slab and rigid cylinder-and-sphere fingers scaled from stature.
Real hands have curved palms, prominent thumb bases, varying palm thickness,
swelling, and fingers that may be curled or contracted. Uniformly scaling a
pre-made palm clip STL onto that rough shape can produce a band that is too
tight, too loose, or presses unevenly on the palm, and checks that miss
collisions with the person's real fingers or thumb.

This design lets a user upload a 3D mesh of their own hand — from a phone
3D scan or an AI mesh generator such as Meshy — align and calibrate it once
to easybite's palm frame, and generate a **custom contoured C-band** shaped
directly to that hand, with the existing pocket, screw, bridge, strap
openings, checks and replay attached. The existing pre-made clip workflow
stays available, and can also be fitted and checked against an uploaded
hand.

### Who uses it

The same people as level 2: makers, carers, occupational therapists and the
project's owner, using a phone scanner or photo-to-3D tool (such as Meshy)
and a desktop 3D printer, without needing a CAD program.

### What success means

A user uploads a phone scan or Meshy hand mesh, aligns and calibrates it in
the interface in under a minute, sees a contoured C-band wrapping their hand
in the 3D view, generates a holder at a scored pose, prints it, and the band
slides onto their real hand smoothly without pinching or rocking while
holding the utensil at the scored pose.

## 2. Goals, non-goals, anti-goals

### Goals

- Accept uploaded hand meshes in `.stl`, `.obj` and `.glb` formats (the
  common outputs of phone scanners and Meshy).
- Clean and close imperfect meshes (open wrists, floating debris, surface
  noise, high triangle counts) into a smooth, watertight solid without
  imprinting raw scan bumps onto the skin-facing surface.
- Provide an automatic geometric initial alignment on upload (with 1-click
  "Flip palm / back" and "Reverse wrist / fingers" buttons) plus a 2-click
  palm-picker fallback and scale/thickness calibration in the interface,
  saving a reusable `.stl` + `.toml` pair so a hand is aligned once and
  works identically from the interface and the command line.
- Support both calibrated scans (real-world units) and unitless AI-generated
  meshes (scaled from a ruler-measured palm breadth, with optional
  palm-thickness calibration along the palm-normal axis).
- Generate a **custom contoured open C-band** from the uploaded hand's
  smoothed geometry at `band_toward_fingers_mm`, with a slide-on inner
  envelope so a rigid PLA/PETG band slides onto the hand without locking on
  palm concavities, and split into `plate`, `closed_end` and `arm` so
  existing strap openings, bridge attachment, checks, replay and output work
  unchanged.
- Build the holder's `keep_out` solid and hand-collision checks from the
  uploaded hand (plus level 1's forearm behind the wrist when the scan ends
  at the wrist).
- Keep the existing clip-STL workflow intact: users can use default hand +
  clip STL (unchanged byte for byte), uploaded hand + contoured band, or
  uploaded hand + clip STL.
- Keep level 1's solver, search and video tracking completely untouched.

### Non-goals

- Using the uploaded hand inside level 1's eating simulation, search, or
  video retargeting.
- Flexible filament bands (TPU), hinged/two-piece cuffs, or gauntlets
  extending up the forearm.
- ML-based landmark detection (deep-learning keypoint inference on rendered
  views). Pure-geometry auto-alignment plus a 2-click palm fallback needs no
  model weights, stays CPU-only, and works on atypical or contracted hands
  where ML detectors fail.
- Non-rigid skin deformation or contact-pressure simulation (the holding
  check remains later work).
- Scanning or photo-to-3D reconstruction inside easybite itself.

### Anti-goals

These would make the feature a failure even if it exports STL files:

- Silently trusting an arbitrary unitless scale (e.g. a Meshy export in
  metres or arbitrary units) and building a band the wrong size.
- Imprinting raw scan noise, spikes or undercuts onto the inside of the
  band so a rigid print cannot slide onto the hand or rubs the skin.
- Moving the utensil away from the scored pose to fit the uploaded hand.
- Silently mirroring a right-hand mesh onto a left-arm run (or vice versa)
  without telling the user.
- Changing any result, check or output byte when no custom hand is used.

## 3. Constraints

- **No new heavy dependencies.** `trimesh`, `manifold3d` (including
  `Manifold.level_set` and `CrossSection`), `scipy` and `numpy` are already
  installed and handle `.stl`/`.obj`/`.glb` loading, voxel/EDT signed
  distance fields, level-set watertight meshing, cross-section offsetting
  and Boolean operations.
- **Same palm frame.** Every pose from level 1 and video mode is defined in
  the palm frame (`docs/palm-frame.md`: origin at palm centre on the skin,
  `+x` toward fingers, `+y` out of palm, `+z` toward thumb, in mm). The
  uploaded hand is registered into this exact frame so scored poses keep
  their meaning.
- **Deterministic.** The same hand mesh, description, pose and settings
  produce the same band, holder and report every time.
- **Local storage.** User-uploaded hands are health/body data and stay in
  `~/.config/easybite/hands/` (under `EASYBITE_CONFIG_DIR`), never sent over
  the network; reports record only the file's base name, never folder paths.
- **Linux, CPU-only, `uv`, Apache-2.0**, as in the rest of easybite.

## 4. Approaches considered

### How the hand is aligned to the palm frame

| Option | Tradeoff | Decision |
|---|---|---|
| A. Hand-written `.toml` only (like clips) | Phone scans and Meshy exports have random rotation, origin and scale; finding 3D vectors in Blender/MeshLab is slow and error-prone | Not enough on its own |
| B. GUI-only alignment stored inside UI state | Breaks CLI reproducibility (`easybite holder --hand`) and forces re-aligning across sessions | Rejected |
| C. **Pure-geometry auto-align (with 1-click flip) + 2-click fallback in the GUI, saving a sidecar `.toml`** | Aligns most open phone scans and Meshy hands automatically with visual palm-axes preview, falls back to 2 simple clicks on curled/atypical hands, needs no ML weights, and loads deterministically from CLI | **Chosen** *(recommended; agreed by owner)* |

### Handling thickness error in AI-generated meshes (Meshy)

From a photo of the palm, depth along the palm normal (`y`) is the axis an
AI generator has to guess. In a rigid open C-band, **palm thickness** is a
hard go/no-go constraint (too small won't slide on or pinches; too large
rocks and loses pose accuracy), whereas **palm surface contour** is a
comfort and anti-twist refinement where soft tissue tolerates 1–2 mm.

- **Calibrated phone scans:** uniform scale from file units (`mm`/`cm`/`m`).
- **Meshy / unscaled meshes:** scale uniformly from ruler-measured **palm
  breadth** at the band position, display the resulting **palm thickness**,
  and offer an **optional palm thickness override** that scales only along
  `y` (about `y = 0`, keeping the palm skin on `y = 0`). This fixes depth
  hallucination while preserving the palm's surface curvature. A correction
  larger than `warn_thickness_scale` (25%) triggers a warning; extreme
  ratios outside 0.5–2.0 are refused.

### How the contoured band is shaped

- **A. Direct Boolean shell of the raw scan.** Fast to describe, but
  imprints scan noise and local palm hollows (undercuts) that prevent a
  rigid C-band from sliding on sideways. Rejected.
- **B. Smooth SDF + slide-on swept inner envelope.** Smooth the hand solid,
  isolate the palm cross-section across the band's width, offset outward by
  `band_clearance_mm`, sweep the inner cavity toward the open side along
  `z` so no undercut blocks sliding the hand in/out, thicken outward by
  `band_thickness_mm`, round the `x` edges, cut open the free side, and
  split into `plate`, `closed_end` and `arm`. **Chosen.**

## 5. How it works

### 5.1 Flow

```
hand mesh (.stl/.obj/.glb)
  │
  ▼  (once, in GUI dialog — or hand-written .toml)
auto-align (+ flip / 2-click fallback) + handedness + units / palm breadth [+ optional thickness]
  │
  ▼  saved to ~/.config/easybite/hands/<name>.stl + <name>.toml
Hand loader: clean, cap wrist, register to palm frame, scale, smooth SDF
  │
  ├──► keep_out solid (+ level 1 forearm behind wrist if scan stops at wrist)
  ├──► hand solid (for utensil-hand check & bridge-in-hand check)
  │
  ├──► [clip = "contoured"] Contoured C-band generator ──► PlacedBand (plate, closed_end, arm)
  └──► [clip = STL path / "example"] Existing place_band on uploaded hand ──► PlacedBand
                                                                │
                                                                ▼
              Existing assemble.py (pocket, screw, bridge, strap openings, checks)
                                                                │
                                                                ▼
              Existing replay.py (convex stand-ins on level 1 / video movement)
                                                                │
                                                                ▼
                    holder.stl   screw.stl   pocket-test.stl   holder.json   README.txt
```

### 5.2 Parts

| Part | Does |
|---|---|
| `holder/hand_mesh.py` | Loads a hand mesh (`.stl`/`.obj`/`.glb`) and its `.toml`, runs pure-geometry auto-alignment and 2-point alignment helpers, cleans & closes open wrists, registers to the palm frame, applies scale & optional thickness calibration, builds the smoothed hand solid and grown `keep_out` solid (with forearm fallback) |
| `holder/contoured.py` | Generates a contoured open C-band (`PlacedBand` with `plate`, `closed_end`, `arm` and `BandFit`) from a loaded custom hand |
| `holder/band.py` | Accepts either the model hand (`SimModel`) or a loaded `CustomHand` for `place_band`, `keep_out`, `model_hand` and `BandFit` |
| `holder/assemble.py` | Adds `hand` to `HolderRequest` and supports `clip = "contoured"`; runs utensil-vs-hand and bridge-in-hand checks against the custom hand when given |
| `holder/output.py` | Records custom-hand metadata and warnings in `holder.json` and `README.txt`; leaves default-hand reports unchanged |
| `cli.py` | Adds `--hand PATH` and `--clip contoured` to `easybite holder` |
| `gui/` | Adds hand selector + "Add a hand" auto-align / 2-click calibration dialog, contoured band option, and renders the uploaded hand + contoured band in `SceneView` |

Each part is usable and testable without the ones after it.

### 5.3 Alignment and the hand description file (`.toml`)

Beside `<name>.stl` sits `<name>.toml`. It stores the resolved palm frame
in the file's coordinates (matching `clip.py`'s style) and carries no
`source`, because it is the user's own statement about their hand mesh:

```toml
hand = "right"                         # "right" or "left"
units = "unknown"                      # "mm", "cm", "m", "inch", or "unknown" (e.g. Meshy)

# Palm frame in the file's coordinates (in `units`, or raw mesh units if "unknown"):
palm_point = [0.02, -0.01, 0.00]       # centre of the palm skin -> palm frame origin (0, 0, 0)
out_of_palm = [0.00, 1.00, 0.00]       # outward normal of the palm skin -> +y
toward_fingers = [1.00, 0.00, 0.00]    # direction toward the fingers -> +x (projected perpendicular to +y)

# Scaling (optional when units is known; palm_breadth_mm is required when units = "unknown"):
palm_breadth_mm = 82.0                 # ruler breadth across the palm at the band position (uniform scale)
palm_thickness_mm = 27.0               # optional ruler thickness at the band position (scales y only)
```

**Frame construction from `.toml`:**

1. `y_hat = normalize(out_of_palm)` (out of palm).
2. Reject if `toward_fingers` is within 45° of `±y_hat`; otherwise
   `x_hat = normalize(toward_fingers - (toward_fingers · y_hat) * y_hat)`
   (toward fingers, perpendicular to `y_hat`).
3. `z_hat = x_hat × y_hat` for `hand = "right"`, or `y_hat × x_hat` for
   `hand = "left"` (toward thumb).
4. **Outward-normal sanity check:** compare `y_hat` to the mesh's outward
   surface normal averaged over faces near `palm_point`. If `y_hat · n_palm
   < 0.3`, refuse with a plain message asking the user to check `out_of_palm`
   or flip the palm side.
5. **Mapping to easybite's internal right-arm palm frame:** express every
   vertex `p` in `(x_hat, y_hat, z_hat)` centred at `palm_point`. For
   `hand = "left"`, this frame has determinant `-1` (it mirrors the left
   hand cleanly into easybite's right-arm working frame); triangle winding
   is flipped so face normals remain outward. At the end of `assemble.py`,
   the finished left-arm holder is mirrored back in `z` before cutting the
   right-handed thread, so it matches the person's real left hand.

**How the GUI produces the palm frame (zero-click auto-align + 2-click fallback):**

1. **Automatic initial guess (runs immediately on upload, pure geometry):**
   - Run PCA on the cleaned hand mesh: the longest axis estimates `±x`
     (wrist–fingers), the second estimates `±z` (across the palm), and the
     shortest estimates `±y` (palm thickness).
   - **Fingers vs. wrist (`+x`):** slice perpendicular to the longest axis
     near both ends; the end with multiple separated cross-section islands
     (fingers) sets `+x`, and the single-island end sets `-x` (wrist).
   - **Palm centre (`palm_point`):** locate the single-island palm region
     just proximal to where the fingers split, and place `palm_point` on
     its skin surface at the centre along `z`.
   - **Palm vs. back (`+y`):** if the fingers curve out of the palm plane,
     the direction they curl toward estimates `+y` (otherwise pick one
     side and let the user verify visually).
   - Provide two 1-click correction buttons right beside the 3D preview:
     - **Flip palm / back:** reverses `out_of_palm` and moves `palm_point`
       to the opposite skin surface along that ray.
     - **Reverse wrist / fingers:** reverses `toward_fingers` by 180°.
2. **2-click palm fallback (for clenched/contracted hands or long forearms
   where PCA tilts):**
   - **Click 1 — palm centre:** sets `palm_point`, and automatically
     computes `out_of_palm` (`+y`) as the area-weighted outward normal of
     mesh triangles within a small local patch around the clicked point
     (faces within 60° of the clicked face normal).
   - **Click 2 — toward middle finger:** anywhere toward the fingers (base
     of middle finger or fingertip; need not lie strictly on the palm
     plane); projected perpendicular to `out_of_palm` to give
     `toward_fingers` (`+x`).
   - Because `z_hat` follows automatically from `hand` (`right`/`left`), no
     third click is needed and clicking slightly off-plane never tilts
     `out_of_palm`.

**Handedness check:** If `hand` does not match the run's `cfg.person.arm`
(e.g. a left-hand mesh used on a right-arm run), refuse with a `ConfigError`
naming both sides rather than silently mirroring.

### 5.4 Loading, cleaning, scaling and smoothing

1. **Read & flatten:** Load `.stl`, `.obj`, or `.glb` with
   `trimesh.load(path, force="mesh")`. Refuse empty meshes or files over
   `MAX_UPLOAD_BYTES` (20 MB) in the GUI.
2. **Drop floating scan debris:** Split into connected face components; keep
   the largest component by surface area. If dropped components account for
   more than 5% of total area, record a warning.
3. **Register & close open wrist:**
   - Transform into the palm frame first (so `-x` is always toward the
     wrist).
   - If the mesh is not already watertight, inspect open boundary loops.
     Small holes are filled via `solid._fill_cracks`. A large open boundary
     at the wrist end (`x < -palm_half` — typical of phone scans that stop
     at the wrist/forearm) is closed cleanly by trimming perpendicular to
     `x` just past the ragged boundary's furthest-inward point and capping
     the planar cut (recording a notice/warning if the cut intrudes into the
     palm region).
   - If the mesh still cannot be closed cleanly (e.g. a single open sheet of
     only the palm side with no back of the hand), refuse with a clear
     `ConfigError`: *"the hand mesh is open and cannot be closed into a solid
     hand; capture both the palm and the back of the hand."*
4. **Scale & optional thickness calibration:**
   - If `units != "unknown"` and `palm_breadth_mm` is omitted: convert using
     `UNITS_TO_M[units] * 1000`.
   - If `palm_breadth_mm` is given (required when `units == "unknown"`):
     measure the palm component's breadth (extent in `z`) at the reference
     band plane (`x = band_toward_fingers_mm` scaled proportionally, or
     iterated to fixed point since `toward_fingers_mm` is in mm — concretely,
     at the widest palm cross-section in the distal palm, or fixed-point
     converged at `x = band_toward_fingers_mm` in 2–3 iterations), and scale
     uniformly so breadth equals `palm_breadth_mm`.
   - Sanity-check size: after uniform scaling, palm breadth must lie in
     `40` to `140 mm` and palm thickness in `10` to `60 mm`; otherwise
     refuse naming the measured size and asking to check `units` or
     `palm_breadth_mm`.
   - If `palm_thickness_mm` is given: measure the palm component's thickness
     (extent in `y`) at the band plane, compute `y_ratio = palm_thickness_mm
     / measured_thickness`. Refuse if `y_ratio` is outside `[0.5, 2.0]`;
     warn if `|y_ratio - 1.0| > warn_thickness_scale` (default `0.25`, i.e.
     25%); otherwise scale all `y` coordinates about `y = 0` by `y_ratio`.
5. **Smoothed solid & `keep_out` via SDF / level set:**
   - Evaluate the signed distance field of the registered, scaled hand solid
     on a regular 3D grid (e.g. `1.0–1.25 mm` spacing), apply Gaussian
     smoothing with `sigma = band_hand_smooth_mm` (default `1.0 mm`,
     clamped to preserve volume/thickness closely) to remove scan bumps and
     decimate 200k-triangle scans into a clean mesh.
   - Extract watertight solids with `manifold3d.Manifold.level_set`:
     - `hand_solid` (isosurface at `0`),
     - `keep_out` (isosurface at `+skin_clearance_mm`, unioned with level
       1's forearm capsules grown by `skin_clearance_mm` behind the scan's
       wrist end if the scan stops before `wrist_x - 30 mm`),
     - `near_hand` (isosurface at `+skin_clearance_mm + NEAR_HAND_MM`, computed
       lazily when `pocket_wall` finds a thin wall, as today).

### 5.5 The contoured C-band (`clip = "contoured"`)

Built in the right-arm palm frame (mm), centred along `x` at
`toward_fingers_mm` with width `band_width_mm` (default `25.0 mm`, matching
the example band so 18 mm strap openings fit with 3.5 mm of wall each side):

1. **Isolate the palm body in the band zone:**
   - Slice the smoothed `hand_solid` across `[x_lo, x_hi]` =
     `[toward_fingers_mm - band_width_mm / 2, toward_fingers_mm +
     band_width_mm / 2]` at regular stations (every 1–2 mm).
   - At each station, pick the connected 2D cross-section component
     representing the palm body (the component containing `(y_mid, z = 0)`,
     or nearest to `z = 0` with area above a minimum threshold). Any separate
     island (such as an abducted thumb beside the palm) is excluded from the
     band's inner envelope — but stays in `hand_solid` and `keep_out`, so
     the checks still detect if the band or bridge hits the thumb!
   - If any station across the band zone has no continuous palm cross-section
     (e.g. `toward_fingers_mm` was placed out on the fingers or off the
     wrist), refuse with a clear reason asking to adjust the band position.
2. **Slide-on inner cavity:**
   - Let `side = +1` when `closed_end == "thumb"` (closed end at `+z`, open
     end at `-z`), and `side = -1` when `closed_end == "little_finger"`.
   - Grow the palm cross-sections outward by `band_clearance_mm` (default
     `0.5 mm`, estimate) so a rigid print slides on smoothly.
   - Sweep each station's grown palm profile toward the open side
     (`-side * z`) out past the palm's open edge: at any `z`, the cavity is
     at least as open in `y` as every palm slice closer to the closed end
     (`side * z_h >= side * z`). This mirrors `pocket.py`'s slide-out sweep:
     the closed-end side hugs the hand closely while no mid-palm hollow can
     trap the rigid band as it slides on or off sideways.
   - Sweep across `[x_lo, x_hi]` cleanly (lofting or unioning station slabs)
     to form the 3D `inner_cavity`.
3. **Outer shell and open C-shape:**
   - Grow `inner_cavity` outward by `band_thickness_mm` (default `3.5 mm`,
     estimate, matching the example band's plate thickness) to get the outer
     band envelope, trimmed cleanly to `[x_lo, x_hi]` with edge rounding of
     `band_edge_round_mm` (default `1.0 mm`, estimate) along the `x = x_lo`
     and `x = x_hi` edges so printed rims are comfortable against skin.
   - Cut away `inner_cavity` from the outer envelope, and trim open the free
     end at the palm's open-side edge (extending slightly past the palm's
     open edge if needed so the free ends of `plate` and `arm` finish
     cleanly for strap openings).
4. **Split into `parts = {"plate", "closed_end", "arm"}`:**
   - Let `z_split` be near the palm's inner closed-end edge (where the band
     curves around the edge of the palm) and `y_mid` be the palm's
     mid-thickness at the band centre:
     - `closed_end`: the band beyond `side * z >= side * z_split`,
     - `plate`: the rest on the palmar side (`y >= y_mid`),
     - `arm`: the rest on the dorsal side (`y < y_mid`).
   - All three parts are attachable (`attach = ("plate", "closed_end",
     "arm")`), and `strap_openings` is enabled by default (cuts one 18 × 3 mm
     slot near each free end via existing `strap.py`, unless turned off).
5. **Fit numbers (`BandFit`):**
   - `gap_mm`: inner height of the contoured band at its centre (equals
     `palm_thickness_mm + 2 * band_clearance_mm` at the centre),
   - `palm_thickness_mm` and `palm_breadth_mm`: measured directly on the
     uploaded hand's palm component at `toward_fingers_mm`,
   - `inner_length_mm`: inside of the closed end to the plate's free end,
   - `overlap_mm`: measured into the full uploaded `hand_solid` (0 on the
     palm body by construction; nonzero only if an abducted thumb or curled
     finger enters the band, in which case the existing overlap warning
     alerts the user — e.g. to move `toward_fingers_mm` or switch
     `closed_end`),
   - `thinnest_mm`: measured with existing `_thinnest(solid)`.

### 5.6 Using an uploaded hand with an existing clip STL

When `hand` is set and `clip` is `"example"` or an uploaded clip STL:

- `place_band` places the clip on the uploaded hand instead of the capsule
  hand:
  - `prefill_scale` uses the uploaded hand's palm breadth divided by the
    clip's suited palm breadth (or hand length if available, falling back to
    `palm_breadth_mm / default_palm_breadth_mm`),
  - `_palm_dimensions` and `_clear_of_palm` measure against the uploaded
    hand's palm cross-section around `toward_fingers_mm` (so an abducted
    thumb does not push the band off the palm),
  - `overlap_mm` is measured into the full uploaded `hand_solid`.
- `keep_out` and the holder checks use the uploaded hand.

### 5.7 Checks, refusals and warnings

All existing refusals and warnings in `checks.py` keep their exact meaning,
measured against the uploaded hand when one is given:

- **Utensil passes through the hand:** checked against the uploaded
  `hand_solid` (+ forearm extension) with the same `hand_overlap_mm`
  threshold (`2 mm`), instead of level 1's capsule hand. Thus a pose clear
  of the person's real fingers builds even if level 1's capsules would have
  touched, and a pose hitting a real thumb or curled finger is refused.
- **Bridge in hand:** measured into the uploaded `hand_solid`.
- **New refusals (hand loading / contoured band):**
  - Handedness mismatch: *"This hand model is a {hand} hand, but the run is
    for the {arm} arm."*
  - Open / uncloseable mesh: *"The hand mesh is open and cannot be closed
    into a solid hand; capture both the palm and the back of the hand."*
  - Bad palm frame / normal disagreement: *"out_of_palm does not point out
    of the hand surface at palm_point (flip palm/back or re-pick palm
    centre)."*
  - Band position off the palm: *"No continuous palm cross-section at
    {x:.0f} mm toward the fingers; move the band position onto the palm."*
  - Implausible scale or thickness ratio: names the measured mm / ratio and
    the allowed range.
- **New warnings (do not block building):**
  - Floating scan debris dropped (> 5% area).
  - Open wrist capped cleanly (and a stronger warning if the open cut
    reached into the palm).
  - Thickness calibration ratio differed from uniform scale by more than
    `warn_thickness_scale` (25%): *"Palm thickness calibration stretched
    (or compressed) the hand mesh by {pct:.0f}% along the palm normal; check
    that the hand mesh's shape is still realistic."*
- **Notices:** `README.txt` notes that the holder was fitted to an uploaded
  hand mesh (naming the file and calibration values), and repeats that
  printed parts are not checked for strength and are not a medical device.

### 5.8 Interface and command line

**Interface (Holder group in `panels.py`):**

- **Hand selector** at the top of the `HOLDER` group:
  - Options: `model hand (default)` and any aligned hands in
    `~/.config/easybite/hands/`, plus a **`+ add`** button.
- **"Add a hand" dialog:**
  1. Upload `.stl`, `.obj` or `.glb` (up to 20 MB), type a name, pick
     **right** or **left** hand.
  2. Interactive 3D scene immediately runs **auto-align** and draws the 3
     palm axes arrows and band slice ring on the hand mesh, with quick
     buttons: **Flip palm / back**, **Reverse wrist / fingers**, and
     **Pick 2 points on palm** (guides the user to click **1. palm centre**
     then **2. toward middle finger**, placing labelled markers, with a
     **Reset to auto** button).
  3. **Scale & calibration:** radio for **Use file units** (`mm` / `cm` /
     `m` / `inch`) vs **Scale to palm breadth (recommended for Meshy /
     unscaled meshes)** with a palm-breadth mm input. Once aligned and
     scaled, the dialog displays:
     - **Measured palm breadth** and **Measured palm thickness** at the band
       position,
     - an **optional Palm thickness (mm)** override field (placeholder =
       measured thickness; leaving it empty keeps uniform scaling), and any
       proportion warning.
  4. **Save** writes `<name>.stl` + `<name>.toml` into
     `~/.config/easybite/hands/`, selects the new hand, and defaults Clip to
     **contoured to hand**.
- **Clip selector:**
  - When `model hand` is selected: `example band` and uploaded clips (exact
    existing behaviour).
  - When an uploaded hand is selected: adds **`contoured to hand`** at the
    top (and hides/disables `Scale factor` while `contoured to hand` is
    chosen, since it is built directly to the hand's size).
- **3D view (`scene3d.py`):**
  - When an uploaded hand is active, draw the uploaded hand mesh at
    `SimModel.palm_pose` (replacing the capsule hand visuals in the scene
    while keeping the rest of the body and arm intact) together with the
    contoured band / generated holder, so fit can be inspected in both idle
    preview and bite playback.
- **`edit holder settings`:** exposes the new `[holder]` contoured-band
  settings alongside the existing ones.

**Command line (`easybite holder`):**

```
uv run easybite holder --hand my-hand.stl --pose 60,36.5,37.7,67.1,-49.7,-23.7 --out my-holder
uv run easybite holder --hand my-hand.stl --result my-result/result.json --label A --out my-holder
uv run easybite holder --hand my-hand.stl --clip example --scale 1.05 --pose ... --out my-holder
```

- `--hand PATH`: hand mesh (`.stl`/`.obj`/`.glb`) with `<stem>.toml` beside
  it.
- `--clip`: accepts `contoured`, `example`, or a clip STL path. Defaults to
  `contoured` when `--hand` is given and `--clip` is omitted; remains
  `example` when `--hand` is omitted.
- `--clip contoured` without `--hand`, or `--scale` with `--clip contoured`,
  exits with code 2 (`ConfigError`).

## 6. New settings (`[holder]` in `defaults.toml`)

All marked `source = "estimate"` (with rows added to `docs/sources.md`):

| Setting | Default | Purpose |
|---|---|---|
| `band_width_mm` | `25.0` | Contoured band width along palm `x` (matches example band; fits 18 mm strap openings) |
| `band_thickness_mm` | `3.5` | Wall thickness of the contoured band (matches example band plate; above `wall_mm = 2.4`) |
| `band_clearance_mm` | `0.5` | Skin-to-band clearance around the smoothed palm profile |
| `band_hand_smooth_mm` | `1.0` | Gaussian smoothing radius on the uploaded hand SDF to remove scan noise |
| `band_edge_round_mm` | `1.0` | Edge rounding on the contoured band's `x` rims |
| `warn_thickness_scale` | `0.25` | Warn when optional palm-thickness calibration alters `y` by more than ±25% |

## 7. Decisions made by the owner

- Primary goal is Option 2: generating a custom contoured band directly from
  an uploaded hand mesh.
- Target hand sources are phone 3D scans and AI-generated meshes such as
  Meshy.
- Alignment uses pure-geometry auto-alignment (with 1-click flip/reverse
  buttons) plus a 2-click palm fallback in the GUI, saving a reusable
  `.toml` sidecar file.
- Band form remains the open C-band with optional strap openings.
- Keep uniform scaling by default, with optional palm-thickness calibration
  along the palm normal when a Meshy mesh's thickness disagrees with a
  ruler.
- Existing pre-made clip STL workflow stays available alongside contoured
  bands (including fitting an existing clip against an uploaded hand).
- Level 1 stays completely untouched.

## 8. Calls I made, for the owner to check

- Accept `.stl`, `.obj` and `.glb` on upload and CLI, storing a cleaned
  `.stl` + `.toml` under `~/.config/easybite/hands/`.
- Store the resolved palm frame (`palm_point`, `out_of_palm`,
  `toward_fingers`) in `.toml` (matching `clip.py`), with pure-geometry
  auto-alignment + 1-click flip/reverse and a 2-click fallback that reads
  `out_of_palm` from the local palm patch normal and derives `+z` from
  left/right handedness (plus an outward-normal sanity check).
- Refuse a handedness mismatch (left hand mesh on right arm run or vice
  versa) rather than silently mirroring.
- Smooth the uploaded hand with a ~1 mm SDF level set so scan bumps are not
  printed against skin, and cap open wrists automatically.
- Union level 1's forearm capsules behind the scan's wrist end when a scan
  stops at the wrist.
- Sweep the contoured band's inner cavity toward the open side along `z` so
  a rigid PLA/PETG band always slides on without catching on palm hollows.
- Uniform `3.5 mm` wall thickness and `25.0 mm` width for the contoured
  band, with `0.5 mm` clearance and `1.0 mm` edge rounding (all editable in
  `[holder]`).
- When an uploaded hand is provided, check utensil-vs-hand collision against
  the uploaded hand rather than level 1's capsule hand.
- Warn above ±25% thickness-calibration distortion; refuse outside 0.5–2.0×.

## 9. Acceptance

1. **Level 1 and default Level 2 unchanged.** With no `--hand`, every
   existing test passes without edits, and `easybite holder` produces the
   exact same STL and `holder.json` bytes as before.
2. **Mesh formats & cleanup.** A noisy synthetic hand mesh with an open
   wrist (exported as `.stl`, `.obj` and `.glb`) loads, caps cleanly,
   aligns from its `.toml`, and becomes one closed solid. An open single-sided
   sheet is refused with a clear message.
3. **Scale & thickness calibration.** A unitless (Meshy-like) mesh scaled
   via `palm_breadth_mm` reaches that exact breadth at the band plane; adding
   `palm_thickness_mm` sets the exact thickness while keeping `y = 0` on the
   palm skin, warns past ±25%, and refuses extreme ratios.
4. **Slide-on contoured band.** On a hand mesh with a realistic palm arch
   and a concave palm hollow, the contoured band builds as one closed solid
   with `plate`, `closed_end` and `arm`, has `0 mm` overlap with the palm
   body, passes a geometric slide-on test (translating the hand out along
   `-side * z` never intersects the band), and gets two 18 × 3 mm strap
   openings when enabled.
5. **Full holder assembly & checks.** A holder builds cleanly on the
   contoured band at a valid pose (one closed solid, utensil at exact pose,
   bridge keeps `skin_clearance_mm` from the uploaded hand's fingers and
   thumb), and refuses poses where the utensil or screw hits the uploaded
   hand's real thumb or curled finger.
6. **Left arm.** A left-hand mesh on a left-arm run builds a contoured left
   holder with a right-handed screw thread; a right-hand mesh on a left-arm
   run is refused.
7. **Uploaded hand + existing clip.** `example-band` places onto the
   uploaded hand, reports overlap against it, and builds a valid holder.
8. **Repeatable.** Same hand mesh, `.toml`, pose and settings produce the
   same STL bytes and `holder.json`.
9. **GUI flow.** Automated NiceGUI test uploads a hand mesh, verifies
   auto-align (plus Flip palm / back and the 2-click palm fallback),
   calibrates breadth/thickness, saves, sees the contoured band on the
   uploaded hand, generates a holder, and downloads the zip.
10. **Real print test (with owner).** The owner scans or generates their own
    hand, aligns it in the interface, generates and prints a contoured
    holder, and verifies that it slides onto their hand comfortably without
    pinching or rocking.

## 10. Suggested build order

1. `holder/hand_mesh.py`: `.stl`/`.obj`/`.glb` loading, `.toml` parsing,
   pure-geometry auto-alignment + 2-point alignment helpers, wrist capping,
   breadth/thickness scaling, smoothed SDF hand solid and `keep_out` (+
   forearm fallback). Acceptance checks 2, 3, 6 (loading part).
2. `holder/contoured.py`: palm-component slicing, slide-on swept inner
   cavity, outer shell with edge rounding, `plate`/`closed_end`/`arm` split,
   `BandFit`. Acceptance check 4.
3. Integration into `holder/band.py`, `holder/assemble.py`, `holder/output.py`
   and `defaults.toml`: `HolderRequest.hand`, `clip="contoured"`, uploaded
   hand with existing clips, custom-hand utensil/bridge checks, report
   fields. Acceptance checks 1, 5, 6, 7, 8.
4. CLI (`cli.py`): `--hand` and `--clip contoured`.
5. GUI (`gui/state.py`, `gui/panels.py`, `gui/scene3d.py`, `gui/app.py`, plus
   an alignment dialog module): hand upload + auto-align / 2-click
   calibration dialog, contoured band option, uploaded hand rendering in
   `SceneView`. Acceptance check 9.
6. Docs (`README.md`, `docs/files.md`, `docs/sources.md`) and real print
   test (acceptance check 10).

## 11. Left to the builder

- Exact voxel grid spacing (target ~1.0–1.25 mm) and fast rasterization /
  EDT details so alignment preview feels interactive (~1–2 s).
- Exact station spacing and lofting/smoothing details for the contoured
  band's inner cavity and `x`-edge rounding.
- How `z_split` between `closed_end` and `plate`/`arm` is chosen on curved
  palm edges so strap openings and bridge attachment stay well-behaved.
- Whether the alignment dialog previews only the palm axes + slice contour
  first and computes the full 3D contoured band preview on save (or live
  with a debounce).
- Whether `hand_mesh.py` caches the cleaned/smoothed SDF solids in memory
  across preview tweaks (e.g. changing `toward_fingers_mm` or `closed_end`)
  so dragging/typing band position stays snappy.
