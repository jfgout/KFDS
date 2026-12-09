# How KFDS works

This page explains the main algorithms in plain terms, for observers who want to understand what the program is doing and for developers getting oriented. Module and function names are given so you can find the code; the [developer guide](developer-guide.md) has the full details and invariants.

- [1. The detector at a glance](#1-the-detector-at-a-glance)
- [2. Finding the Moon and its terminator](#2-finding-the-moon-and-its-terminator)
- [3. Keeping the geometry on the Moon](#3-keeping-the-geometry-on-the-moon)
- [4. Searching for flashes](#4-searching-for-flashes)
- [5. Classifying events](#5-classifying-events)
- [6. Guiding the mount](#6-guiding-the-mount)
- [7. Speed on small PCs](#7-speed-on-small-pcs)
- [8. The analysis tool](#8-the-analysis-tool)
- [9. How the code is validated](#9-how-the-code-is-validated)

## 1. The detector at a glance

```mermaid
flowchart TB
    CAM["Camera thread<br/>full frame rate"] -->|every frame| FW["Flash worker<br/>search · classify"]
    CAM -->|latest frame| GEO["Geometry thread<br/>limb · terminator · tracking"]
    CAM -->|"preview rate (12 fps default)"| GUI["GUI preview + controls"]
    GEO -->|"circle, orange line, verified centre"| FW
    GEO -->|verified centre| GUIDE["Guiding loop"]
    GUIDE -->|guide pulses| MOUNT["Mount (INDI / ASCOM)"]
    FW --> SAVE["PNG writer<br/>event folders"]
```

Capture, preview, geometry and flash analysis run in separate threads. The flash worker sees **every** frame; the slower geometry work runs on the most recent frame only. A slow display or a slow geometry fit therefore never makes the flash search skip frames.

## 2. Finding the Moon and its terminator

`robust_geometry.py` produces three things: the **red circle** (the lunar limb), the fitted **terminator**, and the **orange line** (the search boundary).

### The limb (red circle)

- **Edge direction:** at every point of the real limb, the image gets brighter **toward the disk centre**. Edge points carry their gradient direction, and a RANSAC circle fit only accepts points whose gradient points inward. This rejects the terminator (the opposite polarity), crater rims, stars, hot pixels and the edge of the frame.
- **Saturation-aware refinement:** saturated limb points bloom outward. They are given their own radius offset in the final robust fit, so blooming cannot drag the centre toward the bright side.
- **Sanity checks:** the circle must contain the whole sunlit silhouette, and edge thresholds scale with each frame's brightness range.

### The terminator

Seen from Earth, the terminator is half of an ellipse that shares its endpoints (the horns) with the limb: `u = k·√(R² − v²)` with `k = 1 − 2f`, where `f` is the illuminated fraction. Once the circle is known, only two numbers remain: the direction of the sunlit side and `f`. Both are fitted **photometrically** to the whole disk:

1. A coarse full-circle search with a clipped Lommel–Seeliger brightness model.
2. A band fit around the terminator with a free brightness per chord segment, so that dark maria and bright highlands don't bias it.

The Moon age/phase from the clock (or entered by hand) is only a **weak prior and a consistency check**; the orientation always comes from the image.

### The orange line (search boundary)

The fitted terminator is moved **toward the dark side**:

- by the user margin (default 3 % of the radius) on the central chord;
- never less than 40 % of that margin at the horns, plus a small extra guard there;
- further, wherever light that is connected to the sunlit side is seen beyond it ("last light": peaks and crater rims catching the first sunlight).

An automatic boundary is only offered as final when the fit agrees with the image and with the phase, and enough of the terminator and the sunlit limb is inside the frame. Otherwise the circle is shown and the line is marked **provisional** for manual review.

**Moon larger than the field.** When up to about 20 % of the disk is outside the frame, the coverage requirement is relaxed if the phase prior and the fit agree strongly. The boundary is then built from the fuller of the fitted and expected phase, which can only move it further into the dark.

**Auto-find** (`automatic_geometry.py`) steps through lower exposures and gains, fits several frames, and proposes a geometry only when the fits agree.

## 3. Keeping the geometry on the Moon

Once you **lock** the geometry, its radius and boundary shape are fixed and only the centre is re-measured, because telescope tracking is never perfect.

- **Trusted-centre guard** (`trusted_center.py`): every new centre measurement must be consistent with the last trusted one (limits on step size and distance, which grow with elapsed time). An inconsistent measurement is **held** instead of followed, and flash monitoring and guiding pause rather than act on it.
- **Trackers:** the centre is measured several independent ways: a fixed-radius limb fit, registration of the saturated rim, the dark-limb (earthshine) edge, and a template taken at the science exposure. Agreement between methods is what makes a centre "verified".
- **Re-acquisition** (`lunar_reacquire.py`): if the centre has been held or lost for about 2 s, the whole frame is searched for a circle of the known radius and matched against the last confirmed frame. The two answers must agree on consecutive frames before the overlay jumps to the Moon.
- **Exposure ladder** (`exposure_ladder.py`): geometry is best measured at a low exposure, but flashes are searched at a high one, where the limb saturates and glare (including reflections inside the optics) appears. The ladder raises exposure and gain in steps of at most 1.8×. At each step it registers the new frame against the previous one using Moon-attached features, predicts the brightness change and checks it. In this way it carries the true centre up into saturation without assuming anything about the shape of the glare.

The orange line is **not** moved as the phase changes during the night; re-run Auto-find every couple of hours on long sessions.

## 4. Searching for flashes

`flash_detection.py`, class `FlashWorker`:

1. **Search mask** (`search_mask`): the dark side between the orange line and the limb. It excludes a thin band inside the limb, sectors around both horns, the connected sunlit footprint at the current exposure (dilated), and compact static bright spots (sunlit peaks beyond the terminator, hot pixels), which twinkle in seeing.
2. **Window:** only the bounding box of the mask is analysed. Large ROIs are max-pooled (2×2) so a single bright pixel is never averaged away. In locked mode the mask is **shifted** with the Moon instead of being rebuilt (full rebuild at most every 20 s).
3. **Running baseline:** a per-pixel running average of recent frames (positive jumps are capped, so a flash doesn't pollute it). At least 4 frames of warm-up are needed.
4. **Detection:** the positive difference between frame and baseline must exceed `max(sigma × noise, 15 levels)`. Here `noise` is a robust (median-absolute-deviation) estimate from sparse samples in the mask, and `sigma` is set in the GUI (default 8).
5. **Event:** a trigger needs the previous N frames to be contiguous (no dropped frames), so the "before" frames really are the frames before. The next N frames are then collected and the native-resolution PNGs and `event.json` are written by a separate thread, within a RAM budget.

## 5. Classifying events

Every event gets one heuristic label:

| Label | Rule |
|---|---|
| `likely_satellite` | The detection moves more than 3 analysis pixels over the following frames; **or** it lies on the predicted path of a recently seen satellite; **or** it is a streak that reappears in neighbouring frames (below). |
| `likely_pixel_error` | Very few brightened native pixels, or an elongated footprint that does **not** reappear: hot pixels and cosmic-ray hits. |
| `strong_candidate` | Everything else: compact, point-like, not moving. |

**Fast satellites.** A satellite that crosses many pixels during one exposure is a streak in **every** frame, while a cosmic ray is a streak in one frame. For elongated triggers, `streak_track_evidence` measures the streak's direction and length. It then searches the neighbouring frames (the whole image, not just the dark side, because the satellite is usually in the sky before it crosses the limb) with a filter matched to that streak. It requires at least three frames where the streak lies on the same line, advancing by a constant step per frame, before calling it a satellite.

## 6. Guiding the mount

Guiding is optional and is only about keeping the Moon in the field: flash detection does not depend on it.

- **Guide pulses:** with KStars/Ekos, KFDS sends INDI **timed guide pulses** (`TELESCOPE_TIMED_GUIDE_NS/WE`) to the mount. They are timed by the mount's own controller at its guide rate (typically 0.5× sidereal, a few pixels per second), so corrections are small and precise and never make the image jump. With ASCOM it uses `PulseGuide`. A timed 8× slew mode is kept as a fallback and for the manual buttons.
- **Calibration:** a sequence of pulses in each direction measures how the image moves per millisecond (a 2×2 response matrix) and the reversal slack. If the response is too small, the pulse length is doubled automatically.
- **Correction loop:**
  - **Cadence:** about every 2 s.
  - **Pulse size:** one pulse on the axis with the larger error, removing a set fraction of it (default 50 %), up to about 6 px per pulse (longer for large offsets).
  - **Deadband:** 5 px by default.
- **Verification:** after every pulse the Moon must be seen to move in the commanded direction before the next pulse.
  - **Mount faults switch guiding off:** a wrong-direction move, a growing error, or repeated pulses without progress.
  - **Jumps pause guiding instead:** a move far larger than any pulse could cause (a wind gust, a cable snag) pauses guiding without sending pulses. Guiding then recentres automatically once four verified centres agree over at least a second.

## 7. Speed on small PCs

- **No unnecessary copies:** the camera thread hands each SDK buffer to the analysis without copying it, and per-frame metadata is shared until settings change.
- **Quicker thread switching:** the Python thread switch interval is shortened, so acquisition doesn't wait behind analysis or GUI work.
- **Less pixel work:** analysis is limited to the mask window, and the mask is shifted rather than rebuilt in locked mode.
- **Adjustable load:** preview rate and OpenCV thread count can be set from the command line.

On the 2-core development machine, a 1504×1400 RAW8 stream is analysed at about 1100 frames/s (about 2× the previous release). Expect less on an N100/Celeron-class mini-PC, but still well above typical camera rates.

## 8. The analysis tool

`analysis/lunar_flash_photometry.py`, for each event:

1. **Read cut-outs:** a small cut-out around the trigger position is read from every frame.
2. **Background image:** a per-pixel median of all frames **except** the trigger and the next frame.
3. **Background correction:** subtract that image, then subtract a per-frame median of a surrounding ring.
4. **Aperture light curves:** sum the light in circular apertures (default 2, 3, 5 px) in every frame.
5. **Template amplitude:** use the trigger's own background-subtracted pattern as a template and measure its amplitude in every frame (trigger = 1).
6. **Next-frame test:** compare the next frame's aperture sum and template amplitude with the scatter of the other frames. If both exceed the threshold (default 3) and are positive, report a possible residual.

Details and formulas: [analysis technical guide](analysis-technical-guide.md).

## 9. How the code is validated

KFDS is tested without hardware, using synthetic data with known ground truth and simulators that run the **real** program code:

- **Geometry benchmarks** (`detector/tools/benchmark_geometry.py`, `benchmark_cropped.py`): synthetic Moons at all phases, from low exposure to heavy saturation, with earthshine, glare, maria, sunlit peaks and cropped disks. On the reference benchmark the current fitter finds every circle to within 2 % of the radius (median centre error 0.07 % R). No accepted boundary cuts into the sunlit side.
- **Closed-loop guiding** (`tools/simulate_guiding.py`): the real detection, calibration and guiding code against a simulated mount (latency, backlash, drift, periodic error) and clock.
- **Flash pipeline** (`tools/flash_injection.py`): injected flashes, hot pixels, cosmic rays and satellites through the real flash worker.
- **Field events:** problems found at the telescope are replayed offline, and become regression tests.

Synthetic success is not the same as validation on real skies: keep inspecting what the program proposes. The [changelog](../CHANGELOG.md) lists the benchmark results for each change.
