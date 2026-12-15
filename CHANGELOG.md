# Changelog

Release notes for KFDS. Version numbers are the **detector** version, which continues the numbering of *Lunar Flash Viewer*, the detector's former name. Paths such as `tools/…` or `robust_geometry.py` in these notes are relative to `detector/`.

The analysis tool's photometry (`analysis/lunar_flash_photometry.py`) is unchanged since its November 19, 2026 version; it has since gained a license header and the optional `--gif` animations. Since the repository was created, it has its own tests in `analysis/tests/`.

## Detector 3.29 — December 2026

QHY cameras, GPS time stamps, a Windows installer, and tests that run with PySide6 installed.

- **QHYCCD cameras** are supported in addition to ZWO ASI (`detector/qhy_camera.py`, QHY's own SDK through ctypes; no new Python package). The acquisition loop, flash detection, guiding, event files and session reports are the same code for both brands: `QhyCamera` offers the part of python-zwoasi's `Camera` API that `CameraThread` uses.
- **`--camera`** now chooses among all connected cameras: a number (ZWO cameras first, so existing `--camera N` keeps its meaning when only ZWO cameras are connected), `zwo`, `qhy`, `zwo:N`, `qhy:N` or `qhy:<camera id>`. The chooser lists both brands.
- **QHY options:** `--qhy-offset`, `--qhy-usb-traffic`, `--qhy-read-mode`. The camera's default offset is applied so the dark sky isn't clipped at zero.
- **Dropped frames:** the QHY SDK does not count them; the window shows *SDK drops: n/a* and the session report `null` (not 0). The session report's `camera` block gains `camera_sdk` (`ZWO` or `QHY`).
- **Tests:** `tests/test_qhy_camera.py` compiles a stand-in QHY SDK (`tools/fake_qhyccd.c`, same C signatures as `qhyccd.h`) and checks the ctypes binding, the call order, ROI/binning/format, the cooler, and the real `CameraThread` loop (`tools/qhy_thread_check.py`, also usable with a real camera). Not yet tested on a physical QHY camera.
- **GPS time stamps (QHY174M-GPS):** the camera's GPS header is turned on and decoded for every frame: exposure start and end, GPS state, position, and the PPS clock count (used to correct the camera clock's drift). Each saved frame gets `frames[].gps` in `event.json`, plus `trigger_gps` for the trigger. The session report gains a `gps` block: share of locked frames, last fix, and the delay from exposure end to arrival at the PC. The window shows the GPS state. The 44 header bytes are replaced by the pixels just below them before analysis. `--qhy-gps auto|on|off`. Packets gain an optional 9th item, per-frame camera data; 8-item packets remain valid.
- **Start window** (`--start-dialog`, always for the Windows program): camera list for both brands, *Locate the … SDK* buttons, binning, start-up ROI, preview rate, analysis threads and QHY options, all remembered.
- **Windows program and installer** (`packaging/windows/`): PyInstaller recipe (`KFDS.exe`, entry point `detector/kfds_start.py`, which logs to `%LOCALAPPDATA%\KFDS\logs`), Inno Setup installer (per-user, no administrator rights needed), build script, pinned build packages, icon, and a GitHub workflow that builds the installer for version tags.
- **Tests with PySide6 installed:** `tests/conftest.py` now always installs the Qt stand-in (`qt_stub.install(force=True)`). With the real PySide6 installed, five test files used to fail at start-up (`KeyError: 'PySide6.QtCore'`) and one test failed; a whole-suite run could hang. All 198 tests now pass in one run (about 2 minutes).
- **Same Moon fit on every computer** (`robust_geometry._edge_points`): the 6,000 strongest edge points were chosen with `np.argpartition`, whose output order depends on the CPU (numpy picks SIMD kernels at run time). The limb RANSAC draws points by index, so the same frame gave different fits on different computers: on a Windows PC, `test_partial_moon_and_jumps_v328` failed twice (wrong circle, 60° of limb). The points are now ranked by the exact integer gradients Canny uses, with a stable sort and in image order; the ranking of candidate circles is stable too. This also fixed `test_exposure_ladder_v328`'s failure with OpenCV 5.1 (a 1-DN rendering difference had changed the kept points and their order). `tools/diagnose_platform.py` fingerprints each stage of the fit, to compare two computers.
- **Note:** for a given frame, the limb fit still depends on the RANSAC draw: on the partial-Moon test frame, about 1 point order in 30 fails. Routine detection and Auto-find combine several frames, which absorbs single-frame failures.

## Analysis tool — animated GIFs (December 2026)

- **New option:** `--gif cutout|full|both` writes `cutout.gif` (an enlarged zoom around the trigger) and/or `full.gif` (the whole frame with the trigger circled) next to each event's plots. It is not written for events skipped by `--only-consecutive`.
- **Frame labels:** sequence number, time relative to the trigger and host UTC. The trigger and next frame are held longer, with the same display stretch for every frame.
- **Size options:**
  - `--gif-cutout-radius`, `--gif-cutout-size`
  - `--gif-full-width`, `--gif-full-upscale`
  - `--gif-cutout-levels`, `--gif-full-levels` (fewer grey levels give smaller files)
- **Timing and frame options:** `--gif-interval`, `--gif-hold`, `--gif-before`, `--gif-after`, `--gif-loop`.
- **Display options:**
  - `--gif-gamma`, `--gif-cutout-range`, `--gif-cutout-auto`, `--gif-full-range`
  - `--gif-cutout-mode raw|difference`
  - `--gif-no-labels`, `--gif-no-marker`, `--gif-marker-radius`
- **Near the frame edge:** cut-outs are padded, so events close to the edge still animate.
- **Whole-frame GIFs:** frames are resampled before quantisation, which more than halves the file size.
- **Photometry:** results are unchanged. Six new tests are in `analysis/tests/`, and the documentation's animations are now made with this option.

## Repository (KFDS) — December 2026

- **New repository layout:** the detector is in `detector/` and the analysis tool in `analysis/`.
- **New documentation:** a README and pages in `docs/`.
- **License:** KFDS is released under the GNU General Public License v3.0 or later (`LICENSE`). Every source file carries an SPDX header.
- **Analysis tests:** added in `analysis/tests/`.
- **Worked example:** a real detection (2026-11-18) in `docs/example-detection.md`, with figures made by `docs/images/make_example_figures.py` and by the analysis tool.
- **Demo option:** `detector/tools/flash_injection.py --output DIR [--streaks]` writes the synthetic demo events to a folder, for a full pipeline demo without hardware.

## Detector 3.28 — December 2026

Robust Moon/terminator geometry and a faster analysis path. The rest of this entry is the original release note.

This release replaces the threshold/Hough Moon detector with a physically
modelled one and roughly halves the per-frame cost of flash analysis. Safety
gates (provisional geometry, manual approval, trusted-centre guard, mount
verification) are unchanged.

### Moon and terminator detection (`robust_geometry.py`)

- **Limb circle:** Canny edge points carry their gradient direction. At every
  point of the real limb the brightness gradient points toward the disk
  centre, so a RANSAC circle fit using that polarity ignores terminator
  edges, crater rims, stars, hot pixels and the ROI border. The circle is then
  refined with a robust geometric fit in which **clipped (saturated) limb
  points get their own radius offset**, so blooming can no longer pull the
  centre toward the bright side. A circle must also contain the whole sunlit
  silhouette.
- **Terminator:** the projected terminator is a half-ellipse sharing the cusps
  with the limb (u = k·sqrt(R²−v²), k = 1−2f). Given the circle it has only
  two unknowns, the bright-side direction and the illuminated fraction. Both
  are fitted **photometrically** to the whole disk (clipped Lommel-Seeliger
  model, coarse full-circle search, then a band fit around the terminator
  with a free brightness amplitude per chord segment so that maria do not
  bias it). The UTC/Moon-age phase is used only as a weak prior and as a
  consistency check.
- **Search boundary (orange line):** the fitted terminator moved darkward by
  the user margin (exactly the margin on the central chord, never less than
  40 % of it at the horns, plus a small rotation guard toward the horns), and
  further darkward wherever light connected to the day side is observed
  ("last light"). An automatic boundary is only accepted when the fit agrees
  with the image and the phase, and when most of the terminator and of the
  sunlit limb are inside the ROI; otherwise the circle is shown and the line
  needs manual review, as before.
- `detect_moon()` (routine, unlocked) and Auto-find (`examine_frame(...,
  fitter='robust_v328')`) both use the new fitter. The previous detectors are
  kept as `detect_moon_legacy()` and the `reviewed_v05` fitter.
- **Bug fix:** `validate_deep_boundary()` measured the boundary's extent with
  an axis-aligned bounding box, so any terminator whose chord ran near 45°
  was rejected regardless of fit quality. It is now rotation invariant.

Synthetic benchmark (`tools/benchmark_geometry.py`, 80 frames, seed 7, not used
for tuning; low/normal/clipped/heavily saturated exposures, earthshine, glow,
maria, sunlit peaks, cropped disks):

| | v3.27 routine | v3.27 Auto-find (per frame) | v3.28 |
|---|---|---|---|
| circle found / within 2 % R | 71 / 55 | 74 / 72 | 74 / 74 |
| circle wrong by > 5 % R | 6 | 1 | 0 |
| median centre error | 0.85 % R | 0.48 % R | 0.07 % R |
| automatic boundaries accepted | 18 (all cut into daylight) | 6 | 61 |
| accepted boundaries cutting into the sunlit body | 18 | 5 | 0 |
| time per frame (this test machine) | 48 ms | 850 ms | ~110 ms |

These are synthetic frames. Real seeing, optics and camera artefacts differ:
keep inspecting every proposal.

**Real-frame check (36 frames, 14–21 Nov 2026, from a v3.27 review sheet):**
13 automatic geometries (v3.27: 0), 13 correct circles with the line left for
review, 10 refused (heavily saturated gibbous frames with very wide glare and
screenshot padding). Edge thresholds now also scale with the frame's brightness
range, only the strongest edges are kept on cluttered frames, uniform padding
bands/UI strips at the border are ignored, and the silhouette-containment test
tolerates real blooming.

### Lost Moon: re-acquisition and stronger guiding (field fix, 1 Dec 2026)

Observed: with a slightly saturated bright limb and no usable dark limb, the
Moon drifted out of the centre guard's limits ("CENTER HELD … 62.6 px from
approved center; 32.2 px step") and was never found again, although it was
clearly in the frame. Three causes, three fixes:

- **No recovery path for a held centre.** The existing wide recovery only ran
  when *no* measurement was found; a measurement that the guard *refused*
  disabled it, and a held centre also stops guiding, so the drift could never
  be corrected. New `lunar_reacquire.py`: after 2 s of held/lost centre, the
  whole frame is searched with the known radius by two independent methods: a
  fixed-radius limb fit, and registration against the last frame whose centre
  was confirmed. Both must agree (≤ max(4 px, 1.5 % R)) on 2 consecutive
  frames, or one method on 3 frames along a smooth drift line. The trusted
  centre is then re-anchored and the normal locked trackers must confirm it
  before guiding or flash monitoring use it. Disagreements, clouds and empty
  frames re-acquire nothing.
- **Guard step limit did not grow with time.** The allowed step is measured
  from the last *accepted* centre; a few rejected frames while the Moon kept
  drifting made it permanent. It now grows by max(1 px/s, 0.3 % R/s) since the
  last accepted frame (the leash from the approved anchor is unchanged).
- **Guide corrections too weak.** 12 % of the error per pulse, at most 110 ms,
  with a 50 ms minimum: with ~0.065 px/ms no pulse was sent below ~27 px of
  error, right at the guard's 32 px hold. Now a **"% of error per
  correction"** control (default 50 %), pulses up to 250 ms, and a 50 ms
  minimum pulse whenever it cannot overshoot. All per-pulse safety checks are
  unchanged (one pulse, independent verification, wrong-sign/no-progress
  stop).

Simulation through the real detector (`tools/simulate_lost_moon.py`, R = 230 px,
0.5 px/s drift, slightly clipped bright limb, no dark limb):

| scenario | result |
|---|---|
| no guiding, 240 s with a 30 s cloud gap, v3.27 behaviour | lost after ~15 s, overlay 112 px off at the end |
| same, v3.28 | 11 re-acquisitions, fresh centres ≤ 3.2 px error, 1.7 px at the end |
| guiding 10 min, v3.27 gains | 0 pulses sent (dead zone), Moon 295 px away |
| guiding 10 min, v3.28 gains | 81 pulses, Moon within 19 px of target (12 px deadband) |
| 54 px sudden jump while guiding, without re-acquisition | never recovered |
| same, with re-acquisition | recovered and re-centred by guiding |

### Guide pulses instead of 8× slews (Ekos backend)

Until v3.27 an Ekos "pulse" was not a guide pulse: the program set the mount
to its 8× slew rate, switched INDI `TELESCOPE_MOTION_NS/WE` on, slept on the
PC, and switched it off. That moves the Moon at ~65 px/s in jumps of 3–16 px,
with the move length depending on D-Bus latency, host sleep jitter and mount
acceleration. Jumps of this size are what the trusted-centre guard is built
to distrust (the "32.2 px step" in the field screenshot), and every correction
reset the flash detector's temporal baseline.

v3.28 sends **INDI timed guide pulses** (`TELESCOPE_TIMED_GUIDE_NS/WE`, in ms)
to the mount device. The mount controller times them at its **guide rate**
(typically 0.5× sidereal ≈ 4 px/s here), so there is no host timing, no
rate switching, no slew acceleration, and the RA motor is never reversed.
Corrections become small and frequent: up to ~6 px (or 60 % of a large
error, ≤ 4 s) per pulse, one axis at a time, every ~2 s, each still verified
before the next.

- **Correction pulses** selector: *Guide pulses (mount guide rate)* (default)
  or *8× slew motion (v3.27 method)*. Changing it requires a new calibration.
  If the mount offers no timed guide pulses, the program says so and uses 8×.
- Manual N/S/E/W buttons still use the fast 8× move for hand recentring.
- Guide calibration step defaults to 2000 ms (≈ 8 px); if the Moon moves
  < 3 px it is doubled automatically (up to 6 s). The calibration message
  reports the measured rate in px/s and warns if it is below 1.5 px/s.
- Default deadband 5 px for guide pulses (12 px kept for 8× motion).
- The axis with the larger expected move is corrected first (v3.27 always
  corrected N/S first, which could starve E/W).
- "No progress" is judged along the commanded direction (one-axis pulses
  cannot be judged by the total error), and a missed small correction while
  the error is within 2× the deadband (1.5× for 8×) is not a strike.
- Guide-rate corrections keep the flash detector's temporal baseline (the
  Moon moves ~0.1 px per frame at 40 fps; the mask translation absorbs it).
- The ST-4 port of the camera, which also advertises timed guide properties,
  is never used: the device must also have the mount motion properties.
- ASCOM already used `PulseGuide`; it now uses the same guide-pulse profile
  and accepts pulses up to 6 s.
- `ekos_diagnostics.py` now reports timed-guide support, guide rate and the
  property state for the mount (still read-only).

Closed-loop simulation (`tools/simulate_guiding.py`) runs the real detector
**and the real MainWindow calibration/verification/correction methods** on a
simulated clock, with a mount model: 8× moves start and stop 15–80 ms late
and lose ~25 ms to acceleration; guide pulses scatter 2 %; 1.5 px Dec
backlash on reversal (and RA backlash on 8× East moves); 0.49 px/s drift +
2 px periodic error; R = 230 px.

| 10 min guiding (2 seeds) | 8× slew motion | guide pulses |
|---|---|---|
| Moon offset from target, median | 11.2–11.4 px | 5.6–5.7 px |
| 95th percentile / max | 14 / 16–17 px | 7.1–7.2 / 8.0–8.7 px |
| fastest image motion | 44–46 px/s | 8 px/s |
| flash-baseline resets | one per correction (63–78) | 0 |

| other scenarios | 8× slew motion | guide pulses |
|---|---|---|
| sudden 41 px jump: back within deadband + 5 px | 68 s | 40 s |
| guide rate only 1.2 px/s (calibration auto-lengthened) | — | median 8.7 px, max 10 px |
| guide pulses with a 3 px deadband | — | median 4.5 px, max 5.8 px |

The simulation is only as good as its mount model; **this has not been run on
your CEM70 yet**. First night: run `python ekos_diagnostics.py` and check
`timed_guide_pulses=True` on the mount, check the guide rate in the INDI
mount driver (0.5×–0.9× sidereal is sensible), calibrate, then watch a few
minutes of corrections. Make sure Ekos' own guider and PHD2 are not guiding
the same mount at the same time.

### Automatic recentring after a sudden jump

Until now, a jump of the Moon (wind gust, cable snag, a re-acquired position)
latched guiding OFF ("successive center measurements disagree", "unexpectedly
large drift", "Moon could not be independently reacquired after a pulse") and
waited for the operator. Now these events **pause** guiding (no pulses are
sent) until the Moon is **reliably found** again: at least four
independently verified centres, all after the last pulse and within 3 s,
spanning ≥ 1 s and agreeing within max(4 px, 1 % of the frame). Guiding then
resumes and recentres by itself, whatever the size of the offset, as long as
that strict check passes before every correction. A move far larger than the
commanded correction (> 3× expected + max(10 px, 2 % frame)) is treated as an
outside jump, not as a mount fault. Guiding still **latches off** for mount
faults (wrong direction, error growing, repeated no-progress) and if the Moon
jumps more than 8 times in 15 minutes. Large offsets use guide pulses up to
6 s (60 % of the error per pulse, at the normal guide rate). Session reports
log `guiding_paused_for_reconfirmation` and `guiding_resumed` events.

Closed loop (`tools/simulate_guiding.py`, nobody re-enables guiding):

| sudden jump | 8× slew motion | guide pulses |
|---|---|---|
| 41 px | resumed automatically, back in 63 s | resumed automatically, back in 39 s |
| 142 px (beyond the old 0.2-frame stop) | resumed automatically, back in 115 s | resumed automatically, back in 103 s |

Recentring a large offset with guide pulses is limited by the guide rate
(~4 px/s at 0.5× sidereal here); a higher guide rate (0.9×) roughly halves it.

### Moon partly outside the field of view (~90 % visible)

The limb/centre fit already worked with part of the disk outside the frame,
but the orange boundary was rejected whenever less than 80 % of the
terminator or 50 % of the sunlit limb was in view, which happens whenever the
frame edge crosses the horns or the sunlit limb. Now, **if at least 80 % of the
disk area is inside the frame** and an independent phase prior agrees with the
fit (agreement ≥ 0.9, ≥ 80° of limb detected), 50 % of the terminator and 30 %
of the sunlit limb suffice. In that cut-off case the search boundary is built
from the **fuller** of fitted and prior phase, which can only move it toward
the dark side: with part of the terminator out of view the fitted phase
tends to come out slightly too thin, moving the boundary sunward. (That
also removed a pre-existing small leak on a cut-off Moon.) Moons with less
than 80 % of the disk in view behave exactly as before.

| test (synthetic, ground truth) | result |
|---|---|
| 336 frames, 89–91 % of the disk visible, cut on one side or top+bottom, across sunlit limb / dark limb / horns, all phases and exposures (`tools/benchmark_cropped.py`) | circle found and < 2 % R accurate on all (median 0.16 % R); 319 boundaries accepted (uncut baseline accepts ~92 %); **0 main-lit pixels in the flash mask** |
| main benchmark, 240 frames incl. heavily cut Moons | identical to before (189 boundaries, 0 leaks) |
| locked tracking 240 s, cut 0.30 R at sunlit limb / dark limb / horns, cut growing 0.20 → 0.46 R, Moon taller than frame (`tools/simulate_partial_moon.py`) | median error 1.1–1.8 px, max ≤ 3.5 px (taller: 2.5 / 4.6 px at R = 375 px), same as the full-disk reference |
| exposure ladder + 30 min science tracking, edge-cut and taller-than-frame Moon (`tools/simulate_ladder.py`) | median error 1.3 / 0.9 px, max 1.9 / 1.5 px |
| closed-loop guide-pulse guiding with a 41 px jump, edge-cut / taller Moon | median 5.1 / 6.5 px, recovered automatically in 42 / 45 s |

### Exposure ladder: geometry from a low exposure, carried into glare (`exposure_ladder.py`)

At science exposure the sunlit limb is buried in saturation and glare
(including Hyperstar-type reflections), so the true circle cannot be measured
there. v3.28 measures it at a low exposure and carries it upward:

- **Ladder.** With locked geometry, exposure/gain changes (after Auto-find
  acceptance back to your science settings, or when you move the sliders) are
  applied in steps of at most 1.8x brightness, exposure first, then gain. Each
  frame is registered against the **previous frame times the measured
  brightness ratio, clipped like the sensor**. This relies only on linearity,
  which holds for scattered light and ghosts too, so new clipping contours of
  disk, glare and reflections appear in both images. The gain law is learned
  from the data. Registration uses only Moon-attached structure (log/high-pass
  features in a window that follows the Moon), so smooth glare, veiling light
  and defocused ghosts are suppressed and ghosts are NOT assumed to move with
  the Moon.
- **Science tracking.** Afterwards each frame is registered to a fixed
  science-exposure template whose true centre came from the ladder (no
  accumulating error), refreshed after large drift or 10 min. A fixed-radius
  limb fit referees it: if it rests on unsaturated limb points (earthshine) it
  can confirm or veto; if it rests on bloomed points it can only confirm.
  Without a referee, positions are used only when the template was certified
  on the ladder and the motion is smooth over several frames. Verified
  positions may follow slow tracking drift (new `'template'` source in
  `TrustedCenterGuard`, with a per-update step limit; mount-pulse rules
  unchanged). Anything unverified marks the geometry stale and holds.
- **Fallbacks.** No recently verified centre, a lost Moon, clouds or a
  timeout: the ladder stops at the last good step and the previous
  re-verification path takes over. Each ladder writes
  `exposure_ladder_<UTC>.json` (per step: settings, measured brightness
  ratio, match quality, saturation, glare outline beyond the limb, limb-fit
  agreement) to the event folder; a summary goes into `session_*.json`.
- The checkbox **"Exposure ladder: carry locked geometry to new
  exposure/gain"** (Moon panel, on by default) disables all of this.

Simulation (`tools/simulate_ladder.py`): reference at 1 ms / gain 0, science
at 12 ms / gain 120 (~48x brightness), 30 min tracking, 124 px drift, R = 300 px:

| scene | ladder end error | verified frames | worst verified error |
|---|---|---|---|
| glare | 1.7 px | 359/360 | 1.9 px |
| Hyperstar-like (mirrored defocused ghost, field-dependent glare) | 1.7 px | 356/360 | 2.5 px |
| no earthshine (no referee) | 1.8 px | 234/360 | 2.0 px |
| gibbous 78 % | 1.4 px | 257/360 | 3.5 px |

Refused as intended: a template placed 15 px wrong, a cloud dimming the frame
to 35 %, a frame without the Moon. A 35 px mount bump between ladder steps is
followed (1.8 px). Remaining risk: a ladder certified at low exposure but
wrong later, with no earthshine limb afterwards, would not be caught by the
referee; the per-step registration quality is the only protection there.

The orange line is not updated for phase change during the night (~0.9 % R
per hour near quarter; the 3 % margin covers about 3 h). Re-run Auto-find on
long sessions.

### Flash search mask and classification

- Compact static bright spots inside the search region (sunlit peaks beyond
  the terminator, hot pixels) are excluded with a small guard ring (white
  top-hat). They twinkle in seeing and were a source of false triggers.
- Several completed events can now wait for the PNG writer, within a 400 MB
  RAM budget. v3.27 silently dropped any event that finished while one save
  was still running (e.g. a satellite a second after another trigger).
- A trigger on the extrapolated path of a recently classified satellite is
  labelled `likely_satellite` (`continues_recent_moving_track` in
  `event.json`) instead of `strong_candidate`.
- **Fast satellites that are a streak in every frame** (field event
  2026-12-02, 10 ms exposures, ~43 px/frame, ~20 px streaks) were labelled
  `likely_pixel_error`. The post-trigger tracking only looks inside the
  dark-side mask with the trigger threshold, so a faint satellite that had
  been in the sky until it crossed the limb left no track there, and the
  elongated footprint (aspect 11.5) matched the cosmic-ray rule. Now an
  elongated trigger is checked against the native event frames.
  `streak_track_evidence` looks for the same streak, frame-matched and
  outside the mask, displaced along its own axis by a constant step. Three
  matching neighbour frames make it `likely_satellite` and add it to the
  track memory, and `event.json` gets a `streak` entry. Replaying the field
  event through the worker: v3.27 code `likely_pixel_error`, now
  `likely_satellite` (7 neighbour frames, 42.9 px/frame). Stress test on the
  real event frames: 0 of 80 injected single-frame streaks (dark side and
  near the terminator) and 0 of 20 point flashes called satellites; injected
  fast satellites of 12–20 ADU were recognised in 58 of 60 cases (8 ADU,
  about half the trigger threshold: 14 of 30).
- `trigger_xy_native` is now the centre of the pooled analysis block.

### Speed (small fanless PCs)

- Per-frame analysis runs only inside a padded bounding box of the search
  mask. Without valid geometry no pixel work is done at all.
- In locked mode the mask is moved by integer translation when only the Moon
  centre changes, instead of being rebuilt (full rebuild at most every 20 s
  or when the shape changes).
- The camera thread no longer copies every frame (`bytes(data)`); the SDK
  fills a fresh buffer that is handed to the analysis thread. The per-frame
  metadata snapshot is shared until settings/telemetry change. The RAW16
  preview uses one OpenCV pass.
- `sys.setswitchinterval(0.001)`: the acquisition thread waits at most ~1 ms
  (instead of 5 ms) for the Python GIL behind the analysis/GUI threads.
- New options: `--preview-fps` (default 12; e.g. 5 on slow PCs) and
  `--analysis-threads` (OpenCV threads).

`tools/benchmark_pipeline.py` on the 2-core test machine: 1504×1400 RAW8
about 2.1× the sustained analysis rate of v3.27 (≈530 → ≈1100 frames/s),
RAW16 about 1.8×. Expect lower absolute numbers on an N100/Celeron-class PC.

### RAW16 bit alignment

v3.27 assumed RAW16 values are right-aligned (0…2^ADC−1). If a camera/SDK
places the ADC bits at the top of the 16-bit word, almost every pixel was
saturated in the preview and the analysis. v3.28 detects the alignment from
the data (preview, analysis and quick-look). Please confirm in RAW16 that the
preview looks normal.

### Not changed

Locked-mode centre tracking, the trusted-centre guard, calibration, guiding,
mount backends and event file formats are unchanged. (Offline, the new limb
fit at fixed radius measured the centre to ~0.4 px median vs ~1–4 px for the
existing locked trackers; adopting it for guiding needs hardware validation.)

### Offline tools

`tools/synthetic_sequence.py` and `tools/simulate_ladder.py` (glare, ghosts,
drift, exposure ladder), `tools/synthetic_moon.py` (renderer with ground truth),
`tools/benchmark_geometry.py`, `tools/benchmark_pipeline.py`,
`tools/flash_injection.py`, `tools/fake_camera_harness.py`, `tools/simulate_guiding.py`, `tools/fake_kstars_dbus.py`, `tools/benchmark_cropped.py`, `tools/simulate_partial_moon.py`. None are used by
the live program.

# Lunar Flash Viewer v3.27 — verified center tracking and mount-reference recovery

This release addresses the v3.26 report that the Moon drifts away from the
red overlay, after which the GUI says `CENTER HELD` and guiding pauses.

- During **active guiding only**, the trusted center's bounded displacement
  limit is now allowed to exceed the selected guide deadband (up to a hard
  32-pixel cap), rather than freezing at 9–16 px before a 12 px correction.
  It still requires multiple consistent camera frames; this is **not** an
  automatic reanchor and does not bypass the independent rim check.
- The saturated bright-rim fallback no longer refuses movement precisely at
  the 12-pixel deadband while guiding is enabled. Its bound remains capped.
- **Every independently verified guiding pulse**, not just calibration pulses,
  queues an image-registration rebase on the detector thread. The saturated
  bright-rim reference is also rebased after verified mount motion.
- Rejected detections continue to freeze automatic mount corrections. The
  program never updates the trusted center solely because a pulse was sent.
- The red circle radius, terminator shape, flash classifier, camera interface,
  and Ekos pulse direction/scale are unchanged.

**Critical test:** Reacquire and verify the Moon center, lock the intended
position, calibrate, and enable drift correction. Observe that the red circle
follows the physical lunar limb and that the guider issues small corrections
only with fresh, independent rim verification. Stop the mount immediately if
an incorrect direction or a persistent rim discrepancy is seen. Hardware and
Ekos are not available for live validation in the test environment.

# Lunar Flash Viewer v3.26 — intermittent guide-verification fix

Compared with v3.25:

- An occasional failed outer-limb verification no longer erases the most recent
  independently verified frames. Each failed frame still invalidates the
  **current** center, so it can never by itself trigger a mount pulse.
- A new verified frame plus a second independent verified frame within 3.5 s
  are required before a correction is authorized. As before, corrections are
  bounded, single-pulse and checked independently after movement.
- The track status now reports whether there was a stale limb fit, a center
  guard rejection, or an independent rim verification failure.
- Tracking geometry audit records mount-verification transitions and reasons.
- Camera setting / ROI changes and mount pulses still clear their evidence
  buffer, as previously.

**No change** to the orange curve or red circle fitter. No camera or physical
mount was available for hardware testing; do not assume this fixes every
source of lost limb verification. Monitor the first guided session and stop if
it moves in an unexpected direction.

### Run

```bash
source ~/venvs/lunar-flash/bin/activate
python -m pip install -r requirements.txt
python lunar_viewer.py
```

---

## Earlier detector releases (Lunar Flash Viewer)

The notes below are kept for reference. Installation and usage instructions in them are superseded by the [installation guide](docs/installation.md) and the [detector user guide](docs/detector-guide.md).
### v3.25 — mount calibration center preflight, and additional horn coverage

- A visible provisional orange search boundary is no longer confused with a
  failed Moon-center detection. With geometry locked, pressing **Calibrate**
  begins up to 10 seconds of **no-motion preflight**, requesting independent
  verification of the physical lunar outer limb on new frames. Only a fresh,
  stable, independently verified center permits the first mount pulse. A
  provisional boundary still does **not** authorize flash monitoring or
  automatic drift correction. The guide checkbox stays disabled until manual
  boundary approval.
  If the Moon cannot be independently verified, preflight aborts without pulses.
- The UI now distinguishes "accept proposed geometry / lock red circle" from
  "center verification did not succeed"; it no longer simply says "Moon not
  detected" when a provisional red circle is on screen.
- Local darkward sampling extends toward the lunar horns (from +/-0.76 to
  +/-0.89 of the chord in the reference fitter). It remains provisional and
  subject to manual approval; fitted red circle is not changed.

### v3.24 — local dark-side safety margin on the orange preview

- The v3.23 phase-constrained fit was close to the terminator but could stay
  slightly **inside illuminated terrain on one side** (especially at higher
  exposure). Its global quadratic displacement cannot necessarily follow a
  small left/right asymmetry in the visible boundary.
- At geometry acquisition, v3.24 now samples the low-level rise in light on
  both sides of the fitted arc at 93 cross-sections. When the local rise is
  closer than the user-configured minimum dark-side margin, it moves that
  section **only toward the dark side**. Local moves are limited to an
  additional 4.5% of lunar radius, smoothed along the arc, and fade at the
  horns so no spikes or displaced endpoints are introduced.
- The improved preview is **still provisional**: the live camera reference
  may be different from a screenshot and saturation/bloom can move the
  apparent illuminated edge at longer exposures. Review and approve the
  orange boundary before flash monitoring and mount guidance.
- No modifications to the red-circle fitting, ROI/camera controls, tracking,
  flash detector, or event recording. A separate adaptive live-frame mask
  still protects against illuminated terrain when the exposure is increased.
- Regression tests include spatially asymmetric lunar glow and preservation
  of fixed horn endpoints; v3.23 tests are retained.

### v3.23 — image-guided orange-boundary proposal (manual review required)

- Fixes a v3.22 preview problem: the 87%-near-black verification often
  pushed the orange curve 10–15% of the Moon radius into darkness, far past
  the *observed* illumination transition.
- Derives the bright-side orientation primarily from an annulus immediately
  inside the measured red lunar limb, limiting bias from maria and craters
  covering the middle of the disk.
- Scans brightness across 91 lunar cross-sections, uses a local dark/bright
  reference for each, and robustly fits a **bounded smooth correction** to a
  UTC-phase-constrained projected ellipse; includes the configured 3%-radius
  dark-side margin (or the margin selected in the GUI).
- If image evidence is insufficient, falls back to the phase-only editable
  curve without pretending that it has measured the terminator.
- Recomputes the image-supported preview for *all provisional* automatic
  fits, even if a previous candidate already contains an unverified orange
  curve. If a previously "verified" fit disagrees substantially with the
  image-guided result, it is downgraded to **manual review** rather than
  being silently accepted.
- **Still unverified.** Camera exposure, earthshine, albedo, and saturated
  terrain can deceive brightness thresholds. Neither tracking nor automatic
  flash detection is approved until the operator checks and manually accepts
  the boundary. The red-circle, camera, Ekos and recording code are unchanged.

### v3.22 — phase-guided manual boundary preview when the terminator fit is rejected

- Corrects the misleading **horizontal orange diameter** shown after a stable
  circle-only automatic acquisition when the real terminator cannot be certified.
- On the selected reference frame, a disk-wide light-side estimate + selected
  lunar illumination fraction supply a **curved provisional search boundary**.
  The code also attempts a bounded, darkward displacement based on actual
  reference-frame brightness; it does not derive lunar phase from albedo.
- **This is a manual-editing preview, not an automatically detected physical
  terminator.** The geometry remains `provisional`, and neither guiding nor
  flash monitoring is authorized by generating it. The user must inspect,
  adjust and explicitly approve it. A featureless/saturated frame with no
  trustworthy orientation still gets the clearly labeled manual template.
- The red-circle fitter, camera drivers, EKOS control, and flash detector
  are otherwise unchanged.

# v3.21 — conservative overexposure/ROI recovery (provisional)

This release is **not** a validated solution to the original terminator offset.
It addresses a proven regression: v3.20 discarded the entire Moon when the
calibration image was clipped, even if the outer circle remained measurable.

- Very overexposed reference images now yield a **circle-only provisional**
  candidate when the outer illuminated limb can be fit reliably. No physical
  terminator is fabricated, and detection/guiding remain inhibited until
  operator review. The Auto-find exposure sweep still prefers a minimally
  clipped image.
- Startup/ROI changes with strongly clipped live previews do not display an
  untrustworthy orange boundary.
- Failed automatic acquisition now saves `geometry_failed_*_raw_roi.png`
  and its matching `.json` diagnostics in the configured event directory,
  enabling direct replay of the original 8-bit camera pixels (not display
  screenshots). Submit those two files to investigate a failed fit.
- The v3.20 dark-side verification remains for minimally clipped exposures;
  this has NOT been validated against a camera RAW image from the current
  observing session. Do not use an unverified boundary for automatic guiding.

----

# Lunar Flash Viewer v3.20 — reviewed lunar geometry and Moon-age selection

### v3.20 — visible terminator safety correction

The v3.19 phase-fitted orange line could remain **inside illuminated lunar
terrain**, because its fixed 3%-of-radius offset was relative to the fitted
ellipse rather than to the actual bright edge. v3.20 adds two protections:

- On minimally saturated calibration frames, the geometry lab still fits the
  **phase-constrained physical terminator**, but the proposed **orange search
  boundary** now moves toward the dark side until reference-image brightness
  confirms a buffer of the selected "Minimum dark-side margin" beyond the
  visible illuminated region. Endpoints remain at the lunar horns. If there
  is not enough contrast or the required adjustment exceeds the conservative
  limit, the proposal remains **manual-review only**; it is not automatically
  accepted as safe.
- Independently, the flash detector now excludes the *connected illuminated
  lunar area* at monitoring exposure using an image-adaptive low brightness
  threshold plus dilation. Previously the guard covered only pixels >=205,
  leaving much of the unsaturated bright terrain in the search region. Mask
  generation is cached as in v3.19 to avoid full-frame overhead at 40+ FPS.

**Important:** The orange line describes the geometry accepted at the
reference exposure; if you increase exposure/gain later, scattered light can
expand. The flash detector has a separate brighter-footprint guard, but
verify the orange line visually and start without mount auto-tracking. A
manual "Push entire orange line (+ dark)" adjustment is still available after
geometry lock; manual approval is still required for low-confidence fits.

As with previous releases, this is experimental candidate screening, **not**
validated meteor-impact detection. Please test with saved/short live sessions
before unattended use.


**Experimental geometry integration based on Lunar Geometry Lab v0.5.**
This is a complete new version of the camera-based Lunar Flash Viewer, not
just the offline review editor. Flash detection, event classification, camera
capture, mount backends, and the locked-center tracking modules remain the
same as v3.18. The new fitting engine runs **only** in the manual
**Auto-find Moon geometry** acquisition routine, in a separate worker thread.

### Installation (on Avalon / Linux)

Keep your v3.19 folder as a fallback, and extract the v3.20 ZIP to its own
folder. In your existing Python virtual environment:

```bash
source ~/venvs/lunar-flash/bin/activate
python -m pip install -r requirements.txt
python lunar_viewer.py
```

Dependencies include **PySide6** and **SciPy**. The existing SDK, Ekos,
and camera configuration remain unchanged.

### Recommended first test

1. Open **MOON DETECTION**. At **Phase source for automatic geometry**, leave
   **Automatic from capture UTC**, or choose **Manual Moon age (days)** and set
   the actual lunar age. The UI displays the estimated illuminated fraction and
   a small illustrative phase silhouette (not the actual camera orientation).
2. Set a reasonable ROI containing the Moon, then click **Auto-find Moon
   geometry**. During acquisition, the program tries shorter exposures and
   gain settings to obtain an unsaturated or minimally saturated bright limb.
   Camera frame data are analyzed separately from the high-speed flash worker.
3. Inspect the resulting red circle and orange line, especially at the horns.
   Weak but repeatable phase fits may appear as an **unapproved provisional**
   orange curve rather than a straight-line placeholder. Manually correct it
   and explicitly press **Approve manually adjusted boundary**.
4. Lock geometry after inspection. Only then increase the science exposure or
   gain; your approved circle radius/terminator shape are retained. If a new
   saturation halo makes center tracking uncertain, the application pauses
   correction rather than adopting an unverified center.
5. For initial v3.20 trials, **leave automatic mount tracking off** and check
   the overlay manually. Only enable tracking after it has reliably reacquired
   and independently verified the actual limb at the science exposure.

### Scientific and safety limitations

- UTC phase is computed from an **approximate offline lunar ephemeris**, not a
  high-precision topocentric lunar libration model. Enter a manual Moon age when
  the computer's UTC date/time is unreliable. The Moon's projected brightness
  orientation is inferred from the camera image, not predicted from age.
- Phase controls are fixed during a geometry sweep to avoid mixing incompatible
  geometry priors. Moon age describes the physical phase, **not** the extra
  dark-side safety margin for the flash-search boundary.
- As a protective reference-fit gate, frames with about **6.5% or more** of the
  detected illuminated pixels saturated (>=251 in RAW8) are rejected for the
  *initial* geometry measurement. This is why the automatic exposure/gain sweep
  is essential. It does **not** prevent saturated science exposures after
  manually approved geometry has been locked.
- Poorly supported low-contrast fits, Earthshine-only circle estimates, and
  ambiguous terminators are shown only as provisional review candidates.
  Automatic geometry is **not** permission for unattended guiding.
- The 2 Hz unlocked preview detector still uses the existing fast heuristic;
  it does not run the slower reviewed-lab fitter continually. To use the new
  method, select **Auto-find Moon geometry** before recording.
- The locked-center tracker still has known limitations at very high science
  exposure. Periodic low-exposure absolute position verification has **not**
  yet been implemented.

### Validation

`python -m pytest -q tests` (install `pytest` separately if necessary).
In this release, **79 offline tests passed**, including new checks for Moon
age, coordinate scaling, severe saturation, and provisional phase previews.
Several saved screenshots were also examined. **No physical ASI camera or
Ekos/CEM70 mount test was possible here.**

---

### Earlier v3.18 notes (inherited features)

# Lunar Flash Viewer v3.18 — smooth global lunar terminator and saturation-tolerant tracking

This release builds on v3.17. **The lunar flash detection and event
classification algorithms are unchanged.** The focus is robust Moon geometry
and preserving a manually approved center while tracking a saturated image.

### v3.18: what changed

**Automatic geometry search** now uses a *single smooth projected terminator
ellipse* based on the **shape of the illuminated lunar surface**. The fitted
curvature is constrained by the expected lunar phase at the frame's UTC time;
the orientation comes from the camera image. Rather than tracing crater/mare
edges or applying local corrections at the horns, the fitter compares candidate
illuminated/dark regions to a spatially smoothed image. This eliminates the
artificial hooks that arose from locally bent polylines and uneven ellipse
sampling. The slower global fit only runs during deep geometry acquisition.

- Designed to handle thin crescents, quarter Moon, and gibbous phases with
  adequate brightness separation. A physically visible terminator becomes
  ambiguous extremely close to full Moon and can be unrecoverable under gross
  saturation; those frames must not be approved for unattended geometry
  acquisition. Refit at a short exposure, then retain the locked geometry.
- The ordinary unlocked Moon-detection worker also projects any acceptable
  candidate terminator onto a single smooth conic (rejecting short crater-sized
  arcs); the slower deep fitter uses the image-wide illuminated-region model.
- Uniform angular sampling prevents artificially large near-horn polyline
  steps. The **Push entire orange line** control changes the conic curvature
  smoothly instead of using a sine-squared endpoint taper. Draggable control
  points remain available for intentional local edits.

**Locked geometry under extreme exposure:** When image-based saturated-rim
registration cannot initialize, the detector now also attempts a tight
fixed-radius bright outer-limb fit. Its initial exposure-dependent apparent
center offset is *not* treated as actual Moon motion. Two consistent frames
establish an offset relative to the manually approved circle; subsequent
frames measure translation relative to this baseline. The ordinary trusted
center guard, consecutive-frame checks, and mount-pulse verification still
apply. A failed or inconsistent measurement must hold the center and pause
mount commands rather than move the circle on unreliable evidence.

**Known limits / observing workflow:**

1. Begin at a short/moderate exposure so the illuminated region and the
   terminator have distinguishable brightness. Use **Auto-find Moon geometry**.
2. Inspect and, if necessary, manually adjust the circle and orange boundary.
   Lock/approve the geometry. The shape and manual edits remain frozen.
3. Increase science exposure/gain. The automatic tracker should only measure
   *center translation*. It must not automatically change the radius or
   orange boundary because the illuminated crescent is now saturated.
4. Keep the mount supervised while testing v3.18. **Do not yet rely on this
   version for unattended guiding**; occasional short-exposure reference frames
   will still be required for a stronger absolute-position verification.
5. Check both **Camera FPS** and **Analysis FPS**: the image-wide model is
   not used in the fast science-frame loop.

### Tests

Run `python -m pytest -q tests` (requires `pytest` in your environment).
The v3.18 suite includes low-noise and clipped synthetic Moons from roughly 7%
to 92% illumination, smooth-conic/no-horn regression tests, and bright-halo
relative-center checks. Automated tests do not replace live ZWO/Ekos testing.

---

# Lunar Flash Viewer v3.17 — geometry stability and orange-line endpoints

This is a **targeted safety update** to the v3.16.1 application; the actual
flash detection/classification algorithm is unchanged.

- **Avoid slow red-circle drift:** same-exposure saturated-rim registration is
  now confined to the neighborhood of the locked *outer* limb, with a tighter
  cumulative travel limit from the user-approved center when there has been
  no independently verified mount pulse. Large unverified shifts are **held**
  rather than changing the red-circle position. Once mount movement is
  verified, the usual calibration/guiding code can re-anchor the reference.
- **Cross-check registration:** registration must find evidence of a real
  illuminated outer rim at the proposed new position, not merely a successful
  phase-correlation peak.
- **Smoother orange-line endpoints:** both the phase-model local refinement
  and the user-controlled global orange-line push now use a zero-slope taper
  at the horns, avoiding the hooked segments visible in some screenshots.
- **Tracking diagnostics:** the session JSON now includes up to 400 recent
  locked-center decisions (source, center, rejection reason, and whether the
  mount was calibrating/guiding), plus commanded mount pulses. Share this if
  a position starts wandering.
- **Science exposure warning:** the physical terminator does not move with
  increased exposure. Overexposed terrain and glare may extend beyond the
  approved orange line; use the existing global push and local point editing
  to define a safe *flash-search exclusion boundary*. This release does not
  claim to infer true lost detail from saturated pixels.

**Tradeoff:** the tighter drift guard can pause guiding if the Moon drifts too
far without a verified mount correction. It is intentionally conservative:
reacquire the Moon, use a shorter calibration pulse or manually approve a new
center instead of letting a possibly erroneous fit move the telescope.
Use a generous ROI until mount calibration is complete.

**Testing:** non-hardware regression tests, synthetic shifted scenes, syntax,
ZIP validation. A real CEM70/ASI2600MM observing test is still required.

---

# Lunar Flash Viewer v3.16.1 — startup hotfix

**Fix:** v3.16 could crash while constructing the main window:

```text
AttributeError: 'MainWindow' object has no attribute 'detector'
QThread: Destroyed while thread '' is still running
```

The mount-backend initialization ran before the Moon-detection worker had been
created, but attempted to reset that worker's calibration flags. v3.16.1 moves
mount initialization after detector creation, defends against early Qt backend
selection signals, and starts the flash worker only after the GUI and mount
backend are initialized. No camera, Moon-fitting, calibration, or flash analysis
algorithms have been modified.

**Tested:** Python syntax, initialization-order regression test, and existing
non-hardware unit tests. Physical ZWO and Ekos startup should be verified on Avalon.

---

# Lunar Flash Viewer v3.16

### v3.16 — More reliable Moon reacquisition during mount calibration and readable status messages

### Why mount calibration previously lost the Moon

In v3.15, saturated-limb registration compared the camera image against the
**initial** reference frame for the entire N/S/E/W calibration. Every
intentional mount pulse moved the Moon a little farther from that original
reference. After several pulses, their *cumulative* displacement could exceed
the registration limit even when each individual pulse was valid. The Moon
would then be reported lost and the calibration would stop.

v3.16 changes the procedure:

- **Rebase after each verified pulse:** After a fresh, independently verified
  post-pulse position passes the calibration displacement limit, the detector
  constructs a new registration reference at that accepted lunar center. The
  next pulse is measured relative to the most recent verified reference,
  rather than the beginning of calibration. Camera exposure/gain and the
  user-approved red circle/orange boundary remain unchanged.
- **Calibration-only wider search:** The registration may test a larger
  displacement during calibration than during science monitoring. If it loses
  the saturated rim, it also attempts a wider dark-limb/bright-limb search
  (up to about 130 pixels, depending on disk radius) and requires a separate
  subsequent frame before accepting the candidate.
- **Safer confirmations:** A successful fit must still pass the trusted-center
  guard, independent lunar-rim verification when geometry is locked, and the
  GUI's one-pulse displacement limit. The search is wider, **not** an excuse to
  authorize arbitrary jumps or repeated mount movements.
- **More time to reacquire:** A post-pulse search can take up to 10 seconds,
  and the complete 12-step calibration has a 180-second timeout. Calibration
  stops rather than continuing if the Moon cannot be confidently recovered.
- Recovery and extra search work are limited to **mount calibration**, not the
  ordinary 40-FPS flash-analysis pipeline. After calibration, the normal
  conservative tracking limits are restored.

### Readable messages

- The left sidebar starts wider and can be resized by dragging the separator
  between the controls and the image. The minimum width accommodates most
  control labels.
- Moon-detection, mount, automatic-geometry, tracking, and flash status labels
  now wrap onto multiple lines and support text selection/copying.
- Calibration displays that it is searching for the Moon and the approximate
  remaining per-step reacquisition time, rather than leaving a cryptic
  truncated status.

### Test and safety notes

With the Moon already in the field, choose a ROI that leaves enough room for
intentional calibration pulses. Start with short 50 ms pulses and supervise
initial testing on the CEM70; use a generous ROI if the Moon is near an edge.
The program still stops calibration if it measures an excessive displacement
in one pulse. A large search range cannot recover a disk that has actually
left the camera ROI.

Automated tests include a simulated sequence of **12 saturated-limb mount
pulses**, independent rim confirmation, re-establishing a reference after a
confirmed recovery, rejection of an implausible large jump, and all prior
regressions. These are **offline tests**: camera hardware, Qt controls and
real mount pulses have not been tested in this environment.

### v3.15 — Stable center detection on heavily saturated Moon images

This release addresses **"CENTER HELD" / "independent Moon verification unavailable"** after increasing exposure or gain while geometry is locked. The problem is that the absolute position of a brightness threshold on an overexposed limb is *exposure-dependent*; repeating a dark-limb or bright-halo fit can return biased centers or fail safety verification.

### New exposure-stable registration

- If substantial clipped lunar terrain is present, the locked-geometry tracker now uses the **outer lunar limb as a reference image** and measures its displacement by phase correlation of *gradient images in a narrow annulus*. It does not refit the Moon or copy the halo-derived center.
- The first frame at the new camera setting creates a reference using the **previously approved physical center**. The next frames measure actual image translation relative to that reference. Changes in the brightness of the halo cannot by themselves shift the fitted red circle.
- A fresh measurement also requires a **long coherent illuminated outer-rim edge** in the current frame. Frame-to-frame registration response, plausible displacement bounds, the existing trusted-center multi-frame guard, and mount-pulse direction verification all remain required for guiding.
- A camera exposure/gain change resets the registration reference and briefly pauses verification while the camera settles. ROI changes similarly establish a fresh ROI-local reference without changing the approved sensor-coordinate geometry.
- The program still uses the existing dark/bright limb selector for minimally saturated frames. The transition uses hysteresis so modest saturation changes do not repeatedly switch methods.
- The GUI reports `geometry locked, SATURATED outer-limb registration` when this method is active. It reports a temporary unverified/stale state during reference acquisition. **No mount correction is allowed from an unverified position.**
- The verified, user-approved circle radius, orange boundary shape, manual orange-line adjustments, and flash detection/classification are unchanged.

### Testing and limitations

All 46 offline regression tests passed, including synthetic saturated and shifted moons, an absent dark limb, a blank-frame rejection, exposure reset, ROI crop, and trusted-center jump rejection. I also tested the registration on the user's November 20 saturated application screenshot (cropped to its lunar viewport), including artificially shifting that screenshot. These tests do **not** prove live camera or mount performance; the screenshot includes display overlays, whereas live camera frames do not. The camera acquisition, flash-classifier and mount drivers are otherwise unchanged.

**Important:** A saturated frame can reveal **relative image motion** even when it cannot reveal the exact physical limb from its brightness values. This method therefore relies on a previously validated circle and should not be used as a substitute for initial geometry acquisition. If the moon is already far away from the trusted circle before a new exposure/gain reference is acquired, the software must pause rather than guess where it moved. Periodic short-exposure reference frames remain a good future solution for that case.

### v3.14 — Geometry-search cleanup fix, orange-line push, and local fitting

### Fixes for the reported terminal exceptions and disabled ROI selector

The v3.13 automatic-geometry cleanup code called `self.high_speed_supported`
without initializing that field. That raised `AttributeError` **both when the
exposure search failed and when a proposed fit was accepted**. Because the
exception occurred before the ROI controls were re-enabled, `Select ROI (drag)`
and `Full sensor / Reset ROI` could remain disabled after geometry acquisition.

This version initializes the high-speed capability field, keeps it in sync with
the SDK readback, and restores the ROI buttons immediately upon leaving the
search, regardless of success or failure. The rest of the GUI is then restored.
The ROI selector remains usable after locking geometry; changing ROI at the
same binning preserves the approved radius, orange line, and mount calibration
as in earlier versions.

### Manual full-curve push

After checking **Lock Moon geometry**, a signed **Push entire orange line
(− bright / + dark)** control becomes available. Increase it to move the
entire curve into the dark hemisphere, or decrease it to move toward the bright
side, in increments of 0.5% of the locked lunar radius. The dark-side direction
is inferred **from the actual camera preview when geometry is locked**, not from
whether the curve bends to the left or right. If the illuminated side cannot be
identified, the control rejects the move rather than guessing.

This operation smoothly deforms the entire curve, tapering the displacement to
zero at the two horn endpoints. The endpoints stay on the circle; invalid
shifts are rejected. The old **Edit orange boundary (drag cyan points)**
controls still work and can be used after a whole-line shift. `Reset circle /
orange edits` restores the original locked geometry and sets the shift control
back to zero. ROI crops preserve the relative curve, including manual edits.

**Safety:** The edit updates the *actual locked flash-search boundary*, not just
the preview overlay. Flash background evaluation is reinitialized after a
change. This does not by itself establish a fresh Moon-center measurement;
existing calibration/guide verification requirements are unchanged. Moving
the boundary toward the bright side can increase false positives, so inspect
it carefully before leaving the system unattended.

### More conservative local terminator refinement

The slow, phase-constrained geometry-acquisition fitter can now make a small
local correction where the camera frame contains a coherent dark-to-bright
transition across much of the predicted terminator. The global curvature is
still constrained by the UTC lunar phase; individual dark maria and bright
craters are rejected as outliers and adjustments are limited to about 5.5% of
the lunar radius. If the measured transitions are inconsistent or too weak,
the algorithm retains the existing phase model. This code runs only during
*slow acquisition*, not on each fast survey frame.

**Testing:** 40 offline tests cover the previous geometry, tracking, and
trusted-center checks plus the new orange-line push and both geometry cleanup
paths, including the previously missing `high_speed_supported` attribute.
Camera/GUI operation has **not** been tested against real hardware. Please
supervise the first run, especially automated mount corrections.

### v3.13 — Stop runaway circle-center drift after geometry lock

This release fixes a safety failure in v3.12: once a dark- or bright-limb
matcher returned a center, the program **immediately replaced its search origin
with that new result**. When the saturated bright halo was systematically
mislocated, repeated small errors could walk the red circle away from the Moon
and cause unsafe mount corrections.

v3.13 adds `trusted_center.py` and a **trusted-reference gate** to the existing
locked-geometry worker:

- **The center manually validated (or initially locked) is retained as an
  absolute sensor-coordinate anchor.** Cropping the ROI never resets this anchor.
- Candidate center movements must be verified on separate frames. Small stable
  measurements are accepted immediately after the first confirmation, to avoid
  disabling flash analysis on alternating frames. Larger moves or switches
  between dark and bright limbs require additional confirmation.
- **Cumulative, uncommanded displacement is limited to 2% of the frozen lunar
  radius (minimum 9 pixels)** and each step is separately bounded. A succession
  of 1-pixel biased detections can no longer push the circle indefinitely.
- After exposure/gain changes, the existing center is held; at least three
  consistent new-frame measurements are needed before movement is permitted.
  Neither exposure/gain changes nor a new limb source can silently reanchor
  the physical geometry.
- A large position disagreement or a biased bright/dark mode switch produces
  **`CENTER HELD`** in the Moon Detection status. The previous verified circle
  stays drawn, the suspect result is marked stale, and mount guiding and flash
  geometry validation do not use the rejected measurement.
- Real **mount pulses** temporarily expand the allowed movement, with a separate
  confirmation step. In calibration and automatic guiding, the persistent
  anchor is advanced only **after** the existing mount-response validation
  succeeds; failed or timed-out pulses do not promote a new anchor. Deliberate
  manual mount jogs are confirmed on successive frames.
- The radius, manually edited orange line, dark/bright limb detection methods,
  camera capture, and flash detection/classification routines remain unchanged.

**Operating note:** This release deliberately fails closed. If the Moon drifts
more than about 2% of its radius *without a verified commanded mount move*,
tracking will pause instead of following it. If you deliberately recenter or
reposition the Moon, manually validate its center again (or unlock and relock)
to establish a new reference. This is safer than chasing a misleading saturated
edge, but it does not yet use occasional short-exposure calibration frames.

**Verification:** Offline unit tests cover gradual biased drift, false
bright-limb switching, exposure/gain transitions, two-frame consistency,
manual re-anchoring, mount-pulse confirmation, timeouts, and blank/invalid
measurements. The complete application has not been tested with a live ZWO
camera or CEM70; supervise its first guiding session.

### v3.12 — automatic dark-to-bright limb fallback for LOCKED geometry

This update fixes the failure that occurs when you lock and manually edit a
valid Moon circle, then increase exposure/gain until the dark (Earthshine) limb
is no longer measurable. The previous tracking code unconditionally rejected
the saturated bright outer limb. **v3.12 preserves the locked radius and any
manually edited orange boundary, and changes only the measured center.**

**Center tracking modes**

- **Dark outer limb** (preferred): continues using the noise-adaptive dark-limb
  measurement when it is supported by a real edge.
- **Bright outer-limb fallback**: if the dark limb fails, measures the *outer*
  illuminated lunar arc at the existing locked radius (not the interior
  saturated patch). Two separate frames must agree before the alternative
  measurement can be trusted for guiding or flash analysis.
- **Safe pause/reacquisition**: if neither source is reliable, retain the drawn
  overlay but flag it stale; Ekos/ASCOM corrections and flash searching cannot
  use a stale lunar center. A lost position triggers a bounded, wider search
  with independent confirmation on the following frame.

The active method appears in the Moon status as **dark outer limb tracked** or
**BRIGHT outer-limb fallback**. The selection has **hysteresis** to avoid
oscillating between limbs. While bright fallback is in use, the dark limb is
probed every ~2.2 seconds, or immediately after a manual exposure/gain change.
Switching back to the dark limb requires two consistent measurements and
agreement with the contemporaneous bright-limb center.

**Safety:** Locking or manually approving an overlay does not by itself prove
its live center. Mount tracking still requires a fresh, independently checked
measurement and checks that mount pulses produce the expected movement. Do not
leave guiding unattended until this new mode has been verified on your mount.
The bright-limb fallback may be biased by extreme atmospheric bloom and will
pause if it cannot detect an extended coherent outer rim.

**Testing:** Added synthetic saturated-limb measurements, blank/uniform-image
rejection, forced dark-limb retries after settings changes, two-frame mode
confirmation, and switching hysteresis tests. No changes to acquisition,
flash classification, or event writing. Hardware behavior not yet validated.

### v3.11 — UTC lunar-phase-constrained geometry acquisition

The initial automatic deep search now uses an **independent estimate of the
Moon's illuminated fraction**, calculated offline from its acquisition UTC
clock time. In a gibbous phase, a nearly straight chord is not a physically
plausible terminator: the curve must bow toward the dark hemisphere.

- During **Auto-find Moon geometry**, the full disk circle still comes from
  the bright outer lunar limb at deliberately modest camera exposure.
- A new phase-aware search (`phase_geometry.py`) estimates the *orientation*
  from the actual bright lunar side and fits an ellipse-like terminator. Its
  *curvature* is constrained by the approximate UTC lunar phase, avoiding
  falsely accepting a straight line merely because it crosses the strongest
  texture/brightness gradient in a gibbous image.
- The fit is evaluated across a broad range of points rather than against a
  small crater or patch. Candidate curves need a consistent illumination
  transition, and the multi-frame consensus also checks **agreement between
  the boundary shapes**, not just agreement on lunar circle center and size.
- When the physical curvature cannot be supported by enough image evidence,
  or when the capture UTC is unavailable, the deep fit produces a **provisional
  circle-only proposal** for manual editing. It does not automatically certify
  the old unphysical orange line.
- The status area displays the predicted illuminated fraction (when reliable
  UTC is available). The saved geometry JSON includes the approximate phase,
  proposed boundary method and multi-frame stability statistics.

**This is not a finished unattended mode.** You must still inspect and accept
or manually adjust the geometry. The new UTC phase estimate is approximate:
its low-order analytic ephemeris is a broad constraint rather than a high
precision astronomical model. Check the observatory PC's UTC clock before
using the automatic fit. The camera's on-sky rotation is still inferred from
image intensities and may be ambiguous under adverse conditions.

**Workflow:** Start with a generous ROI, run Auto-find Moon geometry, check
that the estimated illuminated fraction matches the apparent lunar phase,
then review the proposed red circle and orange curve. Accept it if accurate.
Otherwise accept the provisional circle and manually adjust and approve the
boundary. Never trust an ambiguous fit for unattended mount corrections.

**Scope:** Only initial automatic acquisition is modified. The normal locked
center-only limb tracker, mount safety checks, fast flash detection,
classification, event metadata and camera SDK controls are unchanged.

**Verification:** 15 offline automated tests, including rejection of a
straight half-Moon chord at the November 20, 2026 waxing gibbous phase, and a
synthetic noisy/albedo-variable gibbous Moon. The supplied screenshot also
produced a curved candidate close to the visible terminator, but it includes
previous overlays and is not a substitute for testing a clean RAW frame.
The physical camera and GUI have **not** been tested in this environment.

### v3.10 — gibbous Moon geometry and independent manual locking

This update addresses the v3.9 failure seen on a gibbous Moon: the red circle
was approximately correct, but the automatic orange boundary was a tiny arc
following a bright lunar feature instead of the real terminator.

### More reliable initial fitting

- **Rejects local crater arcs.** The deep-fit orange boundary must span at least
  1.55 times the Moon's radius between its two endpoints and cover a substantial
  disk-wide chord; the older check merely ensured it stayed inside the red circle.
  This stricter criterion is used only during automated acquisition, so it does
  not interfere with manually shaped curves in the ordinary detector.
- **New disk-wide gradient fallback.** When the automatic terminator is rejected
  or absent but the red-circle fit is usable, a second routine smooths the lunar
  image, determines the dominant illumination direction, and searches a
  projected great-circle/ellipse-like terminator spanning the disk. It searches
  for coherent brightness changes across many cross-sections instead of
  fitting a small local bright patch. This is especially useful for half/gibbous
  Moon frames. The result is still a PROPOSAL that you must inspect.
- **Circle-only proposals.** If the boundary remains untrustworthy but at least
  four of six images agree on the radius and center, the program proposes the
  circle with a straight **placeholder** orange line for you to edit. It never
  silently treats this placeholder as a verified scientific search boundary.
  If even the circle cannot be fitted, acquisition ends without locking, but
  the manual lock option remains available.

### Manual geometry locking at any time

The **Lock Moon geometry** checkbox is now available whenever the camera is
ready and Moon detection is enabled, even after a failed deep search or when
only a circle was fitted. If no trustworthy boundary exists, a provisional
full-disk circle/line template is offered. You can then:

1. Drag the red circle to the lunar center using **Move locked red circle** and
   **Validate manually positioned circle**.
2. Adjust **Locked circle radius**. Provisional geometry permits a wider radius
   adjustment than the normal ±35% locked-radius safeguard.
3. Check **Edit orange boundary (drag cyan points)** and reshape the line. The
   two endpoints remain constrained to the red disk circle.
4. Press **Approve manually adjusted boundary** to accept the resulting mask.

**Safety:** Provisional geometry is visibly marked and CANNOT drive mount
corrections or enable flash evaluation. Manual approval permits further use
but does NOT itself count as a fresh lunar position measurement: locked-limb
tracking must reacquire the Moon before flash analysis or guiding can use it.
Mount calibration and profile optimization are not automated in this version.

### Offline checks

Ten Python unit tests cover the original setup workflow, rejection of a
synthetic crater-sized terminator, disk-wide fallback on a synthetic gibbous
Moon, multi-frame circle-only proposals, and manual template validation.
The separate supplied screenshot was also inspected and the new offline
geometry fit produced a disk-spanning line rather than the small local arc.
The screenshot contains drawn overlays, not original camera pixels: real-data
results may differ. The GUI and ASI/CEM70 sequence still require live testing.

---

### v3.9 — automatic geometry acquisition (first stage of unattended setup)

This release adds a **supervised, automated initial geometry acquisition** workflow.
It keeps the **existing v3.8 flash detector/classifier, high-speed readout,
manual geometry editor and mount safeguards** unchanged. The setting search is
separate from scientific flash detection and does not move the telescope.

### Quick workflow

1. Connect a ZWO camera, choose an ROI **large enough to contain the lunar disk and its outer illuminated limb**, and use RAW8 (the standard setting) for the first test. Camera connection and normal preview still work as before.
2. Under **MOON DETECTION**, click **Auto-find Moon geometry**. The program temporarily disables flash monitoring, mount drift correction and manual camera-setting edits. It starts at the camera's **minimum gain** and short exposures, increasing exposure until the lit region is bright but has little clipping. It considers higher gains only if no usable low-gain fit is found.
3. It runs a **separate background worker**, so the camera's video stream is not blocked by the multi-frame fit. Each exposure/gain candidate is sampled twice; highly clipped frames are penalized, not treated as better limb evidence. The initial circle comes from the **illuminated outer limb**, not the dark-limb tracker used later at science exposure.
4. The selected camera setting is checked against **six independent frames**. At least four geometrically consistent fits are required. The proposed red circle and orange curve are displayed along with their center/radius scatter and a **heuristic stability score** (not a scientifically calibrated confidence probability).
5. Inspect the overlay, and select **Accept proposed geometry and lock** or **Cancel geometry acquisition**. Accepting uses the existing locked geometry and fast center-only tracker. You may then correct the red-circle position and orange boundary using the manual controls from v3.4/v3.6. Canceling restores your initial exposure and gain. The acquisition can be repeated if the fit is unsatisfactory.
6. Mount calibration and science settings can then be chosen **manually**, just as in v3.8. If you increase gain/exposure substantially, the existing locked dark-limb tracker must reacquire a fresh center before guiding or flash evaluation proceeds.

### Diagnostic files

After a proposed fit, three files are written to the event output directory:

- `geometry_<UTC timestamp>.json`: exposure/gain trial statistics, bright-region clipping estimates, final consensus circle and sampled orange boundary;
- `geometry_<UTC timestamp>_preview.png`: the exact **8-bit preview** used for the last verification frame (not a scientific RAW exposure);
- `geometry_<UTC timestamp>_overlay.png`: that preview with the final red circle/orange line rendered.

These will be especially valuable for fine-tuning the algorithm against actual lunar recordings. The standard session JSON also records any accepted automatic geometry and a short history of acquisition attempts.

### Safeguards, limitations, and next stages

- The mount is **never automatically calibrated or moved by this new procedure**. Any existing drift correction is switched off. Starting the search during an active mount pulse/calibration is blocked. Do not rely on this release for unattended telescope operation yet.
- A proposed fit is **not automatically trusted** for guiding. It requires user acceptance and then a fresh lunar-center detection. The stability score measures **repeatability**, not absolute correctness; a consistently biased bright-limb fit may still need manual correction.
- Changing the camera ROI or binning during acquisition is blocked in the GUI. Acquisition can be canceled at any stage. Exposure/gain are restored on cancel; when accepted, the low-saturation **geometry-acquisition** settings remain until you change them.
- A fit may fail with thin crescents, clipped lunar edges, clouds, or insufficient contrast. Try a wider ROI or different camera settings and include the diagnostic JSON/PNG when reporting a failure.
- **Not included yet:** automated mount calibration, Faint/Bright/Balanced science-profile optimization, artificial-flash injection/recovery experiments, unattended state machine, and automatic switch to highly saturated science exposures. Those are intentionally later stages so this first geometry step can be validated on actual Moon data.

### Offline tests

```bash
python -m unittest discover -s tests -v
```

These tests exercise the exposure/gain plan, clipping measurement, multi-frame agreement and rejection of inconsistent geometry without a camera. Linux/Windows/macOS live acquisition remains subject to their respective ZWO SDK installations and will need on-sky testing.

---

### v3.8: locked-geometry dark-limb acquisition

When geometry is locked, an overexposed crescent can cause the old fixed-contrast dark-limb tracker to reject genuinely visible but faint Earthshine. v3.8 adds a lightweight **noise-adaptive dark-limb center measurement**, using the user-approved fixed circle radius and only the hemisphere opposite the saturated region. The tracker compares a coherent arc of samples around the expected position with control rings and refuses to certify the previous position without fresh signal. The existing two-frame wide-search recovery and mount pulse verification remain active. ROI translations, mount safeguards, camera recording and flash classification are unchanged. A more conservative legacy fallback is retained.

This version has been checked using synthetic lunar frames and available example screenshots, but is not yet tested on an actual camera/mount.

---

# Lunar Flash Viewer v3.7 — Faster dark-limb tracking and safe reacquisition

This update addresses two problems observed in v3.6 with severely saturated lunar images: (1) the analysis FPS drops periodically during center measurement, and (2) locked Moon geometry sometimes reports "limb lost" even though the dark lunar limb is visible.

### What changed

- **Faster center search:** the fixed-radius dark-limb routine evaluates trial centers in batches with NumPy instead of making two OpenCV `remap` calls for every candidate center. It retains the narrow sampling ring and avoids scanning the full frame on normal frames.
- **Recovery after lost lock:** after two unsuccessful local detections, a wider search (up to 85 ROI pixels) tries to reacquire the **dark outer limb**, keeping the user-locked Moon radius and orange curve unchanged. The wide search runs only when tracking is lost, with a cooldown rather than on every frame.
- **Two-frame safety requirement:** the wide search only proposes a center. The candidate must be confirmed by a fresh subsequent frame before the geometry becomes valid for flash detection or mount control. While recovering, the last overlay may remain visible but is marked stale and mount corrections remain paused.
- **Stronger low-confidence rejection:** the dark-limb center finder rejects weak or poorly supported contrast measurements to reduce misidentification of saturated glare as the true limb.
- **User feedback:** Moon Detection status indicates when dark-limb recovery is pending.

No changes were made to the flash detection/classification algorithms, camera acquisition settings, event writer, or Ekos/ASCOM mount-pulse implementation.

**Important:** a screenshot containing the drawn red and orange overlays is not a substitute for raw camera data, so performance tests with the provided screenshots are only provisional. v3.7 has been syntax-checked and exercised on saved images, but not tested with a live camera or mount. **Supervise the first CEM70 tracking test**; if the Moon cannot be confirmed, the program will pause rather than move the mount.

---

# Lunar Flash Viewer v3.5 — safer Moon recentering

**Safety changes (relative to v3.4):** Automatic mount corrections now require an independent, wider-range measurement of the Moon's limb *and* agreement across two recent frames. After each correction, the program reacquires the Moon and checks that the observed displacement agrees with the calibrated pulse direction and has not substantially increased the centering error. Only **one short pulse at a time** is permitted; another pulse cannot be issued until verification succeeds. The tracker stops and requires manual re-enabling if it detects opposite-direction motion, substantially worsening error, two pulses without progress, or failure to reacquire within six seconds. A stale center is never sufficient for another pulse.

The independent verification runs in the existing Moon-analysis worker, not the camera acquisition thread. A weak or strongly cropped limb may prevent guiding; the correct action is then to enlarge the ROI, improve contrast, or recalibrate rather than allowing unverified corrections. The flash detection/classification code remains unchanged.

**Important:** These changes have been tested without a connected physical mount. Verify the corrected-direction and stop behavior with the CEM70 supervised, using small pulses. Mount safeguards reduce risk; they cannot guarantee correct pointing in every circumstance. Use the physical mount stop if it moves unexpectedly.

---

# Lunar Flash Viewer v3.5 — Cross-platform (Linux / Windows / macOS)

v3.3 extends the **working v3.2 ZWO ASI camera and flash-analysis application**, preserving dark-limb Moon detection, geometry locking, high-speed ADC mode, exposure/gain/temperature, event PNG + JSON recording, and session summaries.

### Platform and hardware support

| Feature | Linux | Windows | macOS |
|---|---|---|---|
| ZWO ASI USB camera (native SDK) | Yes* | Yes* | Yes* |
| Multiple ZWO camera selection | Yes | Yes | Yes |
| Ekos/KStars D-Bus mount | Yes | No | No |
| ASCOM Alpaca telescope PulseGuide | Yes | Yes | Yes |
| ASCOM COM telescope PulseGuide | No | Yes | No |
| No mount, camera-only detection | Yes | Yes | Yes |

`*` Requires the vendor's platform-specific ZWO native SDK library, compatible USB drivers, and appropriate device permissions. macOS support is **source-level compatibility only and has not been hardware tested**. Windows COM and Alpaca guiding have **not been validated with a physical mount**. There is no bundled SDK or installer.

**Other camera manufacturers:** Player One and ToupTek are **not enabled** in this release. Their native SDKs and acquisition APIs differ from ZWO's; silently pretending they are interchangeable would put event acquisition at risk. A future release can add separate camera adapters while keeping the flash-analysis and detection code untouched.

### Install

Python 3.10+ recommended (64-bit), compatible with your camera SDK.

```bash
python -m pip install -r requirements.txt
```

For ASCOM COM on Windows, also run:

```powershell
py -m pip install pywin32
```

For Windows, install ZWO's Windows drivers and SDK; for Linux/macOS install ZWO's SDK for that platform. Set the full path to the native SDK library in **ZWO_ASI_LIB**.

**Linux:**

```bash
export ZWO_ASI_LIB=/path/to/libASICamera2.so
python lunar_viewer.py
```

**Windows PowerShell:**

```powershell
$env:ZWO_ASI_LIB = 'C:\path\to\ASICamera2.dll'
py lunar_viewer.py
```

**macOS:**

```bash
export ZWO_ASI_LIB=/path/to/libASICamera2.dylib
python3 lunar_viewer.py
```

The program searches a few common native SDK paths automatically, but an explicit path is more reliable. macOS SDK loading may additionally require a `libusb` dependency and native-library permissions.

### Startup camera selection

On startup, the program enumerates connected ZWO cameras. If there are **two or more**, a chooser shows all detected camera indices and model names. If there is one, it is selected automatically. For unattended operation:

```bash
python lunar_viewer.py --camera 1 --bin 2 --width 1504 --height 1400
```

The current camera interface remains ZWO-only. A camera chosen at startup remains selected for that session.

### Mount controller selection

The **MOUNT / TRACKING** sidebar now has a protocol selector:

- **Ekos D-Bus** (Linux): Existing tested CEM70 mount code and its verified `slewRate` property. Ekos slew speed slider operates only here.
- **ASCOM COM** (Windows): Enter the telescope driver's **ProgID**, such as `ASCOM.Simulator.Telescope`. Requires ASCOM Platform, the telescope driver, and `pywin32`.
- **ASCOM Alpaca** (all platforms): Enter a telescope server URL such as `http://192.168.1.40:11111/0`. The optional `/0` suffix is the Alpaca telescope device number; default is 0. Requires a working Alpaca telescope server accessible from this machine.
- **No mount**: No mount connection or guiding; lunar detection, flash analysis and recording continue as usual.

Both ASCOM backends use the telescope's **PulseGuide** method and verify `CanPulseGuide` before enabling mount calibration. ASCOM uses the driver's configured *guide rate*; the Ekos/CEM70 slew-rate slider is intentionally disabled for ASCOM. The application recalibrates pixel-to-guide-pulse response for every new mount backend. The **N/S/E/W calibration**, lock target, drift correction and ROI-lock coordinate translations continue using the existing shared tracking math.

**Safety:** Real guide directions depend on mount settings, meridian side, and driver implementation. Calibrate carefully and verify manual N/S/E/W motion at low pulse durations before enabling automatic drift correction. The STOP button requests ASCOM `AbortSlew`, but some telescope drivers do **not** interrupt an active `PulseGuide` using `AbortSlew`. Use your mount's physical emergency-stop procedure if required. Do not leave experimental guiding unattended.

### Unchanged v3.2 capabilities

- Saturated-crescent Moon and terminator detection; dark-limb-priority center fitting; optional geometry lock
- ROI crop preserves mount calibration/lock at unchanged binning
- RAW8 and RAW16 acquisition, ZWO Bin1/Bin2, high-speed readout where supported
- Camera sensor temperature, exposure/gain, cooler telemetry, trigger-frame metadata in each event's JSON
- Flash classification, pre- and post-event RAW PNG recording, missed-frame counters, UTC session report

### Testing

- Python syntax checked on the package.
- ASCOM Alpaca connect, `canpulseguide` verification and N/S/E/W pulse request format were checked using a local synthetic HTTP telescope server (no telescope was moved).
- Camera selection and Windows COM backend are not physically tested. Linux Ekos behavior is inherited from v3.2 but should be regression-tested on your CEM70.

### v3.4 — manual locked geometry editing

After automatic fitting produces a plausible circle and orange search boundary, check
**Lock Moon geometry**. The MOON DETECTION section then enables:

- **Locked circle radius (ROI pixels)**: adjust the lunar circle radius directly
  (arrow keys change it by 1 pixel). The orange boundary scales with the radius
  so its endpoints remain attached to the lunar circle. Radius changes are
  limited to ±35% of the initially locked radius; very large changes indicate
  that refitting would be safer.
- **Edit orange boundary (drag cyan points)**: nine cyan control points appear
  along the orange curve. Drag a point to make a smooth local adjustment;
  endpoints remain constrained to the circumference of the red circle. The
  program checks the resulting curve against the disk geometry before accepting
  it. A rejected edit automatically restores the last accepted curve.
- **Reset circle / orange edits**: return to the geometry captured when you
  first checked Lock Moon geometry.

Circle and curve edits are preserved when the Moon center drifts or the ROI is
cropped at the same binning. The saved manual geometry is translated with the
tracked center. Unlocking reverts to automatic fitting, and changing binning
requires a new lock. Manual controls are disabled unless geometry is locked.

**Safety:** While a control point is actively being dragged, flash detection is
paused; it resumes using the edited search geometry after the edit is committed.
Manual adjustment does not override the requirement for fresh Moon-center
measurements: stale geometry cannot drive mount corrections or valid flash
analysis. The orange line is a conservative *search exclusion boundary*, not
necessarily an exact physical terminator. Keep it on the dark side of saturated
lunar terrain to reduce false detections. Visual inspection is essential.

**Compatibility:** v3.4 retains v3.3's ZWO camera choice, platform-specific
SDK loading, Ekos/ASCOM backends, event recording, session reports, and the
existing automatic Moon detection and flash classification algorithms. The Qt
GUI was syntax-checked and geometry edits were tested without camera hardware;
interactive GUI operation has not yet been verified on a live system.


### v3.6 — dark-limb priority and manually validated Moon center

This release addresses saturated crescents that cause the automatic fit to
select an incorrect lunar center despite an approximately correct radius.

- Under strong saturation, **locked-geometry center tracking now uses the dark
  outer limb first**. It does not silently fall back to the saturated bright
  rim when the dark limb cannot be independently measured. Instead the position
  is reported stale and automatic mount correction remains paused.
- **Move locked red circle (drag inside circle)** lets you reposition the red
  circle with the mouse. The orange search boundary translates with the circle
  and retains its shape. The original radius slider and orange edit points
  remain available.
- After moving the circle, click **Validate manually positioned circle** to
  provide a trusted *starting guess* for the next dark-limb measurement, or
  **Cancel manual circle move** to restore the old position.
- Starting a manual edit **turns off automatic drift correction** and pauses
  flash evaluation. Manual validation does not automatically re-enable guiding
  and does **not** constitute a fresh detection: the Moon must be independently
  measured on a later frame before tracking or flash searching may resume.
- Moving the circle does not invalidate the mount's pulse calibration, but
  **Enable drift correction** must be checked again once the Moon has been
  reacquired. Only enable corrections when the lock target is still appropriate.

**Suggested workflow for a saturated Moon:** acquire an initial fit, lock
geometry, activate **Move locked red circle**, drag the overlay until the red
limb matches the faint outer edge of the unlit hemisphere, click **Validate**,
wait for the Moon status to report a measured center, then inspect the circle
and orange curve. Edit radius/boundary if necessary. Only then resume tracking
and flash monitoring. If the dark limb cannot be measured, leave guiding off,
rather than repeatedly nudging the mount from an uncertain position.

The original camera acquisition, Ekos/ASCOM backends, event recording, and
flash classifier have not been changed. The release has been syntax-checked
and the dark-limb detector tested on stored images, but the new PySide6 mouse
interaction and mount guiding have not been tested with live hardware.
