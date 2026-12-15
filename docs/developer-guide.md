# KFDS Detector — Developer and Architecture Guide

> This guide covers the real-time detector in `detector/` (detector version 3.28, formerly *Lunar Flash Viewer*). Paths below are relative to `detector/`. For the offline analysis tool see the [analysis technical guide](analysis-technical-guide.md); for a gentler overview, [How KFDS works](how-it-works.md).

**Audience:** Python developers maintaining the viewer, lunar-geometry acquisition, flash candidate screening or mount guiding.  
**Source:** `detector/` of this repository (detector version 3.28). See the [changelog](../CHANGELOG.md) (top entry) for the changes summarized here.  
**Important:** The code is experimental and includes safety gates specifically added after real observing failures. Preserve them when refactoring.

## 1. Read this first: system invariants

The code is easier to understand if these guarantees are treated as **requirements**, not implementation details.

1. **Acquisition cannot wait for analysis or disk writes.** `CameraThread` acquires images independently. `FlashWorker` has a bounded queue and event saving runs in a separate executor.
2. **Geometry display is not authorization.** A red circle, curved orange preview, or positive fit quality does *not* imply a center is fresh, the boundary is approved, or mount pulses are permitted. `provisional`, `stale`, `mount_verified`, and the tracking evidence must be interpreted separately.
3. **The physical Moon center must be image-verified.** A measured center is checked against an approved reference and multiple fresh frames; it is not blindly adopted from a saturated halo or moved because a mount command was sent.
4. **No back-to-back automatic mount pulses.** Guiding issues at most one pulse, waits for settle and independent post-pulse verification, checks motion direction and whether error improved, and only then considers another pulse.
5. **Geometry and coordinate systems must remain consistent.** ROI crops translate local coordinates; binning changes pixel scale. Only a same-binning ROI change can preserve a mount calibration, and even then re-verification is needed.
6. **Event frames stay native-depth.** GUI preview/downsampled analysis frames are not substitutes for raw acquired frame bytes. Event JSON must carry honest timestamp provenance.
7. **Fail closed under uncertainty.** A stale or provisional search boundary must not trigger flash evaluation, and an unverified center must not trigger mount movement.

These invariants are reflected in `lunar_viewer.py`, `MoonDetectionThread`, `trusted_center.py`, `tracking_evidence.py`, and `flash_detection.py`.

## 2. Repository map

The application is **flat Python modules**, not an installable Python package. Run `python lunar_viewer.py` from its extracted directory (or ensure that directory is importable).

| Module | Responsibility | Functions/classes to start with |
|---|---|---|
| `lunar_viewer.py` | Qt GUI, application state, threads, camera control, geometry workflow, manual editing, mount calibration, guiding, reports | `MainWindow`, `CameraThread`, `MoonDetectionThread`, `GeometryProbeWorker`, `ImageCanvas`, `main()` |
| `camera_discovery.py` | Platform-specific loading of the ZWO SDK; listing of ZWO and QHY cameras and the `--camera` choice | `load_asi_sdk`, `find_cameras`, `select_camera`, `camera_factory` |
| `qhy_camera.py` | QHYCCD cameras through QHY's SDK with ctypes, behind the part of python-zwoasi's `Camera` API that `CameraThread` uses | `QhyCamera`, `list_qhy_cameras`, `load_qhy_sdk` |
| `robust_geometry.py` | **v3.28 default geometry.** Edge-polarity RANSAC limb circle (saturation-aware refit, silhouette containment) and photometric phase-model terminator, search boundary with horn/rotation clearance and last-light correction | `detect_lunar_geometry`, `fit_limb_circle`, `fit_terminator`, `search_boundary`, `shifted_curve` |
| `lunar_reacquire.py` | **v3.28.** Whole-frame re-acquisition of a held/lost locked centre: fixed-radius limb fit + registration to the last confirmed frame must agree | `MoonReacquirer.attempt` |
| `exposure_ladder.py` | **v3.28.** Exposure ladder (linear-prediction registration between brightness steps, learned gain law, limb-fit referee) and science-exposure template tracking with drift following | `register`, `ExposureRamp`, `SciencePositionTracker`, `independent_limb_center` |
| `automatic_geometry.py` | Exposure/gain search helpers, per-frame geometry scoring, multi-frame consensus | `exposure_schedule`, `gain_schedule`, `examine_frame` (`fitter='robust_v328'` default in GUI), `fit_robust_reference`, `consensus_geometry`, `choose_best_candidate` |
| `reviewed_geometry.py` | Wraps offline geometry-lab fitter, handles saturated circle-only proposals and terminator safety | `fit_reviewed_reference`, `overexposed_circle_only` |
| `geometry.py` | Lower-level circle/illuminated-boundary fitting and geometry lab preprocessing | `prepare`, `fit_circle`, `fit_terminator`, `detect_geometry` |
| `phase.py` | Approximate UTC lunar illumination and Moon age | `lunar_phase_info`, `illumination_from_moon_age` |
| `phase_geometry.py` | Phase-constrained physical curve model/refinement | `phase_model_curve`, `fit_phase_constrained_boundary` |
| `phase_preview.py` | Image-guided **provisional** orange curve, rim-direction estimate and local darkward correction | `propose_phase_preview`, `_rim_bright_direction`, `_sample_transition`, `_local_darkward_guard` |
| `illumination_shape.py` | Alternative illuminated-shape fitting | `fit_shape_boundary` |
| `refinement.py` | Lower-level local profile-based boundary refinement | `refine` |
| `terminator_safety.py` | Ref-image brightness verification and bounded darkward shift | `safe_dark_boundary` |
| `boundary_tools.py` | General curve regularization, dark-side direction and manual whole-curve shift | `regularize_automatic_boundary`, `infer_dark_normal`, `shift_curve` |
| `moon_detection.py` | Routine (unlocked) detection wrapper, search boundary validation, locked dark/bright limb measurements | `detect_moon` (→ `robust_geometry`), `detect_moon_legacy` (pre-3.28), `validate_search_boundary`, `measure_locked_dark_limb`, `measure_locked_bright_limb` |
| `locked_limb_tracking.py` | Chooses dark/bright limb measurements and verifies mode changes | `LockedLimbSelector` |
| `lunar_registration.py` | Registration of physical outer-limb image features between frames | `LunarTranslationTracker` |
| `rim_relative_tracking.py` | Compensates for a consistent apparent offset of a saturated bright rim | `RelativeBrightRim` |
| `trusted_center.py` | Guards approved sensor-coordinate center against drifting biased measurements | `TrustedCenterGuard`, `CenterDecision` |
| `tracking_evidence.py` | Short memory of fresh verified center measurements and user-facing diagnostic reasons | `recent_verified_measurements`, `verification_diagnostic` |
| `calibration_gate.py` | Determines whether center data may be used during calibration/preflight | `usable_lunar_center` |
| `ekos_tracking.py` | Ekos D-Bus/INDI pulse backend and shared mount calibration math | `EkosPulseBridge`, `calibrate_vectors`, `corrections`, `estimate_backlash_ms` |
| `mount_backends.py` | ASCOM COM and Alpaca pulse backend; imports Ekos bridge/helpers | `ASCOMPulseBridge` |
| `ekos_diagnostics.py` | CLI to investigate a non-working Ekos connection | `main` |
| `flash_detection.py` | High-rate worker, conservative search mask, temporal candidate detection, classification and PNG+JSON saving | `FlashWorker`, `search_mask`, `_write_event` |
| `tests/` | Regression tests covering geometry, tracking, calibration, phase preview, start-up and mask behavior | `test_*.py` (v3.28: `test_robust_geometry_v328.py`, `test_flash_pipeline_v328.py`) |
| `tools/` | Offline only: synthetic Moon renderer with ground truth, geometry/pipeline benchmarks, flash injection, fake-SDK camera harness, headless Qt stand-in, fake KStars/INDI D-Bus (`fake_kstars_dbus.py`), closed-loop guiding simulator running the real MainWindow tracking methods on a simulated clock (`simulate_guiding.py`) | `synthetic_moon.render`, `benchmark_geometry.py`, `benchmark_pipeline.py`, `flash_injection.py`, `fake_camera_harness.py` |
| `../CHANGELOG.md` | Version-by-version changelog, historical troubleshooting and limitations | Read top entries first; older notes may describe superseded behavior |

**Version label:** since v3.28 the window title and the JSON `version` fields come from `APP_VERSION` in `lunar_viewer.py` (earlier releases wrote a stale `3.25`).

## 3. Runtime architecture and data flow

```text
ZWO native SDK  <-  zwoasi.Camera ----------+
                                             +--  CameraThread (QThread)
QHY native SDK  <-  qhy_camera.QhyCamera ----+     (camera_factory chooses)
                                  |
          +-----------------------+--------------------------+
          |                       |                          |
  frame_ready (QImage)    detection_frame (~0.7 s)    full-rate packet (when enabled)
          |                       |                          |
  MainWindow / Canvas    MoonDetectionThread          FlashWorker (QThread)
          |                       |                          |
          |                result_ready                  search_mask / baseline
          |                       |                          |
          +---------- MainWindow state ----------------------+--> candidate
                      |                      |                     |
         GeometryProbeWorker       mount/calibration logic     PNG/JSON saver
         (Auto-find only)            |                         (executor)
                 |            Ekos / ASCOM backend
        provisional/verified              |
        geometry proposal           real telescope motion
```

- **`CameraThread`** owns the camera (a `zwoasi.Camera`, or a `qhy_camera.QhyCamera` with the same methods, from `camera_factory`). It configures bin/ROI/format/exposure/gain/high-speed/cooling, loops on `camera.get_video_data`, timestamps each acquired frame at **host arrival**, and increments `frame_sequence`.
- **GUI preview** is emitted at approximately **up to 12 Hz**, optionally resized for display (not the science frames).
- **Routine geometry** receives a camera preview about every **0.7 s** when Auto-find is not active; `MoonDetectionThread` retains only the newest pending preview, limiting processing backlog. The routine fitter is not run on every science frame.
- **Auto-find geometry** temporarily sends preview pixels, acquisition settings and an operation token to `GeometryProbeWorker`. `MainWindow` owns the sweep/proposal state machine.
- **Flash monitoring** (only when enabled) submits native byte packets into `FlashWorker.q` (`queue.Queue(maxsize=12)`). `put_nowait` never blocks acquisition. Queue drops and SDK camera drops are different metrics.
- **Mount I/O** is asynchronous: Ekos bridge uses a single-thread executor and `gdbus`; ASCOM implementations use their respective backends. The GUI checks futures, settles the mount and verifies frame response before another command.

**Threading caution:** `MainWindow`, Qt widgets and `ImageCanvas` must be updated on the GUI thread via Qt signals. Mutable detector state is protected with locks (`MoonDetectionThread.lock`, `FlashWorker.lock`). Do not add expensive OpenCV calls, blocking image saves or network/mount I/O to `CameraThread`'s acquisition loop.

## 4. Image and coordinate conventions

### Four coordinate spaces

1. **Full binned sensor coordinates:** `(x_sensor, y_sensor)` with the origin at the current binned sensor's upper left. Locked lunar center is stored here so same-binning ROI changes do not invalidate its physical location.
2. **Camera ROI-local native pixels:** `x_local = x_sensor - roi_x`, `y_local = y_sensor - roi_y`. Most detected circles and orange polylines sent to `ImageCanvas` use ROI-local coordinates.
3. **Analysis pixels:** `FlashWorker` optionally downsamples by integer `factor = ceil(max(ROI_width, ROI_height) / 1050)`. Trigger positions are converted back by this factor for native pixel coordinates.
4. **Display pixels:** scaled Qt canvas coordinates used for mouse interactions. `ImageCanvas._display_to_source()` and `set_image()` map between display and source pixels.

**ROI tuple:** `(start_x, start_y, width, height)` in **binned sensor pixels**. `aligned_roi()` enforces width multiple of 8 and height multiple of 2 while retaining selected area within the sensor.

**Circle tuple:** `(cx, cy, radius)` in ROI-local pixels in current geometry results. Locked geometry stores `locked_center_absolute` in full binned sensor coordinates and `terminator_offsets` relative to the circle center; moving the trusted center translates the curve without altering its shape or radius.

**Polyline:** ordered `[(x0,y0), ...]`, with endpoints constrained to the red circumference. `validate_search_boundary()` checks geometry; `validate_deep_boundary()` adds stricter full-disk-span checks during deep auto-acquisition.

**Timestamp types:** `frame_sequence` (integer acquired-frame index); `time.monotonic()` (GUI/detection freshness and timeouts); `time.time()` (host UTC approximation in science packet); `datetime.now(timezone.utc).isoformat()` (session/diagnostic metadata). **Never compare monotonic time to Unix/UTC seconds**. The program does not read hardware exposure-start timestamps.

### Full-rate camera packet contract

Created by `CameraThread` and consumed by `FlashWorker`:

```python
make_packet(             # flash_detection.make_packet
    data,                # native ROI pixel buffer: bytes/bytearray (v3.28: the SDK-filled
                         # bytearray itself, never written again), or a 1-D uint8 array
    roi_width, roi_height,
    is_raw16,           # bool
    adc_bit_depth,      # real camera ADC precision
    time.time(),        # host arrival timestamp, NOT exposure-midpoint UTC
    frame_sequence,     # monotonically increasing for received frames
    camera_snapshot,    # dict of applied settings and sampled telemetry (shared by frames)
    frame_meta=None,    # v3.29: this frame's own camera data, e.g. {'gps': {...}} from a
                        # QHY174M-GPS (camera.last_frame_metadata); item 8, optional
)
```

`_decode()` uses `uint8` or `uint16` based on `is_raw16`. RAW16 full scale is decided from the data by `raw16_full_scale()` (right-aligned 2^ADC−1 vs. top-aligned 65535; undecided frames keep the right-aligned assumption). Use `_packet_nbytes()` rather than `len(packet[0])`. `_write_event()` saves full native-depth images; the analysis preview is separate. A packet's GPS block (`_frame_gps()`) becomes `frames[].gps` and `trigger_gps` in `event.json`. Readers must index packets (`packet[:7]`, `len(packet) > 7`); older 8-item packets remain valid. If changing the packet shape, update **all** producers/consumers and tests, and maintain backward compatibility for existing event readers where possible.

## 5. Geometry acquisition and the orange boundary

### Auto-find state machine (`MainWindow`)

```text
ready -> sweep (gain/exposure candidates, 2 frames each)
      -> verify (best candidate, 6 independent frames)
      -> proposed (operator inspects)
      -> accepted/locked OR cancelled
```

Relevant methods: `start_auto_geometry`, `_auto_geom_set_step`, `_auto_geom_next_step`, `on_auto_geom_frame`, `on_auto_geom_observation`, `_auto_geom_finish_sweep`, `_auto_geom_finish_verification`, `accept_auto_geometry`, `cancel_auto_geometry`, `_auto_geom_end`. `check_auto_geom_watchdog` cancels a stalled sweep after a **35 s** progress timeout.

- `start_auto_geometry()` requires a usable phase fraction (approximately 2.5%–97.5% lit), disables flash monitoring/tracking and camera UI controls during acquisition, records original exposure/gain and starts camera geometry capture.
- `exposure_schedule()` starts with short exposures up to a 120,000 µs cap; `gain_schedule()` tries minimum gain and up to two increased camera-gain levels. The sweep evaluates **two** independent frames per combination.
- `GeometryProbeWorker` calls `automatic_geometry.examine_frame(..., fitter='reviewed_v05')`, which invokes `reviewed_geometry.fit_reviewed_reference()`. Large reference frames are downscaled internally for fitting, then mapped back to the actual ROI.
- `choose_best_candidate()` ranks settings using clipping and fit quality. The chosen settings are rechecked on **six** frames; `consensus_geometry(required=4, allow_circle_only=True)` requires enough consistent measurements.
- In verification, `phase_preview.propose_phase_preview()` can replace a previous over-shifted or provisional orange line. **Such a replacement is marked provisional** and requires manual review. It never implies measured optical certainty.
- Acceptance locks the proposed circle/curve. `provisional` still requires explicit boundary approval, and independent center verification still gates mount movements.

### v3.28 robust fitter (`robust_geometry.py`), used by default

1. **Limb circle.** Canny edges (thresholds from a robust noise estimate) with Sobel direction. RANSAC over 3-point circles, keeping only hypotheses whose gradient at all three points points toward the centre. Scoring is weighted by inliers (distance and polarity). Hypotheses that leave >3 % of clearly sunlit pixels outside 1.04 R are rejected. Then Huber-weighted geometric refits in which points whose bright side is clipped get a separate radius offset δ (blooming). The centre stays unbiased; the radius comes from unclipped limb when available (`radius_saturation_biased` flags otherwise). `ok` requires ≥70° of limb, low RMS, contrast and containment.
2. **Terminator model.** Disk samples (σ≈0.006 R blur) are fitted with min(A·LS(θ, a)+E, 255), LS = Lommel-Seeliger, a = phase angle, f = (1+cos a)/2, k = 1−2f. Full-circle coarse grid (fixed robust scale for all hypotheses), fine grid, then three passes of a **band fit** (|μ0|<0.3) with a free amplitude per chord segment and an analytic Jacobian. The phase prior adds a weak penalty and a ±0.07 acceptance check.
3. **Boundary.** `shifted_curve`: u(v) = s(v)·sqrt(1−v²) − m·[0.6·sqrt(1−v²)+0.4] − 0.02·|v|, clipped exactly to the limb. s(v) = k plus darkward-only corrections from the connected sunlit region's per-bin "last light".
4. **Acceptance** (`boundary_ok`): phase agreement, contrast, image/model agreement ≥0.86, 0.03<f<0.97, geometric validity, ≥80 % of the terminator and ≥50 % of the sunlit limb inside the ROI. An inconsistent model plus a mostly hidden sunlit limb also downgrades `circle_ok` (a gibbous terminator arc can masquerade as a limb on heavily cropped frames).

The integration points are `moon_detection.detect_moon` and `automatic_geometry.fit_robust_reference` / `examine_frame(..., fitter='robust_v328')`. `MoonDetectionThread` does not re-smooth robust boundaries (`regularize_automatic_boundary` would drop horn clearance), and receives the phase prior via `set_phase_fraction`. For a confident robust consensus, Auto-find skips the older `propose_phase_preview` override.

Evaluate changes with `python tools/benchmark_geometry.py --count 80 --seed 7 --detectors legacy,reviewed,routine`. The `offset` column is the signed darkward clearance from the true terminator.

### How the earlier (v3.27) terminator fitting works

The process is *not* a single brightness threshold:

1. **Find outer lunar circle.** `geometry.py` analyzes limb candidates; `reviewed_geometry.py` returns a circle even under heavy clipping when possible, but may refuse the terminator.
2. **Constrain shape by phase.** `phase.py` supplies an approximate illumination fraction. `phase_geometry.py` models a smooth projected great-circle boundary. The projected image orientation is inferred from the image, not assumed from sky north/east.
3. **Measure local image evidence.** `phase_preview._rim_bright_direction()` reduces central albedo bias; `_sample_transition()` measures brightness transitions along sections of the curve. The geometric proposal is refined smoothly instead of tracking every crater edge.
4. **Add dark-side clearance.** `_local_darkward_guard()` (as of v3.25) makes bounded, one-sided local corrections, including nearer the horns. `terminator_safety.safe_dark_boundary()` is part of the separate reviewed-reference path.
5. **Validate geometry and confidence.** `validate_search_boundary()` prevents malformed arcs; `validate_deep_boundary()` rejects small crater-like arcs that do not span the lunar disk. The UI permits a **provisional** candidate when the underlying photometric constraints are insufficient.

For heavily clipped frames, `reviewed_geometry.overexposed_circle_only()` may recover the **red circle only**. `automatic_geometry.manual_boundary_template()` is an editable horizontal diameter, explicitly not a detected physical terminator. `phase_preview.propose_phase_preview()` may instead offer an image-supported curved preview, but marks it unverified.

**Geometry values to preserve during maintenance:** `circle`, `terminator`, `stale`, `provisional`, `quality`, `method`, `effective_margin_frac`, `provisional_phase_preview`, optional `mount_verified` and `mount_verify_reason`. A heuristic `quality`/score must not be treated as a calibrated probability.

### Partial Moon (v3.28)

`detect_lunar_geometry` reports `disk_visible_fraction`. If ≥ 0.8, a phase prior is given and matched (≤ `phase_tolerance`), agreement ≥ 0.9 and limb coverage ≥ 80°, the coverage gate relaxes from (terminator ≥ 0.8, sunlit limb ≥ 0.5) to (≥ 0.5, ≥ 0.3). Whenever any of the disk is outside the frame (< 0.995) and the prior is fuller than the fit (within tolerance), `search_boundary` uses k = 1 − 2·prior (`boundary_phase` in the result). That can only move the boundary darkward. Regression: `tools/benchmark_cropped.py`, `tools/simulate_partial_moon.py`, partial scenes in `tools/simulate_ladder.py`, `tests/test_partial_moon_and_jumps_v328.py`.

### Locked geometry versus unlocked fitting

- **Unlocked:** `MoonDetectionThread.run()` calls `detect_moon()` (fast preview path), smooths the circle across frames, and can briefly display an old arc marked `stale=True` if the current fit fails. That held arc cannot authorize detection/guiding.
- **Locked:** the operator-approved circle radius and curve offsets are frozen; only a separately measured center may move. `LockedLimbSelector`, `LunarTranslationTracker`, `RelativeBrightRim`, and `TrustedCenterGuard` provide complementary methods of measuring that motion.
- **Editing:** `ImageCanvas` changes local control points or the center; `MoonDetectionThread.edit_locked_boundary`, `push_locked_boundary`, `resize_locked_radius`, `set_locked_center_manual` perform validation/state transitions. The GUI suspends flash analysis while an edit is in progress. A manually moved circle is a *proposal*, not a newly measured physical center.

### Why the physical terminator and search boundary differ

The search boundary is intentionally moved into darkness by a configurable fraction of lunar radius. The region closer to sunlit terrain is excluded, reducing false triggers from seeing, saturation and limb glow. A high-quality fit to the *physical* terminator can still be unsafe for flash screening at a longer exposure; hence separate masked-pixel checks in `flash_detection.search_mask()`.

## 6. Trusted center and ROI-safe lunar tracking

`MoonDetectionThread` tracks `locked_center_absolute` and holds `TrustedCenterGuard`. Its `run()` produces a result dictionary with a `circle` and (when permitted) additional fields such as `stale`, `limb_source`, `center_guard_status`, `mount_verified` and `mount_verify_reason`.

**Center verification pipeline:**

```text
new camera preview
   -> choose dark limb / registered limb / bright-rim fallback
   -> propose candidate center (ROI-local)
   -> convert to absolute binned-sensor coordinates
   -> TrustedCenterGuard.measure(...) across independent frames
   -> if accepted, translate frozen circle + orange polyline
   -> optional _verify_limb_center(...) independent rim measurement
   -> result_ready to GUI
   -> only fresh, mount_verified centers become guiding evidence
```

- `LockedLimbSelector` prefers suitable dark-limb measurements and manages source switching.
- `LunarTranslationTracker` measures outer-rim feature translation in a narrow limb annulus, not central crater textures. It can be reseeded after exposure/gain changes or verified mount pulses.
- `RelativeBrightRim` allows a repeatably observed saturated halo to remain offset from the *physical* red circle, while using the **difference** from a saved reference to measure translation. The apparent halo center is not silently adopted as the lunar center.
- `TrustedCenterGuard` retains an approved **anchor**, requires consistent successive measurements, rejects large unexplained per-step/total displacement, and treats source changes conservatively. During active guiding, the leash can exceed the chosen deadband but is capped at **32 px** in ordinary uncommanded motion. A deliberate pulse temporarily relaxes the window; reanchoring requires verified response.
- `tracking_evidence.recent_verified_measurements()` keeps a short (**3.5 s**) window. v3.26 no longer clears the entire history after one bad frame, but each failed frame invalidates the **current** guide-authorized center. A new verified measurement and another recent corroborating measurement are required.

### Settings and ROI transitions

`MainWindow.on_configuration()` resets ROI-local flash analysis, clears the GUI's latest lunar center and guide evidence, and imposes a settling delay. At **unchanged binning**, an existing calibration matrix can survive a crop, with the tracking target translated through absolute sensor coordinates. If the crop excludes the target, the user must lock a new one. On **binning changes**, geometry lock and mount calibration are invalidated. `request_limb_recheck()` invalidates image registration after exposure/gain changes without moving the approved physical center.

### Lost-centre re-acquisition (v3.28)

In the locked branch of `MoonDetectionThread.run()`, every stale result starts or extends a hold timer (`hold_started`). After `reacquire_after_s` (2 s), and unless a manual centre is pending, `MoonReacquirer.attempt()` runs on each frame. When it returns a centre, the detector replaces `locked_center_absolute` and the `TrustedCenterGuard` (with deadband and calibration mode), and resets the selector, registration and bright-rim references. It emits a STALE result with method `fixed_geometry_reacquired`: guiding and flash monitoring resume only after the normal trackers confirm the new centre. `last_confirmed` (set on every accepted centre, cleared by any settings or geometry change) is the registration reference.

`TrustedCenterGuard.measure` adds max(1 px/s, 0.3 % R/s) × (time since last accepted − 0.7 s), capped at 30 s, to the step limit; the leash is unchanged. `ekos_tracking.corrections(..., allow_minimum_pulse=True)` sends the minimum pulse when the proportional pulse is too short but a minimum pulse removes ≤ 80 % of that axis' full error. `update_tracking` uses `guide_aggressiveness` (default 50 %) and `max_pulse_ms=250`. Tests: `test_reacquisition_v328.py`; closed-loop simulation: `tools/simulate_lost_moon.py` (`run`, `run_guided`).

### Exposure ladder and science template (v3.28)

`MainWindow._start_exposure_ramp` pauses the detector, flash analysis and guide evidence, switches the camera thread to geometry-frame capture, and steps settings via `ExposureRamp.next_settings()`. `_ramp_on_frame` accepts only frames whose settings match the request and whose `frame_sequence` is newer than the request. On completion `MoonDetectionThread.install_science_tracker()` sets a fresh `TrustedCenterGuard` at the carried centre and stores the `SciencePositionTracker`; `request_limb_recheck()` (any exposure/gain change) and every geometry change discard it. In locked mode the tracker is the only centre source while installed. Only *verified* tracker positions reach the guard, as source `'template'`. `TrustedCenterGuard._measure_template` limits each update to max(6 px, 2 % R) (wider during commanded pulses) and lets the anchor follow; it does not move the anchor while a mount pulse awaits verification. `_verify_limb_center(..., 'template')` requires the last tracker measurement to be verified and not vetoed by a limb fit.

Referee rule (`independent_limb_center`): a fixed-radius fit is *strong* if ≤30 % of its limb points are clipped (earthshine/dim limb, unbiased) and may veto; otherwise it is *weak* and may only confirm. In simulation the weak fit drifted to 6–19 px where the registration chain stayed below 2 px. Tests: `test_exposure_ladder_v328.py`, `test_ladder_detector_integration_v328.py` (real detector loop, headless), `test_ladder_gui_sequencing_v328.py` (real MainWindow methods, simulated camera). Simulation: `tools/simulate_ladder.py`.

**Important maintenance regression:** v3.27 rebases both registered and saturated-rim references **after a guiding pulse has been independently verified**, not merely after calibration. Do not move this rebase to the point where the pulse is *requested*; a requested command is not evidence of actual Moon movement.

## 7. Mount backend, calibration and guiding

### Backend interfaces

The GUI uses `self.ekos` for the selected mount-controller object, even for ASCOM. Backends are expected to provide connection state, asynchronous pulse behavior, and stopping/shutdown hooks. `EkosPulseBridge` uses D-Bus (`gdbus`) and can fall back to INDI mount motion switches. `ASCOMPulseBridge` supports HTTP Alpaca or Windows COM/`pywin32` and requires `CanPulseGuide`.

For Ekos, `slewRate` is an actual D-Bus property read/written/confirmed in `ekos_tracking.py`; do not substitute an unverified `setSlewRate()` call. The displayed CEM70 speed index must be confirmed before 8× motion pulses. ASCOM uses the telescope driver's guide rate rather than this slider.

**Pulse modes (v3.28).** `EkosPulseBridge` has two mechanisms, `mode in ('guide', 'motion')`:

- `guide`: INDI timed guide pulses. `_timed_guide()` sets the opposite element of `TELESCOPE_TIMED_GUIDE_NS/WE` to 0 and the commanded element to the length in ms (`INDI.setNumber`), sends the property, waits the duration, then polls `getPropertyState` until it leaves `Busy` (≤ 2 s extra; `Alert` raises). The mount firmware times the pulse.
- `motion`: the v3.27 timed slew (Ekos `motionCommand` or INDI `TELESCOPE_MOTION_*` switches with a host sleep at the confirmed slew rate).

`connect(device, speed_index, prefer_guide=True)` runs `_discover_indi()` (exactly one device with `TELESCOPE_MOTION_NS/WE`, which excludes cameras whose ST-4 port also advertises timed guide properties). It then keeps the old motion discovery order (Ekos Mount first, then INDI switches) and reads `GUIDE_RATE` if present. A slew-rate failure is fatal only when no guide pulses exist. `pulse(direction, ms, mode=None)` validates per-mode limits (`PULSE_LIMITS_MS`: motion 50–500 ms, guide 10–6000 ms). `set_mode()` / `available_modes()` switch mechanisms. `_abort()` zeroes both timed-guide properties before stopping motion. `ASCOMPulseBridge` reports `mode='guide'` and accepts the guide limits.

**Guiding policy** lives in `ekos_tracking` so the GUI and the simulator share it. `GuideProfile`/`PROFILES`/`profile_for(mode)` hold the per-mode cadence, settle time, pulse limits, reversal-slack caps, calibration step, recommended deadband and verification tolerances. `max_pulse_ms(matrix, profile, error_px)` makes the guide limit a distance (max(6 px, 0.6·error) at the slower axis' calibrated rate, ≤ 4000 ms). `choose_correction()` picks ONE axis with the largest expected move and applies reversal slack. `progress_verdict()` judges a verified response along the commanded direction.

### Calibration

`MainWindow.start_calibration()` first verifies whether `latest_moon` is recent (within **2 s**). If not, but geometry is locked, it can run a **10 s no-motion verification preflight**. The orange line may still be provisional for calibration, because only the physical center is needed; autonomous drift correction remains blocked until boundary approval.

`start_calibration()` records `calibration_mode` (the active pulse mode) and `calibration_guide_ms` (from the *guide calibration step* field). In guide mode, a step that moved the Moon < 3 px is repeated at twice the length (≤ `calibration_max_ms`), without recording a response. `advance_calibration()` iterates a predefined direction sequence (`MainWindow.calibration_sequence`), measures displacement between baseline and new frames after settling, rejects lost or excessive movement, and calls `ekos_tracking.calibrate_vectors()` once it has suitable N/S/E/W samples. That routine verifies opposing directions and rejects an ill-conditioned 2×2 response matrix. Columns represent approximately **N-positive and E-positive image displacement in pixels per millisecond**. `estimate_backlash_ms()` returns heuristic reversal-slack estimates.

### Guiding

`MainWindow.update_tracking()` and `_verify_tracking_response()` implement a **closed-loop guarded pulse controller**:

1. Validate the outcome of any previous pulse before doing anything else.
2. Enforce settled camera/mount state and the profile's minimum interval between corrections (**2 s** guide, **5 s** motion; settle 0.3 s / 0.8 s).
3. Require a fresh independently verified center (age at most **1.8 s**) plus at least two agreeing recent verified frames.
4. Compare to `tracking_target`. Do nothing inside the user-selected deadband (default **5 px** guide, **12 px** motion; `_sync_correction_mode` switches an untouched default).
5. Reject implausibly large drift. `choose_correction(matrix, error, profile, guide_aggressiveness/100, previous_track_direction, backlash_ms)` returns **one** direction pulse; never two axes consecutively without verification.
6. After settling, independently measure the response. Stop guiding if movement is opposite the expected calibrated direction, or if tracking error worsens. Also stop if `profile.no_progress_strikes` consecutive pulses (4 guide, 2 motion) give `progress_verdict(...) == 'none'`. Progress means ≥ min(1.5 px, 35 %) of the expected move along the commanded direction. Pulses expected to move < 2 px (guide), or misses while the error is within `strike_margin`×deadband, are not judged.
7. Only after successful post-pulse verification, call `detector.confirm_mount_motion()` to rebase trusted-center and registration references.

**Jump handling (v3.28).** `_pause_for_reconfirmation(reason)` replaces the former latching stops for Moon/measurement events: no verified frame within 6 s after a pulse, successive measurements that disagree, and a verified move > 3×expected + max(10 px, 2 % frame) (checked before the wrong-sign test). It clears pending verification and evidence, sets `tracking_reconfirm`, logs `guiding_paused_for_reconfirmation`, and latches off after more than `JUMP_PAUSE_LIMIT` (8) pauses in `JUMP_PAUSE_WINDOW_S` (900 s). `update_tracking` resumes (logging `guiding_resumed`) only when `_position_reliable()` passes. That check uses `tracking_history` (verified centres of the last 5 s, appended in `on_moon_detected`) and needs ≥ 4 samples after `settle_until`, within 3 s, spanning ≥ 1 s, with spread ≤ max(4 px, 1 % frame). The same check gates every correction while the offset exceeds 0.2×frame; an unconfirmed cycle just waits and does not count as a pause. Mount-response faults still use `_stop_unsafe_tracking`.

`start_pulse(direction, ms, kind, mode=None)` queues asynchronous mount commands; guide-mode *tracking* pulses do not restart the flash worker's temporal baseline. Manual buttons use `mode='motion'` when available; `poll_ekos()` handles completion/settling. `emergency_stop()` and `_safe_mount_abort()` request a stop, but third-party drivers may not interrupt an already running `PulseGuide`; the mount's physical stop remains essential.

**Do not 'solve' tracking pauses by removing `mount_verified`, raising every leash, or repeatedly pulsing when the circle is stale.** Such changes can drive the telescope in response to a saturation halo or false Moon detection.

## 8. Flash candidate detection

`FlashWorker.run()` receives packets from a bounded queue and implements the following stages:

```text
native frame bytes
  -> (no valid mask: history/counters only, no pixel work)
  -> crop to padded bounding box of the search mask ("window")
  -> optionally max-pool/downsample for analysis (max dimension ~1050, exact blocks)
  -> validated dark-side search mask (cached; translated in locked mode; rebuilt on shape change or after 20 s)
  -> running baseline and robust sparse residual-noise estimate
  -> > max(15 ADU, sigma * noise) positive residual test
  -> connected component (area 1..90 analysis px)
  -> require N contiguous pre-trigger native frames
  -> inspect native-resolution local patch morphology
  -> collect N post-trigger frames and local motion evidence
  -> classify (heuristic) -> queue native PNG+JSON save
```

### Search mask (`flash_detection.search_mask`)

- Takes ROI/analysis image shape, `detection` dictionary and current grayscale image; **returns `None`** if geometry is stale/invalid or contrast inadequate.
- Builds two candidate polygons between the orange curve and the appropriate outer-limb arc, selects the **darker** one by sampled image medians, and clips to an inner lunar disk (default `limb_guard=0.018`).
- Separately identifies the **connected illuminated footprint** at current monitoring exposure using an adaptive threshold derived from the disk's image percentiles; dilates and subtracts that footprint.
- Removes compact static bright spots (white top-hat, ~2.5 % R scale; skipped if spots would cover >2 % of the region): sunlit peaks, hot pixels (`spot_guard=True`).
- Removes sectors around both horns (default `horn_guard=0.085`) and returns a `uint8` mask with 0/255.
- The mask is cached using quantized geometry and the analysis session. Be careful: if changing how exposure updates or illumination footprint expands, verify when the cache should be invalidated/recomputed. Changing exposure/gain causes a detector recheck and an analysis session restart in the GUI pathways, but the cache is not recomputed on every science frame.

### Temporal/morphological screen

- `baseline` is a floating-point running image, updated using capped positive changes (`cv2.accumulateWeighted(..., 0.20)`). `warmup >= 4` frames is required before evaluation.
- `_sample_noise()` uses sparsely sampled signed residuals and MAD-based noise (`1.4826 * MAD + 1`) plus median offset. Detection threshold is `max(15, sigma * noise)` (default GUI sigma **8**), applied to positive differences.
- Connected components initially need area `1–90` **analysis** pixels. Candidate ROI-local position is converted back to native coordinates and re-evaluated in a small native image patch.
- It requires exactly `N` contiguous previous frame sequence numbers; this preserves the meaning of pre-trigger frames despite dropped queued analysis frames. An event then buffers `N` post-trigger frames. The packet ring buffer is limited to **900 MB** and the GUI preflights the expected event size against roughly **1 GB**.
- Classification: `likely_satellite` if multiple nearby post-trigger detections move more than **3 analysis pixels**; `likely_pixel_error` for too few native brightened pixels or aspect ratio over **2.7**; otherwise `strong_candidate`. All three are **heuristics**.
- Saves are sequential in one executor thread; completed events may queue while the frames they pin stay within `max_pending_save_bytes` (400 MB). Beyond that, events are skipped with a message. A detected event or analysis queue drop must not be confused with an SDK camera drop.
- A trigger on the extrapolated path of a recent `likely_satellite` (kept in a short track memory) is classified `likely_satellite` with `continues_recent_moving_track=true`.
- v3.28 fast satellites: when neither rule above applies and the native footprint is elongated (area ≥ 3, aspect > 2.0), `streak_track_evidence(native_frames, trigger_index, native_xy)` runs on the event frames.
  - `_measure_streak` measures the streak angle and length against a local median background.
  - It then searches the frames within ±4 of the trigger, without the dark-side mask, using a line-matched filter (length L, the streak angle) at 5σ.
  - It keeps detections within max(4, 0.25 L) of the streak axis.
  - It requires ≥ 3 detections with a consistent along-axis step per frame (within max(3 px, 20 %)), a step ≥ 3 px, and L ≤ 1.3·step + 8 (exposure ≤ frame interval).
  - A match is classified `likely_satellite`, recorded in the track memory (analysis velocity), and stored as `streak` in `event.json`.
  - Without a match, the event keeps the old rule, with a note that it is a single-frame streak.
- The baseline exists only inside the window; a window change (mask bbox leaving the padded window) restarts the 4-frame warm-up. Geometry updates are deferred while an event is being collected.

### Event file contract

`_write_event()` creates a unique directory under the category (`strong_candidate`, `likely_satellite`, `likely_pixel_error`), saves native PNG frame buffers (including the trigger frame), writes `TRIGGER_MARKED.png`, and writes `event.json` containing trigger sequence, coordinates, parameters, camera settings and per-frame host timestamps. `camera_at_trigger` is taken from the **trigger packet**, not the final buffered frame. `session_*.json` is written by `MainWindow.write_session_report()` during normal shutdown.

**Timing limitation:** `time.time()` is assigned on host receipt, not from an exposure clock. If accurate occultation/impact timing is a future requirement, introduce explicitly modeled camera exposure start/end times, measured latency and time-base validation before calling these timestamps scientific UTC.

## 9. State transitions and API contracts to test

| Transition / operation | Must happen | Must not happen |
|---|---|---|
| Auto-find begins | Pause flash and guide, capture verified settings | Continue issuing mount pulses |
| Provisional geometry accepted | Display/edit locked circle and curve | Automatically authorize flash/guiding |
| Manual boundary approved | Mark geometry approved after validation | Declare a fresh center or auto-pulse merely because operator clicked |
| Exposure/gain changed | Invalidate old rim-registration evidence, settle, reacquire | Replace the physical circle with a saturation halo |
| ROI changed at same bin | Reset ROI-local analysis and reacquire, transform target if visible | Assume old local coordinates are valid |
| Binning changed | Invalidate mount calibration and locked pixel geometry | Reuse px/ms matrix |
| Candidate center rejected | Hold approved reference, mark stale and withhold pulses | Incrementally walk the circle toward bad data |
| New guide pulse commanded | Temporarily allow expected motion but await outcome | Rebase trusted center before image verification |
| Previous guide pulse verified | Rebase registration reference, then permit future corrections | Repeat pulse without verifying sign/improvement |
| Flash worker overload | Increment analysis-drop counter; never block camera | Silently invent contiguous pre-trigger frames |

## 10. Tests, development workflow and offline replay

### Environment and tests

```bash
cd KFDS/detector
source ~/venvs/kfds/bin/activate
python -m pip install -r requirements.txt
python -m pip install pytest
python -m pytest -q tests
python -m compileall -q .
# offline, no camera/Qt required
python tools/benchmark_geometry.py --count 60
python tools/benchmark_pipeline.py --size 1504x1400
python tools/flash_injection.py
python tools/fake_camera_harness.py
python tools/qhy_thread_check.py      # QHY: CameraThread on a real camera (or QHYCCD_LIB=stand-in)
```

**Qt in the tests.** `tests/conftest.py` installs the Qt stand-in (`tools/qt_stub.py`, forced even when PySide6 is installed) before any test imports `lunar_viewer`. The tests rely on its semantics: a signal calls its slots at once in the emitting thread, and `QThread` is a plain Python thread. Real Qt would queue those calls for an event loop the tests don't run, so with PySide6 installed several tests used to fail or hang. Tests that need the real Qt (`test_qhy_camera`'s camera-thread checks, `test_start_dialog`) run it in a separate process.

**Windows program.** `packaging/windows/` builds `KFDS.exe` (PyInstaller, entry point `detector/kfds_start.py`) and the installer (Inno Setup). See `packaging/windows/README.md`; the GitHub workflow `windows-release.yml` builds it for version tags.

The bundled tests are plain pytest-style files (`test_*.py`). They exercise many **synthetic** geometry and tracking cases and some source-structure invariants; passing tests does **not** establish live ZWO/Ekos correctness. Developers should also run integration tests on saved **raw geometry ROI PNGs** and use a simulated/dummy mount backend before moving hardware.

### Recommended bug workflow

1. Reproduce against an **unmodified checkout** of the current detector code and record exactly which controls/settings were used.
2. Capture the **raw `geometry_*_preview.png` or `geometry_failed_*_raw_roi.png`** plus its matching JSON; use screenshot only as supplementary UI evidence.
3. Write a regression test first. For geometry: compare center/radius, horn endpoints, safety-mask coverage, and brightness leakage on **both** unsaturated and saturated reference frames. For tracking: vary deliberate pulse, bad-frame gaps, ROI crop, binning, false halo offset and delayed fresh frames.
4. Change the smallest relevant module; run targeted tests, then the entire test suite and `compileall`.
5. Replay saved camera data and inspect the proposed overlay/mask. Where feasible, test on a mount simulator with a forced wrong-sign response to verify fail-closed behavior.
6. Only then test with real hardware under supervision, using short pulses, low speeds and the emergency stop within reach.

**Offline geometry entry points:**

```python
import cv2
from phase_preview import propose_phase_preview
from automatic_geometry import examine_frame
from flash_detection import search_mask

frame = cv2.imread('geometry_reference.png', cv2.IMREAD_GRAYSCALE)
# Example use after determining a reliable circle in this image:
# preview = propose_phase_preview(frame, (cx, cy, r), illuminated_fraction=0.85,
#                                 margin_fraction=0.03)
# mask = search_mask(frame.shape, {'circle': (cx,cy,r),
#                                 'terminator': preview['terminator'], 'stale': False}, frame)
# A preview is NOT approval; do not feed it to live guiding without the normal checks.
```

The offline sample intentionally leaves `cx`, `cy`, `r` unspecified: they must be measured in **this** image and its native ROI coordinates, not copied from a different screenshot.

### Suggested small refactors, in order of risk

- **Low risk:** split the long historical [changelog](../CHANGELOG.md) by version; correct stale version labels; add typed data structures (`TypedDict`/dataclasses) for geometry and event metadata; add a machine-readable version constant; extend logging and diagnostic replays.
- **Moderate risk:** split the nearly 4,000-line `lunar_viewer.py` into GUI, camera controller, geometry session, and tracking controller classes, preserving all Qt signal and worker ownership rules. Start with pure logic and dependency injection for mount/camera testing.
- **High risk:** change horn fitting, mask caching, geometry lock/reanchor logic, direction matrix interpretation, pulse gating, or event timing. Each needs recorded-frame regression coverage and supervised hardware validation.

## 11. Unresolved limitations and places where the code is provisional

- Geometry fitting and classification remain experimental; lunar surface brightness, saturation and earthshine can defeat even a smooth phase-constrained curve.
- The phase prior is **approximate** and not topocentric. The fitted orientation is camera-derived.
- Camera backends: ZWO (`zwoasi`) and QHY (`qhy_camera.py`, an adapter with python-zwoasi's `Camera` methods and control numbers). Another brand (Player One, ToupTek…) can follow the QHY pattern: an adapter class, a listing function in `camera_discovery.find_cameras`, and a test against a stand-in SDK (`tools/fake_qhyccd.c`). The QHY adapter has no SDK dropped-frame counter (`counts_dropped_frames = False`).
- The current code is monolithic at the GUI level, uses dictionaries rather than explicit typed contracts, and has some stale displayed version strings.
- Camera arrival UTC is not precise exposure timing. ZWO/QHY SDK frame delivery latency is not separately estimated here. QHY GPS cameras (QHY174M-GPS) carry exposure timestamps in the frame header; KFDS does not read them yet.
- Automated tests are not a substitute for physical CEM70/Ekos guiding or multi-camera flash confirmation.
- Some debug/geometry diagnostic PNGs are 8-bit **camera previews**, not full scientific RAW frames. Use `event.json` and actual event PNGs when analyzing detected flash photometry.

**Navigation:** Use the [detector user guide](detector-guide.md) for the observing workflow; consult the [changelog](../CHANGELOG.md) for version history and the relevant `tests/test_*.py` file before altering a behavior.
