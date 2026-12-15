# KFDS Detector — User Guide

**Audience:** observers using a ZWO ASI or QHYCCD camera to monitor the unilluminated part of the Moon for possible impact flashes.
**Program:** `detector/lunar_viewer.py` (detector version 3.28; the window title still reads *Lunar Flash Viewer*, the detector's former name).
**Status:** experimental candidate detector. A saved *strong candidate* is **not** a confirmed lunar impact.

> [!CAUTION]
> **Before a live session:** learn the **STOP TRACKING / MOUNT** control and your mount's physical emergency-stop procedure. Check every automatic geometry proposal visually. Do not leave guiding unattended until you have watched it work on your own setup.

**Contents:** [What it does](#1-what-the-software-does) · [Installation](#2-hardware-software-and-installation) · [Controls](#3-the-main-controls) · [Observing workflow](#4-recommended-observing-workflow) · [Output files](#5-output-files-and-timestamps) · [Troubleshooting](#6-troubleshooting) · [Limitations](#7-known-limitations)

### First night checklist

1. Install the packages and your camera's SDK, ZWO or QHY ([installation guide](installation.md)); run `python detector/lunar_viewer.py`.
2. Draw an ROI around the whole Moon; set an exposure that shows the sunlit limb with little clipping.
3. **Auto-find Moon geometry** → check the red circle and orange line → **Accept proposed geometry and lock**.
4. Raise exposure/gain to your science settings (the exposure ladder carries the geometry up).
5. Optional: connect the mount, **Calibrate**, **Lock current Moon position**, **Enable drift correction**, and watch the first minutes.
6. **Enable flash detection / event recording**; check that *analysis drops* stay at zero.
7. Next day: review events and run the [analysis tool](analysis-guide.md).

## 1. What the software does

The program acquires frames from a ZWO ASI or QHYCCD camera, displays a live Moon preview, estimates the lunar disk and a conservative boundary around the illuminated hemisphere, and monitors the remaining dark lunar region for sudden localized brightening. It can save a candidate with frames from before and after the trigger. An optional mount interface can calibrate short directional motions and attempt gentle drift correction.

The interface uses four important visual elements:

| Display | Meaning | Operational consequence |
|---|---|---|
| **Red circle** | Estimated **outer lunar limb**; in locked mode, radius and boundary shape remain fixed while the center may be re-measured | Check alignment with the physical limb, not the saturation halo |
| **Orange curve** | **Search exclusion boundary**, deliberately placed slightly into the dark side relative to the visible terminator | Illumination should be on the *excluded* side; check the horns closely |
| **Cyan cross** | Locked image position that mount drift correction tries to hold | Not necessarily the current center until you lock it |
| **Cyan handles** | Manual editing points on the orange curve | Available after locking geometry and enabling curve editing |

**Distinguish the three concepts:** (1) the physical terminator, (2) the orange *safety boundary*, and (3) the actual flash-search mask. The real-time mask applies additional bright-footprint, outer-limb, and horn exclusions; therefore the orange drawing is an operator aid, not a pixel-perfect visualization of every searched pixel.

## 2. Hardware, software and installation

### Requirements

- Python 3.10+ recommended (64-bit), with packages in `detector/requirements.txt`: `numpy`, `opencv-python`, `PySide6`, `zwoasi`, and `scipy`.
- ZWO ASI camera with appropriate USB drivers and the **native ZWO SDK** library (the Python `zwoasi` package does not replace this SDK), or a QHYCCD camera with QHY's drivers and SDK library (`libqhyccd` / `qhyccd.dll`, see the [installation guide](installation.md#qhyccd-sdk)).
- Optional: KStars/Ekos with D-Bus and INDI on Linux, or an ASCOM Alpaca server / Windows ASCOM COM driver for mount control.
- Adequate storage for native-depth image sequences; a small ROI is usually desirable for high frame rates and manageable event buffers.

**Linux virtual environment example** (from the repository root; see the [installation guide](installation.md) for details):

```bash
source ~/venvs/kfds/bin/activate
python -m pip install -r detector/requirements.txt
python detector/lunar_viewer.py
```

If the SDK is not found automatically, set its path before starting:

```bash
export ZWO_ASI_LIB=/full/path/to/libASICamera2.so
python detector/lunar_viewer.py
```

Your virtual environment is activated with `source .../bin/activate`, **not** `conda activate`. Verify the interpreter with `which python` if packages seem to be missing.

**Other platforms:** on Windows, set `ZWO_ASI_LIB` to the SDK `.dll`; ASCOM COM additionally requires `pywin32`. On macOS use the `.dylib` path. macOS and some ASCOM hardware paths are documented as source-level support, not hardware-validated integrations.

### Startup options

```bash
python detector/lunar_viewer.py --camera 0 --bin 1 --width 1504 --height 1400
python detector/lunar_viewer.py --preview-fps 5 --analysis-threads 2   # small fanless PC
```

`--preview-fps` sets only the on-screen preview rate (default 12); the camera and the flash analysis still run at the full capture rate. `--analysis-threads` limits OpenCV's worker threads (default: OpenCV's choice).

`--camera` chooses the camera: a number (position among all cameras found, ZWO first), `zwo`, `qhy`, `zwo:N`, `qhy:N` or `qhy:<camera id>`; omit it to auto-select the only camera or see a chooser if multiple are connected. `--bin` accepts `1` or `2`. `--width` and `--height` must be specified together; by default the program starts with the full sensor. The exact available bin modes and RAW16 support depend on the camera.

## 3. The main controls

| Section | Control | Purpose / cautions |
|---|---|---|
| Camera | **Exposure**, **Gain** | Balance visible lunar limb for geometry fitting against science settings for flash monitoring. Changes temporarily invalidate center evidence. |
| Camera | **Camera bit depth** | RAW8 or camera-supported RAW16 container; event frames are saved at the acquisition depth. |
| Camera | **Sensor binning** | Bin1 or Bin2 where supported. **Changing binning invalidates geometry and mount pixel calibration.** |
| Camera | **GPS** (QHY174M-GPS only) | *GPS: locked (…% of frames locked) \| delay to PC … ms*: the camera's GPS state, and how long frames take to reach the PC after their exposure ends. Green when locked. Saved events carry the GPS exposure times of every frame. |
| Camera | **High-speed sensor readout** | ZWO cameras: requests high-speed mode if supported; SDK readback confirms actual state. Unavailable with QHY cameras (use `--qhy-usb-traffic`). |
| Camera | **Cooler**, **Target temperature** | Active only if supported. Temperature and cooler-power telemetry are sampled periodically, not per exposure. |
| Camera/display | **Select ROI (drag)**; **Full sensor / Reset ROI** | Crop readout for better speed. ROI is aligned to camera constraints; at unchanged binning, previous mount pixel scale can be retained, but lunar center must be reacquired. |
| Display | **Zoom** and **Fit** | Display only; does not change native ROI pixels. |
| Moon | **Auto-detect Moon** | Enable/disable routine lunar detection. |
| Moon | **Minimum dark-side margin** | Default **3.0% of lunar radius**; changes require examining the new boundary. Increasing the margin sacrifices dark-side area for more separation from the bright side. |
| Moon | **Phase source** | Approximate UTC model, or manually supplied Moon age in days. Phase fraction constrains geometry shape; actual orientation is estimated from the camera image. |
| Moon | **Auto-find Moon geometry** | A separate lower-exposure/gain acquisition sequence that looks for a stable reference fit; pauses tracking and flash analysis. |
| Moon | **Accept proposed geometry and lock** | Locks the proposed circle and curve; a low-confidence curve can remain **provisional**. |
| Moon | **Approve manually adjusted boundary** | Explicit operator approval required for provisional geometry before monitoring/guiding. Approval alone is **not proof of a fresh mount-verified lunar center**. |
| Moon | **Edit orange boundary**, **Push entire orange line**, **Locked circle radius**, **Move locked red circle** | Fine manual adjustments, available in locked mode. Positive push shifts toward darkness. |
| Mount | **Connect mount**, **N/S/E/W**, **Calibrate**, **Lock current Moon position**, **Enable drift correction** | Optional mount control. Calibrate cautiously and verify physical direction before autonomous corrections. |
| Flash | **Enable flash detection / event recording**; before/after frame count; sigma threshold; output folder | Start/stop candidate acquisition and saving. |

## 4. Recommended observing workflow

### A. Establish camera readout and ROI

1. Start the program and confirm the camera model, FPS and preview are sensible.
2. Choose RAW8/RAW16 and Bin1/Bin2 for the intended observing session; a change in binning later requires recalibration.
3. Drag an ROI containing the **entire Moon and some surrounding sky**, including both horns and the faint outer limb. Avoid clipping its edge. The selected ROI is rounded to camera-valid dimensions (width multiple of 8, height multiple of 2).
4. Use an exposure and gain that show the illuminated limb **without excessive clipping** for geometry acquisition. Science exposure can be increased later.

### B. Find and inspect geometry

*How the geometry is found:* the red circle is fitted to the sunlit limb using edge direction (the limb is the only long edge whose brightness rises toward the disk centre), with clipped limb points handled separately so blooming does not shift the centre. The orange line is a physical terminator model (bright-side direction and illuminated fraction, fitted to the whole disk), moved darkward by your margin and beyond any light connected to the day side. Clearance is never zero at the horns. The lunar phase is used only as a consistency check. If the fit disagrees with the phase or the image, or if much of the terminator or sunlit limb is outside the ROI, the line is offered as provisional, as before.

1. Under **MOON DETECTION**, leave **Automatic from capture UTC** selected if the computer clock is correct. The displayed lunar-age picture is schematic: it is **not** the camera's rotation/orientation.
2. Start **Auto-find Moon geometry**. The software tries an exposure/gain schedule, evaluates separate reference frames, and proposes a stable circle and terminator/search boundary. During this sweep, flash detection and automatic drift correction are stopped.
3. Check the **red circle** along the full visible outer limb. Especially with a saturated Moon, do **not** align it to a blooming halo.
4. Check the **orange curve** on the dimmest useful image. It should lie in the **dark region**, not pass through obvious illuminated pixels. Inspect both horn intersections: the curve should meet the red circle cleanly, not follow it tangentially for an extended distance.
5. Select **Accept proposed geometry and lock**. If its status is **provisional**, manually adjust the radius, circle position, and/or orange curve, then select **Approve manually adjusted boundary**. A displayed line alone does not mean it is approved.
6. Restore or increase exposure/gain for flash monitoring. With **Exposure ladder** checked (default), accepting Auto-find returns to the settings you had before Auto-find automatically, in steps of at most 1.8× brightness; moving the exposure/gain sliders while the geometry is locked does the same. Each step carries the true lunar centre measured at low exposure up into saturation and glare. The status line reports each step; flash monitoring and guiding are paused until it finishes, then you re-enable them. Check that scattered light has not expanded beyond the exclusion region.

**Exposure ladder details.** At the science exposure the Moon is then tracked against a template taken at that exposure, and checked by an earthshine-limb fit when the earthshine limb is visible. The overlay may follow normal tracking drift. If the position cannot be verified (clouds, the Moon leaving the ROI, a disagreeing limb fit), the geometry turns stale and holds, and flash monitoring and guiding pause, as before. The ladder needs a recently verified centre to start from; otherwise the new settings are applied directly and the limb is re-verified the old way. Each ladder writes `exposure_ladder_<UTC>.json` to the event folder (per step: settings, measured brightness ratio, match quality, saturation, how far the glare outline extends beyond the limb, limb-fit agreement). It is useful for checking the behaviour with your optics. The orange line is **not** updated as the phase changes during the night; re-run Auto-find every ~2 hours on long sessions.

**Manual boundary adjustment:** with locked geometry, use **Edit orange boundary (drag cyan points)** to change the curve locally; move the endpoints along the red circumference if necessary. The **Push entire orange line** control can shift the curve globally (positive = into darkness), but a **local horn problem should preferably be corrected locally**, not by moving the whole curve. **Reset circle / orange edits** restores the original locked geometry. Manual red-circle movement requires **Validate manually positioned circle** and then fresh image verification; it never itself authorizes a mount pulse.

**Very saturated image:** The software may produce **circle only**, **provisional**, or **no reliable terminator**. This is intentional. An overexposed frame cannot necessarily reveal the physical terminator. Reduce exposure/gain and reacquire rather than treating a proposed orange line as automatically safe. (The fitter models clipping explicitly and often still finds a valid line on clipped frames; a minimally clipped reference remains the best input.)

### C. Optional mount calibration and drift correction

1. Choose **Correction pulses**: **Guide pulses (mount guide rate)** (default, recommended) or **8× slew motion (v3.27 method)**. Then connect the requested backend: **Ekos D-Bus**, **ASCOM Alpaca**, **ASCOM COM** (Windows), or choose **No mount**. For Ekos, KStars/Ekos and the mount must already be running and connected. The status line reports whether the mount offers INDI timed guide pulses (and its guide rate, if the driver reports it); if it does not, corrections use 8× slew motion and the message says so. Guide pulses run at the guide rate set in the mount's INDI driver; 0.5×–0.9× sidereal is sensible. Do not let Ekos' guider or PHD2 guide the same mount at the same time.
2. Test small **N/S/E/W** moves while watching the Moon and mount. The manual buttons use the fast **8×** move (duration **50–200 ms**, field *Manual move / 8× calibration step*), which is convenient for recentring by hand. Use conservative values.
3. With a credible locked red circle, press **Calibrate N / S / E / W**. If it lacks a fresh trusted center, the software runs a **no-pulse preflight**, waiting up to **10 seconds** for independent lunar-limb verification. It does **not** need the orange boundary to be approved just to measure calibration motion.
4. Calibration issues direction pulses, measures the image displacement, checks the opposite directions and the conditioning of the resulting response matrix, and estimates reversal slack. It can abort if the Moon is not re-detected or motion is excessive. With guide pulses each step is **2000 ms** by default (field *guide calibration step*; aim for 8–12 px of movement). If the Moon moves less than 3 px, the step is doubled automatically (up to 6 s), so calibration can take 1–3 minutes. The result reports the response in px/s; below 1.5 px/s it suggests raising the mount guide rate. Changing the correction method requires a new calibration; changing the 8× slew speed does not affect a guide-pulse calibration.
5. Press **Lock current Moon position** to define the target displayed by the cyan cross. Verify it is the point you want to keep stationary.
6. Only after the boundary has been approved and calibration is valid, enable **Enable drift correction**. With guide pulses the default deadband is **5 px** and corrections come roughly every **2 seconds** (up to ~6 px per pulse, more when the error is large, never longer than 4 s), one axis at a time, each followed by independent verification. The Moon never jumps (about 4 px/s at 0.5× guide rate), and flash monitoring keeps its baseline. With 8× slew motion the default deadband is **12 px** and corrections come at most every **5 seconds** (up to 250 ms).
   **Correction strength:** "% of error per correction" (default 50 %) sets how much of the measured error one pulse removes. If corrections oscillate, lower it. If the Moon keeps drifting toward the edge of the deadband, raise it, or raise the mount guide rate.

   **After a sudden jump:** a gust or snag no longer switches drift correction off. Guiding pauses, sending no pulses, until the Moon is reliably found again: four independently verified centres agreeing over at least a second. Then it recentres by itself, also from large offsets. It still switches off for mount problems (wrong direction, error growing, no progress) and if the Moon jumps more than 8 times in 15 minutes.

   **If the Moon is lost:** after about 2 s of a held or lost centre, the program searches the whole frame for the Moon with the known radius. A limb fit and a match against the last confirmed frame must agree on 2 frames. Then the overlay jumps to the Moon, the status reads "Moon re-acquired …; confirming", and guiding resumes once the normal trackers confirm it. Nothing is re-acquired from cloudy or empty frames or from conflicting answers.
7. Watch the first several minutes. If the circle slips off the limb, direction appears wrong, or tracking shows repeated uncertainty, press **STOP TRACKING / MOUNT** and turn off automatic drift correction.

**Understanding status messages:**

| Message | Interpretation / first action |
|---|---|
| `PROVISIONAL manual geometry` | Circle/curve are visible but not yet approved. Inspect and approve before monitoring. |
| `CENTER HELD; center held: ... px` | A new center was inconsistent with the locked trusted reference; the red overlay may remain at its old position. Stop guiding and reacquire/verify instead of simply raising the deadband. |
| `Tracking paused: independent ... rim check failed` | No fresh independently confirmed physical lunar center. The mount should not correct on this frame. Reduce saturation or improve ROI/lunar-limb visibility. |
| `Tracking: confirming Moon center on another frame` | The system is waiting for a second consistent independently verified image. |
| `Tracking paused: searching for Moon after pulse` | Awaiting fresh post-pulse evidence; corrections are withheld. |
| `TRACKING STOPPED — ...` | An unsafe response was detected (e.g. wrong sign, lack of improvement). Inspect before manually restarting. With guide pulses, "no improvement" means 4 pulses in a row did not move the Moon in the commanded direction while it was more than 2× the deadband away. Check that the mount accepts guide pulses (cable/driver) and that nothing else is guiding it. |
| `Tracking paused: … waiting until the Moon is reliably found again` / `confirming the new Moon position (n/4 confirming frames)` | The Moon jumped or measurements disagreed. No pulses are sent; guiding resumes by itself once the position is confirmed. |
| `Tracking: large offset N px; confirming the Moon position before recentring` | Large offsets are corrected only while each correction is preceded by a strictly confirmed position. |
| `Calibration: x px for N ms; repeating with 2N ms guide pulses` | The guide calibration step was too short for your guide rate and image scale; it is lengthened automatically. |
| `Calibration preflight ... No mount pulses yet` | Lunar-center verification underway; no motor movement has begun. |

A checked **Enable drift correction** box can coexist with a **Tracking paused** message: the guiding state is enabled, but its verification gate has not authorized a new movement. It is not proof the mount is actively correcting.

**Moon larger than the field.** The program finds the limb, centre and orange boundary with about 10% of the disk outside the frame (one edge, or top and bottom when the Moon is taller than the sensor). Keep at least ~80% of the disk in view and set the Moon age/phase, which this case relies on. With less of the disk in view, the circle is usually still found, but the orange boundary needs manual review as before. Flash detection only searches the part of the dark side that is inside the frame.

### D. Start flash monitoring

1. Confirm a **non-stale, approved** boundary. In particular, after changing science exposure or camera mode, allow geometry/center reacquisition.
2. Set **frames before + after** (default **10** on each side) and the **sigma threshold** (default **8 sigma**, a heuristic detection threshold). Select the **Event output folder**.
3. Enable **flash detection / event recording**. Monitor the displayed capture FPS, analysis FPS, frames analyzed/evaluated, analysis drops, and the number of saved events.
4. Review every event manually and, if possible, against a second synchronized camera. A strong candidate is a **screening label**, not confirmation of a meteoroid impact. [Example: a real detection](example-detection.md) shows what a good candidate looks like.

The program samples the camera at its selected capture/ROI rate; the preview and geometry workers run more slowly. A lower on-screen preview FPS does not automatically mean the science camera is capturing at the same low rate.

The live search mask also excludes small static bright spots on the night side (sunlit peaks beyond the terminator, hot pixels), which twinkle in seeing. A trigger on the predicted path of a recently seen satellite is saved as `likely_satellite`. A satellite fast enough to be drawn as a streak in every frame is also saved as `likely_satellite`: the program finds the same streak in the neighbouring frames, stepping along its own direction (it looks in the whole frame, so frames where the satellite was still in the sky count too). `event.json` then contains a `streak` entry with its length, direction and speed in pixels per frame. A streak that appears in one frame only (cosmic ray or meteor) stays `likely_pixel_error`, with a note saying so.

### Running on a small fanless PC

- Use an ROI that contains the whole Moon and little else, and RAW8 unless you need RAW16. Analysis cost scales with the searched dark-side area, and USB/SDK cost with the ROI.
- Start with `--preview-fps 5`. Close other programs that use the CPU.
- Watch **analysis drops** (analysis could not keep up) separately from **SDK drops** (USB/camera). If analysis drops rise, reduce the ROI or the capture rate. If SDK drops rise, check USB and the high-speed readout setting. (QHY's SDK does not count dropped frames: *SDK drops: n/a*.)
- Lock the geometry for the observing run: in locked mode the search mask is translated rather than refitted, which is the cheapest mode.
- RAW16: the program detects whether the camera's ADC bits are right- or top-aligned in the 16-bit word. Check once that the RAW16 preview looks like the RAW8 preview.

## 5. Output files and timestamps

The event directory contains category subfolders (names used by the code):

```text
lunar_events/
  strong_candidate/
    YYYYMMDDTHHMMSS_microsecondsZ_xxxxxx/
      000_frame_000012345.png
      ...
      TRIGGER_MARKED.png
      event.json
  likely_satellite/
  likely_pixel_error/
  geometry_..._preview.png
  geometry_....json
  geometry_failed_..._raw_roi.png
  geometry_failed_....json
  session_YYYYMMDDTHHMMSS_microsecondsZ.json
```

Each event has native acquisition-depth PNGs for the selected pre/post frame window, a marked quick-look image of the trigger position, and `event.json` containing the category, trigger sequence/coordinates, ROI, per-frame host timestamps and camera settings at the trigger. RAW16 frames retain their `uint16` pixel container; `TRIGGER_MARKED.png` is an 8-bit display visualization.

**Critical timestamp limitation:** the code stores `time.time()` near receipt of the image. These are **host arrival timestamps**, not camera-provided exposure-start or exposure-midpoint UTC. Do not use them uncorrected for precise meteor timing or occultation astrometry; first establish and measure the capture latency/dead time and UTC clock accuracy. The JSON explicitly records this limitation.

On a normal application close, a `session_*.json` report records camera acquisition counts, SDK drops, analysis receipts/processed/evaluated/dropped counts, setting changes, saved-event category totals, accepted geometry and a bounded audit log of locked-center tracking. A forced termination may leave no final session report or unfinished event saves.

## 6. Troubleshooting

| Symptom | Likely cause / check |
|---|---|
| `ModuleNotFoundError: PySide6` | Activate your virtual environment (e.g. `~/venvs/kfds`) and install the package with `python -m pip install -r detector/requirements.txt`. Verify `which python`. |
| No camera or SDK failure | Check `ZWO_ASI_LIB` (ZWO) or `QHYCCD_LIB` (QHY), USB cable/USB permissions, the camera driver (and QHY firmware on Linux), and whether another application owns the camera. |
| Geometry is a straight orange line | Unverified **manual template**, not a detected terminator. Acquire a minimally clipped reference and re-run Auto-find. |
| Orange line overlaps bright terrain | Lower exposure for fit, adjust left/right horn locally, increase margin only if necessary, and examine science exposure after restoring it. |
| Full Moon or near new Moon fit refused | The automatic phase model rejects illumination fractions near 0% and 100%; the terminator geometry is ill-constrained. |
| Geometry changes when ROI changes | ROI-local coordinates and analysis caches reset; reacquire the Moon. Geometry lock at unchanged binning should retain absolute sensor position but still needs fresh verification. |
| `CENTER HELD … px from approved center` for a long time | The program re-acquires after ~2 s when the limb fit and the frame match agree. If the status keeps saying "limb fit and registration disagree" or "Moon not found", the frame is unusable (clouds, Moon outside the ROI): fix that, or re-run Auto-find. |
| Red circle stays at old position | The center guard rejected a new candidate or the limb measurement is stale. Check `CENTER HELD` and tracking audit; reacquire/verify. |
| Mount calibration stalls | A fresh center was not verified or calibration motion was too small/large. Check the status and try a safer pulse speed/duration; never override verification to force pulses. |
| Monitoring is enabled but no events | The mask may be unavailable because geometry is stale, too bright, or lacks dark/bright contrast; also inspect evaluated-frame counter, ROI and sigma threshold. |
| Analysis drops rise | Flash worker queue (size 12) may be overloaded. Reduce ROI, choose RAW8, lower `--preview-fps`, or reduce saved frame count; distinguish SDK drops from analysis-queue drops. |
| RAW16 preview almost white | The program detects whether RAW16 data are top- or right-aligned; if the preview is still wrong, report the camera model. |
| `Save backlog: event skipped` | More than ~400 MB of events are waiting for the PNG writer (slow disk or many triggers). Reduce ROI or before/after frames, or use a faster disk. |
| Very large event buffers | Reduce ROI, RAW16 to RAW8 if appropriate, or number of before/after frames. The GUI rejects predicted events above ~1 GB. |

### Collecting a reproducible bug report

Save the exact program version, full console traceback, camera name, ROI/binning/RAW mode, exposure, gain, selected lunar phase, screenshots **and** the original camera `geometry_*` or `geometry_failed_*` PNG+JSON pair. For tracking bugs, include the `session_*.json` audit and whether a calibration or guide pulse just occurred. A screenshot is useful for the UI but may be contrast-stretched and is less reliable for fitting diagnostics than raw reference pixels.

## 7. Known limitations

- The phase calculation is an approximate offline solar/lunar longitude model, **not** a precision ephemeris, libration solution or topocentric prediction.
- The orange curve is a conservative, manually reviewed **search** boundary, not a measured high-precision lunar terminator.
- The mask and classifier are experimental. Bright lunar topography, scattered light, saturation, satellites, cosmic rays, hot pixels and camera artifacts can yield false candidates.
- Driver behavior, especially mount pulse direction/stop behavior, can differ across Ekos/ASCOM devices. Mount hardware testing is required.
- The package includes automated tests but is **not** certified for unattended guiding or accurate impact timing.

For how the algorithms work, see [How KFDS works](how-it-works.md); for module-level details, the [developer guide](developer-guide.md). Saved events are described in [Event format](event-format.md).
