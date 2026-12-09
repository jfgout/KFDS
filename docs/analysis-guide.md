# KFDS Analysis — User Guide

`analysis/lunar_flash_photometry.py` is the offline companion to the detector. It measures the events that the detector saved: how bright the candidate was, how its brightness evolved frame by frame, and whether some light remained in the frame **after** the trigger. A real impact flash often lasts long enough to appear in two consecutive frames; a cosmic ray or hot pixel appears in one.

It is a **screening tool**: it produces measurements and plots to help you decide which candidates deserve a closer look. It does not confirm impacts and does not produce calibrated magnitudes.

- [Quick start](#quick-start)
- [What you get](#what-you-get)
- [Reading the results](#reading-the-results)
- [Recommended workflow](#recommended-workflow)
- [Options](#options)
- [Limitations to keep in mind](#limitations-to-keep-in-mind)
- [Troubleshooting](#troubleshooting)

For the exact algorithm, equations and code map, see the [analysis technical guide](analysis-technical-guide.md). For a complete real example, see [Example: a real detection](example-detection.md).

## Quick start

```bash
python -m pip install -r analysis/requirements.txt     # numpy, Pillow, matplotlib

# one event folder
python analysis/lunar_flash_photometry.py lunar_events/strong_candidate/20261202T114728_373240Z_176287

# a whole night: the detector's category folders contain the event folders,
# so use --recursive
python analysis/lunar_flash_photometry.py lunar_events --recursive \
    --output lunar_flash_photometry_results

# keep detailed outputs only for events with a significant next-frame signal
python analysis/lunar_flash_photometry.py lunar_events --recursive \
    --only-consecutive --threshold 3 --output lunar_flash_photometry_results
```

The input can be a single event folder, a single `event.json`, or a parent folder. Without `--recursive`, only direct sub-folders of the parent are searched.

## What you get

Example terminal output, for the real event in the [worked example](example-detection.md):

```text
[1/1] lunar_events/strong_candidate/20261118T015611_168350Z_1162bc
  Trigger: 3590  at (861.17, 289.50)  | reported detection SNR: 65.7
  Frames: 21 available, 0 missing | PNG crop analysis (not calibrated flux)
  Trigger excess r=3px: +1973.0 DN
  Next frame 3591: aperture r=3px +358.0 DN, empirical z=15.76
  Next template: +15.0% of trigger, empirical z=14.22
  Assessment: POSSIBLE residual (both estimators exceed threshold; verify independently)
```

For each event, a folder (`<event>/photometry/`, or `<output>/<event-folder-name>/` with `--output`) containing:

| File | Contents |
|---|---|
| `photometry.csv` | One row per frame: sequence number, host UTC, time relative to the trigger, local background offset, template amplitude, and background-subtracted brightness in each aperture |
| `lightcurve.png` | Brightness through each aperture (default radii 2, 3 and 5 px) versus time |
| `template_lightcurve.png` | How much of the trigger's own spatial pattern is present in each frame (trigger = 1) |
| `difference_crops.png` | Small background-subtracted cut-outs of the frame before, the trigger, the next frame and the one after, all with the same display stretch |

Plus one `lunar_flash_summary.csv` for the whole batch, with one row per saved event.

| Difference images | Aperture light curve |
|---|---|
| ![Difference images of a real candidate](images/real_event_difference_crops.png) | ![Aperture light curve of a real candidate](images/real_event_lightcurve.png) |

![Template light curve of a real candidate](images/real_event_template_lightcurve.png)

<sub>Real candidate of 2026-11-18 (not independently confirmed): the flash in frame 3590 is still visible, at about 15 % of its brightness, in frame 3591. The [worked example](example-detection.md) goes through these plots in detail.</sub>

## Reading the results

The analysis subtracts a background built from the **other** frames of the event (the trigger and the frame after it are left out, so a lingering flash is not subtracted from itself). It then measures the light at the trigger position in every frame.

**The verdict** compares the frame right after the trigger with the frame-to-frame scatter of all the other frames:

| Assessment | Meaning |
|---|---|
| `POSSIBLE residual (both estimators exceed threshold; verify independently)` | The next frame contains positive excess light at the trigger position, at least `--threshold` (default 3) times the scatter, in **both** the aperture and the template measurement. Consistent with a flash lasting more than one frame, **and also** with anything that stays there for two frames. |
| `No jointly significant next-frame residual in these estimators` | Nothing significant in the next frame. Typical of cosmic rays and hot-pixel hits, but also of a genuine flash that was shorter than one frame. |
| `Next-frame test unavailable` | The frame immediately after the trigger is missing. A later frame is never used as a substitute. |

**What to look at in the plots:**

- **Light curve:** a real flash rises in one frame and decays over one or a few frames; it should look similar in all apertures. A signal that grows with aperture radius, without a clear core, suggests background changes (seeing, scattered light) rather than a point source.
- **Template light curve:** values near 0 away from the trigger and a clear positive value in the next frame (for example 0.4 = 40 % of the trigger) indicate the same point-like pattern fading.
- **Difference crops:** a flash is a round blob the size of a star image, at the same place in both frames. An elongated streak is a satellite or cosmic ray. A blob that moves between frames is a satellite. A sharp single pixel is a hot pixel or cosmic ray.

## Recommended workflow

1. **Start from the detector's category.** `strong_candidate` events are the ones to analyse first. `likely_satellite` and `likely_pixel_error` are useful as negative controls.
2. **Run the analysis on the whole night** and sort the summary table by `next_template_z` / `next_ap3_z`.
3. **Inspect every candidate by eye**: the `TRIGGER_MARKED.png` the detector saved (is it on the dark side, away from the terminator?), the difference crops, and the original frames.
4. **Be careful with satellites.** A slowly moving satellite is still close to the trigger position one frame later, so it can produce a `POSSIBLE residual`. The demo sequence shows exactly this. The detector's `likely_satellite` label (and the `streak` / motion fields in `event.json`) are the better guide there.
5. **Look for independent confirmation**: a simultaneous detection by another telescope, ideally at another site, at the same lunar position and time.
6. **Archive the evidence**: keep the original event folder (`event.json` and PNGs) unmodified, together with the exact command line and the version of the script you used.

## Options

| Option | Default | What it does |
|---|---|---|
| `path` | (required) | Event folder, `event.json`, or a parent folder |
| `--recursive` | off | Search all nested folders for `event.json` (needed for the detector's `category/event` layout) |
| `--output DIR` | inside each event | Write results to `DIR/<event-folder-name>/` and the summary to `DIR/` |
| `--apertures R …` | `2 3 5` | Aperture radii in native pixels |
| `--crop-radius N` | `45` | Half-size of the cut-out read from each frame |
| `--annulus-inner R` / `--annulus-outer R` | `16` / `40` | Background ring used to remove a per-frame offset |
| `--template-radius R` | `6` | Radius of the trigger-shaped template |
| `--display-radius N` | `13` | Half-size of the difference-crop panels |
| `--threshold Z` | `3` | Minimum next-frame significance for both estimators |
| `--only-consecutive` | off | Only write plots/CSV (and summary rows) for events that pass the next-frame test; all events are still reported in the terminal |

The radii must satisfy: aperture < annulus inner < annulus outer < crop radius, and display radius < crop radius.

Choose apertures that match your seeing: the default 3 px primary aperture suits star images of about 2–4 px FWHM. For a heavily oversampled setup, enlarge apertures, annulus and crop together.

## Limitations to keep in mind

- **Units are PNG digital numbers**, background-subtracted, not photons, calibrated flux or magnitudes. With RAW16 events the numbers are on the 16-bit scale.
- **Fixed position:** apertures stay at the trigger position in every frame; there is no re-centring or tracking. Field drift between frames of an event is assumed negligible (it is tiny over the ~1 s of a typical event).
- **Timing:** the x-axis uses the detector's **host arrival** timestamps (when the PC received each frame), not exposure times. Don't use them for sub-frame timing without calibrating your system's latency.
- **Significance:** the two next-frame estimators use the same pixels, so they are correlated. The threshold is a practical screening rule, not a formal false-alarm probability. The scatter is an ordinary sample standard deviation over the other frames, so a few outlier frames can inflate it.
- **Output names:** with `--output`, results are stored by event-folder name. The detector's folder names are unique timestamps, so this only matters if you mix events from different sources with identical names.
- **Column names** `trigger_ap3_DN`, `next_ap3_DN`, … keep the "ap3" name even if you change the primary aperture.

## Troubleshooting

| Message | Likely cause | What to do |
|---|---|---|
| `No event.json found` | Pointed at the top-level folder without `--recursive` | Add `--recursive`, or point at an event folder |
| `Only N readable frames; at least 5 needed` | Event saved with very few frames, or PNGs missing | Check the folder; increase the detector's before/after frame count |
| `Trigger frame … not found` | Trigger PNG missing or renamed | Check `event.json` against the files |
| `too near image edge` | Candidate closer than `--crop-radius` to the frame border | Use a smaller crop radius (and annulus) for that event |
| `is color, not grayscale` | A colour or display image instead of the native frames | Use the detector's native PNGs |
| `Trigger has zero template power` | No signal at the given position | Check `trigger_xy_native` against the images |
