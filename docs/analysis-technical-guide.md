# KFDS Analysis — Technical and Developer Guide

Technical reference for `analysis/lunar_flash_photometry.py`. For everyday use, start with the [analysis user guide](analysis-guide.md).

## 1. Purpose and provenance

`lunar_flash_photometry.py` is an **offline batch screening program** for candidate lunar-impact-flash events recorded by the KFDS detector (`detector/lunar_viewer.py`, formerly *Lunar Flash Viewer*). It reads an `event.json` file and the corresponding event PNGs, subtracts a temporal background, measures the candidate's brightness through several fixed apertures, compares the immediate next frame with the trigger's spatial pattern, and generates diagnostic plots and CSVs.

**Source provenance:** This manual describes the script as saved on **November 19, 2026**, including the later `--only-consecutive` option; the copy in `analysis/` is that script with a two-line license header (GPL-3.0-or-later) and the optional `--gif` animations added in December 2026. The photometry itself is unchanged. It does not document the detector's geometry fitting, guiding, flash trigger or camera driver (see the [developer guide](developer-guide.md)).

**Scope:** The script produces `difference_crops.png`, a **single comparison panel of small difference-image cutouts**, and, with `--gif`, timestamp-labelled animated GIFs of a zoom around the trigger and of the whole frame. It does **not** produce calibrated fluxes or magnitudes.

## 2. Dependencies and execution model

- Python 3, with `numpy`, `Pillow` (`PIL`) and `matplotlib`.
- No PySide6, Qt, ZWO SDK, KStars/Ekos, INDI, or GPU is required.
- Batch command-line program; runs on Linux, macOS, and Windows with an ordinary Python environment.
- Uses Matplotlib's `Agg` noninteractive backend, so it can run headlessly on a cluster.
- Reads image cutouts from source PNGs; it does not load the entire frame sequence into RAM. With `--gif`, each full frame is read once more, one at a time, and only the (cropped or downscaled) GIF frames are kept in memory.
- Processing is serial: events are analyzed one at a time; there are no worker threads.

Install in a virtual environment (from the repository root):

```bash
source ~/venvs/kfds/bin/activate
python -m pip install -r analysis/requirements.txt
python analysis/lunar_flash_photometry.py --help
```

Examples:

```bash
# One event folder
python analysis/lunar_flash_photometry.py lunar_events/strong_candidate/EVENT_FOLDER

# Traverse the detector's category/event hierarchy
python analysis/lunar_flash_photometry.py lunar_events --recursive \
  --output lunar_flash_photometry_results

# Save detailed outputs only for events with a significant next-frame residual
python analysis/lunar_flash_photometry.py lunar_events --recursive \
  --only-consecutive --threshold 3 \
  --output lunar_flash_photometry_results
```

Note that the detector's output folder has category folders such as `strong_candidate/`, each containing event folders. Use `--recursive` for that nesting; without it, only direct child folders are discovered.

## 3. Source-file map

The implementation is a **single script** (529 lines). Everything is top-level; there are no classes.

| Approximate source lines | Symbol | Responsibility |
|---|---|---|
| 1-23 | license header, imports and backend | Runtime dependencies; select headless plotting |
| 26-40 | `load_crop(path, x, y, radius)` | Read a fixed-size image cutout centered on candidate position; reject edge cases and non-grayscale RGB |
| 43-55 | `robust_std`, `is_finite`, `fmt` | Noise and status formatting helpers |
| 58-66 | `event_folders(path, recursive)` | Discover events from one JSON, one directory, or child directories |
| 69-70 | `seconds_from_iso(ts)` | Convert ISO UTC timestamps into Unix seconds |
| 73-233 | `analyze(folder, meta_path, out_root, args)` | All photometry, screening, plots, CSVs and event summary |
| 236-419 | `gif_palette`, `gif_font`, `read_frame`, `padded_crop`, `to_levels`, `gif_label`, `save_gif`, `make_gifs` | Optional animated GIFs (`--gif`): see section 7.1 |
| 422-529 | `main()` | Define CLI (including the `--gif` option group), validate radii and GIF options, iterate events, write summary CSV |

The high-level control flow is:

```text
CLI main()
  |
  +-- parse arguments, discover event folders
  |
  +-- for each event --> analyze()
  |                     |
  |                     +-- event.json + PNG frame locations
  |                     +-- load_crop() for each available PNG
  |                     +-- temporal-median baseline
  |                     +-- per-frame annulus background correction
  |                     +-- fixed-aperture photometry
  |                     +-- trigger-template amplitude series
  |                     +-- next-frame threshold test
  |                     +-- optional --only-consecutive filtering
  |                     +-- per-event CSV and three PNG diagnostic plots
  |
  +-- aggregate accepted events into lunar_flash_summary.csv
```

## 4. Input data contract

Each event directory must contain an `event.json` and the corresponding PNG frames, with file names referenced relative to that folder. The script directly reads these keys:

| JSON key | Required? | Use |
|---|---|---|
| `trigger_xy_native` | Yes | Two-element `[x, y]` coordinate; must refer to pixels in **saved PNGs** |
| `trigger_sequence` | Yes | Integer sequence identifier of the trigger frame |
| `frames` | Yes | Array of per-frame records |
| `frames[].file` | Yes | Relative path to saved PNG |
| `frames[].seq` | Yes | Integer frame sequence, used to identify the immediately next frame |
| `frames[].utc` | Optional | Host-arrival ISO timestamp, preferred for the x-axis |
| `peak_snr` | Optional | Reported trigger detection SNR; printed and stored, **not recomputed** |
| `camera_at_trigger.exposure_us` | Optional | Used to estimate relative time if the timestamp series is absent, invalid, or non-monotonic; default 40,000 µs |

Minimal example (illustrative structure, not copied from a particular event):

```json
{
  "trigger_xy_native": [112.4, 95.8],
  "trigger_sequence": 1007,
  "peak_snr": 12.4,
  "camera_at_trigger": {"exposure_us": 50000},
  "frames": [
    {"seq": 1005, "utc": "2026-11-19T04:20:43.100Z", "file": "000_frame_000001005.png"},
    {"seq": 1006, "utc": "2026-11-19T04:20:43.150Z", "file": "001_frame_000001006.png"},
    {"seq": 1007, "utc": "2026-11-19T04:20:43.200Z", "file": "002_frame_000001007.png"},
    {"seq": 1008, "utc": "2026-11-19T04:20:43.250Z", "file": "003_frame_000001008.png"},
    {"seq": 1009, "utc": "2026-11-19T04:20:43.300Z", "file": "004_frame_000001009.png"}
  ]
}
```

The script needs **at least five readable frames** including the trigger, and **at least three other frames** after excluding trigger and immediately next frame. A missing PNG is logged and skipped; a missing trigger is fatal for that event. The *next frame* is explicitly `trigger_sequence + 1`, not merely the next available file in sorted order. If it is missing, next-frame inference is unavailable.

`load_crop()` crops each PNG to `(2 * crop_radius + 1)^2` pixels using a rounded center. It rejects a candidate too near any image edge to provide the full crop. RGB/RGBA PNGs are accepted only if the first three channels are exactly identical (grayscale encoded as RGB). The alpha channel is ignored. Pixel values are converted to `float32` while retaining their PNG DN scale.

**Coordinate assumption:** The candidate position must already be in the same local pixel coordinate system as the PNG (the detector's `trigger_xy_native` is; see [Event format](event-format.md)). If a future detector version saves absolute sensor positions or changes crop/binning conventions, an explicit coordinate transform will be needed before `load_crop()`.

## 5. Photometry algorithm, step by step

### 5.1 Temporal reference image

For each event, the program reads a small square around the trigger from every available frame. Let `I_k(x,y)` denote the cutout for frame `k`.

Construct a baseline pixel image using the median across frames **excluding both the trigger and its immediately consecutive frame**:

`B(x,y) = median_{k not in {trigger,next}} I_k(x,y)`.

This exclusion is intentional: if the flash has an afterglow in the next frame, its signal should not contaminate the baseline that will be subtracted from that same next frame. The first difference is

`D'_k(x,y) = I_k(x,y) - B(x,y)`.

This is temporal background subtraction, not a dark, flat or absolute photometric calibration.

### 5.2 Local background annulus

Create a radial distance map from the fractional trigger coordinates. For each frame, calculate a median offset within an annulus of radii `annulus_inner` to `annulus_outer` (defaults **16 to 40 native pixels**):

`b_k = median_{annulus} D'_k(x,y)`.

The working difference image is then

`D_k(x,y) = D'_k(x,y) - b_k`.

This removes a uniform per-frame background difference in that local area. It does not correct spatial gradients, lunar limb illumination drift, or PSF motion.

### 5.3 Fixed circular apertures

For each configured radius `r` (defaults **2, 3, 5 px**), compute the summed difference-image signal:

`F_{k,r} = sum_{distance(x,y) <= r} D_k(x,y)`.

Units are summed **PNG digital numbers (DN)**, not photons, electrons, flux-calibrated counts or magnitudes. The apertures are **fixed at the trigger position for every frame**: there is no registration, recentering, centroid fitting, or moving-star tracking.

### 5.4 Trigger-based matched template

Within `template_radius` (default **6 px**), use the trigger's own difference-image pixel values as a fixed spatial template `T`. Compute an amplitude for each frame:

`A_k = sum(D_k * T) / sum(T^2)`.

Consequently, **`A_trigger = 1`** (unless the template is degenerate, in which case the code raises an error). Other frame amplitudes describe how much of the *trigger-shaped residual* is present relative to the trigger. This is **not a fitted optical point-spread function (PSF)**, an independent verification, or a calibrated brightness measurement. A cosmic ray in the trigger will also define a template.

### 5.5 Empirical noise and the next-frame test

For the template amplitude sequence and each aperture signal series, estimate variation using the **sample standard deviation** (NumPy `std(..., ddof=1)`) across frames excluding the trigger and next frame.

The helper name `robust_std()` is misleading: it uses an ordinary sample standard deviation, **not** median absolute deviation or another outlier-resistant estimate.

The program calculates:

`z_ap = F_next,primary / sd(F_other,primary)`

`z_template = A_next / sd(A_other)`.

The *primary* aperture is radius **3 px** when included in `--apertures`; otherwise, it is the first configured aperture. With default threshold `3`, a **POSSIBLE residual** is reported only if a real consecutive next frame exists and **both** `z_ap >= 3` and `z_template >= 3`, with positive aperture and template amplitudes. These two tests are **correlated**, because they are based on the same pixel data. Their combination is a practical screening rule, not a formal combined p-value, a statistically independent confirmation, or proof of a lunar impact.

When `--only-consecutive` is supplied, events not passing the same criterion are summarized in the terminal **but do not produce per-event plot/CSV outputs**, nor are they included in the batch summary. Without that flag, all events that can be processed produce their outputs whether or not the immediate next frame is significant.

## 6. Timing model and limitations

The script attempts to parse `frames[].utc` for every frame and sets

`relative_ms[k] = 1000 * (arrival_utc[k] - arrival_utc[trigger])`.

It verifies that timestamps are finite and **strictly increasing**. If not, it falls back to

`relative_ms[k] = (seq[k] - trigger_sequence) * exposure_us / 1000`.

Both are approximations to exposure timing. The timestamps from the KFDS detector are **host frame-arrival timestamps**, not camera-confirmed exposure-start or exposure-midpoint UTC. The fallback ignores exposure overhead/dead time and assumes one exposure interval per sequence increment. Do not use these plots for sub-frame impact timing without independent camera timing/latency calibration.

## 7. Outputs and directory behavior

For each event, the default output folder is `<event_folder>/photometry/`. With `--output ROOT`, the folder becomes `ROOT/<event_folder_name>/`.

| File | Contents |
|---|---|
| `photometry.csv` | One row per available frame: sequence, UTC, relative milliseconds, annulus offset, template amplitude, each aperture excess |
| `lightcurve.png` | Multiple aperture difference-DN light curves (default radii 2/3/5 px) |
| `template_lightcurve.png` | Time series of matched-trigger template amplitude (trigger = 1) |
| `difference_crops.png` | Up to four fixed-stretch panels: frame before trigger, trigger, immediately next frame, subsequent frame when present |
| `cutout.gif` | With `--gif cutout` or `both`: animated zoom around the trigger (section 7.1) |
| `full.gif` | With `--gif full` or `both`: animated whole frame with the trigger circled (section 7.1) |
| `lunar_flash_summary.csv` | Batch-level event metrics, assessment and output folder; saved at CLI input folder (or its parent when a JSON was passed), unless `--output` supplied |

If all events fail `--only-consecutive` (or all encounter errors), the batch summary is not written. Failed events print to standard error; the process returns a nonzero exit status if any per-event exception occurred.

**Caveat:** With `--output ROOT`, event outputs are keyed by **event folder basename**, not their full relative path. If two different category directories contain event folders with the same name, outputs can overwrite each other. Consider changing this naming rule before large unattended batch processing.

The summary field names `trigger_ap3_DN`, `next_ap3_DN`, and related fields retain the `ap3` spelling even if 3 px was omitted from `--apertures` and the primary aperture changed. This can mislead downstream readers.

### 7.1 Animated GIFs (`--gif`)

`make_gifs()` runs inside `analyze()` after the PNG plots, so an event skipped by `--only-consecutive` gets no GIF. It uses the same frame list, trigger index `ti`, next-frame index `ni` and relative times `t_ms` as the photometry.

- **Frames:** all available frames, or `--gif-before` / `--gif-after` frames around the trigger. Each frame lasts `--gif-interval` ms; the trigger and the next frame last `--gif-hold` ms (default 4 × interval).
- **Palette:** a fixed 256-entry palette (252 grey levels, a yellow marker colour, white text, a black label band), so frames need no colour quantisation and no dithering. `to_levels()` maps image counts to that grey ramp through a linear stretch, an optional gamma (`v^(1/gamma)`), and `--gif-*-levels` grey steps.
- **`cutout.gif`:**
  - **Pixels:** `padded_crop()` reads a (2r+1)² cut-out around the rounded trigger position. Parts outside the frame are filled with the frame median, so events near an edge still animate.
  - **Mode:** `difference` subtracts the per-pixel median of the frames, excluding the trigger and next frame (the same exclusion rule as the photometry baseline).
  - **Stretch:** fixed for all frames. It is either `--gif-cutout-range`, or automatic from the median and MAD noise of frames more than one frame away from the trigger: background − 4σ to background + 30σ (`faint`), or up to 60 % of the trigger peak if higher (`peak`).
  - **Output:** enlarged with nearest-neighbour sampling to `--gif-cutout-size`; the trigger frame is outlined.
- **`full.gif`:**
  - **Stretch:** set by percentiles (`--gif-full-range`) of the trigger frame, applied to every frame.
  - **Scaling:** frames are resampled in floating point (box filter when shrinking) *before* quantisation. This averages noise, so fewer grey levels really compress (about 2.7 MB instead of 6.3 MB for the 21-frame, 1864-px-wide example at 800 px).
  - **Marker:** a circle of `--gif-marker-radius` native pixels.
- **Labels:** sequence number, `t_ms` relative to the trigger (the same timing model as the plots), and host-arrival UTC when available.
- **Use:** GIFs are display products; never measure on them.

## 8. Command-line reference

| Option | Default | Function |
|---|---|---|
| `path` | required | Event folder, `event.json`, or parent of event folders |
| `--recursive` | off | Discover any nested `event.json` files |
| `--output PATH` | event-local | Output root for one or many events |
| `--apertures R [R ...]` | `2 3 5` | Circular aperture radii in native pixels |
| `--crop-radius N` | `45` | Input cutout half-width; image width is `2N+1` |
| `--annulus-inner R` | `16` | Inner background radius |
| `--annulus-outer R` | `40` | Outer background radius |
| `--template-radius R` | `6` | Trigger-template fit radius |
| `--display-radius N` | `13` | Difference-panel cutout half-width |
| `--threshold Z` | `3` | Minimum next-frame z for both estimators |
| `--only-consecutive` | off | Suppress event files unless both next-frame tests pass |
| `--gif cutout\|full\|both` and `--gif-…` | off | Animated GIFs; all options are listed in the [analysis user guide](analysis-guide.md#animated-gifs) |

CLI validation enforces aperture radii below the inner annulus, outer annulus below crop radius, and display radius below crop radius. Not all invalid `template-radius` values are validated at argument-parsing time, so check custom radii carefully.

## 9. Worked developer trace

For an event with 21 listed frames, trigger sequence `50010`, and 1 missing PNG:

1. `main()` discovers its `event.json` and calls `analyze()`.
2. `analyze()` checks `trigger_xy_native`, frame paths and sequence numbers, and loads up to 20 `(2R+1)^2` crops.
3. It finds the exact trigger and checks for sequence `50011`. If that PNG is absent, next-frame screening cannot pass.
4. It constructs a median baseline excluding trigger and sequence `50011` if present.
5. For each of the 20 crops it subtracts both baseline and median annulus offset.
6. It measures sums at each aperture radius and correlation with the frozen trigger template.
7. It calculates empirical next-frame scores and chooses one assessment label.
8. It optionally suppresses outputs according to `--only-consecutive`.
9. It saves CSV and three PNGs and returns a dict to `main()`.
10. `main()` writes the aggregate summary over saved events.

## 10. Common errors and data-quality checks

| Symptom / message | Likely issue | Recommended action |
|---|---|---|
| `No event.json found` | Wrong parent level or no nested recursion | Add `--recursive` or point directly to event folder |
| `Only N readable frames; at least 5 needed` | Missing/partial capture | Check `event.json`, image paths, save completion |
| `Trigger frame ... not found` | Trigger PNG missing or sequence mismatch | Check filenames and `frames[].seq` |
| `too near image edge` | Candidate closer than `crop-radius` to a PNG boundary | Reduce crop radius if background annulus still fits, or fix acquisition ROI |
| `is color, not grayscale` | RGB image has different channels | Analyze native grayscale PNG, not a colorized preview |
| `Trigger has zero template power` | Trigger difference image contains no detectable template | Inspect trigger and baseline; check pixel coordinates |
| No next-frame inference | Sequence immediately after trigger absent | Do not use a later frame as a substitute; note missing evidence |
| Odd relative milliseconds | Missing or non-monotonic arrival times | Check UTC strings and fall-back exposure interval |
| No `photometry/` output in filtered mode | Next-frame evidence below threshold | Rerun without `--only-consecutive` to inspect all candidates |

To reduce false positives, check for cosmic rays, hot pixels, satellite trails, compression artifacts, camera readout glitches, field drift and saturated illumination. The original code does not automatically classify or reject each of these in its offline analysis.

## 11. Modifying the code safely

Suggested change points:

- **New diagnostic images:** after `diffs` is computed in `analyze()`, near the `difference_crops.png` block (where `make_gifs()` is also called). Label `frames[].utc` as *host arrival UTC*, keep the display stretch fixed across frames, and retain native source PNGs.
- **Better background model:** replace `baseline` and `ann_offset` calculations, but keep the trigger/next-frame exclusion and compare science outputs against a fixed fixture before deployment.
- **Subpixel alignment / tracking:** add per-frame registration before measuring `apertures` or `amp`. Any resampling alters noise covariance; do not silently treat resulting z-scores as independent measurements.
- **True uncertainty estimates:** replace `robust_std()` with an explicitly named estimator, and check whether Poisson noise, detector gain/read noise, covariance, and small sample counts require a different model.
- **Multiple-frame afterglow analysis:** generalize `ni` to a specified post-trigger sequence list, preserve baseline exclusion, account for multiple comparisons, and keep reported inference separate from impact confirmation.
- **Calibrated flux / magnitude:** read linear sensor data and calibration metadata, apply dark/flat/bias corrections, validate saturation/bit depth, and use a proper photometric calibration source. PNG DN is insufficient for absolute magnitude by itself.
- **Event grouping:** use full relative event paths or unique event IDs when saving into `--output ROOT` to avoid filename collisions.
- **Refactoring:** divide `analyze()` into loading, preprocessing, photometry, screening, and export functions, with typed intermediate arrays; keep the CLI wrapper backward compatible.

For regression safety, establish synthetic tests covering: no signal, one-frame-only pulse, two-frame residual, a missing immediate-next frame, missing timestamps, drifted frame positions, large gradients, saturated pixels, RGB display PNGs, edge-near detections, unusual apertures, and identically named events under different categories.

## 12. Reproducibility and validation

Run the tests (they are separate from the script itself):

```bash
cd analysis
python -m unittest discover -s tests -v
```

The tests (`analysis/tests/test_photometry.py`) generate temporary synthetic `event.json` + PNG frames and run the actual CLI. They cover: a two-frame flash (possible residual, all output files, trigger template amplitude = 1), a single-frame pulse, `--only-consecutive` filtering and the batch summary, a missing next frame, 16-bit PNGs, and recursive discovery of category folders. For `--gif` they cover:

- image sizes, frame counts and per-frame durations;
- frame ranges, labels and looping;
- native size and no upscaling of the full frame;
- difference mode on 16-bit frames near the image edge;
- no GIFs for events skipped by `--only-consecutive`;
- rejection of invalid options. Synthetic success confirms expected code paths but is not validation against real lunar impacts or camera calibration.

Preserve original `event.json`, raw PNG frames, the command line, and analysis script hash for each scientifically reported event. If you modify the algorithm, update output version metadata and rerun known negative and positive controls before comparing with older results.
