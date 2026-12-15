# Event folder format

The detector and the analysis tool only communicate through the event folders the detector writes. This page documents that format, so that you can write your own tools, or check what a saved file means.

## Folder layout

By default the detector writes to `lunar_events/` (the output folder can be changed in the GUI):

```text
lunar_events/
├── strong_candidate/
│   └── 20261202T114728_373240Z_176287/        ← one event (trigger time UTC + random suffix)
│       ├── 000_frame_000060268.png            ← native frames, before the trigger …
│       ├── …
│       ├── 010_frame_000060278.png            ← … the trigger frame …
│       ├── …
│       ├── 020_frame_000060288.png            ← … and after it
│       ├── TRIGGER_MARKED.png                 ← 8-bit quick-look with the trigger circled
│       └── event.json                         ← metadata (below)
├── likely_satellite/
├── likely_pixel_error/
├── session_YYYYMMDDTHHMMSS_ffffffZ.json      ← run report, written on normal exit
├── exposure_ladder_<UTC>.json                 ← one per exposure ladder
└── geometry_*.png / geometry_*.json           ← geometry snapshots (also geometry_failed_*)
```

- **Event folder name:** `YYYYMMDDTHHMMSS_ffffffZ_xxxxxx`, the host time of the trigger frame (UTC, microseconds) plus a random 6-character suffix, so names are unique.
- **Frame files:** `NNN_frame_SSSSSSSSS.png`, where `NNN` is the position in the event (000 = first saved frame) and `SSSSSSSSS` the camera frame sequence number. Frames are saved at the **acquisition bit depth**: 8-bit for RAW8, 16-bit container for RAW16. They are the ROI exactly as read out, without any processing.
- **`TRIGGER_MARKED.png`** is for viewing only (8-bit, RGB, annotated). Don't measure on it.

## `event.json`

Example (from the synthetic demo; frame list shortened):

```json
{
  "category": "likely_satellite",
  "peak_snr": 10.9,
  "trigger_sequence": 83,
  "trigger_xy_native": [206.19, 220.29],
  "trigger_xy_analysis": [206.19, 220.29],
  "downsample_factor": 1,
  "detected_area_analysis_px": 31,
  "detected_area_native_px": 36,
  "native_aspect_ratio": 5.79,
  "motion_analysis_px": 0.0,
  "continues_recent_moving_track": false,
  "classification_note": "Heuristic: requires human review; not confirmed impact",
  "streak": {
    "satellite": true,
    "angle_deg": 45.0,
    "length_native_px": 19.5,
    "matched_neighbour_frames": 8,
    "velocity_native_px_per_frame": [29.53, 29.49]
  },
  "consecutive_frames": true,
  "analysis_frames_dropped_total": 0,
  "roi": [0, 0, 900, 840],
  "camera_adc_depth": 8,
  "camera_at_trigger": {"exposure_us": 10000},
  "trigger_host_utc": "2023-11-14T22:13:20.820000+00:00",
  "frame_count": 13,
  "timestamp_note": "Host arrival timestamps, NOT guaranteed camera exposure UTC",
  "temperature_note": "Sensor temperature is the most recent SDK telemetry sample, not an exact trigger-instant measurement.",
  "frames": [
    {"file": "000_frame_000000077.png", "utc": "2023-11-14T22:13:20.760000+00:00", "seq": 77},
    {"file": "001_frame_000000078.png", "utc": "2023-11-14T22:13:20.770000+00:00", "seq": 78}
  ],
  "marked_trigger_png": "TRIGGER_MARKED.png",
  "trigger_frame_index": 6
}
```

### Fields

**Identification and classification**

| Field | Type | Meaning |
|---|---|---|
| `category` | string | `strong_candidate`, `likely_satellite` or `likely_pixel_error`. The folder the event is stored in. A heuristic label, not a confirmation. |
| `classification_note` | string | Human-readable caveat; for a single-frame streak it says "cosmic ray or meteor". |
| `peak_snr` | number | Peak positive residual of the trigger (frame minus running baseline) divided by the robust frame noise, on the 8-bit analysis image (RAW16 is scaled to 8 bits for detection). A trigger needs a residual above max(sigma × noise, 15 levels), with sigma set in the GUI (default 8). |
| `continues_recent_moving_track` | bool | The trigger lies on the predicted path of a recently classified satellite. |
| `motion_analysis_px` | number | Displacement of the detection over the post-trigger frames, in analysis pixels. More than 3 px means a moving object. |
| `streak` | object, optional | Present when the trigger was elongated and checked as a possible fast satellite: `satellite` (bool), `angle_deg` (0–180°, from +x toward +y in image coordinates), `length_native_px`, `matched_neighbour_frames`, `velocity_native_px_per_frame` (`[vx, vy]`, or `null`). |

**Position and morphology**

| Field | Type | Meaning |
|---|---|---|
| `trigger_xy_native` | `[x, y]` | Trigger position in the **saved PNG pixel coordinates** (ROI-local, native resolution). This is what the analysis tool uses. |
| `trigger_xy_analysis` | `[x, y]` | Same position in the (possibly downsampled) analysis image. |
| `downsample_factor` | int | Analysis image scale factor: 1 = full resolution; 2 = 2×2 max-pooled, used for large ROIs. |
| `detected_area_analysis_px`, `detected_area_native_px` | int | Number of brightened pixels at analysis and native resolution |
| `native_aspect_ratio` | number or null | Elongation of the native footprint. Point sources are close to 1; streaks are large. |
| `roi` | `[x, y, w, h]` | Camera ROI on the sensor (sensor pixels at the current binning). Sensor position = ROI origin + `trigger_xy_native`. |

**Frames and timing**

| Field | Type | Meaning |
|---|---|---|
| `trigger_sequence` | int | Camera sequence number of the trigger frame |
| `trigger_frame_index` | int | Index of the trigger in `frames` |
| `frames[]` | list | One entry per saved PNG: `file` (relative path), `seq` (sequence number), `utc` (host arrival time, ISO 8601) |
| `frame_count` | int | Number of saved frames (before + trigger + after) |
| `consecutive_frames` | bool | `true` if the saved sequence numbers have no gaps |
| `analysis_frames_dropped_total` | int | Frames the analysis could not process since monitoring started (PC too slow). Not the same as camera/USB drops. |
| `trigger_host_utc` | string | Host arrival time of the trigger frame |
| `timestamp_note` | string | Reminder that times are **host arrival** times, not camera exposure times |
| `frames[].gps` | object, optional | GPS cameras (QHY174M-GPS) only: the camera's own GPS-latched times for that frame: `start_utc` and `end_utc` (exposure start and end, ISO 8601, µs), `now_utc`, `exposure_us`, `state` (`on`, `searching`, `locking`, `locked`), `locked`, `sequence` (the camera's frame counter), `latitude`, `longitude`, `pps_count` (10 MHz clock ticks in the last GPS second, used to correct the clock's drift), the flag bytes, and `raw` (the 44-byte header as hex, for re-decoding). **Use these times only when `locked` is true.** |
| `trigger_gps` | object, optional | The trigger frame's `start_utc`, `end_utc`, `exposure_us`, `state`, `locked` and `sequence` |

**Camera**

| Field | Type | Meaning |
|---|---|---|
| `camera_adc_depth` | int | Sensor ADC bit depth reported by the camera |
| `camera_at_trigger` | object | Camera state for the trigger frame. Real cameras report `exposure_us`, `gain`, `roi`, `binning`, `pixel_format` (`RAW8`/`RAW16`), `high_speed`, `cooler_on`, `target_temperature_c`, `sensor_temperature_c`, `sensor_temperature_sample_utc`, `cooler_power_percent`, `camera_name`, `sensor_adc_bit_depth`. |
| `temperature_note` | string | The temperature is the latest telemetry sample, not measured at the trigger instant |
| `marked_trigger_png` | string | File name of the quick-look image |

### Timing caveat

All `utc` values are taken with the PC clock when each frame **arrives** from the camera (`time.time()`), not when it was exposed. The offset includes USB transfer and driver latency, and the PC clock is only as good as its time synchronisation (use NTP or GPS). Measure your system's latency before using these timestamps for anything that needs better than roughly a frame of accuracy.

With a **QHY174M-GPS**, each frame also carries the exposure start and end measured by the camera's GPS (`frames[].gps`), independent of the PC. The session report's `gps` block gives the fix, the share of locked frames and the typical delay between the end of an exposure and the frame's arrival at the PC (`arrival_delay_ms_median`), which is also a measurement of your system's latency. Verify the camera's timing once with the method your timing community uses (for example an LED/PPS test) before relying on it at the millisecond level.

## Using events in your own tools

A minimal Python reader:

```python
import json, pathlib
import numpy as np
from PIL import Image

event = pathlib.Path('lunar_events/strong_candidate/20261202T114728_373240Z_176287')
meta = json.loads((event / 'event.json').read_text())
frames = [np.asarray(Image.open(event / f['file'])) for f in meta['frames']]
trigger = frames[meta['trigger_frame_index']]
x, y = meta['trigger_xy_native']
print(meta['category'], meta['peak_snr'], trigger.dtype, trigger[int(round(y)), int(round(x))])
```

New fields may be added in future versions. Readers should ignore keys they don't know, and treat `streak` and the extended `camera_at_trigger` keys as optional.
