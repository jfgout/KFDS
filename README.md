# KFDS — KStars Flash Detection Software

[![License: GPL v3](https://img.shields.io/badge/License-GPLv3-blue.svg)](LICENSE)

**Real-time detection and offline analysis of meteoroid impact flashes on the night side of the Moon.**

KFDS watches a high-frame-rate video stream of the Moon and looks for brief, point-like brightenings on the unilluminated part of the disk. These are the flashes produced when small meteoroids strike the lunar surface. It saves every candidate with the frames before and after it, labels it, and comes with a separate tool that measures each saved event.

KFDS was first built around **KStars/Ekos**, hence the name, and integrates with it for mount control. KStars is **not required**: the detector runs with just a ZWO or QHY camera, and can also drive a mount through ASCOM.

![A real KFDS detection: the saturated sunlit crescent, the earthshine-lit dark side, and a flash candidate circled with a native-pixel zoom](docs/images/real_event_overview.png)

<sub>A real `strong_candidate` recorded with KFDS on 2026-11-18 at 01:56:11 UTC (ZWO ASI2600MM Duo, ≈ 22 frames/s). Not independently confirmed. The sunlit crescent is deliberately overexposed so that the dark side, where flashes are searched for, is visible. Full walkthrough: [docs/example-detection.md](docs/example-detection.md).</sub>

---

## Contents

- [What KFDS does](#what-kfds-does)
- [What a flash looks like](#what-a-flash-looks-like)
- [Features](#features)
- [Important: what a candidate is and is not](#important-what-a-candidate-is-and-is-not)
- [Requirements](#requirements)
- [Quick start](#quick-start)
- [Try it without a telescope](#try-it-without-a-telescope)
- [A typical observing night](#a-typical-observing-night)
- [Documentation](#documentation)
- [Repository layout](#repository-layout)
- [Testing](#testing)
- [Contributing](#contributing)
- [License](#license)
- [Acknowledgements](#acknowledgements)

## What KFDS does

KFDS has two programs that work as a pipeline:

| Component | Folder | What it does | Runs |
|---|---|---|---|
| **Detector** | [`detector/`](detector/) | Live camera control and preview, finds the Moon and its terminator, builds a search mask over the dark side, detects and classifies flashes, saves events. Optionally keeps the Moon centred by guiding the mount. | At the telescope, in real time (GUI) |
| **Analysis** | [`analysis/`](analysis/) | Batch photometry of saved events: light curves through several apertures, a matched-template measurement, and a test for a residual in the frame after the trigger. Plots and CSV files per event, plus a summary table. | Afterwards, anywhere (command line) |

```mermaid
flowchart LR
    CAM["ZWO ASI or QHYCCD camera<br/>(RAW8/RAW16 video)"] --> DET["KFDS detector<br/>detector/lunar_viewer.py"]
    MOUNT["Mount<br/>(KStars/Ekos INDI or ASCOM, optional)"] <-. guide pulses .-> DET
    DET --> EV["Event folders<br/>event.json + PNG frames"]
    EV --> ANA["KFDS analysis<br/>analysis/lunar_flash_photometry.py"]
    ANA --> OUT["Light curves, difference images,<br/>photometry.csv, summary CSV"]
```

The two programs only share the event folder format, documented in [docs/event-format.md](docs/event-format.md).

## What a flash looks like

An impact flash is a **sudden, point-like brightening on the dark side** that fades within a few tens of milliseconds, often visible in only one or two video frames. Here is the event above, zoomed to native pixels:

<p align="center">
  <img src="docs/images/real_event_cutout.gif" alt="Animated zoom of the 21 frames saved around the flash: a bright spot appears in one frame, is fainter in the next, then vanishes" width="246">
</p>

![Raw-frame zooms: nothing in frame 3589; a bright compact spot in 3590; a faint spot at the same place 42 ms later in 3591; back to the background in 3592](docs/images/real_event_zoom_sequence.png)

Nothing is there before; a compact spot appears in frame 3590, is still visible at the same place in frame 3591 (42 ms later), and has essentially faded by frame 3592. It doesn't move (not a satellite), it isn't a streak (not a cosmic-ray track), and it lasts more than one frame. The analysis tool measures that persistence:

| Background-subtracted cut-outs (frames 3589–3592) | Light in a 2/3/5 px aperture, frame by frame |
|---|---|
| ![Difference images from the analysis tool](docs/images/real_event_difference_crops.png) | ![Aperture light curve from the analysis tool](docs/images/real_event_lightcurve.png) |

The next frame keeps about 15–18 % of the trigger's light, **15.8 σ** above the frame-to-frame noise. The step-by-step reading of these plots is in the [worked example](docs/example-detection.md).

## Features

**Detector**

- **Moon geometry:**
  - **Limb fit:** the edge-direction fit of the limb ignores crater rims, the terminator, stars and the frame border.
  - **Saturation:** saturated limb points are handled explicitly, so blooming doesn't shift the centre.
  - **Terminator model:** the terminator is fitted photometrically to the whole disk.
  - **Search boundary (orange line):** drawn conservatively into the dark side, with extra clearance at the horns.
- **Works on difficult images:**
  - **Glare:** heavy saturation and internal reflections, such as the glare from Hyperstar-type optics.
  - **Exposure ladder:** a steady geometry carried from a low exposure up to the science exposure.
  - **Moon larger than the sensor:** a Moon that is about 10 % outside the field.
- **Flash detection:**
  - **Detection:** a running temporal baseline with a robust noise estimate and a sigma threshold.
  - **What is excluded:** the sunlit hemisphere, the horns, the limb, and twinkling sunlit peaks.
  - **What is saved:** every event keeps its frames before and after the trigger at native bit depth.
- **Classification** of each event as `strong_candidate`, `likely_satellite` (including fast satellites that are a streak in every frame) or `likely_pixel_error` (hot pixels, cosmic rays).
- **Guiding (optional):**
  - **Pulses:** real **INDI timed guide pulses** through KStars/Ekos, or ASCOM `PulseGuide`.
  - **Calibration:** done automatically.
  - **Safety:** every correction is verified, and guiding pauses and recentres on its own after a jump.
  - **Recovery:** the Moon is re-acquired automatically if it is lost.
- **Built for small fanless PCs:**
  - **Separate threads:** capture, preview and analysis each run in their own thread.
  - **Configurable preview rate.**
  - **Cheaper analysis:** analysis is limited to the search area, and the mask is shifted rather than recomputed.

**Analysis**

- **Batch processing:** a single event folder, or a whole night's category tree.
- **Light curves:**
  - **Aperture photometry:** background-subtracted, at several radii.
  - **Template amplitude:** matched to the trigger's own shape.
- **Next-frame residual test:** a flash that is still visible in the following frame is screened with two estimators.
- **Outputs:** fixed-stretch difference images, a CSV per event, and a batch summary (see [What a flash looks like](#what-a-flash-looks-like)).
- **Animated GIFs (optional):** a zoom around the flash and/or the whole frame, with frame numbers and times, at the size and speed you choose (`--gif`). The animation above was made this way.

## Important: what a candidate is and is not

> [!WARNING]
> A `strong_candidate` is a **screening label, not a confirmed lunar impact.** Cosmic rays, hot pixels, satellites, glints and camera artefacts can all produce candidates. A flash is usually considered confirmed only when it is seen **simultaneously by an independent second telescope** (ideally at another site) and checked by eye.

- **Timestamps are host arrival times** (when the PC received each frame), not camera exposure times. Calibrate your system's latency before using them for precise timing. With a QHY174M-GPS, every saved frame also carries the exposure start/end measured by the camera's GPS.
- **Photometry is in PNG digital numbers**, not calibrated flux or magnitudes.
- **Guiding moves real hardware.** Learn the program's **STOP TRACKING / MOUNT** button and your mount's own emergency stop. Watch the first minutes of any new guiding setup.

## Requirements

**Hardware**

- A telescope and a **ZWO ASI or QHYCCD camera**. A fast camera with a small region of interest gives the best frame rates.
- Optional: a mount controlled by **KStars/Ekos (INDI)** on Linux, or by **ASCOM** (Alpaca on any OS, COM on Windows).
- A PC: KFDS is designed to run on a basic fanless Linux mini-PC.

**Software**

| | Detector | Analysis |
|---|---|---|
| Python | 3.10+ (64-bit) | 3.8+ |
| Packages | `numpy`, `opencv-python`, `PySide6`, `zwoasi`, `scipy` | `numpy`, `Pillow`, `matplotlib` |
| Other | ZWO ASI SDK library (`libASICamera2`) or QHY SDK library (`libqhyccd`); optionally KStars/Ekos or an ASCOM driver | none |
| Tested on | Linux (with KStars/Ekos) | Linux; should run anywhere Python runs |

Windows and macOS are supported at source level for the detector but are less tested. See [docs/installation.md](docs/installation.md).

## Quick start

```bash
git clone https://github.com/jfgout/KFDS.git
cd KFDS
python3 -m venv ~/venvs/kfds
source ~/venvs/kfds/bin/activate
python -m pip install -r detector/requirements.txt -r analysis/requirements.txt
```

**Windows, without the command line:** download `KFDS-<version>-setup.exe` from the *Releases* page, install the camera's driver and SDK, run the installer, and start *KFDS Lunar Flash Detector*. A start window lets you choose the camera and options ([details](packaging/windows/README.md)).

**Run the detector** (camera connected, ZWO or QHY SDK installed):

```bash
export ZWO_ASI_LIB=/path/to/libASICamera2.so    # only if the SDK is not found automatically
export QHYCCD_LIB=/path/to/libqhyccd.so          # QHY cameras: the same
python detector/lunar_viewer.py
```

Useful start-up options: `--camera 0` (or `--camera qhy`, `--camera zwo:1`…), `--bin 1|2`, `--width W --height H` (initial ROI), `--preview-fps 5` (lighter display on small PCs) and `--analysis-threads 2`.

**Analyse a night of events** (the detector writes them to `lunar_events/` by default):

```bash
python analysis/lunar_flash_photometry.py lunar_events --recursive \
    --output lunar_flash_photometry_results
```

## Try it without a telescope

The detector ships with a synthetic test sequence: a crescent Moon with a two-frame flash, a hot pixel, a cosmic-ray streak and two kinds of satellites. It runs the real flash-detection code on it and saves real event folders, which you can then pass to the analysis tool:

```bash
python detector/tools/flash_injection.py --streaks --output demo_events
python analysis/lunar_flash_photometry.py demo_events --recursive --output demo_results
```

You should get one `strong_candidate`, two `likely_pixel_error` and three `likely_satellite` events. The analysis reports a next-frame residual for the two-frame flash, and also for both triggers of the slowly moving satellite, which is still near the trigger position one frame later. Use the analysis result together with the detector's category, not instead of it.

## A typical observing night

1. **Frame the Moon.** Choose RAW8/RAW16 and binning. Draw an ROI around the whole Moon plus a little sky, and set an exposure that shows the sunlit limb without heavy clipping.
2. **Find the geometry.** Press **Auto-find Moon geometry** and check the red circle (limb) and the orange line (search boundary, which must lie in the dark). Then **Accept and lock**.
3. **Go to the science exposure.** The exposure ladder raises exposure and gain in steps, keeping the geometry locked on the true Moon even when it saturates.
4. **Optional, guiding:** connect the mount (KStars/Ekos or ASCOM), **Calibrate**, **Lock current Moon position**, **Enable drift correction**.
5. **Start flash detection.** Set the frames kept before and after each trigger (default 10) and the threshold (default 8 σ).
6. **Next day:** review the event folders, run the analysis tool, and compare candidates with other observers.

The full walkthrough is in the [detector user guide](docs/detector-guide.md).

## Documentation

| Document | For |
|---|---|
| [Installation](docs/installation.md) | Python environment, ZWO and QHY SDKs, KStars/Ekos and ASCOM setup, small-PC tips |
| [Example: a real detection](docs/example-detection.md) | One real event from the telescope to the analysis, and how to read it |
| [Detector user guide](docs/detector-guide.md) | Every control, the observing workflow, status messages, troubleshooting |
| [Analysis user guide](docs/analysis-guide.md) | Running the photometry, reading its plots and verdicts |
| [How KFDS works](docs/how-it-works.md) | The algorithms: geometry, tracking, flash detection, classification, guiding |
| [Event format](docs/event-format.md) | The event folder and `event.json` fields shared by both programs |
| [Detector developer guide](docs/developer-guide.md) | Architecture, module map, invariants, testing |
| [Analysis technical guide](docs/analysis-technical-guide.md) | Step-by-step photometry algorithm and code map |
| [Changelog](CHANGELOG.md) | Release notes, including validation benchmarks |

## Repository layout

```text
KFDS/
├── README.md
├── LICENSE                        GNU GPL v3
├── CHANGELOG.md
├── CONTRIBUTING.md
├── detector/                      real-time detector (GUI)
│   ├── lunar_viewer.py            ← start here: main program
│   ├── robust_geometry.py         Moon limb + terminator fitting
│   ├── flash_detection.py         flash search, classification, event saving
│   ├── ekos_tracking.py           KStars/Ekos (D-Bus/INDI) mount control and guiding policy
│   ├── mount_backends.py          ASCOM Alpaca / COM mount control
│   ├── exposure_ladder.py, trusted_center.py, lunar_reacquire.py, …
│   ├── ekos_diagnostics.py        read-only check of your KStars/Ekos mount setup
│   ├── requirements.txt
│   ├── tests/                     automated tests (no camera or mount needed)
│   └── tools/                     simulators, benchmarks, synthetic data
├── analysis/                      offline event photometry (command line)
│   ├── lunar_flash_photometry.py
│   ├── requirements.txt
│   └── tests/
└── docs/                          user and developer documentation
```

## Testing

No camera, mount or display is needed:

```bash
cd detector && python -m pytest -q             # detector: ~175 tests, about 2 minutes
cd ../analysis && python -m unittest discover -s tests -v
```

The detector tests include closed-loop simulations that run the real detection, calibration and guiding code against a simulated camera, mount and clock. The `detector/tools/` folder has the simulators and benchmarks used to validate changes (see the [developer guide](docs/developer-guide.md)).

## Contributing

Bug reports, field reports and pull requests are welcome; see [CONTRIBUTING.md](CONTRIBUTING.md). Saved event folders and `session_*.json` reports are the most useful attachments when something goes wrong at the telescope.

## License

Copyright (C) 2026 Jean-Francois Gout

KFDS is free software: you can redistribute it and/or modify it under the terms of the GNU General Public License as published by the Free Software Foundation, either version 3 of the License, or (at your option) any later version. It is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See [LICENSE](LICENSE) for the full text.

In short: you may use KFDS for any purpose, study and change it, and share it, including modified versions. If you distribute KFDS or software based on it, you must do so under the same license and make the source code available.

The ZWO ASI SDK and the QHYCCD SDK are not part of KFDS and are not distributed with it; they are downloaded separately from ZWO and QHYCCD under their own terms.

## Acknowledgements

- [KStars/Ekos](https://kstars.kde.org/) and [INDI](https://www.indilib.org/): the observatory control software KFDS was first built around.
- ZWO for the ASI camera SDK, and the [`zwoasi`](https://github.com/python-zwoasi/python-zwoasi) Python bindings.
- QHYCCD for the QHY camera SDK; INDI's QHY driver was the reference for the SDK's live-video call sequence.
- [OpenCV](https://opencv.org/), [NumPy](https://numpy.org/), [SciPy](https://scipy.org/), [Qt for Python (PySide6)](https://doc.qt.io/qtforpython/), [Matplotlib](https://matplotlib.org/) and [Pillow](https://python-pillow.org/).
- The code was developed with the help of AI coding assistants (ChatGPT and Claude), with design, field testing and validation at the telescope by the author.

The detector was previously distributed as *Lunar Flash Viewer*. Its window title and reports still use that name, and its version numbering continues from those releases (current detector version: 3.28).
