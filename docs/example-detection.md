# Example: a real detection, step by step

This page follows one real event from the telescope to the analysis. It shows what a lunar impact-flash **candidate** looks like in KFDS data, what the detector saved, and how to read the analysis output.

> [!NOTE]
> This event is a **candidate**: it has not been confirmed by an independent telescope. Detector effects (cosmic rays, image persistence) and other instrumental causes cannot be excluded from a single camera's data. It is shown here because it is a clean example of what KFDS is built to find.

## The event

| | |
|---|---|
| Date and time | 2026-11-18, 01:56:11.168 UTC (PC arrival time of the trigger frame, not exposure time) |
| Camera | ZWO ASI2600MM Duo, RAW8, ROI 1864 × 1638 px |
| Frame rate | ≈ 22 frames/s (median frame interval 45.4 ms) |
| Detector category | `strong_candidate` |
| Trigger frame | 3590, at x = 861.2, y = 289.5 (ROI pixels) |
| Detection | peak SNR 65.7; 14 brightened native pixels; aspect ratio 1.44 (point-like); no motion (0.42 analysis px) |
| Saved frames | 21: 10 before, the trigger, 10 after (frames 3580–3600) |

The event was recorded with an earlier version of the detector (then called *Lunar Flash Viewer*), which did not yet store the exposure and gain in `event.json`.

## What the detector saw

![The trigger frame: a sunlit crescent at the bottom right, the earthshine-lit dark side above it, and the flash circled, with a native-pixel zoom](images/real_event_overview.png)

The sunlit part of the Moon is completely saturated, because the exposure is set for the much fainter dark side. Its glare spreads into the surrounding sky and onto the dark side. The dark side itself is faintly visible in earthshine. The flash is the small point in the yellow circle, well inside the dark part of the disk and far from the terminator: exactly the region the search mask covers.

Zooming in on the raw frames around the trigger (same display stretch in every panel):

![Four raw-frame zooms: nothing in frame 3589; a bright compact spot in 3590; a faint spot at the same place in 3591; essentially nothing in 3592](images/real_event_zoom_sequence.png)

And as an animation over all 21 saved frames, slowed down. The trigger and the next frame are held longer, and the trigger frame is outlined:

![Animated zoom of the 21 saved frames around the flash](images/real_event_cutout.gif)

The same frames over the whole field of view (the flash is circled; it is tiny at this scale, which is why the search runs at native resolution):

![Animated whole-frame view of the 21 saved frames, with the flash position circled](images/real_event_full.gif)

What makes this a good candidate:

- **It appears suddenly.** Nothing is visible at that spot in the 10 frames before.
- **It is point-like:** a compact spot about the size of a star image, not a streak (aspect ratio 1.44).
- **It doesn't move.** A satellite would move between frames; this spot fades in place.
- **It lasts more than one frame.** It is still visible, fainter, in the next frame, 42 ms later. A cosmic-ray hit or a hot-pixel glitch is normally confined to a single frame.
- **It is on the dark side, away from the terminator,** where sunlit peaks or scattered light can't cause it.

## What the analysis measured

Run on the event folder:

```bash
python analysis/lunar_flash_photometry.py lunar_events/strong_candidate/20261118T015611_168350Z_1162bc
```

```text
[1/1] lunar_events/strong_candidate/20261118T015611_168350Z_1162bc
  Trigger: 3590  at (861.17, 289.50)  | reported detection SNR: 65.7
  Frames: 21 available, 0 missing | PNG crop analysis (not calibrated flux)
  Trigger excess r=3px: +1973.0 DN
  Next frame 3591: aperture r=3px +358.0 DN, empirical z=15.76
  Next template: +15.0% of trigger, empirical z=14.22
  Assessment: POSSIBLE residual (both estimators exceed threshold; verify independently)
```

**Difference images.** Each frame minus a background built from the other frames. The flash is the only thing left, and it is clearly present in frame 3591 too:

![Background-subtracted cut-outs of frames 3589 to 3592](images/real_event_difference_crops.png)

**Aperture light curve.** Background-subtracted light within 2, 3 and 5 px of the flash position, frame by frame:

![Aperture light curve: flat before the trigger, a sharp peak at 0 ms, a smaller value at +42 ms, back to the baseline after](images/real_event_lightcurve.png)

**Template light curve.** How much of the trigger's own spatial pattern is present in each frame (trigger = 1):

![Template light curve: 1.0 at the trigger, 0.15 in the next frame, near zero elsewhere](images/real_event_template_lightcurve.png)

### Reading the numbers

| Frame | Time (host) | 3 px aperture | Significance | Template amplitude | Significance |
|---|---|---|---|---|---|
| 3589 | −47 ms | −18 DN | — | −0.003 | — |
| **3590 (trigger)** | 0 ms | **+1973 DN** | — | **1.000** | — |
| **3591 (next)** | +42 ms | **+358 DN** | **15.8 σ** | **0.150** | **14.2 σ** |
| 3592 | +87 ms | +76 DN | 3.3 σ | 0.036 | 3.4 σ |
| 3593 | +132 ms | +35 DN | 1.5 σ | 0.020 | 1.9 σ |

The significance (σ) is each value divided by the frame-to-frame scatter of the other frames: 22.7 DN for the aperture, 0.011 for the template.

- **The next frame keeps about 15–18 % of the trigger's light**, far above the noise in both measurements. That is the signature of light that continued into a second exposure (or of a flash that straddled the gap between two exposures).
- **A small excess of about 4 % (≈ 3 σ) remains in frame 3592**, and the light curve is back to the baseline from frame 3593 on.
- **The trigger is a lower limit:** 3 pixels of the flash are saturated (value 255) in the trigger frame, so its true peak brightness is higher than measured.
- **Units are raw 8-bit image counts** above the background, not calibrated magnitudes. Converting to a magnitude would need a photometric calibration (for example against stars imaged with the same setup), which KFDS does not do.

## What would be needed to confirm it

- **A second, independent detection** of the same flash at the same lunar position and time, ideally from another site. This is what rules out cosmic rays and detector effects.
- **Accurate timing:** the times above are PC arrival times. To compare with another observer, measure the camera-to-PC latency of your system, and make sure the PC clock is synchronised (NTP or GPS).
- **Instrument checks:** the same pixel position in other events and in dark frames, to exclude a hot pixel or persistence from an earlier bright exposure.

## Reproducing the figures

The analysis plots and both animations come straight from `analysis/lunar_flash_photometry.py`:

```bash
python analysis/lunar_flash_photometry.py lunar_events/strong_candidate/20261118T015611_168350Z_1162bc \
    --gif both --gif-cutout-size 246 --gif-full-width 640 --gif-full-levels 48 --gif-hold 1000
```

The overview image and the zoom strip are made by [`make_example_figures.py`](images/make_example_figures.py) from the same event folder:

```bash
python docs/images/make_example_figures.py lunar_events/strong_candidate/20261118T015611_168350Z_1162bc
```
