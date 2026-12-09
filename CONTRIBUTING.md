# Contributing to KFDS

Thanks for your interest! KFDS is a small project for amateur and professional lunar-impact observers. Bug reports from the telescope are as valuable as code.

## Reporting a problem

Please open a GitHub issue with:

- **Versions:** the detector version (window title / `session_*.json`) and your OS, Python version and camera model.
- **Settings:** ROI, binning, RAW8/RAW16, exposure, gain, and the selected Moon phase/age.
- **What happened** and what you expected, plus the full console output or traceback.
- **The evidence:**
  - **Wrong classification or a missed flash:** the whole event folder (`event.json` + PNGs).
  - **Geometry problems:** the `geometry_*` or `geometry_failed_*` PNG + JSON pair. Screenshots are contrast-stretched and less useful for fitting.
  - **Tracking or guiding problems:** the `session_*.json` report, and the output of `python detector/ekos_diagnostics.py` for KStars/Ekos connections.

Event folders can be large; zip them, or share a link.

## Making changes

1. Fork the repository and create a branch.
2. Install the development requirements:

   ```bash
   python -m pip install -r detector/requirements.txt -r analysis/requirements.txt pytest
   ```

3. Make your change, and add or update a test. Field problems are best turned into a regression test with synthetic data, using the tools in `detector/tools/` (synthetic Moon renderer, flash injection, guiding and tracking simulators).
4. Run the tests:

   ```bash
   cd detector && python -m pytest -q
   cd ../analysis && python -m unittest discover -s tests -v
   ```

5. For changes to geometry, flash detection or guiding, run the relevant benchmark or simulator before and after (for example `python tools/benchmark_geometry.py`, `python tools/simulate_guiding.py`) and include the numbers in the pull request.
6. Update the documentation in `docs/` and add an entry to `CHANGELOG.md`.

## Ground rules for the detector

These are described in detail in the [developer guide](docs/developer-guide.md):

- **The orange search boundary may only err toward the dark side.** A change that lets the search mask include sunlit pixels is a bug, even if it finds more geometry.
- **Never act on an unverified Moon centre.** Guiding must not send a pulse based on a measurement that the trusted-centre guard has not accepted.
- **Mount faults latch guiding off;** only Moon/measurement events may pause and resume automatically.
- **The flash worker must keep up with the camera.** Avoid per-frame work outside the search window, and per-frame copies of full frames.
- **Event files are an interface.** Add fields to `event.json` rather than renaming or removing them, and update [docs/event-format.md](docs/event-format.md).

## License of contributions

KFDS is licensed under the [GNU General Public License v3.0 or later](LICENSE). By submitting a contribution, you agree that it is licensed under the same terms. New source files should start with:

```python
# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Jean-Francois Gout
```

(Contributors may add their own copyright line for substantial new files.)

## Style

Plain Python 3 with NumPy/OpenCV; keep dependencies minimal. Prefer small, well-named functions with a docstring explaining *why*, especially for thresholds and safety rules.
