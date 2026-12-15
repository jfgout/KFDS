# Installing KFDS

KFDS has two independent parts with separate requirements. You can install only the analysis tool on a desktop computer and keep the detector on the observing PC.

- [1. Get the code](#1-get-the-code)
- [2. Python environment](#2-python-environment)
- [3. Detector](#3-detector)
- [4. Mount control (optional)](#4-mount-control-optional)
- [5. Analysis](#5-analysis)
- [6. Running on a small fanless PC](#6-running-on-a-small-fanless-pc)
- [7. Checking the installation](#7-checking-the-installation)

## 1. Get the code

```bash
git clone https://github.com/jfgout/KFDS.git
cd KFDS
```

Or download a release archive from the GitHub *Releases* page and unpack it.

## 2. Python environment

Use a virtual environment so KFDS's packages do not interfere with the system Python or with KStars:

```bash
python3 -m venv ~/venvs/kfds
source ~/venvs/kfds/bin/activate          # Windows: %USERPROFILE%\venvs\kfds\Scripts\activate
python -m pip install --upgrade pip
```

Activate the environment (`source …/bin/activate`) every time you open a new terminal. If a package seems to be missing, check with `which python` (Linux/macOS) or `where python` (Windows) that you are using the environment's interpreter.

## 3. Detector

### Windows: the installer (no command line)

Windows users can install KFDS from `KFDS-<version>-setup.exe` (the repository's *Releases* page) instead of setting up Python: install the camera's driver and SDK, run the installer, then start *KFDS Lunar Flash Detector* from the Start menu. A start window lists the cameras and remembers the options. Details, and how to build the installer: [`packaging/windows/README.md`](../packaging/windows/README.md).

The rest of this page is the Python installation, for Linux, macOS, Windows users who prefer it, and development.

### Python packages

```bash
python -m pip install -r detector/requirements.txt
```

This installs `numpy`, `opencv-python`, `PySide6` (Qt GUI), `zwoasi` (camera bindings) and `scipy`. Python 3.10 or newer (64-bit) is recommended. `zwoasi` is needed for QHY cameras too (only its constants are used then; it does not need the ZWO SDK).

KFDS works with **ZWO ASI** and **QHYCCD** cameras. Install the SDK of your camera's brand (or both).

### ZWO ASI SDK

The `zwoasi` package is only a Python wrapper: it needs ZWO's native **ASI camera SDK** library.

1. Download the *ASI Camera SDK* for your operating system from ZWO's website (developer/software section).
2. Unpack it and locate the library for your platform and CPU:
   - Linux: `lib/<arch>/libASICamera2.so` (for example `x64`, or `armv8` on a Raspberry Pi 4/5)
   - Windows: `ASICamera2.dll`
   - macOS: `libASICamera2.dylib`
3. Tell KFDS where it is if it is not found automatically:

```bash
export ZWO_ASI_LIB=/full/path/to/libASICamera2.so     # Linux / macOS
set ZWO_ASI_LIB=C:\path\to\ASICamera2.dll              # Windows (cmd)
```

**Linux USB permissions.** The SDK includes a udev rules file (`asi.rules`). Install it once so the camera can be opened without root:

```bash
sudo install -m 0644 lib/asi.rules /etc/udev/rules.d/
sudo udevadm control --reload-rules && sudo udevadm trigger
```

Then unplug and reconnect the camera.

### QHYCCD SDK

KFDS uses QHY's native SDK library directly (`detector/qhy_camera.py`, no extra Python package).

1. Install QHY's SDK and drivers for your system:
   - Linux: QHY's Linux SDK (run its `install.sh`), or the `libqhy` package if you use the INDI packages for Ubuntu. Either one installs `libqhyccd.so`, the camera firmware and the udev rules. Then unplug and reconnect the camera.
   - Windows: QHY's *All-in-One* driver package (drivers) and the Windows SDK (`qhyccd.dll`, x64).
   - macOS: QHY's macOS SDK (`libqhyccd.dylib`).
2. Tell KFDS where the library is if it is not found automatically (it looks next to `lunar_viewer.py`, in the usual system folders and on the library path):

```bash
export QHYCCD_LIB=/usr/local/lib/libqhyccd.so          # Linux / macOS
set QHYCCD_LIB=C:\path\to\x64\qhyccd.dll              # Windows (cmd)
```

What differs from ZWO cameras:

- **Dropped frames:** the QHY SDK does not count them. The window shows *SDK drops: n/a* and the session report has `"sdk_dropped_frames": null`. Analysis drops are counted as usual.
- **High-speed readout** is a ZWO setting; it is unavailable with QHY cameras. Use `--qhy-usb-traffic` instead (lower values give faster frames on a good USB 3 link).
- **Offset (black level):** KFDS sets the camera's default offset, so the dark sky is not clipped at zero. Override it with `--qhy-offset`.
- **Read modes** (for cameras that have several, such as the QHY268/600): `--qhy-read-mode N`. Planetary cameras (QHY174, QHY178, QHY462, QHY5III…) normally need none.
- **Colour cameras** deliver their raw Bayer mosaic, as ZWO colour cameras do.
- **RAW16** data are 12/14-bit values in the top bits of each 16-bit word; KFDS detects this, as for ZWO.

- **GPS (QHY174M-GPS):** KFDS turns on the camera's GPS header and records, for every saved frame, the exposure start and end times measured by the camera's GPS, plus the GPS state (see [event format](event-format.md)). The window shows *GPS: locked … delay to PC … ms*. The header occupies the first 44 bytes of each frame; KFDS replaces them with the pixels just below, so the flash detector never sees them. `--qhy-gps off` switches it off.

To check a QHY camera without the GUI: `python detector/tools/qhy_thread_check.py --seconds 4` runs the acquisition loop for a few seconds and prints what it received (with GPS data for a GPS camera).

**Only one program can own the camera.** If KStars/Ekos is running, make sure its CCD/camera driver is **not** connected to the camera that KFDS uses (KStars can still run for the mount). The same goes for SharpCap, FireCapture and the like.

### Start the detector

```bash
python detector/lunar_viewer.py
```

Start-up options:

| Option | Meaning |
|---|---|
| `--camera N` | Choose a camera (otherwise the only camera is used, or a chooser is shown): `N` = position among all cameras found (ZWO first), `zwo` / `qhy` = the first camera of that brand, `zwo:N` / `qhy:N` = the N-th of that brand, `qhy:<camera id>` = that QHY camera (for example `qhy:QHY174M-6b7c58b1e3d4`) |
| `--bin 1\|2` | Sensor binning at start-up |
| `--width W --height H` | Initial centred ROI (both required); default is the full sensor |
| `--preview-fps F` | On-screen preview rate (default 12). Capture and flash analysis always run at full rate |
| `--analysis-threads N` | Limit OpenCV worker threads |
| `--qhy-offset N`, `--qhy-usb-traffic N`, `--qhy-read-mode N` | QHY cameras only: offset (black level), USB traffic, read mode (defaults: the camera's) |
| `--qhy-gps auto\|on\|off` | QHY174M-GPS: GPS time stamps (default `auto`: on when the camera has GPS) |
| `--start-dialog` | Choose the camera and these options in a start window instead (remembered) |

## 4. Mount control (optional)

The detector can keep the Moon centred by sending guide pulses. Mount control is entirely optional: flash detection works without it.

### KStars/Ekos (Linux)

1. Start KStars, open Ekos and start a profile that connects your **mount** (INDI driver).
2. In the mount's INDI control panel, set the **guide rate**: 0.5×–0.9× sidereal works well.
3. Make sure **nothing else guides the mount** while KFDS does: no Ekos internal guider and no PHD2 sending pulses.
4. Check what KFDS can see with the read-only diagnostic:

   ```bash
   python detector/ekos_diagnostics.py
   ```

   On the mount line you should see `mount=True timed_guide_pulses=True` (and the guide rate, if the driver reports it). A camera's ST-4 port may also report timed guide pulses; KFDS ignores it and uses the mount.
5. In KFDS choose **Correction pulses → Guide pulses (mount guide rate)**, then **Connect mount → Ekos D-Bus**.

KFDS talks to KStars over the session D-Bus with `gdbus` (part of GLib, present on standard Linux desktops). It must run in the same desktop session as KStars.

If the mount driver offers no timed guide pulses, KFDS falls back to timed 8× slew moves and says so.

### ASCOM (Windows, or Alpaca on any OS)

- **ASCOM Alpaca:** start your mount's Alpaca server, choose **ASCOM Alpaca (network / all platforms)** in KFDS and enter the telescope device URL in the address field, for example `http://192.168.1.20:11111/0`.
- **ASCOM COM (Windows only):** install the ASCOM Platform and your mount driver, then `python -m pip install pywin32`. Choose **ASCOM COM** and enter the driver's ProgID (for example `ASCOM.Simulator.Telescope`).

ASCOM uses `PulseGuide` at the guide rate set in the driver. The driver must report `CanPulseGuide`.

## 5. Analysis

```bash
python -m pip install -r analysis/requirements.txt      # numpy, Pillow, matplotlib
python analysis/lunar_flash_photometry.py --help
```

It needs no camera, Qt, KStars or GPU, runs headless (Matplotlib `Agg` backend), and works on Linux, macOS and Windows with Python 3.8+.

## 6. Running on a small fanless PC

KFDS is designed to keep up with the camera on a basic fanless mini-PC:

- **Keep the ROI small:** just the Moon plus a little sky. USB transfer and analysis cost scale with the area.
- **Use RAW8** unless you really need RAW16.
- **Start with `--preview-fps 5`** and close other CPU-hungry programs.
- **Lock the geometry** for the session; in locked mode the search mask is shifted instead of refitted, which is the cheapest mode.
- **Watch two counters:** *analysis drops* mean the PC can't keep up (reduce the ROI or frame rate); *SDK drops* point to the USB link or camera (check the cable, the USB port and the high-speed readout setting).
- **Use a reasonably fast disk** for events. A slow SD card can make the save queue back up (`Save backlog: event skipped`).

## 7. Checking the installation

Without any hardware:

```bash
python -m pip install pytest
cd detector && python -m pytest -q
cd ../analysis && python -m unittest discover -s tests -v
```

Then try the synthetic end-to-end demo from the repository root:

```bash
python detector/tools/flash_injection.py --streaks --output demo_events
python analysis/lunar_flash_photometry.py demo_events --recursive --output demo_results
```

### Common installation problems

| Symptom | Fix |
|---|---|
| `ModuleNotFoundError: PySide6` (or `cv2`, `zwoasi`) | The virtual environment is not active, or the requirements were installed into another Python. Activate it and reinstall. |
| Camera not found / SDK error | Set `ZWO_ASI_LIB` (ZWO) or `QHYCCD_LIB` (QHY); install the udev rules and, for QHY, the firmware (Linux); close other programs that hold the camera (including a connected KStars camera driver). |
| `Cannot safely connect` (Ekos) | KStars/Ekos not running in the same session, mount not connected in Ekos, or `gdbus` missing. Run `python detector/ekos_diagnostics.py` and include its output in a bug report. |
| ASCOM COM not available | Windows only; install `pywin32` and the ASCOM Platform. |
| The GUI does not start over SSH | PySide6 needs a display. Use the observing PC's desktop, VNC, or X forwarding. |
