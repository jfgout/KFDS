# Windows program and installer

KFDS can be given to Windows users as an ordinary installer, `KFDS-<version>-setup.exe`. Nothing has to be typed:

1. **Install the camera's driver and SDK** from the manufacturer:
   - ZWO: the *ASI camera driver*, plus the *ASI Camera SDK* or ASIStudio, which provide `ASICamera2.dll`.
   - QHY: the *All-in-One* driver package and the Windows SDK (`qhyccd.dll`, x64).
2. **Run the installer.** It installs for the current user without administrator rights, unless you choose "all users". It adds a Start menu entry and, optionally, a desktop icon. Settings and events are kept when KFDS is updated or uninstalled.
3. **Start "KFDS Lunar Flash Detector".** The start window lists the connected cameras (ZWO and QHY). If a camera's SDK isn't found automatically, press *Locate the ZWO SDK…* or *Locate the QHY SDK…* once and choose `ASICamera2.dll` or `qhyccd.dll`. Binning, start-up region of interest, preview rate and the QHY options (offset, USB traffic, read mode, GPS) are set there and remembered. Then press **Start**.

Where things go:

| What | Where |
|---|---|
| Saved events and session reports | `lunar_flash_events` in your user folder (changeable in the program) |
| Log files (one per day; send them with a problem report) | `%LOCALAPPDATA%\KFDS\logs` |
| Remembered start-up choices | Windows registry, `HKEY_CURRENT_USER\Software\KFDS\Lunar Flash Detector` |

**"Windows protected your PC".** The installer is not code-signed, so SmartScreen warns about it at first. Choose *More info → Run anyway*. Signing it removes the warning; see *Code signing* below.

The program is the same KFDS as `python detector/lunar_viewer.py`; the command-line options still work: `KFDS.exe --camera qhy --bin 2`.

## Building it

### On GitHub (recommended)

`.github/workflows/windows-release.yml` builds the installer on GitHub's Windows machines:

- **Release:** on the repository page, *Releases → Draft a new release*, create the tag `v3.29` (matching `APP_VERSION`), write the notes and *Publish release*. The workflow runs the detector tests, builds the installer and attaches it to that release (about 15 minutes). Users download it from the *Releases* page.
- **Test build:** *Actions → Windows release → Run workflow*. The installer is then a downloadable artifact of the run. Tests can be switched off there.

### On a Windows PC

Needs 64-bit Python 3.10–3.13 (the Microsoft Store Python works too) and [Inno Setup](https://jrsoftware.org/isinfo.php) 6.3 or newer. Double-click `packaging\windows\build.bat`, or run:

```bat
powershell -ExecutionPolicy Bypass -File packaging\windows\build.ps1
```

The script creates its own virtual environment (`build\venv-win`) with the exact packages of `requirements-build.txt`, runs the detector tests, then PyInstaller (`kfds.spec`, giving the program folder `dist\KFDS`), then Inno Setup (`kfds.iss`, giving `dist\KFDS-<version>-setup.exe`). The version is taken from `APP_VERSION` in `detector/lunar_viewer.py`. Options: `-SkipTests`, `-Python <python.exe>`, `-SdkDir <folder>`, `-InstallerOnly` (only remake the installer from `dist\KFDS`), `-Iscc <path to ISCC.exe>` (if Inno Setup isn't found automatically).

### Package versions

`requirements-build.txt` pins every package, so a release is reproducible and has passed the tests with exactly what it ships. The build uses the smaller `opencv-python-headless` and `PySide6-Essentials`: KFDS uses only QtCore/QtGui/QtWidgets and no OpenCV windows.

Change a pin only after the whole test suite passes with the new version (the workflow runs it before every build; locally, `build.ps1` does). To compare the Moon fit between two computers, run `python detector/tools/diagnose_platform.py` on both and compare the outputs line by line.

### Camera SDK libraries

The SDKs are not part of KFDS and are not included by default. To ship them inside the program, put the DLLs in a folder (for QHY, `qhyccd.dll` and the DLLs next to it in QHY's SDK) and build with `-SdkDir <folder>`, or set `KFDS_SDK_DIR`. They then go into the program's `sdk` folder, where KFDS looks first. **Do this only if ZWO's and QHY's licence terms allow you to redistribute them.**

### Code signing

Unsigned programs trigger SmartScreen warnings until they build up "reputation". Signing removes them, with a code-signing certificate (Authenticode) used by `signtool` after the PyInstaller and Inno Setup steps; Inno Setup can sign the installer and uninstaller (`SignTool=` in `kfds.iss`). Open-source projects can get free signing through the SignPath Foundation.

### The icon

`kfds.ico` is drawn by `make_icon.py` (cairocffi and Pillow); `kfds_icon.png` is the same picture at 256 px.
