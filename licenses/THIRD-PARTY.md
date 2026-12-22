# Third-party software in Downloader

Downloader's own code is under the MIT License (`Downloader-LICENSE.txt` in this folder). The Windows
download also contains the programs and libraries below, each under its own licence. The full texts are in
this folder; files named `<package>-<version>...` are copied from the exact versions that were packaged.

## FFmpeg (GNU GPL, version 3 or later)

`_internal\imageio_ffmpeg\binaries\ffmpeg-*.exe` is an unmodified FFmpeg build by gyan.dev, supplied by the
imageio-ffmpeg package. It includes GPL parts such as x264 and x265, so the whole program is under the GPL.
Downloader runs it as a separate program, to join video and sound and to cut clips.

- Licence: `GPL-3.0.txt`
- Source code of FFmpeg 7.1: https://ffmpeg.org/releases/ffmpeg-7.1.tar.xz
- The build, its configuration and its libraries: https://www.gyan.dev/ffmpeg/builds/
- To see the exact version and options, run the file with `-version`; with `-L` it prints its licence.

FFmpeg is a trademark of Fabrice Bellard. Downloader is not affiliated with the FFmpeg project.

## Qt, PySide6 and Shiboken6 (GNU LGPL, version 3)

The window is built with Qt for Python, used unmodified under the LGPL v3.

- Licence: `LGPL-3.0.txt`, which adds to `GPL-3.0.txt`
- Source code of Qt: https://download.qt.io/official_releases/qt/
- Source code of PySide6 and Shiboken6: https://download.qt.io/official_releases/QtForPython/pyside6/

Qt and PySide6 are separate DLL files in `_internal\PySide6` and `_internal\shiboken6`. You may replace them
with your own compatible build, and reverse engineer the app to debug such changes. The app's source code and
build script are at https://github.com/mohamed-ibrahim47/downloader.

## Other parts

| Part | Licence |
|---|---|
| Python | Python Software Foundation License |
| yt-dlp | The Unlicense |
| imageio-ffmpeg | BSD 2-Clause |
| requests | Apache License 2.0 |
| urllib3 | MIT |
| charset-normalizer | MIT |
| idna | BSD 3-Clause |
| setuptools | MIT |
| certifi | Mozilla Public License 2.0 (source: https://github.com/certifi/python-certifi) |
| PyInstaller (start-up program) | GPL 2.0 with an exception that allows any licence for the packaged app |
| Inter font | SIL Open Font License 1.1 |
