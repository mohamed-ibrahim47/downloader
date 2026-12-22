"""Make a built app folder ready to give out: python scripts/finish_build.py <dist>/downloader

Removes the Qt parts that are GPL-only, then copies in the licence notices.

The texts come from the packages installed now, so they always match what PyInstaller just packaged.
Stops with an error if one is missing: a release must not go out without it.
"""
import shutil
import sys
from importlib.metadata import distribution
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
# Qt, PySide6 and Shiboken6 are covered by licenses/LGPL-3.0.txt: their wheels don't carry that text.
PACKAGES = ["certifi", "charset-normalizer", "idna", "imageio-ffmpeg", "pyinstaller", "requests",
            "setuptools", "urllib3", "yt-dlp"]
# PyInstaller adds Qt Virtual Keyboard by itself. It is GPL-only, not LGPL, and the app never uses it.
GPL_ONLY = ["Qt6VirtualKeyboard.dll", "plugins/platforminputcontexts/qtvirtualkeyboardplugin.dll"]


def drop_gpl_only(app_dir: Path) -> None:
    qt = app_dir / "_internal/PySide6"
    for name in GPL_ONLY:
        (qt / name).unlink(missing_ok=True)
    left = [p.name for p in qt.rglob("*") if "virtualkeyboard" in p.name.lower()]
    if left:
        raise SystemExit(f"GPL-only Qt files left in the build: {left}")


def collect(app_dir: Path) -> Path:
    out = app_dir / "licenses"
    if out.exists():
        shutil.rmtree(out)
    shutil.copytree(REPO / "licenses", out)
    shutil.copyfile(REPO / "LICENSE", out / "Downloader-LICENSE.txt")
    shutil.copyfile(REPO / "downloader/ui/assets/fonts/OFL.txt", out / "Inter-OFL.txt")
    shutil.copyfile(Path(sys.base_prefix) / "LICENSE.txt", out / "Python-LICENSE.txt")
    for name in PACKAGES:
        dist = distribution(name)
        texts = [f for f in dist.files or []
                 if ".dist-info" in f.parts[0] and f.name.upper().startswith(("LICEN", "COPYING", "NOTICE"))]
        if not texts:
            raise SystemExit(f"{name} {dist.version} has no licence file")
        for f in texts:
            shutil.copyfile(dist.locate_file(f), out / f"{name}-{dist.version}-{Path(f.name).stem}.txt")
    return out


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    app = Path(sys.argv[1])
    if not (app / "_internal/PySide6").is_dir():
        raise SystemExit(f"No built app at {app}")
    drop_gpl_only(app)
    print(f"Licences in {collect(app)}")
