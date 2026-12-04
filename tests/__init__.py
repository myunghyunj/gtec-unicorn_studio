import os
from pathlib import Path
import sys

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = _REPO_ROOT / "src"
for _p in (_SRC_DIR, _REPO_ROOT):
    _s = str(_p)
    if _p.is_dir() and _s not in sys.path:
        sys.path.insert(0, _s)

if (
    sys.platform == "win32"
    and os.environ.get("QT_QPA_PLATFORM") == "offscreen"
    and not os.environ.get("QT_QPA_FONTDIR")
):
    _win_fonts = Path(os.environ.get("WINDIR", r"C:\Windows")) / "Fonts"
    if _win_fonts.is_dir():
        os.environ["QT_QPA_FONTDIR"] = str(_win_fonts)
