"""Resolve standard macOS sans-serif UI and tabular-numeral measurement fonts.

Uses locally installed system sans-serif faces (.AppleSystemUIFont / SF Pro Text /
Helvetica Neue / Arial) for clean, familiar prose and labels, paired with OpenType
tabular figures (`tnum`) on numeric readouts so live EEG measurements never jitter
and never show dotted coder zeros or typewriter monospacing.
"""

from functools import lru_cache
import sys

from PySide6.QtGui import QFont, QFontDatabase, QFontInfo, QFontMetricsF


def _digit_spread(font):
    probe = QFont(font)
    probe.setPixelSize(12)
    metrics = QFontMetricsF(probe)
    advances = [metrics.horizontalAdvance(ch) for ch in "0123456789"]
    return max(advances) - min(advances)


@lru_cache(maxsize=2)
def _base_font(tabular):
    font = QFontDatabase.systemFont(QFontDatabase.SystemFont.GeneralFont)
    installed = set(QFontDatabase.families())
    candidates = []
    if sys.platform == "darwin":
        # Prefer the native macOS UI font alias + SF Pro / Helvetica Neue cascade.
        sys_family = QFontInfo(font).family()
        if sys_family:
            candidates.append(sys_family)
    elif sys.platform == "win32":
        candidates.append("Segoe UI")
    candidates.extend(("SF Pro Text", "SF Pro", "Helvetica Neue", "Arial", "Segoe UI"))
    for name in candidates:
        if name in installed or (sys.platform == "darwin" and name.startswith(".")):
            font.setFamily(name)
            break

    if not tabular:
        return font

    tabular_sans = QFont(font)
    tabular_sans.setFeature(QFont.Tag("tnum"), 1)
    if _digit_spread(tabular_sans) < 0.05:
        return tabular_sans

    # Fallback for non-macOS hosts whose default sans lacks an OpenType `tnum` table.
    for fallback_name in ("Helvetica Neue", "Arial", "Segoe UI", "Menlo", "Consolas"):
        if fallback_name in installed:
            candidate = QFont(fallback_name)
            candidate.setFeature(QFont.Tag("tnum"), 1)
            if _digit_spread(candidate) < 0.05:
                return candidate
    fixed = QFontDatabase.systemFont(QFontDatabase.SystemFont.FixedFont)
    if _digit_spread(fixed) < 0.05:
        return fixed
    return tabular_sans


def _sized_font(tabular, px, weight):
    font = QFont(_base_font(tabular))
    if tabular:
        font.setFeature(QFont.Tag("tnum"), 1)
    if px is not None:
        font.setPixelSize(px)
    if weight is not None:
        font.setWeight(QFont.Weight(weight))
    return font


def ui_font(px=None, weight=None):
    """Proportional system sans-serif for controls, headings, and prose."""
    return _sized_font(False, px, weight)


def mono_font(px=None, weight=None):
    """System sans-serif with strict tabular numerals (`tnum`) for live readouts."""
    return _sized_font(True, px, weight)


tabular_font = mono_font


def apply_viewer_font(widget):
    """Set the nd2wsi shell's 13 px UI font before constructing its children."""
    widget.setFont(ui_font(13))
