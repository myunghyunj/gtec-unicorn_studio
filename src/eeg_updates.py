"""Manual OS/CPU-verified GitHub update checker and summarized release-notes parser.

Modeled after nd2wsi-viewer's `release_selection.py` and `update_card.py`:
- Zero network requests at import or application startup.
- Queries only the public GitHub Releases metadata endpoint when the user
  explicitly checks for updates (bounded size, TLS verified, redirects refused).
- Never crosses OS or CPU boundaries (macOS `.dmg` vs Windows `-setup.exe`/`.zip`)
  and never auto-replaces or terminates a running session.
- Summarizes Markdown, HTML, or plain-text release notes into clean, plain-text
  `{"title": str, "detail": str}` items (4-bullet summary + expandable details).
"""

from __future__ import annotations

from html.parser import HTMLParser
from importlib.metadata import PackageNotFoundError, version as _dist_version
import json
import os
from pathlib import Path
import platform
import re
import ssl
import sys
import threading
from typing import Callable
from urllib.parse import quote
import urllib.request
import uuid
import webbrowser

APP_DISPLAY_NAME = "gtec-Unicorn Studio"
PACKAGE_NAME = "gtec-unicorn-studio"
REPOSITORY = "myunghyunj/gtec-unicorn_studio"
RELEASES_API = f"https://api.github.com/repos/{REPOSITORY}/releases?per_page=100"
RELEASES_WEB_URL = f"https://github.com/{REPOSITORY}/releases"
DISABLE_UPDATES_ENV = "UNICORN_DISABLE_UPDATES"
MAX_METADATA_BYTES = 2 * 1024 * 1024
_DARWIN_CAFILE = "/etc/ssl/cert.pem"

SUMMARY_NOTE_LIMIT = 4
RELEASE_NOTE_LIMIT = 8
RELEASE_NOTE_TITLE_LIMIT = 80
RELEASE_NOTE_ITEM_LIMIT = 300
RELEASE_NOTE_SOURCE_LIMIT = 65536
RELEASE_NOTE_STOP_HEADINGS = {
    "downloads",
    "checksums",
    "assets",
    "installation",
    "sha-256",
    "sha256",
}

_VERSION = re.compile(r"v?(\d+)\.(\d+)(?:\.(\d+))?(?:(a|b|rc)(\d+))?", re.I)
_ASSET = re.compile(
    r"(?:gtec-unicorn-studio|unicorn-studio|unicorn-viewer)-(\d+\.\d+\.\d+(?:(?:a|b|rc)\d+)?)-(macos|windows)-"
    r"(arm64|x64|x86_64|universal2|universal)(-setup)?(\.dmg|\.zip|\.exe)",
    re.I,
)
_DEFAULT_URLOPEN = urllib.request.urlopen

BUNDLED_RELEASE_NOTES: dict[str, str] = {
    "1.4.1": """
- **Doodle Jump `.BDF` / Multi-Format Plugin Replay**: Replay `.bdf`/`.BDF`, `.edf`/`.EDF`, `.csv`, and `.gteg` recordings directly inside Doodle Jump Neurofeedback via the plugin `Replay` button (`Plugins → Load Replay…`) or top-bar `Import recording` (`⌘O` / `Ctrl+O`), with format-aware `REPLAY (.bdf)` badges and synchronized playhead scrubbing.
- **Active `.BDF` Neurofeedback Timeline & TAL Recovery**: Synthesizes deterministic 20 Hz auto-steered neurofeedback gameplay alongside the `8–12 Hz` Alpha Pulse-Train Spectrogram and `Target Alpha Bandpower` concentric ring when replaying `.BDF` files, recovering calibrated baselines and `Without Aid` / `With Aid` trial markers from BDF+/EDF+ TAL annotations (or scaling to the recording's resting posterior alpha median).
- **`.BDF` Gameplay Video Export & Sample-Rate Adaptation**: Supports rendering offscreen `.mp4` gameplay replay videos (`Video` button / `nf_doodle_replay.py`) from `.bdf`/`.BDF` recordings and automatically resamples external non-250 Hz BDF/EDF recordings onto the 250 Hz replay grid.
""".strip(),
    "1.4.0": """
- **BDF+ & EDF+ Export (`gteg-export` & `File → Export…`)**: One-way export from lossless `.gteg` archives to 24-bit BDF+ (`~0.0894 µV/step` native ADS1299 resolution) and 16-bit EDF+ (DC-offset removed, `0.1 µV/step` with explicit clipped-sample reporting), accompanied by a `<stem>.export.json` provenance, scaling, and counter-gap sidecar.
- **Context-Aware Default Recording Formats**: Clicking `Record EEG` defaults to standard 24-bit BDF+ (`.bdf` + `.export.json`) on standard EEG views (`Map`, `Traces`, `Posterior`) and defaults to lossless `.gteg` whenever a plugin workspace is active, with `.bdf`, `.edf`, and `.gteg` selectable in the Save dialog.
- **Universal Multi-Format 250 Hz Replay (`⌘O` / `Ctrl+O`)**: Import and replay `.gteg`, `.bdf` (BDF/BDF+), `.edf` (EDF/EDF+), `.csv`, or custom-extension EEG recordings directly inside the studio across all views.
- **Gap, Dropout & Event Annotations**: Dropped hardware counter packets, `validation != 1` dropouts, partial final-record padding, sub-second start times, and plugin/protocol markers (`Without Aid`, `With Aid`, EO/EC cues) map cleanly to EDF+/BDF+ TAL annotations.
""".strip(),
    "1.3.0": """
- **Target Alpha Bandpower Ring**: Anchored flush to the bottom-right corner of the Doodle Jump canvas with fluorescent green/mint accents and clear neurofeedback state labels (`BELOW TARGET`, `IN TARGET`, `ABOVE TARGET`, `SIGNAL HOLD`, `Feedback Masked`).
- **macOS-Native Inspector Side Panel**: Redesigned the Doodle Jump sidebar with a unified glass inspector container, hairline dividers, `CapsuleSwitch` toggles, `MacComboBox` dropdowns, and minimalist `MacPushButton` controls.
- **Unified Top-Bar Recording Control**: Consolidated `.gteg` session recording onto the top-bar `Record EEG` button with a synced sidebar status readout while keeping `Without Aid`, `With Aid`, and `Start Round` trial actions separate.
""".strip(),
    "1.2.1": """
- **Doodle Jump Right-Bottom Concentric Ring & Without/With-Aid Protocol**: Integrated the active `8–12 Hz` concentric target ring (`[R_in, R_out]` teal annulus with overshoot decay) directly into the right bottom of Doodle Jump Neurofeedback (`Without Aid` masks the ring while the monster jumps & boosts; `With Aid` reveals the live modulated concentric ring).
- **Unlimited Chronological Without-Aid / With-Aid Run Recording**: Press `Without Aid` and `With Aid` any number of times in any order—every button press and completed run is recorded in chronological time order with explicit button label, attempt count, participant ID, and distance across the UI log, CSV/JSON export, and `.gteg` manifest.
- **Synchronized Record Button, 8–12 Hz Pulse-Train Spectrogram & Gameplay Video Replay**: Record sessions directly from Doodle Jump to replay the `.gteg` 17-channel EEG stream, live/scrubbable `2–25 Hz` STFT `8–12 Hz` alpha pulse-train spectrogram, and concentric-ring Doodle Jump gameplay in lockstep or export `.mp4` gameplay videos.
- **Streamlined Built-In Plugin Catalog & Top-Bar Icon Hover Bubbles**: Retired `Alpha Calm Trainer` and `Alpha Ring Runner` so Doodle Jump Neurofeedback (`⌘3` / `Ctrl+3`) is the unified built-in game, and restricted custom hover bubbles strictly to top-bar icon buttons.
""".strip(),
    "1.2.0": """
- **Alpha Ring Runner Neurofeedback Task**: Active concentric 8–12 Hz alpha intensity modulation (`[R_in, R_out]` teal target ring with overshoot decay), dual-anchor 20 s personal calibration, paired 1-minute `Without Aid` vs. `With Aid` multi-participant distance comparison, CSV/JSON/`.gteg` export, and live `2–25 Hz` STFT alpha pulse-train spectrogram.
- **Click-to-Fold Game Columns**: Click `Panels ▸` / `◂ Panels` in Doodle Jump or Alpha Ring Runner (or via the `Plugins` submenu) to fold both the plugin sidebar and the host viewer inspector during gameplay while keeping keyboard focus on the canvas.
- **Relocatable macOS App & Release Verification**: Standalone `gtec-Unicorn-Studio.app` drags directly from `.dmg` to `/Applications` with self-healing per-user Python setup, release tag/asset preflight checks, and isolated macOS/Windows distribution smoke tests.
""".strip(),
    "1.0.0": """
- **250 Hz Live & Replay Workspace**: Native macOS and Windows 8-channel EEG montage, raw trace canvas, electrode FFT/STFT detail windows, and 6-axis head-motion inspector.
- **Deterministic .gteg v1.0 Archives**: Lossless 250 Hz EEG, telemetry, and event recording with gap-safe CSV export, live disk-health status, and multi-take MP4 capture.
- **Extensible Plugin SDK & Catalog**: Zero-import plugin discovery, hot-reloadable custom plugins, shared calibration state, Doodle Jump neurofeedback, and Alpha Calm Trainer.
- **Audited Hardware Verification**: Eyes-open and eyes-closed posterior alpha protocol with per-block completion gates, 50/60 Hz mains QC, and counter-contiguous filtering.
- **Cross-Platform Distribution & Updates**: GNCL-compliant signed macOS ARM64 .dmg and Windows x64 installer/portable .zip with OS/CPU-verified update checks and summarized release notes.
""".strip(),
}

__all__ = [
    "APP_DISPLAY_NAME",
    "BUNDLED_RELEASE_NOTES",
    "DISABLE_UPDATES_ENV",
    "MAX_METADATA_BYTES",
    "PACKAGE_NAME",
    "RELEASES_API",
    "RELEASES_WEB_URL",
    "RELEASE_NOTE_ITEM_LIMIT",
    "RELEASE_NOTE_LIMIT",
    "RELEASE_NOTE_TITLE_LIMIT",
    "REPOSITORY",
    "SUMMARY_NOTE_LIMIT",
    "UpdateCheckSession",
    "bundled_release_note_items",
    "channel_for_version",
    "check_for_updates",
    "fetch_releases",
    "installed_version",
    "normalize_machine",
    "plain_text",
    "release_note_items",
    "select_release_asset",
]


def _version_key(value: str) -> tuple[int, int, int, int, int] | None:
    if not isinstance(value, str) or not (match := _VERSION.fullmatch(value.strip())):
        return None
    major, minor, patch, stage, number = match.groups()
    return (
        int(major),
        int(minor),
        int(patch or 0),
        {"a": 0, "b": 1, "rc": 2, None: 3}[stage.lower() if stage else None],
        int(number or 0),
    )


def _pyproject_version(repo_root: Path | None = None) -> str | None:
    if repo_root is None:
        here = Path(__file__).resolve().parent
        root = here.parent if here.name == "src" and (here.parent / "pyproject.toml").is_file() else here
    else:
        root = Path(repo_root)
    pyproject = root / "pyproject.toml"
    if not pyproject.is_file():
        return None
    try:
        text = pyproject.read_text(encoding="utf-8")
    except OSError:
        return None
    try:
        import tomllib  # type: ignore[import-not-found]
    except ModuleNotFoundError:
        tomllib = None
    if tomllib is not None:
        try:
            ver = str(tomllib.loads(text)["project"]["version"]).strip()
            if ver:
                return ver
        except Exception:  # noqa: BLE001
            pass
    in_project = False
    for raw_line in text.splitlines():
        line = raw_line.split("#", 1)[0].strip()
        if not line:
            continue
        if line.startswith("[") and line.endswith("]"):
            in_project = line == "[project]"
            continue
        if in_project and (m := re.match(r'^version\s*=\s*["\']([^"\']+)["\']\s*$', line)):
            return m.group(1).strip()
    return None


def installed_version(repo_root: Path | None = None) -> str:
    """Resolve installed application version from staged `pyproject.toml` or package metadata."""
    if (local_ver := _pyproject_version(repo_root)) is not None:
        return local_ver
    try:
        return _dist_version(PACKAGE_NAME)
    except PackageNotFoundError:
        return "development"


def channel_for_version(value: str) -> str:
    parsed = _version_key(value)
    return {0: "beta", 1: "beta", 2: "rc"}.get(parsed[3], "stable") if parsed else "stable"


def _effective_channel(platform_name: str, current_version: str, channel: str) -> str:
    current = _version_key(current_version)
    if current and current[3] == 3 and (platform_name == "win32" or channel == "beta"):
        return "stable"
    return channel


def normalize_machine(value: str) -> str | None:
    if not isinstance(value, str):
        return None
    return {
        "arm64": "arm64",
        "aarch64": "arm64",
        "x86_64": "x86_64",
        "x64": "x86_64",
        "amd64": "x86_64",
    }.get(value.strip().lower())


def _text_source(value: str, *, group_list_items: bool = False) -> str:
    class _TextParser(HTMLParser):
        def __init__(self) -> None:
            super().__init__(convert_charrefs=True)
            self.parts: list[str] = []
            self.suppressed = 0
            self.list_depth = 0

        def boundary(self) -> None:
            self.parts.append(" " if group_list_items and self.list_depth else "\n")

        def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
            if tag in ("script", "style"):
                self.suppressed += 1
            if tag == "li":
                self.boundary()
                if not group_list_items or not self.list_depth:
                    self.parts.append("• ")
                self.list_depth += 1
            elif tag in ("p", "br", "div", "ul", "ol", "h1", "h2", "h3", "h4", "h5", "h6", "pre"):
                self.boundary()

        def handle_endtag(self, tag: str) -> None:
            if tag in ("script", "style"):
                self.suppressed = max(0, self.suppressed - 1)
            if tag == "li":
                self.list_depth = max(0, self.list_depth - 1)
            if tag in ("p", "li", "div", "ul", "ol", "h1", "h2", "h3", "h4", "h5", "h6", "pre"):
                self.boundary()

        def handle_data(self, data: str) -> None:
            if not self.suppressed:
                if group_list_items and self.list_depth:
                    data = re.sub(r"\s+", " ", data)
                self.parts.append(data)

    parser = _TextParser()
    parser.feed(str(value or "")[:RELEASE_NOTE_SOURCE_LIMIT])
    return "".join(parser.parts)


def plain_text(value: object, limit: int = 600) -> str:
    lines = [" ".join(line.split()) for line in _text_source(str(value or "")).splitlines()]
    return "\n".join(line for line in lines if line)[:limit]


def _clean_note(item: str) -> str:
    destination = r"\((?:[^()\n]|\([^()\n]*\))*\)"
    item = re.sub(r"!\[[^]]*\]" + destination, "", item)
    item = re.sub(r"\[([^]]+)\]" + destination, r"\1", item)
    item = re.sub(r"\[([^]]+)\]\[[^]]*\]", r"\1", item)
    item = re.sub(r"(\*\*|__|~~|\*|_)(.+?)\1", r"\2", item)
    item = re.sub(r"\*\*|__", "", item)
    item = item.replace("`", "")
    item = re.sub(r"\\([\\*_{}\[\]()#+.!>\-])", r"\1", item)
    item = re.sub(r"[\x00-\x08\x0b-\x1f\x7f]", "", item)
    return " ".join(item.split())


def _shorten(text: str, limit: int, *, clause: bool = False) -> str:
    if len(text) <= limit:
        return text
    cut = text[: limit - 1]
    clauses = [m.start() for m in re.finditer(r"[,;] |\s[–—]\s", cut)] if clause else []
    if clauses and clauses[-1] > limit // 3:
        cut = cut[: clauses[-1]]
    elif (space := cut.rfind(" ")) > limit // 2:
        cut = cut[:space]
    return cut.rstrip(" ,;:.-–—") + "…"


def _first_sentence(text: str) -> tuple[str, str]:
    for match in re.finditer(r"[.!?][\"'”’)\]]*(?=\s+(\S))", text):
        if not match[1].islower():
            return text[: match.end()], text[match.end() :].strip()
    return text, ""


def _bold_lead(text: str) -> tuple[str, str] | None:
    lead = re.match(r"(\*\*|__)(.+?)\1(.*)", text)
    if lead is None:
        return None
    inner, after = lead[2], lead[3]
    separator = re.match(r"\s+[-–—](?=\s|$)|[.:]?(?=\s|$)", after)
    if separator is None:
        return None
    rest = after[separator.end() :]
    following = rest.lstrip()[:1]
    if not (
        separator.group()
        or inner.rstrip()[-1:] in ".:!?"
        or not following
        or following.isupper()
        or following.isdigit()
    ):
        return None
    return inner, rest


def _note_item(text: str) -> dict[str, str]:
    text = re.sub(r"^\[[ xX]\]\s*", "", text.strip())
    lead = _bold_lead(text)
    if lead:
        heading, rest = _clean_note(lead[0]), _clean_note(lead[1])
        if not heading.strip(".: "):
            heading, rest = _first_sentence(rest)
    else:
        heading, rest = _first_sentence(_clean_note(text))
    title = re.sub(r"\s*[.:]$", "", heading)
    if len(title) > RELEASE_NOTE_TITLE_LIMIT:
        title, rest = (
            _shorten(title, RELEASE_NOTE_TITLE_LIMIT, clause=True),
            f"{heading} {rest}".strip(),
        )
    return {"title": title, "detail": _shorten(rest, RELEASE_NOTE_ITEM_LIMIT)}


def release_note_items(value: object) -> list[dict[str, str]]:
    """Summarize Markdown, HTML, or plain release notes into bounded plain-text items."""
    if not isinstance(value, str) or not value.strip():
        return []
    source = value[:RELEASE_NOTE_SOURCE_LIMIT]
    source = re.sub(r"<h[1-6]\b[^>]*>", "\n# ", source, flags=re.I)
    source = re.sub(r"<\s*/?\s*(?:strong|b)\b[^>]*>", "**", source, flags=re.I)
    text = _text_source(source, group_list_items=True)
    bullets: list[str] = []
    paragraphs: list[str] = []
    current: int | None = None
    paragraph: int | None = None
    fenced: str | None = None
    for raw in text.splitlines():
        line = raw.strip()
        if fence := re.match(r"^(`{3,}|~{3,})", line):
            marker = fence[1][0]
            if fenced is None:
                fenced = marker
            elif fenced == marker:
                fenced = None
            continue
        if fenced or re.match(r"^\[[^]]+\]:", line):
            continue
        if not line:
            current = paragraph = None
            continue
        if heading := re.match(r"^#{1,6}\s+(.+?)\s*#*$", line):
            current = paragraph = None
            if _clean_note(heading[1]).rstrip(":").casefold() in RELEASE_NOTE_STOP_HEADINGS:
                break
            continue
        if re.fullmatch(r"[-*_]{3,}", line):
            current = paragraph = None
            continue
        if item := re.match(r"^(?:[-*+•‣]|\d+[.)])\s+(.+)$", line):
            bullets.append(item[1])
            current = len(bullets) - 1
            paragraph = None
        elif current is not None:
            bullets[current] += " " + line
        elif paragraph is not None:
            paragraphs[paragraph] += " " + line
        else:
            paragraphs.append(line)
            paragraph = len(paragraphs) - 1

    result: list[dict[str, str]] = []
    for entry in bullets or paragraphs:
        parsed = _note_item(entry)
        if parsed["title"]:
            result.append(parsed)
        if len(result) == RELEASE_NOTE_LIMIT:
            break
    return result


def bundled_release_note_items(ver: str | None = None) -> list[dict[str, str]]:
    """Return summarized release notes shipped locally for `ver` (or latest bundled version)."""
    clean_ver = str(ver or "").strip().removeprefix("v")
    raw = BUNDLED_RELEASE_NOTES.get(clean_ver)
    if raw is None and BUNDLED_RELEASE_NOTES:
        raw = next(reversed(BUNDLED_RELEASE_NOTES.values()))
    return release_note_items(raw or "")


def _candidate_asset(
    name: str, release_version: tuple[int, int, int, int, int], platform_name: str, machine: str
) -> tuple[int, str, bool] | None:
    if not isinstance(name, str) or not (match := _ASSET.fullmatch(name)):
        return None
    asset_version, asset_platform, asset_arch, setup_suffix, extension = match.groups()
    asset_platform_l = asset_platform.lower()
    asset_arch_l = asset_arch.lower()
    ext_l = extension.lower()
    if _version_key(asset_version) != release_version:
        return None
    if setup_suffix and (asset_platform_l != "windows" or ext_l != ".exe"):
        return None
    if platform_name == "darwin":
        if asset_platform_l != "macos" or ext_l != ".dmg":
            return None
        if asset_arch_l in ("universal", "universal2"):
            return (2, "universal2", False)
        normalized = normalize_machine(asset_arch_l)
        return (3, normalized, False) if normalized == machine else None
    if platform_name == "win32":
        if asset_platform_l != "windows" or ext_l not in (".zip", ".exe"):
            return None
        normalized = normalize_machine(asset_arch_l)
        if normalized == machine:
            return (4 if ext_l == ".exe" else 3, normalized, False)
        if machine == "arm64" and normalized == "x86_64":
            return (2 if ext_l == ".exe" else 1, normalized, True)
    return None


def select_release_asset(
    releases: object,
    *,
    platform_name: str,
    machine: str,
    current_version: str,
    channel: str = "stable",
) -> dict | None:
    """Select the newest strictly newer, OS/CPU-compatible published release asset."""
    architecture = normalize_machine(machine)
    current = _version_key(current_version)
    if (
        platform_name not in ("darwin", "win32")
        or architecture is None
        or current is None
        or channel not in ("stable", "beta", "rc")
        or not isinstance(releases, list)
    ):
        return None
    effective_channel = _effective_channel(platform_name, current_version, channel)
    candidates: list[tuple[tuple[int, int, int, int, int], int, str, dict, object]] = []
    for release in releases:
        if not isinstance(release, dict) or release.get("draft") is not False:
            continue
        tag = release.get("tag_name")
        if not isinstance(tag, str):
            continue
        parsed = _version_key(tag)
        if parsed is None or parsed <= current:
            continue
        prerelease = release.get("prerelease")
        if not isinstance(prerelease, bool):
            continue
        stable = parsed[3] == 3 and prerelease is False
        beta = parsed[3] in (0, 1) and prerelease is True
        rc = parsed[3] == 2 and prerelease is True
        allowed_prerelease = (
            (effective_channel == "beta" and (beta or rc))
            or (effective_channel == "rc" and rc)
        )
        if not stable and not allowed_prerelease:
            continue
        assets = release.get("assets")
        if not isinstance(assets, list):
            continue
        for asset in assets:
            if not isinstance(asset, dict) or asset.get("state", "uploaded") != "uploaded":
                continue
            name = asset.get("name")
            if not isinstance(name, str):
                continue
            compatibility = _candidate_asset(name, parsed, platform_name, architecture)
            if compatibility is None:
                continue
            expected_url = (
                f"https://github.com/{REPOSITORY}/releases/download/"
                f"{quote(tag, safe='')}/{quote(name, safe='')}"
            )
            if asset.get("browser_download_url") != expected_url:
                continue
            priority, download_arch, emulated = compatibility
            offer = {
                "version": tag.removeprefix("v").removeprefix("V"),
                "tag": tag,
                "asset_name": name,
                "download_url": expected_url,
                "release_url": f"https://github.com/{REPOSITORY}/releases/tag/{quote(tag, safe='')}",
                "platform": platform_name,
                "architecture": architecture,
                "download_architecture": download_arch,
                "emulated": emulated,
                "channel": "beta" if beta else "rc" if rc else "stable",
            }
            candidates.append((parsed, priority, name, offer, release.get("body")))
    if not candidates:
        return None
    selected = max(candidates, key=lambda item: item[:3])
    return {**selected[3], "release_notes": release_note_items(selected[4])}


def _current_release_info(releases: object, current_version: str) -> tuple[list[dict[str, str]], str]:
    target = _version_key(current_version)
    if target is not None and isinstance(releases, list):
        for release in releases:
            if not isinstance(release, dict) or release.get("draft") is not False:
                continue
            tag = release.get("tag_name")
            if isinstance(tag, str) and _version_key(tag) == target:
                notes = release_note_items(release.get("body"))
                rel_url = f"https://github.com/{REPOSITORY}/releases/tag/{quote(tag, safe='')}"
                if notes:
                    return notes, rel_url
                return bundled_release_note_items(current_version), rel_url
    return bundled_release_note_items(current_version), ""


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):  # noqa: ANN001
        raise ValueError("unexpected update metadata redirect")


def fetch_releases() -> list:
    """Perform one bounded, redirect-free HTTPS metadata request to GitHub Releases."""
    request = urllib.request.Request(
        RELEASES_API,
        headers={
            "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": "2022-11-28",
            "User-Agent": "gtec-unicorn-studio-manual-update-check",
        },
    )
    ctx = ssl.create_default_context()
    if sys.platform == "darwin" and os.path.isfile(_DARWIN_CAFILE):
        ctx.load_verify_locations(cafile=_DARWIN_CAFILE)
    if urllib.request.urlopen is _DEFAULT_URLOPEN:
        opener = urllib.request.build_opener(
            urllib.request.HTTPSHandler(context=ctx),
            _NoRedirectHandler(),
        )
        cm = opener.open(request, timeout=8)
    else:
        cm = urllib.request.urlopen(request, timeout=8, context=ctx)
    with cm as response:
        if response.geturl() != RELEASES_API:
            raise ValueError("unexpected update metadata redirect")
        data = response.read(MAX_METADATA_BYTES + 1)
    if len(data) > MAX_METADATA_BYTES:
        raise ValueError("update metadata exceeded its size limit")
    releases = json.loads(data)
    if not isinstance(releases, list):
        raise ValueError("invalid release metadata")
    return releases


def check_for_updates(
    *,
    platform_name: str | None = None,
    machine: str | None = None,
    current_version: str | None = None,
    channel: str | None = None,
    open_download: bool = False,
    fetch_fn: Callable[[], list] | None = None,
) -> dict:
    """Run an explicit manual update check without modifying or closing the app."""
    platform_name = sys.platform if platform_name is None else platform_name
    machine = platform.machine() if machine is None else machine
    current_version = installed_version() if current_version is None else current_version
    selected_channel = channel_for_version(current_version) if channel is None else channel
    selected_channel = _effective_channel(platform_name, current_version, selected_channel)
    base = {
        "ok": False,
        "available": False,
        "mode": "manual-download",
        "current_version": current_version,
        "platform": platform_name,
        "architecture": normalize_machine(machine),
        "channel": selected_channel,
        "release_notes": [],
    }
    if os.environ.get(DISABLE_UPDATES_ENV) == "1":
        return {**base, "message": "Updates are disabled for this build."}
    if platform_name not in ("darwin", "win32") or base["architecture"] is None:
        return {**base, "message": "No verified update package is available for this OS/CPU."}
    if _version_key(current_version) is None or selected_channel not in ("stable", "beta", "rc"):
        return {**base, "message": "Cannot determine this installation's update version/channel."}
    try:
        releases = (fetch_releases if fetch_fn is None else fetch_fn)()
        selected = select_release_asset(
            releases,
            platform_name=platform_name,
            machine=machine,
            current_version=current_version,
            channel=selected_channel,
        )
    except Exception:  # noqa: BLE001
        return {**base, "message": "Could not check updates safely. Please try again later."}

    if selected is None:
        cur_notes, cur_url = _current_release_info(releases, current_version)
        return {
            **base,
            "ok": True,
            "release_notes": cur_notes,
            "release_url": cur_url,
            "notes_version": current_version,
            "message": f"You are running {APP_DISPLAY_NAME} {current_version}, the newest compatible release for this OS/CPU.",
        }

    result = {**base, **selected, "available": True, "notes_version": selected["version"]}
    if not open_download:
        return {
            **result,
            "ok": True,
            "opened": False,
            "message": "A compatible update is available. Close every viewer window before installing.",
        }
    try:
        opened = bool(webbrowser.open(selected["download_url"]))
    except Exception:  # noqa: BLE001
        opened = False
    return {
        **result,
        "ok": opened,
        "opened": opened,
        "message": (
            "Opened the compatible download. Close every viewer window before installing."
            if opened
            else "A compatible update is available, but the download could not be opened."
        ),
    }


class UpdateCheckSession:
    """Thread-safe, token-scoped manual update offer manager (mirrors nd2wsi `Api`)."""

    def __init__(self, *, browser_open: Callable[[str], bool] | None = None) -> None:
        self._lock = threading.Lock()
        self._offer: dict | None = None
        self._browser_open = webbrowser.open if browser_open is None else browser_open

    def check(self, **kwargs: object) -> dict:
        with self._lock:
            self._offer = None
        result = check_for_updates(open_download=False, **kwargs)  # type: ignore[arg-type]
        token = uuid.uuid4().hex
        if result.get("ok") and (result.get("available") or result.get("release_url")):
            with self._lock:
                self._offer = {**result, "token": token}
        return {**result, "token": token}

    def open_download(self, token: str) -> dict:
        return self._open_offer_url(token, notes=False)

    def open_notes(self, token: str) -> dict:
        return self._open_offer_url(token, notes=True)

    def _open_offer_url(self, token: str, *, notes: bool) -> dict:
        if os.environ.get(DISABLE_UPDATES_ENV) == "1":
            return {"ok": False, "message": "Updates are disabled for this build."}
        with self._lock:
            offer = self._offer
            if (
                not isinstance(token, str)
                or offer is None
                or token != offer.get("token")
                or offer.get("platform") != sys.platform
                or offer.get("architecture") != normalize_machine(platform.machine())
            ):
                return {"ok": False, "message": "Check for a compatible update again."}
            url = str(offer.get("release_url" if notes else "download_url") or "")
            expected_prefix = (
                f"https://github.com/{REPOSITORY}/releases/tag/"
                if notes
                else f"https://github.com/{REPOSITORY}/releases/download/"
            )
            if not url.startswith(expected_prefix):
                return {"ok": False, "message": "The requested release link is not available."}
            if not notes and not offer.get("available"):
                return {"ok": False, "message": "No newer update download is active."}
            if not notes:
                self._offer = None  # duplicate clicks never open twice
        try:
            opened = bool(self._browser_open(url))
        except Exception:  # noqa: BLE001
            opened = False
        if not opened and not notes:
            with self._lock:
                if self._offer is None:
                    self._offer = offer
        return {
            "ok": opened,
            "message": (
                ("Opened the release notes." if notes else "Opened the compatible download.")
                if opened
                else "Could not open the browser. Try again."
            ),
        }
