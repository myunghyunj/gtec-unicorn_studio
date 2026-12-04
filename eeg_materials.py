"""Shared nd2wsi-viewer material tokens and measured geometry for the EEG viewer.

Measured sources:
- nd2wsi/static/materials-v1.css (colors, translucency, hairlines, two-layer shadows, radii, heights)
- nd2wsi/static/native-shell-v1.css & native-v1.css (42 px toolbar, 28 px status bar, 30 px large controls)
- nd2wsi/static/style.css (22 px status pills, 36×16 scaled macOS kit capsule switch, 180 ms transitions)
- promptuary/prompt/01-ui-design-rules/prompt.md (2 px #0a84ff focus ring, concentric corners, data invariance)
"""

from types import MappingProxyType

from PySide6.QtGui import QColor, QPalette


MATERIAL_METRICS = MappingProxyType({
    "toolbarHeight": 42,         # native-v1.css #toolbar height: 42px; native-shell-v1.css --tabbar-height: 42px
    "detailHeaderHeight": 38,    # native-shell-v1.css .native-chrome --tabbar-height: 38px
    "statusBarHeight": 28,       # native-v1.css #statusbar height: 27px (rounded to even 28px in Qt)
    "controlHeight": 28,         # materials-v1.css --control-height: 28px
    "controlHeightLarge": 30,    # materials-v1.css --control-height-large: 30px
    "controlHeightCompact": 24,  # translucent-v1.css #zoom-input / #zoom-apply height: 24px
    "toolbarIconBoxWidth": 34,   # native-shell-v1.css .shell-icon-button width: 34px
    "toolbarIconSize": 16,       # native-v1.css .icon-sliders 16×16px
    "controlRadius": 8,          # materials-v1.css --control-radius: 8px
    "controlRadiusSmall": 6,     # materials-v1.css --control-radius-small: 6px
    "panelRadius": 14,           # materials-v1.css --panel-radius: 14px
    "controlGap": 6,             # materials-v1.css --control-gap: 6px
    "capsuleRadius": 999,        # native-shell-v1.css capsule border-radius: 999px
    "pillHeight": 22,            # style.css .scene-picker-btn height: 22px
    "pillRadius": 11,            # concentric capsule: pillHeight / 2 = 11px
    "segmentPadding": 2,         # concentric container inset: 2px
    "segmentOuterRadius": 8,     # concentric outer radius: 6px + 2px = 8px (--control-radius)
    "segmentInnerRadius": 6,     # concentric inner radius: 8px - 2px = 6px (--control-radius-small)
    "focusRingWidth": 2,         # prompt.md: visible 2 px accent focus ring
    "switchWidth": 36,           # style.css .switch width: 36px (0.66× Apple 54×24 kit switch)
    "switchHeight": 16,          # style.css .switch height: 16px
    "switchInset": 2,            # concentric knob inset: 2px
    "switchKnobWidth": 20,       # wide pill knob (scaled from Apple kit 32×20 inside 54×24)
    "switchKnobHeight": 12,      # switchHeight - 2 * switchInset = 12px
    "transitionMs": 180,         # style.css 0.18s ease (within prompt.md 120–250 ms; 0 ms when reduced)
    "controlDisabledOpacity": 0.45,  # materials-v1.css --control-disabled-opacity: 0.45
    "inspectorWidth": 236,       # native-v1.css .mac-window min-width: 232px + 4px layout inset
    "analysisRailWidth": 276,    # floating analysis settings drawer width in ElectrodeDetail
    "shadowContactRadius": 3,    # materials-v1.css 0 2px 6px -> QPainter half-spread r=3, y=1
    "shadowContactOffsetY": 1,
    "shadowAmbientRadius": 14,   # materials-v1.css 0 10px 26px -> QPainter spread r=14, y=6
    "shadowAmbientOffsetY": 6,
    "shadowContactAlphaDark": 0.12,   # materials-v1.css --material-panel-shadow dark contact: 0.12
    "shadowAmbientAlphaDark": 0.20,   # materials-v1.css --material-panel-shadow dark ambient: 0.20
    "shadowContactAlphaLight": 0.05,  # materials-v1.css --material-panel-shadow light contact: 0.05
    "shadowAmbientAlphaLight": 0.10,  # materials-v1.css --material-panel-shadow light ambient: 0.10
})


def material_metrics():
    """Return a copy of the measured control, layout, shadow, and motion metrics."""
    return dict(MATERIAL_METRICS)


# Semantic colors are resolved onto the opaque QWidget surface. Source tokens
# are nd2wsi/static/materials-v1.css, native-shell-v1.css, and style.css.
def material_tokens(light):
    canvas = QColor("#ffffff" if light else "#191919")
    ink = QColor("#000000" if light else "#ffffff")
    black = QColor("#000000")
    white = QColor("#ffffff")

    def mix(base, fill, opacity):
        channels = zip(base.getRgb()[:3], fill.getRgb()[:3])
        return QColor(*(round(a * (1 - opacity) + b * opacity) for a, b in channels)).name()

    control = mix(canvas, ink, .05 if light else .08)   # --material-control
    hover = mix(canvas, ink, .08 if light else .12)     # --material-control-hover
    active = mix(canvas, ink, .12 if light else .16)    # --material-control-active
    accent = "#0a84ff"                                  # --accent
    primary_fill = "#0071e3"                            # --primary-fill
    live = "#247341" if light else "#79cf9b"
    # The nd2wsi progress meter pairs its accent with a neutral active-control
    # track. Band meters are persistent data, so mix the blue into a gray of
    # the appropriate luminance to keep the spectrogram visually prominent.
    meter_gray = QColor(mix(canvas, ink, .62 if light else .67))
    meter_fill = mix(meter_gray, QColor(primary_fill if light else accent), .32)
    return {
        "canvas": canvas.name(),
        "label": mix(canvas, ink, .88),                              # --label (0.88)
        "secondary": mix(canvas, ink, .68 if light else .78),        # --label-2 (0.68 light / 0.78 dark)
        "tertiary": mix(canvas, ink, .42 if light else .40),         # --label-3 (0.42 light / 0.40 dark)
        "hairline": mix(canvas, ink, .10 if light else .12),         # --material-hairline
        "control": control,
        "hover": hover,
        "active": active,
        "button": control if light else mix(canvas, ink, .05),       # --material-button
        "buttonHover": hover if light else mix(canvas, ink, .075),   # --material-button-hover
        "buttonPressed": active if light else mix(canvas, black, .14),  # --material-button-pressed
        "panel": mix(canvas, ink, .022 if light else .035),
        "elevated": canvas.name() if light else mix(canvas, ink, .09),
        "accent": accent,
        "primaryFill": primary_fill,                                 # --primary-fill
        "primaryHover": "#0068d3",                                   # --primary-hover
        "primaryPressed": "#005dbd",                                 # --primary-pressed
        "primaryInk": "#ffffff",                                     # --primary-ink
        "primaryEdge": mix(QColor(primary_fill), QColor("#003778") if light else white, .16 if light else .14),
        "record": "#bf2534" if light else "#ff716d",
        "warning": "#9b580a" if light else "#ffb55b",
        "meterFill": meter_fill,
        "meterTrack": active,
        "meterEdge": mix(canvas, ink, .18 if light else .22),
        "glassBase": mix(canvas, ink, .045 if light else .055),
        "glassEdge": mix(canvas, ink, .34 if light else .40),
        "specular": "#ffffff",                                       # physical highlight stays literal white
        "shadowBase": "#000000",
        "badgeFill": "#e6e7e9" if light else "#3b3d41",
        "badgeInk": "#41434a" if light else "#e2e3e6",
        "onlineFill": "#dceee2" if light else "#203a2b",
        "onlineInk": "#245c3c" if light else "#a1dfb4",
        "offlineFill": "#f6e1e0" if light else "#492c30",
        "offlineInk": "#8f3436" if light else "#f4b5b9",
        "replayFill": "#ebe4fb" if light else "#332158",
        "replayInk": "#5b21b6" if light else "#ddd6fe",
        "batteryEdge": mix(canvas, ink, .53 if light else .59),
        "batteryLow": "#955b00" if light else "#ffad37",
        "batteryReady": live,
        "switchOff": mix(canvas, QColor("#787880") if light else black, .22 if light else .38),
        "switchEdge": mix(canvas, ink, .16 if light else .18),
        "switchKnob": "#ffffff",
        # Chart grid & axis chrome tokens (signal trace & LUT colors remain data-invariant).
        "chartAxis": mix(canvas, ink, .66 if light else .64),
        "chartGrid": mix(canvas, ink, .115 if light else .095),
        "chartDivision": mix(canvas, ink, .075 if light else .052),
        "chartBaseline": mix(canvas, ink, .135 if light else .10),
        "chartBorder": mix(canvas, ink, .18 if light else .13),
        # Montage anatomical schematic chrome tokens (electrode trace rings remain data-invariant).
        "headContour": "#8d8d8d" if light else "#878787",
        "headFold": "#a3a3a3" if light else "#737373",
        "headEngraving": "#cccccc" if light else "#4b4b4b",
        "headGuide": "#d0d0d0" if light else "#4c4c4c",
        "headTissueStart": "#dddddd" if light else "#494949",
        "headTissueMid": "#f1f1f1" if light else "#4f4f4f",
        "headTissueEnd": "#e0e0e0" if light else "#393939",
        "headShell0": "#fafafa" if light else "#3f3f3f",
        "headShell1": "#f1f1f1" if light else "#383838",
        "headShell2": "#e5e5e5" if light else "#313131",
        "headShell3": "#d5d5d5" if light else "#292929",
        "electrodeFace": "#ffffff" if light else "#262626",
        "electrodeInk": "#282828" if light else "#f2f2f2",
    }


def material_palette(tokens):
    """Set native control and popup colors for a window in the chosen appearance."""
    role = QPalette.ColorRole
    palette = QPalette()
    for key, roles in (
        ("canvas", (role.Window, role.Base)),
        ("panel", (role.AlternateBase, role.ToolTipBase)),
        ("control", (role.Button,)),
        ("label", (role.WindowText, role.Text, role.ButtonText, role.ToolTipText)),
        ("secondary", (role.PlaceholderText,)),
        ("accent", (role.Highlight, role.Link, role.Accent)),
    ):
        for item in roles:
            palette.setColor(item, QColor(tokens[key]))
    palette.setColor(role.HighlightedText, QColor(tokens["primaryInk"]))
    disabled = tokens.get("tertiary", tokens["secondary"])
    for item in (role.WindowText, role.Text, role.ButtonText):
        palette.setColor(QPalette.ColorGroup.Disabled, item, QColor(disabled))
    return palette
