"""macOS glass for window controls, with a Qt material for other platforms."""

from __future__ import annotations

from functools import lru_cache
import logging
import sys
import warnings

import numpy as np
from PySide6.QtCore import QEvent, QPoint, QRect, QRectF, QSize, Qt, QTimer
from PySide6.QtGui import (
    QColor,
    QGuiApplication,
    QImage,
    QLinearGradient,
    QPainter,
    QPainterPath,
    QPen,
)
from PySide6.QtWidgets import QFrame, QVBoxLayout
from scipy.ndimage import gaussian_filter
from shiboken6 import isValid

from eeg_materials import MATERIAL_METRICS, material_tokens


_reduced_motion_override: bool | None = None


def set_reduced_motion_override(enabled: bool | None = None) -> None:
    """Override macOS Reduce motion preference (`None` restores system setting)."""
    global _reduced_motion_override
    _reduced_motion_override = None if enabled is None else bool(enabled)


def prefers_reduced_motion() -> bool:
    """Follow macOS's Reduce motion accessibility preference (or test override)."""
    if _reduced_motion_override is not None:
        return _reduced_motion_override
    if sys.platform == "darwin":
        try:
            from AppKit import NSWorkspace

            return bool(NSWorkspace.sharedWorkspace().accessibilityDisplayShouldReduceMotion())
        except (ImportError, AttributeError):
            pass
    return False


def transition_duration_ms() -> int:
    """Return 0 ms when motion is reduced, else the measured 180 ms UI duration."""
    return 0 if prefers_reduced_motion() else int(MATERIAL_METRICS["transitionMs"])


@lru_cache(maxsize=1)
def _cocoa_material():
    if sys.platform != "darwin":
        return None
    try:
        import AppKit
        import objc
    except ImportError:
        return None
    try:
        effect_class = objc.lookUpClass("NSGlassEffectView")
    except objc.nosuchclass_error:
        return None

    class UnicornStudioPassiveBackdrop(AppKit.NSView):
        def hitTest_(self, point):
            return None

    return AppKit, objc, effect_class, UnicornStudioPassiveBackdrop


def prepare_glass_window(window):
    """Compatibility with plugin windows. Normal titled windows stay opaque."""
    return False


def set_native_appearance(mode):
    """Match Cocoa title bars and dialogs to the viewer, or restore system inheritance."""
    if QGuiApplication.platformName() != "cocoa":
        return
    try:
        import AppKit
    except ImportError:
        return
    app = AppKit.NSApp()
    if app is None:
        return
    names = {"light": AppKit.NSAppearanceNameAqua, "dark": AppKit.NSAppearanceNameDarkAqua}
    appearance = AppKit.NSAppearance.appearanceNamed_(names[mode]) if mode in names else None
    app.setAppearance_(appearance)
    for window in app.windows():
        if window.styleMask() & AppKit.NSWindowStyleMaskTitled:
            window.setAppearance_(appearance)


class _CocoaGlass:
    """Material between two panel-owned NSViews; the window frame is never touched."""

    def __init__(self, radius):
        appkit, _, effect_class, passive_view = _cocoa_material()
        frame = ((0.0, 0.0), (1.0, 1.0))
        autoresize = appkit.NSViewWidthSizable | appkit.NSViewHeightSizable
        self.backdrop = passive_view.alloc().initWithFrame_(frame)
        self.backdrop.setAutoresizingMask_(autoresize)
        self.effect = effect_class.alloc().initWithFrame_(frame)
        self.effect.setIdentifier_("UnicornStudio.InspectorMaterial")
        self.effect.setCornerRadius_(radius)
        self.effect.setAutoresizingMask_(autoresize)
        self.backdrop.addSubview_(self.effect)
        self.light = None

    def sync(self, surface, light):
        appkit, objc, _, _ = _cocoa_material()
        if (
            surface.isWindow()
            or surface._material_host is None
            or surface._controls is None
            or surface._material_host.parentWidget() is not surface
            or surface._controls.parentWidget() is not surface._material_host
        ):
            return False
        host_id = int(surface._material_host.winId() or 0)
        controls_id = int(surface._controls.winId() or 0)
        if not host_id or not controls_id:
            return None
        host = objc.objc_object(c_void_p=host_id)
        controls = objc.objc_object(c_void_p=controls_id)
        if host is None or controls is None:
            return None
        owner = host.window()
        if owner is None:
            return None
        if (
            owner.contentView() == host
            or controls.superview() != host
            or not host.isDescendantOf_(owner.contentView())
        ):
            return False
        if self.backdrop.superview() != host:
            self.detach()
            self.backdrop.setFrame_(host.bounds())
            host.addSubview_positioned_relativeTo_(self.backdrop, appkit.NSWindowBelow, controls)
        if self.light != light:
            name = appkit.NSAppearanceNameAqua if light else appkit.NSAppearanceNameDarkAqua
            self.effect.setAppearance_(appkit.NSAppearance.appearanceNamed_(name))
            self.light = light
        return True

    def detach(self, *_):
        self.backdrop.removeFromSuperview()


class _PanelControls(QFrame):
    """Clear only the panel's native foreground layer, before Qt draws its controls."""

    def paintEvent(self, event):
        host = self.parentWidget()
        surface = host.parentWidget() if host is not None else None
        if surface is None or getattr(surface, "_native", None) is None:
            return super().paintEvent(event)
        painter = QPainter(self)
        try:
            painter.setCompositionMode(QPainter.CompositionMode.CompositionMode_Source)
            painter.fillRect(event.rect(), Qt.GlobalColor.transparent)
        finally:
            painter.end()


def _reduce_transparency():
    if sys.platform == "darwin":
        try:
            from AppKit import NSWorkspace

            return bool(NSWorkspace.sharedWorkspace().accessibilityDisplayShouldReduceTransparency())
        except (ImportError, AttributeError):
            pass
    return False


def _rgba(color, alpha):
    result = QColor(color)
    result.setAlphaF(alpha)
    return result


def blend_colors(first: str, second: str, amount: float) -> QColor:
    """Linearly interpolate two RGB colors onto an opaque QColor."""
    a = QColor(first)
    b = QColor(second)
    u = max(0.0, min(1.0, float(amount)))
    return QColor(
        round(a.red() * (1.0 - u) + b.red() * u),
        round(a.green() * (1.0 - u) + b.green() * u),
        round(a.blue() * (1.0 - u) + b.blue() * u),
    )


def resolved_widget_light(widget, explicit_light: bool | None = None) -> bool:
    """Resolve explicit light/dark override or inherit from the owning window palette."""
    if explicit_light is not None:
        return explicit_light
    return widget.window().palette().window().color().lightness() >= 128


def draw_two_layer_shadow(painter: QPainter, rect: QRectF, radius: float, light: bool) -> None:
    """Paint the measured nd2wsi / Apple kit contact + ambient shadow outside `rect`."""
    tokens = material_tokens(light)
    shadow_base = tokens["shadowBase"]
    ambient_r = float(MATERIAL_METRICS["shadowAmbientRadius"])
    ambient_dy = float(MATERIAL_METRICS["shadowAmbientOffsetY"])
    ambient_alpha = float(
        MATERIAL_METRICS["shadowAmbientAlphaLight" if light else "shadowAmbientAlphaDark"]
    )
    contact_r = float(MATERIAL_METRICS["shadowContactRadius"])
    contact_dy = float(MATERIAL_METRICS["shadowContactOffsetY"])
    contact_alpha = float(
        MATERIAL_METRICS["shadowContactAlphaLight" if light else "shadowContactAlphaDark"]
    )

    extent = ambient_r + abs(ambient_dy) + contact_r + abs(contact_dy) + 4.0
    outer_clip = QPainterPath()
    outer_clip.addRect(rect.adjusted(-extent, -extent, extent, extent))
    inner_cutout = QPainterPath()
    inner_cutout.addRoundedRect(rect, radius, radius)

    painter.save()
    painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    painter.setClipPath(outer_clip.subtracted(inner_cutout), Qt.ClipOperation.IntersectClip)
    painter.setPen(Qt.PenStyle.NoPen)

    for blur_r, offset_y, peak_alpha, steps in (
        (ambient_r, ambient_dy, ambient_alpha, 8),
        (contact_r, contact_dy, contact_alpha, 4),
    ):
        if blur_r <= 0.0 or peak_alpha <= 0.0:
            continue
        shifted = rect.translated(0.0, offset_y)
        for step in range(steps, 0, -1):
            spread = blur_r * (step / steps)
            f_prev = (1.0 - (step - 1) / steps) ** 2
            f_curr = (1.0 - step / steps) ** 2
            step_alpha = peak_alpha * (f_prev - f_curr)
            if step_alpha <= 0.0:
                continue
            shell = QPainterPath()
            shell_r = max(0.0, radius + spread)
            shell.addRoundedRect(shifted.adjusted(-spread, -spread, spread, spread), shell_r, shell_r)
            painter.fillPath(shell, _rgba(shadow_base, step_alpha))

    painter.restore()


class GlassSurface(QFrame):
    """Chrome that blurs the content actually beneath it; child controls stay sharp."""

    def __init__(
        self,
        parent=None,
        *,
        radius=MATERIAL_METRICS["panelRadius"],
        solid=False,
        border_edge: str | None = None,
    ):
        super().__init__(parent)
        if border_edge not in (None, "top", "bottom"):
            raise ValueError(f"border_edge must be None, 'top', or 'bottom', got {border_edge!r}")
        self._radius = radius
        self._solid = solid
        self._border_edge = border_edge
        self._material_host = None
        self._controls = None
        self._light = None
        self._reduced_override = None
        self._reduced = _reduce_transparency()
        self._sources = ()
        self._backdrop = QImage()
        self._native = None
        self._native_failed = False
        self._native_retry_pending = False
        self._native_retry_count = 0
        self.setAutoFillBackground(False)
        self._timer = QTimer(self)
        self._timer.timeout.connect(self.refresh_backdrop)
        self._timer.setInterval(1000)

    def control_host(self):
        """Opt into a local native material with all interactive Qt children above it."""
        if self._controls is None:
            # Qt promotes siblings of a native widget. An isolated host keeps the
            # surrounding layout and every plot on their existing Qt backing stores.
            self._material_host = QFrame(self)
            self._controls = _PanelControls(self._material_host)
            for parent, child in ((self, self._material_host), (self._material_host, self._controls)):
                layout = QVBoxLayout(parent)
                layout.setContentsMargins(0, 0, 0, 0)
                layout.addWidget(child)
        return self._controls

    def set_light(self, light):
        self._light = None if light is None else bool(light)
        if self._native is not None:
            self._sync_native()
        self.update()

    def _is_light(self):
        return resolved_widget_light(self, self._light)

    def _drop_native(self):
        native = self._native
        if native is None:
            return
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                self.destroyed.disconnect(native.detach)
        except (RuntimeError, TypeError):
            pass
        finally:
            self._native = None
            native.detach()

    def _retry_native_sync(self):
        self._native_retry_pending = False
        if not isValid(self) or not self.isVisible():
            return
        self.refresh_backdrop()

    def _sync_native(self):
        eligible = (
            self._controls is not None
            and not self.isWindow()
            and not self._reduced
            and not self._native_failed
            and not self._sources
            and self.isVisible()
            and QGuiApplication.platformName() == "cocoa"
            and _cocoa_material() is not None
        )
        if not eligible:
            self._drop_native()
            return False
        try:
            if self._native is None:
                # These are child backing stores owned exclusively by this inspector.
                # Avoid promotion of the workspace or scientific plots to native views.
                attribute = Qt.WidgetAttribute
                self._material_host.setAttribute(attribute.WA_DontCreateNativeAncestors)
                self._controls.setAttribute(attribute.WA_DontCreateNativeAncestors)
                self._controls.setAttribute(attribute.WA_TranslucentBackground)
                self._material_host.setAttribute(attribute.WA_NativeWindow)
                self._controls.setAttribute(attribute.WA_NativeWindow)
                self._native = _CocoaGlass(self._radius)
                self.destroyed.connect(self._native.detach)
            result = self._native.sync(self, self._is_light())
            if result is None:
                self._drop_native()
                if not self._native_retry_pending and self.isVisible() and self._native_retry_count < 5:
                    self._native_retry_pending = True
                    self._native_retry_count += 1
                    QTimer.singleShot(0, self, self._retry_native_sync)
                return False
            if result:
                self._native_retry_count = 0
                return True
            self._native_failed = True
        except Exception as error:
            # Qt's compositor is still usable if this OS/host window cannot
            # accommodate a system material.
            logging.getLogger(__name__).warning("Using the Qt window material: %s", error)
            self._native_failed = True
        self._drop_native()
        return False

    def set_reduced_transparency(self, enabled=None):
        """None follows macOS's Reduce transparency accessibility preference."""
        self._reduced_override = enabled
        self.refresh_backdrop()

    def set_backdrop(self, *widgets):
        # Ancestor / descendant grabs could recursively capture the controls in this panel.
        self._sources = tuple(
            widget
            for widget in widgets
            if widget is not None
            and widget is not self
            and not widget.isAncestorOf(self)
            and not self.isAncestorOf(widget)
        )
        self._timer.setInterval(160 if self._sources else 1000)
        self._backdrop = QImage()
        self.update()
        if self.isVisible():
            self._schedule_refresh()

    def _schedule_refresh(self):
        if self._solid:
            return
        if self._sources or QGuiApplication.platformName() == "cocoa":
            self._timer.start()
        else:
            self._timer.stop()
        QTimer.singleShot(0, self, self.refresh_backdrop)

    def showEvent(self, event):
        super().showEvent(event)
        self._native_retry_count = 0
        self._schedule_refresh()

    def hideEvent(self, event):
        self._timer.stop()
        self._native_retry_pending = False
        self._native_retry_count = 0
        self._drop_native()
        super().hideEvent(event)

    def changeEvent(self, event):
        super().changeEvent(event)
        if event.type() in (QEvent.Type.PaletteChange, QEvent.Type.ApplicationPaletteChange):
            self.update()

    def refresh_backdrop(self):
        if self._solid:
            return
        reduced = self._reduced_override
        if reduced is None:
            reduced = _reduce_transparency()
        previous = self._reduced
        self._reduced = bool(reduced)
        had_native = self._native is not None
        native = had_native
        if not native or self._reduced or self._sources:
            native = self._sync_native()
        sample = self._sources and not native and not self._reduced and self.isVisible()
        image = self._capture() if sample else QImage()
        if previous != self._reduced or native != had_native or image != self._backdrop:
            self._backdrop = image
            if self._controls is not None:
                self._controls.update()
            self.update()

    def _capture(self):
        origin = self.mapToGlobal(QPoint())
        target = QRect(origin, self.size())
        regions = []
        for widget in self._sources:
            if not isValid(widget) or not widget.isVisible() or widget.window() != self.window():
                continue
            source_origin = widget.mapToGlobal(QPoint())
            area = target.intersected(QRect(source_origin, widget.size()))
            if not area.isEmpty():
                regions.append((widget, area.translated(-source_origin), area.translated(-origin)))
        if not regions or self.width() <= 0 or self.height() <= 0:
            return QImage()

        # Blur only the panel-sized sample. 22 pt blur and 145% saturation come
        # from the nd2wsi material; downsampling keeps live plots responsive.
        factor = 4
        size = QSize(
            max(1, (self.width() + factor - 1) // factor),
            max(1, (self.height() + factor - 1) // factor),
        )
        image = QImage(size, QImage.Format.Format_RGBA8888)
        image.fill(self.window().palette().window().color())
        painter = QPainter(image)
        try:
            painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
            painter.scale(size.width() / self.width(), size.height() / self.height())
            for widget, source, dest in regions:
                pixmap = widget.grab(source)
                painter.drawPixmap(QRectF(dest), pixmap, QRectF(pixmap.rect()))
        finally:
            painter.end()
        rgb = np.frombuffer(image.bits(), np.uint8).reshape(size.height(), size.width(), 4)[
            :, :, :3
        ]
        blurred = gaussian_filter(
            rgb.astype(np.float32), sigma=(22 / factor, 22 / factor, 0), mode="nearest"
        )
        luminance = blurred @ np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)
        saturated = luminance[:, :, None] + 1.45 * (blurred - luminance[:, :, None])
        # Bend the sampled image inwards near the panel edge.
        x, y = np.arange(size.width()), np.arange(size.height())

        def refract(axis):
            offset = 2 * (np.exp(-axis / 2) - np.exp(-(axis[-1] - axis) / 2))
            return np.rint(axis + offset).astype(int).clip(0, axis[-1])

        rgb[:] = np.clip(saturated[refract(y)[:, None], refract(x)], 0, 255)
        return image

    def paintEvent(self, event):
        light = self._is_light()
        tokens = material_tokens(light)
        specular = tokens["specular"]
        painter = QPainter(self)
        try:
            painter.setRenderHints(
                QPainter.RenderHint.Antialiasing | QPainter.RenderHint.SmoothPixmapTransform
            )
            bounds = QRectF(self.rect()).adjusted(0.5, 0.5, -0.5, -0.5)
            shape = QPainterPath()
            shape.addRoundedRect(bounds, self._radius, self._radius)
            if self._solid:
                if self._radius:
                    painter.fillPath(shape, QColor(tokens["glassBase"]))
                    rim = QLinearGradient(bounds.topLeft(), bounds.bottomLeft())
                    rim.setColorAt(
                        0.0,
                        blend_colors(tokens["hairline"], specular, 0.55 if light else 0.16),
                    )
                    rim.setColorAt(0.22, QColor(tokens["hairline"]))
                    rim.setColorAt(0.78, QColor(tokens["hairline"]))
                    rim.setColorAt(
                        1.0,
                        blend_colors(tokens["hairline"], specular, 0.30 if light else 0.08),
                    )
                    painter.setBrush(Qt.BrushStyle.NoBrush)
                    painter.setPen(QPen(rim, 1.0))
                    painter.drawPath(shape)
                else:
                    painter.fillRect(self.rect(), QColor(tokens["glassBase"]))
                    edge = self._border_edge or (
                        "top" if self.objectName() == "workspaceStatusBar" else "bottom"
                    )
                    y = 0 if edge == "top" else self.height() - 1
                    painter.setPen(QColor(tokens["hairline"]))
                    painter.drawLine(0, y, self.width(), y)
                return
            if self._native is not None:
                painter.fillPath(shape, QColor(tokens["glassBase"]))
                return
            painter.setClipPath(shape)
            sampled = not self._reduced and not self._backdrop.isNull()
            if sampled:
                painter.drawImage(bounds, self._backdrop)
            opacity = 1.0 if self._reduced else (0.76 if light else 0.72)
            painter.fillPath(shape, _rgba(tokens["glassBase"], opacity))
            if self._reduced:
                painter.setClipping(False)
                painter.setPen(QPen(_rgba(tokens["glassEdge"], 0.5), 1.0))
                painter.setBrush(Qt.BrushStyle.NoBrush)
                painter.drawPath(shape)
                return
            sheen = QLinearGradient(bounds.topLeft(), bounds.bottomRight())
            sheen.setColorAt(0.0, _rgba(specular, 0.18 if light else 0.035))
            sheen.setColorAt(0.48, _rgba(specular, 0.0))
            sheen.setColorAt(1.0, _rgba(specular, 0.04 if light else 0.015))
            painter.fillPath(shape, sheen)
            rim = QLinearGradient(bounds.topLeft(), bounds.bottomLeft())
            rim.setColorAt(0.0, _rgba(specular, 0.78 if light else 0.32))
            rim.setColorAt(0.18, _rgba(tokens["glassEdge"], 0.55))
            rim.setColorAt(0.78, _rgba(tokens["glassEdge"], 0.35))
            rim.setColorAt(1.0, _rgba(specular, 0.72 if light else 0.2))
            painter.setClipping(False)
            painter.setPen(QPen(rim, 1.0))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawPath(shape)
        finally:
            painter.end()
