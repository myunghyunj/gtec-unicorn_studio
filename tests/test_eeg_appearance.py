"""Appearance changes across the native shell, persistent preferences and plots."""

import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

os.environ["QT_QPA_PLATFORM"] = "offscreen"

import view_eeg
import numpy as np
from PySide6.QtCore import (
    QAbstractAnimation,
    QCoreApplication,
    QEvent,
    QPoint,
    QRect,
    QRectF,
    QSettings,
    QSignalBlocker,
    Qt,
    QTimer,
)
from PySide6.QtGui import QAccessible, QColor, QEnterEvent, QHelpEvent, QImage, QPainter, QPalette
from PySide6.QtTest import QTest
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDialogButtonBox,
    QMainWindow,
    QPushButton,
    QScrollArea,
    QSlider,
    QStyle,
    QStyleOptionComboBox,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from eeg_glass import (
    GlassSurface,
    _CocoaGlass,
    _PanelControls,
    _cocoa_material,
    draw_two_layer_shadow,
    prefers_reduced_motion,
    set_native_appearance,
    set_reduced_motion_override,
    transition_duration_ms,
)
from eeg_materials import MATERIAL_METRICS, material_tokens
from eeg_motion import MotionInspector
import eeg_controls
import eeg_toolbar
from eeg_toolbar import (
    CapsuleSwitch,
    HoverBubbleManager,
    MacComboBox,
    MacDoubleSpinBox,
    MacPushButton,
    MacSpinBox,
    ToolbarButton,
    _ContentTitle,
    _HoverBubble,
    active_hover_bubble,
    install_hover_bubbles,
    native_controls_qss,
    use_content_window_title,
)
from eeg_colormaps import DEFAULT_SPECTROGRAM_MAP, EXACT_MATLAB_MAP, spectrogram_colormap
from eeg_stream import DisplaySink
from eeg_window import ViewerWindow


class AppearanceTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        directory = self.enterContext(tempfile.TemporaryDirectory())
        path = str(Path(directory) / "viewer.ini")
        self.settings = QSettings(path, QSettings.Format.IniFormat)
        created_settings = [self.settings]

        def _make_settings(*_):
            s = QSettings(path, QSettings.Format.IniFormat)
            created_settings.append(s)
            return s

        def _sync_all_settings():
            for s in created_settings:
                s.sync()
            created_settings.clear()
            self.settings = None

        self.addCleanup(_sync_all_settings)
        self.enterContext(patch("eeg_window.QSettings", side_effect=_make_settings))
        self.addCleanup(self.app.styleHints().unsetColorScheme)

    def open_viewer(self):
        window = QMainWindow()
        window.menuBar().setNativeMenuBar(False)
        viewer = ViewerWindow(window, view_eeg.parse_args(["--simulate"]), DisplaySink(60))
        viewer.timer.stop()
        window.show()
        self.app.processEvents()
        self.addCleanup(self.close_window, window)
        return viewer

    def close_window(self, window):
        window.close()
        window.deleteLater()
        QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)

    def assert_icon_action(self, button, label):
        self.assertEqual(button.text(), "")
        self.assertFalse(button.icon().isNull())
        interface = QAccessible.queryAccessibleInterface(button)
        self.assertEqual(interface.text(QAccessible.Text.Name), label)
        self.assertIn(label, button.toolTip())
        self.assertEqual(interface.state().disabled, not button.isEnabled())
        if button.isCheckable():
            self.assertEqual(interface.state().checked, button.isChecked())

    def press_window_shortcut(self, window, key, modifiers=Qt.KeyboardModifier.NoModifier):
        window.activateWindow()
        window.setFocus()
        self.app.processEvents()
        QTest.keyClick(window.windowHandle(), key, modifiers)
        self.app.processEvents()

    def test_fallback_glass_resamples_after_resize_and_reduced_transparency(self):
        window = QWidget()
        self.addCleanup(self.close_window, window)
        window.resize(300, 125)
        source = QWidget(window)
        source.setGeometry(window.rect())
        source.setAutoFillBackground(True)
        surface = GlassSurface(window)
        surface.setGeometry(25, 10, 150, 85)
        surface.set_light(False)
        surface.set_backdrop(source)
        button = QPushButton("Inspect", surface)
        button.setCheckable(True)
        button.setGeometry(20, 25, 70, 32)
        window.show()
        self.app.processEvents()

        def sample(background):
            palette = source.palette()
            palette.setColor(QPalette.ColorRole.Window, QColor(background))
            source.setPalette(palette)
            surface.refresh_backdrop()
            image = window.grab().toImage()
            point = surface.mapTo(window, QPoint(surface.width() - 20, surface.height() // 2))
            return image.pixelColor(point * image.devicePixelRatio())

        for reduced, width in ((False, 150), (True, 200), (False, 240)):
            with self.subTest(reduced=reduced, width=width):
                surface.resize(width, 85)
                surface.set_reduced_transparency(reduced)
                blue, red = sample("#2070c0"), sample("#ee3020")
                if reduced:
                    self.assertEqual(blue, red)
                else:
                    self.assertGreater(blue.blue(), red.blue() + 8)
                    self.assertGreater(red.red(), blue.red() + 8)
        center = button.mapTo(window, button.rect().center())
        QTest.mouseClick(window.windowHandle(), Qt.MouseButton.LeftButton, pos=center)
        self.assertTrue(button.isChecked())

    def test_appkit_backdrop_never_intercepts_its_childs_mouse_target(self):
        material = _cocoa_material()
        if material is None:
            self.skipTest("Requires the macOS Liquid Glass runtime")
        appkit, _, _, backdrop_class = material
        backdrop = backdrop_class.alloc().initWithFrame_(((0., 0.), (60., 40.)))
        child = appkit.NSView.alloc().initWithFrame_(((5., 5.), (50., 30.)))
        backdrop.addSubview_(child)
        self.assertIsNone(backdrop.hitTest_((2., 2.)))
        self.assertIsNone(backdrop.hitTest_((20., 10.)))

    def test_native_glass_can_only_mount_inside_its_inspector(self):
        appkit = Mock(NSWindowBelow=-1)
        owner = Mock(spec_set=["contentView"])
        host = Mock(spec_set=["window", "isDescendantOf_", "bounds", "addSubview_positioned_relativeTo_"])
        controls = Mock(spec_set=["superview"])
        content = owner.contentView.return_value
        host.window.return_value = owner
        controls.superview.return_value = host
        host.isDescendantOf_.return_value = True
        surface = Mock()
        surface.isWindow.return_value = False
        surface._material_host.parentWidget.return_value = surface
        surface._controls.parentWidget.return_value = surface._material_host
        surface._material_host.winId.return_value, surface._controls.winId.return_value = 11, 22
        objc = Mock()
        objc.objc_object.side_effect = lambda c_void_p: {11: host, 22: controls}[c_void_p]
        self.enterContext(patch("eeg_glass._cocoa_material", return_value=(appkit, objc, None, None)))
        bridge = _CocoaGlass.__new__(_CocoaGlass)
        bridge.light = True
        bridge.backdrop = Mock()
        self.assertTrue(bridge.sync(surface, True))
        host.addSubview_positioned_relativeTo_.assert_called_once_with(bridge.backdrop, -1, controls)
        bridge.backdrop.setFrame_.assert_called_once_with(host.bounds())
        host.addSubview_positioned_relativeTo_.reset_mock()

        owner.contentView.return_value = host
        self.assertFalse(bridge.sync(surface, True))
        owner.contentView.return_value = content
        controls.superview.return_value = content
        self.assertFalse(bridge.sync(surface, True))
        controls.superview.return_value = host
        host.isDescendantOf_.return_value = False
        self.assertFalse(bridge.sync(surface, True))
        host.addSubview_positioned_relativeTo_.assert_not_called()

    def test_cocoa_title_bars_follow_light_dark_and_system_modes(self):
        appkit = Mock(NSAppearanceNameAqua="Aqua", NSAppearanceNameDarkAqua="DarkAqua",
                      NSWindowStyleMaskTitled=1)
        appkit.NSAppearance.appearanceNamed_.side_effect = lambda name: name
        app = appkit.NSApp.return_value
        viewer, detail, untitled = Mock(), Mock(), Mock()
        viewer.styleMask.return_value, detail.styleMask.return_value, untitled.styleMask.return_value = 3, 1, 0
        app.windows.return_value = (viewer, detail, untitled)
        with patch("eeg_glass.QGuiApplication") as platform, patch.dict("sys.modules", AppKit=appkit):
            platform.platformName.return_value = "cocoa"
            for mode, expected in (("light", "Aqua"), ("dark", "DarkAqua"), ("system", None)):
                set_native_appearance(mode)
                for target in (app, viewer, detail):
                    target.setAppearance_.assert_called_with(expected)
                untitled.setAppearance_.assert_not_called()

    def test_cocoa_keeps_titles_bars_and_plots_on_opaque_windows(self):
        platform = self.enterContext(patch("eeg_glass.QGuiApplication"))
        platform.platformName.return_value = "cocoa"
        self.enterContext(patch("eeg_glass._cocoa_material", return_value=True))
        self.enterContext(patch("eeg_glass._reduce_transparency", return_value=False))
        bridge = self.enterContext(patch("eeg_glass._CocoaGlass", side_effect=lambda *args: Mock()))
        viewer = self.open_viewer()
        viewer.show_raw(True)
        viewer.toggle_detail(6)
        detail = viewer.details[6]
        detail.resize(1280, 900)
        detail.analysis_button.click()
        self.app.processEvents()

        for window in (viewer.window_handle, detail):
            self.assertFalse(window.testAttribute(Qt.WidgetAttribute.WA_TranslucentBackground))
            for flag in (Qt.WindowType.FramelessWindowHint, Qt.WindowType.ExpandedClientAreaHint,
                         Qt.WindowType.NoTitleBarBackgroundHint):
                self.assertFalse(window.windowFlags() & flag)
            self.assertTrue(window.windowTitle())

        for surface in (viewer.toolbar_surface, viewer.footer_surface):
            self.assertEqual(surface.geometry().left(), 0)
            self.assertEqual(surface.geometry().right(), viewer.rect().right())
        self.assertEqual(viewer.toolbar_surface.geometry().top(), 0)
        self.assertEqual(viewer.footer_surface.geometry().bottom(), viewer.rect().bottom())

        bars = (viewer.toolbar_surface, viewer.footer_surface, detail.header, detail.analysis_rail, detail.band_surface)
        surfaces = (*bars, viewer.inspector_surface)
        plots = (viewer.canvas, detail.trace_plot.viewport(), detail.tf_plot.viewport())
        for surface in surfaces:
            self.assertTrue(surface.isVisible())
            surface.refresh_backdrop()
            self.assertIsNone(surface._native)
            self.assertFalse(any(timer.isActive() for timer in surface.findChildren(
                QTimer, options=Qt.FindChildOption.FindDirectChildrenOnly)))
        for widget in (*bars, *plots):
            image = widget.grab().toImage()
            point = QPoint(widget.width() // 2, min(5, widget.height() // 2))
            self.assertEqual(image.pixelColor(point * image.devicePixelRatio()).alpha(), 255)

        bridge.assert_not_called()
        native_attribute = Qt.WidgetAttribute.WA_NativeWindow
        self.assertFalse(viewer.canvas.testAttribute(native_attribute))
        self.assertFalse(detail.analysis_rail.testAttribute(native_attribute))
        self.assertFalse(viewer.inspector.testAttribute(native_attribute))

    def test_opt_in_glass_host_detaches_on_hide_and_falls_back_on_failure(self):
        platform = self.enterContext(patch("eeg_glass.QGuiApplication"))
        platform.platformName.return_value = "cocoa"
        self.enterContext(patch("eeg_glass._cocoa_material", return_value=True))
        self.enterContext(patch("eeg_glass._reduce_transparency", return_value=False))
        bridge = self.enterContext(patch("eeg_glass._CocoaGlass", side_effect=lambda *args: Mock()))
        window = QWidget()
        self.addCleanup(self.close_window, window)
        inspector = GlassSurface(window)
        controls = inspector.control_host()
        window.show()
        inspector.refresh_backdrop()
        native = inspector._native
        self.assertIsNotNone(native)
        self.assertTrue(controls.testAttribute(Qt.WidgetAttribute.WA_NativeWindow))
        inspector.hide()
        native.detach.assert_called_once()
        inspector.show()
        inspector.refresh_backdrop()
        self.assertIsNotNone(inspector._native)
        inspector.set_reduced_transparency(True)
        self.assertIsNone(inspector._native)
        bridge.side_effect = RuntimeError("native effect unavailable")
        inspector.set_reduced_transparency(False)
        self.assertIsNone(inspector._native)
        self.assertFalse(window.testAttribute(Qt.WidgetAttribute.WA_TranslucentBackground))

    def test_raw_device_panel_paints_opaque_behind_readings_and_gain(self):
        viewer = self.open_viewer()
        window = viewer.window_handle
        window.resize(1100, 950)
        viewer.show_raw(True)
        self.app.processEvents()
        surface = viewer.inspector_surface
        background = surface.parentWidget()
        background.setAutoFillBackground(True)
        for mode in ("light", "dark"):
            viewer.set_appearance_mode(mode)
            base = QColor(material_tokens(mode == "light")["glassBase"])
            for color in ("#00ff00", "#ff00ff"):
                with self.subTest(mode=mode, background=color):
                    palette = background.palette()
                    palette.setColor(QPalette.ColorRole.Window, QColor(color))
                    background.setPalette(palette)
                    self.app.processEvents()
                    image = window.grab().toImage()
                    exposed = background.mapTo(window, background.rect().bottomLeft())
                    self.assertEqual(image.pixelColor(exposed * image.devicePixelRatio()), QColor(color))
                    for widget in (viewer.battery_icon, viewer.health, viewer.scale):
                        point = widget.mapTo(window, QPoint(-4, widget.height() // 2))
                        self.assertEqual(image.pixelColor(point * image.devicePixelRatio()), base)

    def test_solid_bars_hide_contrasting_backdrops_in_each_theme(self):
        window = QWidget()
        self.addCleanup(self.close_window, window)
        window.setAutoFillBackground(True)
        window.resize(200, 80)
        surface = GlassSurface(window, radius=0, solid=True)
        surface.setGeometry(20, 10, 155, 55)
        window.show()

        def sample(background):
            palette = window.palette()
            palette.setColor(QPalette.ColorRole.Window, QColor(background))
            window.setPalette(palette)
            self.app.processEvents()
            image = window.grab().toImage()
            bounds = surface.rect()
            return [image.pixelColor(surface.mapTo(window, p) * image.devicePixelRatio())
                    for p in (bounds.topLeft(), bounds.center(), bounds.bottomRight())]

        for light in (False, True):
            surface.set_light(light)
            first = sample("#00ff00")
            self.assertEqual(first, sample("#ff00ff"))
            self.assertTrue(all(pixel.alpha() == 255 for pixel in first))
            self.assertEqual(first[1].lightness() >= 128, light)

    def test_rendered_glass_icon_contrast_and_keyboard_only_focus_ring(self):
        viewer = self.open_viewer()
        window, gear = viewer.window_handle, viewer.settings_button

        def gear_pixels():
            area = QRect(gear.mapTo(window, QPoint()), gear.size())
            image = window.grab(area).toImage().convertToFormat(QImage.Format.Format_RGBA8888)
            pixels = np.frombuffer(image.bits(), np.uint8).reshape(image.height(), image.bytesPerLine())
            return pixels[:, :4 * image.width()].reshape(image.height(), image.width(), 4)[:, :, :3].copy()

        def accent_pixels(pixels):
            red, green, blue = pixels.transpose(2, 0, 1)
            return np.count_nonzero((red < 50) & (green > 80) & (green < 190) & (blue > 220))

        for mode in ("light", "dark"):
            with self.subTest(mode=mode):
                viewer.set_appearance_mode(mode)
                window.activateWindow()
                gear.clearFocus()
                gear.setFocus(Qt.FocusReason.ActiveWindowFocusReason)
                self.app.processEvents()
                screenshot = window.grab().toImage()
                for surface in (viewer.toolbar_surface, viewer.inspector_surface):
                    point = surface.mapTo(window, QPoint(7, 6)) * screenshot.devicePixelRatio()
                    lightness = screenshot.pixelColor(point).lightness()
                    if mode == "dark":
                        self.assertLess(lightness, 100)
                    else:
                        self.assertGreater(lightness, 180)
                pixels = gear_pixels()
                self.assertEqual(accent_pixels(pixels), 0)
                self.assertGreater(pixels.max() - pixels.min(), 130)
                QTest.keyClick(window.windowHandle(), Qt.Key.Key_Tab)
                QTest.keyClick(window.windowHandle(), Qt.Key.Key_Backtab, Qt.KeyboardModifier.ShiftModifier)
                self.app.processEvents()
                self.assertTrue(gear.hasFocus())
                self.assertGreater(accent_pixels(gear_pixels()), 8)

    def test_settings_and_inspector_icons_match_shortcuts_in_both_themes(self):
        viewer = self.open_viewer()
        window = viewer.window_handle
        # Qt maps ControlModifier to the Command key on macOS.
        command = Qt.KeyboardModifier.ControlModifier
        for mode in ("light", "dark"):
            with self.subTest(mode=mode):
                viewer.set_appearance_mode(mode)
                self.assert_icon_action(viewer.settings_button, "Viewer settings")
                self.assert_icon_action(viewer.inspector_button, "Hide inspector")
                self.press_window_shortcut(window, Qt.Key.Key_I, command)
                self.assertFalse(viewer.inspector.isVisible())
                self.assert_icon_action(viewer.inspector_button, "Show inspector")
                QTest.mouseClick(viewer.inspector_button, Qt.MouseButton.LeftButton)
                self.assertTrue(viewer.inspector.isVisible())
                self.assert_icon_action(viewer.inspector_button, "Hide inspector")

                self.press_window_shortcut(window, Qt.Key.Key_Comma, command)
                self.assertTrue(viewer.settings_dialog.isVisible())
                viewer.settings_dialog.reject()
                QTest.mouseClick(viewer.settings_button, Qt.MouseButton.LeftButton)
                self.assertTrue(viewer.settings_dialog.isVisible())
                viewer.settings_dialog.reject()

                viewer.toggle_detail(0)
                detail = viewer.details[0]
                self.assert_icon_action(detail.analysis_button, "Show analysis settings")
                detail.analysis_button.setFocus()
                QTest.keyClick(detail.analysis_button, Qt.Key.Key_Return)
                self.assertTrue(detail.analysis_rail.isVisible())
                self.assert_icon_action(detail.analysis_button, "Hide analysis settings")
                QTest.mouseClick(detail.analysis_button, Qt.MouseButton.LeftButton)
                self.assertFalse(detail.analysis_rail.isVisible())
                detail.close()

    def test_raw_updates_between_spectra_and_idle_frames_still_become_stale(self):
        clock = self.enterContext(patch("eeg_window.monotonic", return_value=100.0))
        self.enterContext(patch("eeg_stream.monotonic", new=clock))
        viewer = self.open_viewer()
        viewer.show_raw(True)

        def append_frame(first, count):
            indices = np.arange(first, first + count)
            telemetry = np.zeros((count, 9))
            telemetry[:, 7] = indices
            telemetry[:, 8] = 1
            viewer.buffer.step({"eeg": np.broadcast_to(indices[:, None], (count, 8)), "telemetry": telemetry})

        append_frame(0, 500)
        viewer.toggle_detail(6)
        detail = viewer.details[6]
        trace = self.enterContext(patch.object(detail.trace_curve, "setData", wraps=detail.trace_curve.setData))
        spectrum = self.enterContext(patch.object(detail, "_plot_spectrum", wraps=detail._plot_spectrum))
        clock.return_value += .040
        append_frame(500, 10)
        viewer.refresh()
        self.assertEqual(detail.trace_curve.getData()[1][-1], 509)
        self.assertEqual(viewer.canvas._samples[-1, 6], 509)
        self.assertEqual(trace.call_count, 1)
        spectrum.assert_not_called()

        clock.return_value += .2
        viewer.refresh()
        self.assertEqual(trace.call_count, 1)
        self.assertEqual(spectrum.call_count, 1)

        clock.return_value += .2
        viewer.refresh()
        self.assertEqual(trace.call_count, 1)
        self.assertEqual(spectrum.call_count, 1)

        append_frame(510, 10)
        viewer.refresh()
        self.assertEqual(detail.trace_curve.getData()[1][-1], 519)
        self.assertEqual(spectrum.call_count, 2)

        clock.return_value += 2.1
        viewer.refresh()
        self.assertEqual(viewer.stream.text(), "Offline")
        self.assertTrue(detail._disconnected)

    def test_pause_icon_requires_samples_and_resumes_the_latest_trace(self):
        viewer = self.open_viewer()
        window = viewer.window_handle
        viewer.set_appearance_mode("light")
        viewer.show_raw(True)
        self.assertFalse(viewer.freeze.isEnabled())
        self.assertFalse(viewer.freeze_action.isEnabled())
        self.assert_icon_action(viewer.freeze, "Pause display")
        self.press_window_shortcut(window, Qt.Key.Key_Space)
        self.assertFalse(viewer.freeze.isChecked())

        def append_frame(first, value):
            telemetry = np.zeros((8, 9))
            telemetry[:, 0] = value
            telemetry[:, 7] = first + np.arange(8)
            telemetry[:, 8] = 1
            viewer.buffer.step({"eeg": np.full((8, 8), value), "telemetry": telemetry})
            viewer.refresh()

        append_frame(0, 1.)
        self.assertTrue(viewer.freeze_action.isEnabled())
        self.press_window_shortcut(window, Qt.Key.Key_Space)
        self.assertTrue(viewer.freeze.isChecked())
        self.assert_icon_action(viewer.freeze, "Resume display")
        viewer.set_appearance_mode("dark")
        self.assert_icon_action(viewer.freeze, "Resume display")
        append_frame(8, 2.)
        self.assertEqual(viewer.motion.accel[0], 2.)
        np.testing.assert_array_equal(viewer.canvas._samples, np.ones((8, 8)))
        QTest.mouseClick(viewer.freeze, Qt.MouseButton.LeftButton)
        self.assertFalse(viewer.freeze.isChecked())
        self.assert_icon_action(viewer.freeze, "Pause display")
        np.testing.assert_array_equal(viewer.canvas._samples[-8:], np.full((8, 8), 2.))

    def test_toolbar_cycles_and_restores_saved_mode(self):
        viewer = self.open_viewer()
        self.assertEqual(viewer.appearance_mode, "system")
        viewer.appearance_button.click()
        self.assertTrue(viewer.light)
        viewer.appearance_button.click()
        self.assertFalse(viewer.light)
        self.assertEqual(self.settings.value("appearance/mode"), "dark")
        # A contrary OS change must preserve the explicit override.
        self.app.styleHints().colorSchemeChanged.emit(Qt.ColorScheme.Light)
        self.assertFalse(viewer.light)
        restored = self.open_viewer()
        self.assertEqual(restored.appearance_mode, "dark")
        self.assertFalse(restored.light)
        restored.appearance_button.click()
        self.assertEqual(restored.appearance_mode, "system")
        self.assertEqual(self.settings.value("appearance/mode"), "system")

    def test_system_recolors_settings_inspector_menu_and_raw_canvas(self):
        viewer = self.open_viewer()
        viewer.toggle_detail(6)
        detail = viewer.details[6]
        viewer.open_settings()
        dialog = viewer.settings_dialog
        for scheme in (Qt.ColorScheme.Light, Qt.ColorScheme.Dark):
            self.app.styleHints().colorSchemeChanged.emit(scheme)
            light = scheme == Qt.ColorScheme.Light
            colors = material_tokens(light)
            self.assertEqual(viewer.montage.light, light)
            self.assertEqual(viewer.canvas._canvas_color.name(), colors["canvas"])
            for widget in (viewer.window_handle, dialog, detail):
                self.assertEqual(widget.palette().window().color().name(), colors["canvas"])
            for graph in (detail.trace_plot, detail.psd_plot, detail.tf_plot):
                self.assertEqual(graph.backgroundBrush().color().name(), colors["canvas"])
            menu = viewer.window_handle.menuBar()
            rendered = menu.grab().toImage()
            color = rendered.pixelColor(rendered.width() - 5, rendered.height() // 2)
            self.assertEqual(color.name(), colors["panel"])
        dialog.appearance.setCurrentIndex(dialog.appearance.findData("light"))
        dialog.reject()
        self.assertEqual(viewer.appearance_mode, "system")
        viewer.open_settings()
        dialog = viewer.settings_dialog
        dialog.appearance.setCurrentIndex(dialog.appearance.findData("light"))
        dialog.accept()
        self.assertEqual(viewer.appearance_mode, "light")
        self.assertTrue(viewer.light)
        self.assertEqual(detail.palette().window().color().name(), material_tokens(True)["canvas"])

    def test_electrode_color_maps_share_lookup_table_and_restore_on_relaunch(self):
        self.settings.setValue("spectrogram/colormap", "obsolete")
        viewer = self.open_viewer()
        viewer.toggle_detail(0)
        viewer.toggle_detail(6)
        picker = viewer.details[6].colormap
        self.assertEqual(picker.currentData(), DEFAULT_SPECTROGRAM_MAP)
        picker.setCurrentIndex(picker.findData("Intan"))
        viewer.details[0].db_range.setCurrentIndex(2)
        limits = tuple(viewer.details[0].db_range.currentData())
        viewer.toggle_detail(1)

        def check(detail):
            self.assertEqual(detail.colormap.currentData(), "Intan")
            actual = detail.image.getColorMap()
            self.assertIs(detail.db_scale.colorMap(), actual)
            self.assertEqual(actual.mapToQColor(.5), spectrogram_colormap("Intan").mapToQColor(.5))
            self.assertEqual(tuple(detail.db_scale.levels()), limits)
            self.assertEqual(tuple(detail.image.getLevels()), limits)

        for detail in viewer.details.values():
            check(detail)
        self.assertEqual(self.settings.value("spectrogram/colormap"), "Intan")
        restored = self.open_viewer()
        restored.toggle_detail(3)
        check(restored.details[3])

    def test_imported_palette_replacement_refreshes_open_and_future_inspectors(self):
        self.settings.setValue("spectrogram/matlabRgb", ["invalid", "#ffffff"])
        self.settings.setValue("spectrogram/colormap", EXACT_MATLAB_MAP)
        viewer = self.open_viewer()
        viewer.toggle_detail(0)
        self.assertEqual(viewer.details[0].colormap.currentData(), DEFAULT_SPECTROGRAM_MAP)
        self.assertEqual(viewer.details[0].colormap.findData(EXACT_MATLAB_MAP), -1)
        viewer.set_matlab_colors(["#000000", "#abcdef"])
        viewer.toggle_detail(2)
        colors = ["#133447", "#fcfaf6"]
        viewer.set_matlab_colors(colors)
        restored = self.open_viewer()
        restored.toggle_detail(3)
        for detail in (*viewer.details.values(), restored.details[3]):
            self.assertEqual(detail.colormap.currentData(), EXACT_MATLAB_MAP)
            actual = detail.image.getColorMap()
            self.assertIs(detail.db_scale.colorMap(), actual)
            self.assertEqual(actual.mapToQColor(0.).name(), colors[0])
            self.assertEqual(actual.mapToQColor(1.).name(), colors[-1])

    def test_capsule_switch_is_qcheckbox_and_honors_reduced_motion(self):
        self.addCleanup(set_reduced_motion_override, None)
        viewer = self.open_viewer()
        self.assertIsInstance(viewer.auto_gain, QCheckBox)
        self.assertIsInstance(viewer.auto_gain, CapsuleSwitch)

        host = QWidget()
        self.addCleanup(self.close_window, host)
        switch = CapsuleSwitch("Auto-fit", host)
        host.resize(200, 60)
        host.show()
        self.app.processEvents()

        set_reduced_motion_override(False)
        self.assertFalse(prefers_reduced_motion())
        self.assertEqual(transition_duration_ms(), MATERIAL_METRICS["transitionMs"])
        switch.setChecked(True)
        self.assertEqual(switch._anim.duration(), MATERIAL_METRICS["transitionMs"])
        switch._anim.stop()

        set_reduced_motion_override(True)
        self.assertTrue(prefers_reduced_motion())
        self.assertEqual(transition_duration_ms(), 0)
        switch.setChecked(False)
        self.assertEqual(switch._anim.duration(), 0)
        self.assertEqual(switch.knob_progress, 0.0)
        switch.setChecked(True)
        self.assertEqual(switch.knob_progress, 1.0)

    def test_two_layer_shadow_renders_outer_falloff_in_light_and_dark(self):
        card = QRectF(30.0, 20.0, 120.0, 60.0)
        radius = float(MATERIAL_METRICS["panelRadius"])
        alphas = {}
        for light in (True, False):
            image = QImage(200, 130, QImage.Format.Format_RGBA8888)
            image.fill(Qt.GlobalColor.transparent)
            painter = QPainter(image)
            draw_two_layer_shadow(painter, card, radius, light)
            painter.end()
            self.assertEqual(image.pixelColor(90, 50).alpha(), 0)
            self.assertEqual(image.pixelColor(90, 124).alpha(), 0)
            near_alpha = image.pixelColor(90, 82).alpha()
            far_alpha = image.pixelColor(90, 90).alpha()
            self.assertGreater(near_alpha, far_alpha)
            self.assertGreater(near_alpha, 0)
            alphas[light] = near_alpha
        self.assertGreater(alphas[False], alphas[True])

    def test_native_controls_qss_scopes_subcontrol_zeroing_to_mac_subclasses(self):
        for symbol in ("CapsuleSwitch", "MacComboBox", "MacDoubleSpinBox", "MacSpinBox", "native_controls_qss"):
            self.assertIs(getattr(eeg_toolbar, symbol), getattr(eeg_controls, symbol))
        self.assertTrue(issubclass(ToolbarButton, eeg_controls._KeyboardFocusMixin))
        self.assertTrue(issubclass(CapsuleSwitch, eeg_controls._KeyboardFocusMixin))

        host = QWidget()
        self.addCleanup(self.close_window, host)
        host.setStyleSheet(native_controls_qss(material_tokens(False)))
        mac_combo = MacComboBox(host)
        mac_combo.addItems(["Oz", "PO7 + Oz + PO8"])
        stock_combo = QComboBox(host)
        stock_combo.addItems(["Oz", "PO7 + Oz + PO8"])
        mac_dspin = MacDoubleSpinBox(host)
        mac_spin = MacSpinBox(host)
        for idx, widget in enumerate((mac_combo, stock_combo, mac_dspin, mac_spin)):
            widget.move(10, 10 + idx * 34)
        host.resize(240, 180)
        host.show()
        self.app.processEvents()

        mac_opt = QStyleOptionComboBox()
        mac_combo.initStyleOption(mac_opt)
        mac_arrow = mac_combo.style().subControlRect(
            QStyle.ComplexControl.CC_ComboBox, mac_opt, QStyle.SubControl.SC_ComboBoxArrow, mac_combo
        )
        self.assertEqual(mac_arrow.width(), 0)

        stock_opt = QStyleOptionComboBox()
        stock_combo.initStyleOption(stock_opt)
        stock_arrow = stock_combo.style().subControlRect(
            QStyle.ComplexControl.CC_ComboBox,
            stock_opt,
            QStyle.SubControl.SC_ComboBoxArrow,
            stock_combo,
        )
        self.assertGreater(stock_arrow.width(), 10)
        self.assertGreater(stock_arrow.height(), 10)
        slider = QSlider(Qt.Orientation.Horizontal, host)
        slider.setGeometry(10, 146, 120, 22)
        slider.show()
        self.app.processEvents()
        unfocused = slider.grab().toImage()
        accent = QColor(material_tokens(False)["accent"]).name()
        top_edge_hex = {
            unfocused.pixelColor(x, 0).name() for x in range(2, unfocused.width() - 2)
        }
        self.assertNotIn(accent, top_edge_hex)
        self.assertFalse(host.grab().isNull())

    def test_capsule_switch_syncs_under_signal_blocker_clicks_and_hide(self):
        self.addCleanup(set_reduced_motion_override, None)
        set_reduced_motion_override(False)
        host = QWidget()
        self.addCleanup(self.close_window, host)
        switch = CapsuleSwitch("Auto-fit", host)
        switch.setGeometry(10, 10, 140, 32)
        host.resize(200, 60)
        host.show()
        self.app.processEvents()

        # Under QSignalBlocker, checkStateSet snaps knob_progress immediately with no running animation.
        with QSignalBlocker(switch):
            switch.setChecked(True)
        self.assertTrue(switch.isChecked())
        self.assertEqual(switch.knob_progress, 1.0)
        self.assertEqual(switch._anim.state(), QAbstractAnimation.State.Stopped)

        with QSignalBlocker(switch):
            switch.setChecked(False)
        self.assertFalse(switch.isChecked())
        self.assertEqual(switch.knob_progress, 0.0)
        self.assertEqual(switch._anim.state(), QAbstractAnimation.State.Stopped)

        with QSignalBlocker(switch):
            switch.setCheckState(Qt.CheckState.Checked)
        self.assertEqual(switch.knob_progress, 1.0)

        # Mouse click & Spacebar still animate via nextCheckState even without toggled signal connection.
        with QSignalBlocker(switch):
            switch.setChecked(False)
        QTest.mouseClick(switch, Qt.MouseButton.LeftButton)
        self.app.processEvents()
        self.assertTrue(switch.isChecked())
        self.assertEqual(switch._anim.state(), QAbstractAnimation.State.Running)

        # Hiding mid-transition immediately stops the animation and snaps knob_progress.
        host.hide()
        self.app.processEvents()
        self.assertEqual(switch._anim.state(), QAbstractAnimation.State.Stopped)
        self.assertEqual(switch.knob_progress, 1.0)

        host.show()
        self.app.processEvents()
        switch.setFocus(Qt.FocusReason.TabFocusReason)
        QTest.keyClick(switch, Qt.Key.Key_Space)
        self.app.processEvents()
        self.assertFalse(switch.isChecked())
        self.assertEqual(switch._anim.state(), QAbstractAnimation.State.Running)
        switch.hide()
        self.assertEqual(switch._anim.state(), QAbstractAnimation.State.Stopped)
        self.assertEqual(switch.knob_progress, 0.0)

        # Production ViewerWindow.adjust_gain uses QSignalBlocker on auto_gain.
        viewer = self.open_viewer()
        viewer.show_raw(True)
        self.assertTrue(viewer.auto_gain.isChecked())
        self.assertEqual(viewer.auto_gain.knob_progress, 1.0)
        viewer.adjust_gain(100.0)
        self.assertFalse(viewer.auto_gain.isChecked())
        self.assertEqual(viewer.auto_gain.knob_progress, 0.0)

    def test_mac_push_button_keyboard_only_focus_ring_without_text_shift(self):
        self.assertIs(eeg_toolbar.MacPushButton, eeg_controls.MacPushButton)
        self.assertTrue(issubclass(MacPushButton, eeg_controls._KeyboardFocusMixin))
        self.assertTrue(issubclass(MacPushButton, QPushButton))

        tokens = material_tokens(False)
        accent = QColor(tokens["accent"]).name()
        host = QWidget()
        self.addCleanup(self.close_window, host)
        host.resize(320, 220)
        host.setStyleSheet(native_controls_qss(tokens))

        stock = QPushButton("Stock", host)
        stock.setGeometry(10, 10, 120, 30)
        plain = MacPushButton("Plain", host)
        plain.setGeometry(10, 50, 120, 30)
        seg = MacPushButton("Segment", host)
        seg.setProperty("segment", True)
        seg.setCheckable(True)
        seg.setChecked(True)
        seg.setGeometry(10, 90, 120, 24)
        primary = MacPushButton("Primary", host)
        primary.setProperty("accent", "primary")
        primary.setGeometry(10, 125, 120, 30)

        host.show()
        host.activateWindow()
        self.app.processEvents()

        def top_ring(widget):
            img = widget.grab().toImage()
            x = widget.width() // 2
            return (img.pixelColor(x, 0).name() == accent, img.pixelColor(x, 1).name() == accent)

        def interior(widget):
            img = widget.grab().toImage().convertToFormat(QImage.Format.Format_RGBA8888)
            arr = np.frombuffer(img.bits(), np.uint8).reshape(img.height(), img.bytesPerLine())
            return arr[:, :4 * img.width()].reshape(img.height(), img.width(), 4)[4:-4, 6:-6, :3].copy()

        stock.setFocus(Qt.FocusReason.MouseFocusReason)
        self.app.processEvents()
        self.assertEqual(top_ring(stock), (True, True))

        for btn in (plain, seg, primary):
            btn.clearFocus()
            self.app.processEvents()
            before_text = interior(btn)
            btn.setFocus(Qt.FocusReason.MouseFocusReason)
            self.app.processEvents()
            self.assertFalse(btn.property("keyboardFocus"))
            self.assertEqual(top_ring(btn), (False, False))

            btn.clearFocus()
            self.app.processEvents()
            btn.setFocus(Qt.FocusReason.TabFocusReason)
            self.app.processEvents()
            self.assertTrue(btn.property("keyboardFocus"))
            self.assertEqual(top_ring(btn), (True, True))
            np.testing.assert_array_equal(before_text, interior(btn))

            QTest.mousePress(btn, Qt.MouseButton.LeftButton)
            QTest.mouseRelease(btn, Qt.MouseButton.LeftButton)
            self.app.processEvents()
            self.assertFalse(btn.property("keyboardFocus"))
            self.assertEqual(top_ring(btn), (False, False))

    def test_toolbar_button_check_state_blocker_paint_safety_and_idempotent_title(self):
        host = QWidget()
        self.addCleanup(self.close_window, host)
        host.resize(200, 80)

        symbol_only = ToolbarButton("eye", "Toggle view", checked_symbol="eye.slash", parent=host)
        self.assertTrue(symbol_only.isCheckable())

        button = ToolbarButton(
            "pause.fill",
            "Pause display",
            checked_symbol="play.fill",
            checked_label="Resume display",
            shortcut_hint="Space",
            parent=host,
        )
        button.setGeometry(10, 10, button.width(), button.height())
        host.show()
        self.app.processEvents()

        # Sync under QSignalBlocker without needing toggled signal.
        with QSignalBlocker(button):
            button.setChecked(True)
        self.assertEqual(button.symbol, "play.fill")
        self.assertEqual(button.accessibleName(), "Resume display")
        self.assertEqual(button.toolTip(), "Resume display (Space)")

        with QSignalBlocker(button):
            button.setChecked(False)
        self.assertEqual(button.symbol, "pause.fill")
        self.assertEqual(button.accessibleName(), "Pause display")

        # Mouse click also keeps icon & accessible metadata synced.
        QTest.mouseClick(button, Qt.MouseButton.LeftButton)
        self.app.processEvents()
        self.assertTrue(button.isChecked())
        self.assertEqual(button.symbol, "play.fill")
        self.assertEqual(button.accessibleName(), "Resume display")

        # paintEvent does not mutate widget icon state via setIcon() mid-paint.
        button.set_light(None)
        button._painted_light = True
        palette = host.palette()
        palette.setColor(QPalette.ColorRole.Window, QColor("#191919"))
        host.setPalette(palette)
        button._painted_light = True
        with patch.object(button, "setIcon", wraps=button.setIcon) as set_icon:
            _ = button.grab()
            set_icon.assert_not_called()
        self.app.processEvents()
        self.assertFalse(button._painted_light)

        # use_content_window_title is idempotent and _ContentTitle.apply guards None parent.
        self.assertFalse(_ContentTitle(None).apply())
        handle = int(host.winId())
        view = Mock()
        native = view.window.return_value
        native.titleVisibility.return_value = 0
        appkit = Mock(NSWindowTitleHidden=1)
        objc = Mock()
        objc.objc_object.side_effect = lambda c_void_p: view if c_void_p == handle else None
        with patch("eeg_toolbar.QApplication") as platform, patch.dict(
            sys.modules, AppKit=appkit, objc=objc
        ):
            platform.platformName.return_value = "cocoa"
            use_content_window_title(host)
            use_content_window_title(host)
            policies = host.findChildren(
                _ContentTitle, options=Qt.FindChildOption.FindDirectChildrenOnly
            )
            self.assertEqual(len(policies), 1)
            native.setTitleVisibility_.assert_called_with(appkit.NSWindowTitleHidden)

    def test_glass_surface_drop_native_retry_panel_controls_and_border_edge(self):
        window = QWidget()
        self.addCleanup(self.close_window, window)
        window.resize(240, 120)
        surface = GlassSurface(window)
        surface.setGeometry(10, 10, 160, 60)

        # _drop_native always detaches and clears _native even if destroyed.disconnect raises.
        fake_native = Mock()
        surface._native = fake_native
        surface._drop_native()  # never connected -> disconnect raises RuntimeError/TypeError
        fake_native.detach.assert_called_once()
        self.assertIsNone(surface._native)

        # _CocoaGlass.sync distinguishes retryable pre-attach states (None) from permanent errors (False).
        appkit = Mock(NSWindowBelow=-1)
        host_ns = Mock(spec_set=["window", "isDescendantOf_", "bounds", "addSubview_positioned_relativeTo_"])
        controls_ns = Mock(spec_set=["superview"])
        host_ns.window.return_value = None
        objc = Mock()
        objc.objc_object.side_effect = lambda c_void_p: {11: host_ns, 22: controls_ns}[c_void_p]
        fake_surface = Mock()
        fake_surface.isWindow.return_value = False
        fake_surface._material_host.parentWidget.return_value = fake_surface
        fake_surface._controls.parentWidget.return_value = fake_surface._material_host
        fake_surface._material_host.winId.return_value = 0
        fake_surface._controls.winId.return_value = 22
        bridge = _CocoaGlass.__new__(_CocoaGlass)
        bridge.light = True
        bridge.backdrop = Mock()
        with patch("eeg_glass._cocoa_material", return_value=(appkit, objc, None, None)):
            self.assertIsNone(bridge.sync(fake_surface, True))
            fake_surface._material_host.winId.return_value = 11
            self.assertIsNone(bridge.sync(fake_surface, True))

        # GlassSurface._sync_native schedules retry instead of latching _native_failed on None.
        retry_results = iter([None, True])
        native_instances = []

        def make_bridge(_radius):
            inst = Mock()
            inst.sync.side_effect = lambda *_args: next(retry_results)
            native_instances.append(inst)
            return inst

        with (
            patch("eeg_glass.QGuiApplication") as platform,
            patch("eeg_glass._cocoa_material", return_value=True),
            patch("eeg_glass._reduce_transparency", return_value=False),
            patch("eeg_glass._CocoaGlass", side_effect=make_bridge),
        ):
            platform.platformName.return_value = "cocoa"
            surface.control_host()
            window.show()
            surface.refresh_backdrop()
            # First attempt returned None (retryable): must NOT latch _native_failed.
            self.assertFalse(surface._native_failed)
            self.assertIsNone(surface._native)
            self.assertEqual(len(native_instances), 1)
            native_instances[0].detach.assert_called_once()
            # Process the scheduled singleShot retry -> second attempt succeeds.
            self.app.processEvents()
            self.assertFalse(surface._native_failed)
            self.assertIsNotNone(surface._native)
            self.assertEqual(len(native_instances), 2)

        # Detached _PanelControls paints safely without raising AttributeError.
        orphan_controls = _PanelControls()
        self.addCleanup(orphan_controls.deleteLater)
        orphan_controls.resize(40, 20)
        self.assertFalse(orphan_controls.grab().isNull())

        # Explicit border_edge selects top vs bottom hairline and validates bad values.
        with self.assertRaises(ValueError):
            GlassSurface(window, radius=0, solid=True, border_edge="left")
        tokens = material_tokens(False)
        base = QColor(tokens["glassBase"])
        for edge, obj_name, expected_y, other_y in (
            ("top", "", 0, 29),
            ("bottom", "", 29, 0),
            (None, "workspaceStatusBar", 0, 29),
        ):
            bar = GlassSurface(window, radius=0, solid=True, border_edge=edge)
            if obj_name:
                bar.setObjectName(obj_name)
            bar.set_light(False)
            bar.setGeometry(10, 75, 100, 30)
            bar.show()
            self.app.processEvents()
            img = bar.grab().toImage()
            self.assertNotEqual(img.pixelColor(50, expected_y), base)
            self.assertEqual(img.pixelColor(50, other_y), base)
            bar.hide()

    def test_material_tokens_prunes_dead_keys_and_keeps_plugin_tokens(self):
        for light in (True, False):
            tokens = material_tokens(light)
            for pruned in ("inset", "sheen", "activeSheen", "accentSoft", "live"):
                self.assertNotIn(pruned, tokens)
            for required in ("button", "buttonHover", "buttonPressed", "batteryReady"):
                self.assertIn(required, tokens)

    def test_standalone_dark_motion_inspector_label_ink_and_focus_policy(self):
        motion = MotionInspector()
        self.addCleanup(self.close_window, motion)
        self.assertIsInstance(motion.accel_button, MacPushButton)
        self.assertIsInstance(motion.gyro_button, MacPushButton)
        self.assertIs(motion.segment.property("segmentContainer"), True)
        self.assertIs(motion.accel_button.property("segment"), True)
        self.assertIs(motion.gyro_button.property("segment"), True)
        self.assertEqual(motion.accel_button.focusPolicy(), Qt.FocusPolicy.StrongFocus)
        self.assertEqual(motion.gyro_button.focusPolicy(), Qt.FocusPolicy.StrongFocus)

        motion.set_light(False)
        motion.resize(240, 220)
        motion.show()
        self.app.processEvents()

        dark = material_tokens(False)
        self.assertEqual(motion.palette().color(QPalette.ColorRole.Window).name(), dark["canvas"])
        self.assertEqual(motion.angle.palette().color(QPalette.ColorRole.WindowText).name(), dark["label"])
        self.assertEqual(motion.status.palette().color(QPalette.ColorRole.WindowText).name(), dark["secondary"])
        img = motion.grab().toImage().convertToFormat(QImage.Format.Format_RGBA8888)
        arr = np.frombuffer(img.bits(), np.uint8).reshape(img.height(), img.bytesPerLine())
        rgb = arr[:, :4 * img.width()].reshape(img.height(), img.width(), 4)[:, :, :3]
        rect = motion.angle.geometry()
        angle_pixels = rgb[rect.top():rect.bottom() + 1, rect.left():rect.right() + 1]
        self.assertGreaterEqual(int(angle_pixels.max()), 200)
        self.assertLessEqual(int(angle_pixels.min()), 40)

        # Extreme float vectors must render cleanly without overflow/NaN warnings.
        for unit, vec in (("g", (1e308, 1e308, 1e308)), ("°/s", (1e307, 0.0, 0.0))):
            motion.plot.unit = unit
            motion.plot.vector = vec
            self.assertFalse(motion.plot.grab().isNull())

    def test_import_toolbar_button_placement_glyph_and_hover_bubbles_only_on_top_bar_icons(self):
        for sym in ("_HoverBubble", "HoverBubbleManager", "install_hover_bubbles", "active_hover_bubble"):
            self.assertIs(getattr(eeg_toolbar, sym), getattr(eeg_controls, sym))

        viewer = self.open_viewer()
        window = viewer.window_handle
        viewer.toggle_detail(0)
        detail = viewer.details[0]
        self.assertEqual(viewer.toolbar_surface._border_edge, "bottom")
        self.assertEqual(viewer.footer_surface._border_edge, "top")
        self.assertEqual(detail.header._border_edge, "bottom")
        detail.close()

        # Verify import_button sits immediately next to record_button with arrow.down icon.
        self.assertEqual(
            viewer.toolbar_buttons,
            (
                viewer.record_button,
                viewer.import_button,
                viewer.freeze,
                viewer.settings_button,
                viewer.appearance_button,
                viewer.inspector_button,
            ),
        )
        self.assertEqual(viewer.import_button.objectName(), "importGtegButton")
        self.assertEqual(viewer.import_button.symbol, "arrow.down")
        self.assertIn("Import recording", viewer.import_button.hover_bubble_text)
        self.assert_icon_action(viewer.import_button, "Import recording")
        self.assertGreater(
            viewer.import_button.geometry().left(),
            viewer.record_button.geometry().right(),
        )
        self.assertLessEqual(
            viewer.import_button.geometry().left() - viewer.record_button.geometry().right(),
            8,
        )

        def send_hover_enter(btn):
            center = btn.rect().center()
            enter = QEnterEvent(
                center.toPointF(),
                btn.mapTo(btn.window(), center).toPointF(),
                btn.mapToGlobal(center).toPointF(),
            )
            QApplication.sendEvent(btn, enter)
            self.app.processEvents()

        def send_hover_leave(btn):
            QApplication.sendEvent(btn, QEvent(QEvent.Type.Leave))
            self.app.processEvents()

        # Verify rendered _HoverBubble pixels in Light & Dark themes + immediate hide on leave/click.
        for mode in ("light", "dark"):
            with self.subTest(mode=mode):
                viewer.set_appearance_mode(mode)
                self.app.processEvents()
                area = QRect(
                    viewer.import_button.mapTo(window, QPoint()),
                    viewer.import_button.size(),
                )
                btn_img = window.grab(area).toImage().convertToFormat(
                    QImage.Format.Format_RGBA8888
                )
                btn_rgb = np.frombuffer(btn_img.bits(), np.uint8).reshape(
                    btn_img.height(), btn_img.bytesPerLine()
                )[:, :4 * btn_img.width()].reshape(btn_img.height(), btn_img.width(), 4)[:, :, :3]
                self.assertGreater(int(btn_rgb.max()) - int(btn_rgb.min()), 120)

                self.assertFalse(viewer.import_button.is_hover_bubble_visible())
                send_hover_enter(viewer.import_button)
                self.assertTrue(viewer.import_button.is_hover_bubble_visible())
                bubble = active_hover_bubble()
                self.assertIsNotNone(bubble)
                self.assertIs(bubble, viewer.import_button.hover_bubble_widget)
                self.assertIsInstance(bubble, _HoverBubble)
                self.assertEqual(bubble.light, mode == "light")
                self.assertIn("Import recording", bubble.text)
                self.assertEqual(bubble.pointer_edge, "top")

                rendered = bubble.grab().toImage().convertToFormat(QImage.Format.Format_RGBA8888)
                rgba = np.frombuffer(rendered.bits(), np.uint8).reshape(
                    rendered.height(), rendered.bytesPerLine()
                )[:, :4 * rendered.width()].reshape(rendered.height(), rendered.width(), 4).copy()
                card = bubble.card_rect.toRect()
                interior = rgba[
                    card.top() + 3 : card.bottom() - 2,
                    card.left() + 6 : card.right() - 5,
                ]
                self.assertTrue(np.all(interior[:, :, 3] == 255))
                self.assertGreater(int(interior[:, :, :3].max()) - int(interior[:, :, :3].min()), 120)
                # Shadow skirt below the card has translucent shadow pixels.
                shadow_row = min(rendered.height() - 1, card.bottom() + 3)
                self.assertGreater(int(rgba[shadow_row, card.center().x(), 3]), 0)
                self.assertLess(int(rgba[shadow_row, card.center().x(), 3]), 255)

                # Native QEvent.Type.ToolTip is intercepted so no duplicate OS tooltip draws over bubble.
                tip_event = QHelpEvent(
                    QEvent.Type.ToolTip,
                    viewer.import_button.rect().center(),
                    viewer.import_button.mapToGlobal(viewer.import_button.rect().center()),
                )
                self.assertTrue(QApplication.sendEvent(viewer.import_button, tip_event))

                send_hover_leave(viewer.import_button)
                self.assertFalse(viewer.import_button.is_hover_bubble_visible())
                self.assertIsNone(active_hover_bubble())

        # Mouse press also dismisses an active hover bubble immediately.
        send_hover_enter(viewer.import_button)
        self.assertTrue(viewer.import_button.is_hover_bubble_visible())
        with patch.object(viewer.gteg_importer, "activate", return_value=False):
            QTest.mouseClick(viewer.import_button, Qt.MouseButton.LeftButton)
        self.app.processEvents()
        self.assertFalse(viewer.import_button.is_hover_bubble_visible())

        # Verify ALL top-bar icon ToolbarButtons (including disabled Record and detail gear icon) show hover bubbles.
        viewer.toggle_detail(0)
        detail = viewer.details[0]
        self.app.processEvents()
        for button, expected_substr in (
            (viewer.record_button, "Record EEG"),
            (viewer.import_button, "Import recording"),
            (viewer.freeze, "Pause display"),
            (viewer.settings_button, "Viewer settings"),
            (viewer.appearance_button, "appearance"),
            (viewer.inspector_button, "Hide inspector"),
            (detail.analysis_button, "Show analysis settings"),
        ):
            self.assertTrue(HoverBubbleManager.is_bubble_button(button))
            send_hover_enter(button)
            bubble = active_hover_bubble()
            self.assertIsNotNone(bubble)
            self.assertIs(bubble.anchor, button)
            self.assertIn(expected_substr, bubble.text)
            send_hover_leave(button)
            self.assertIsNone(active_hover_bubble())

        # Non-icon buttons anywhere in the app (including top-bar segment/text buttons and plugin buttons like "Finish Cal")
        # must NEVER show a hover bubble and must not have native QEvent.Type.ToolTip swallowed by HoverBubbleManager.
        mgr = install_hover_bubbles()
        self.assertIsNotNone(mgr)
        viewer.retry_button.show()
        viewer.exit_replay_button.show()
        viewer.show_raw(True)
        doodle_plugin = viewer.plugin_host.open_plugin("doodle_jump", activate=True)
        self.addCleanup(viewer.plugin_host.unmount_all)
        self.assertIsNotNone(doodle_plugin)
        doodle_ws = doodle_plugin.workspace
        doodle_entry = viewer.plugin_host._find_entry(doodle_plugin)
        self.assertIsNotNone(doodle_entry)
        self.app.processEvents()

        non_bubble_controls = (
            viewer.map_view_button,
            viewer.traces_view_button,
            viewer.posterior_view_button,
            doodle_entry.segment_button,
            viewer.retry_button,
            viewer.exit_replay_button,
            *detail.mode_group.buttons(),
            *detail.band_panel.preset.buttons(),
            viewer.raw_button,
            viewer.auto_gain,
            detail.auto,
            doodle_ws.next_participant_button,
            doodle_ws.calibrate_button,
            doodle_ws.without_aid_button,
            doodle_ws.with_aid_button,
            doodle_ws.stop_trial_button,
            doodle_ws.start_button,
            doodle_ws.replay_button,
            doodle_ws.export_video_button,
            doodle_ws.set_neutral_button,
            doodle_ws.popout_button,
            doodle_ws.export_runs_csv_button,
            doodle_ws.export_runs_json_button,
            doodle_ws.clear_runs_button,
            doodle_ws.alpha_hud.fold_button,
            doodle_ws.canvas.fold_panels_button,
        )
        for ctrl in non_bubble_controls:
            self.assertFalse(HoverBubbleManager.is_bubble_button(ctrl))
            self.assertEqual(HoverBubbleManager.resolve_text(ctrl), "")
            self.assertFalse(mgr.show_for(ctrl))
            send_hover_enter(ctrl)
            self.assertIsNone(active_hover_bubble())
            tip_ev = QHelpEvent(
                QEvent.Type.ToolTip,
                ctrl.rect().center(),
                ctrl.mapToGlobal(ctrl.rect().center()),
            )
            self.assertFalse(mgr.eventFilter(ctrl, tip_ev))
            send_hover_leave(ctrl)

        # Explicitly verify "Finish Calibration" active calibration state on Doodle Jump button never produces a bubble.
        doodle_ws.toggle_calibration()
        self.app.processEvents()
        self.assertEqual(doodle_ws.calibrate_button.text(), "Finish Calibration")
        send_hover_enter(doodle_ws.calibrate_button)
        self.assertIsNone(active_hover_bubble())
        send_hover_leave(doodle_ws.calibrate_button)
        doodle_ws.toggle_calibration()
        self.app.processEvents()

        # Verify MontageView electrode buttons also never show a hover bubble.
        viewer.show_raw(False)
        self.app.processEvents()
        for elec_btn in viewer.montage.buttons:
            self.assertFalse(HoverBubbleManager.is_bubble_button(elec_btn))
            send_hover_enter(elec_btn)
            self.assertIsNone(active_hover_bubble())
            send_hover_leave(elec_btn)

        # Entering a non-icon button dismisses an active top-bar icon bubble even without a prior Leave event,
        # and WindowDeactivate also dismisses an active top-bar icon bubble.
        send_hover_enter(viewer.import_button)
        self.assertIsNotNone(active_hover_bubble())
        send_hover_enter(viewer.map_view_button)
        self.assertIsNone(active_hover_bubble())

        send_hover_enter(viewer.import_button)
        self.assertIsNotNone(active_hover_bubble())
        QApplication.sendEvent(window, QEvent(QEvent.Type.WindowDeactivate))
        self.assertIsNone(active_hover_bubble())

        # Boundary checks:
        # 1. A ToolbarButton placed outside a top bar (e.g., in footer_surface) must NOT get a hover bubble.
        stray_footer_icon = ToolbarButton("gearshape", "Footer gear", parent=viewer.footer_surface)
        stray_footer_icon.show()
        self.app.processEvents()
        self.assertFalse(HoverBubbleManager.is_bubble_button(stray_footer_icon))
        send_hover_enter(stray_footer_icon)
        self.assertIsNone(active_hover_bubble())
        stray_footer_icon.deleteLater()

        # 2. A plain QToolButton placed on workspaceToolbar without hoverBubbleEnabled must NOT get a hover bubble.
        plain_tool = QToolButton(viewer.toolbar_surface)
        plain_tool.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonIconOnly)
        plain_tool.setToolTip("Plain tool button")
        plain_tool.show()
        self.app.processEvents()
        self.assertFalse(HoverBubbleManager.is_bubble_button(plain_tool))
        send_hover_enter(plain_tool)
        self.assertIsNone(active_hover_bubble())
        plain_tool.deleteLater()
        detail.close()

        # Screen-edge horizontal clamping, bottom-edge pointer flip, dynamic disable, and anchor destruction safety.
        edge_host = QWidget()
        edge_host.setProperty("topBar", True)
        self.addCleanup(self.close_window, edge_host)
        edge_btn = ToolbarButton("gearshape", "Clamped near bottom right corner", parent=edge_host)
        edge_btn.setGeometry(0, 0, 34, 30)
        fake_screen = QRect(100, 100, 320, 180)
        edge_host.setGeometry(395, 250, 34, 30)
        edge_host.show()
        self.app.processEvents()
        with patch("eeg_controls._screen_geometry_for", return_value=fake_screen):
            send_hover_enter(edge_btn)
            flipped = active_hover_bubble()
            self.assertIsNotNone(flipped)
            self.assertEqual(flipped.pointer_edge, "bottom")
            self.assertTrue(fake_screen.contains(flipped.geometry()))
            edge_btn.setProperty("hoverBubbleEnabled", False)
            self.app.processEvents()
            self.assertIsNone(active_hover_bubble())
            edge_btn.setProperty("hoverBubbleEnabled", True)
            self.app.processEvents()
            send_hover_enter(edge_btn)
            self.assertIsNotNone(active_hover_bubble())
        edge_btn.deleteLater()
        QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
        self.assertIsNone(active_hover_bubble())

    def test_hover_bubble_bottom_shadow_flip_theme_sync_scroll_hide_and_unbroken_wrap(self):
        viewer = self.open_viewer()
        viewer.set_appearance_mode("dark")
        self.app.processEvents()

        def send_hover_enter(btn):
            center = btn.rect().center()
            enter = QEnterEvent(
                center.toPointF(),
                btn.mapTo(btn.window(), center).toPointF(),
                btn.mapToGlobal(center).toPointF(),
            )
            QApplication.sendEvent(btn, enter)
            self.app.processEvents()

        def send_hover_leave(btn):
            QApplication.sendEvent(btn, QEvent(QEvent.Type.Leave))
            self.app.processEvents()

        # 1. Bottom-edge shadow clamping must flip above instead of overlapping the anchor top-bar icon button.
        edge_host = QWidget(None, Qt.WindowType.FramelessWindowHint)
        edge_host.setProperty("topBar", True)
        self.addCleanup(self.close_window, edge_host)
        edge_btn = ToolbarButton("eye", "Switch to whole raw trace view", parent=edge_host)
        edge_btn.setGeometry(0, 0, 34, 30)
        edge_host.setGeometry(650, 541, 34, 30)
        edge_host.show()
        self.app.processEvents()
        screen_rect = QRect(0, 0, 800, 600)
        with patch("eeg_controls._screen_geometry_for", return_value=screen_rect):
            send_hover_enter(edge_btn)
            bubble = active_hover_bubble()
            self.assertIsNotNone(bubble)
            self.assertEqual(bubble.pointer_edge, "bottom")
            self.assertTrue(screen_rect.contains(bubble.geometry()))
            anchor_global = QRect(edge_btn.mapToGlobal(QPoint(0, 0)), edge_btn.size())
            card_global = bubble.card_rect.toRect().translated(bubble.pos())
            tip_y = bubble.pos().y() + bubble.card_rect.bottom() + _HoverBubble._POINTER_HEIGHT
            self.assertFalse(card_global.intersects(anchor_global))
            self.assertLess(tip_y, anchor_global.top())
        send_hover_leave(edge_btn)

        # 2. Active hover bubble on top-bar ToolbarButtons (workspaceToolbar & detailToolbar) switches Light/Dark live.
        viewer.toggle_detail(0)
        detail = viewer.details[0]
        self.app.processEvents()
        for target_btn in (viewer.record_button, detail.analysis_button):
            viewer.set_appearance_mode("dark")
            self.app.processEvents()
            send_hover_enter(target_btn)
            bubble = active_hover_bubble()
            self.assertIsNotNone(bubble)
            self.assertFalse(bubble.light)
            viewer.set_appearance_mode("light")
            self.app.processEvents()
            bubble = active_hover_bubble()
            self.assertIsNotNone(bubble)
            self.assertTrue(bubble.light)
            viewer.set_appearance_mode("dark")
            self.app.processEvents()
            bubble = active_hover_bubble()
            self.assertIsNotNone(bubble)
            self.assertFalse(bubble.light)
            send_hover_leave(target_btn)
        detail.close()

        # 3. Long unbroken tooltip string wraps within _MAX_TEXT_WIDTH.
        wrap_host = QWidget()
        wrap_host.setProperty("topBar", True)
        self.addCleanup(self.close_window, wrap_host)
        wrap_btn = ToolbarButton("gearshape", "X" * 120, parent=wrap_host)
        wrap_btn.setGeometry(20, 20, 34, 30)
        wrap_host.resize(200, 100)
        wrap_host.show()
        self.app.processEvents()
        send_hover_enter(wrap_btn)
        wrapped = active_hover_bubble()
        self.assertIsNotNone(wrapped)
        self.assertLessEqual(wrapped.card_rect.width(), _HoverBubble._MAX_TEXT_WIDTH + 18.0)
        self.assertGreater(wrapped.card_rect.height(), MATERIAL_METRICS["controlHeightCompact"] + 4)
        self.assertFalse(wrapped.grab().isNull())
        send_hover_leave(wrap_btn)

        # 4. Programmatically scrolling a QScrollArea anchor out of viewport hides the bubble.
        scroll = QScrollArea()
        scroll.setProperty("topBar", True)
        self.addCleanup(self.close_window, scroll)
        scroll.setWidgetResizable(True)
        content = QWidget()
        vlay = QVBoxLayout(content)
        scroll_btn = ToolbarButton("gearshape", "Visible until scrolled away")
        vlay.addWidget(scroll_btn)
        spacer = QWidget()
        spacer.setFixedHeight(400)
        vlay.addWidget(spacer)
        scroll.setWidget(content)
        scroll.resize(220, 120)
        scroll.show()
        self.app.processEvents()
        send_hover_enter(scroll_btn)
        self.assertIsNotNone(active_hover_bubble())
        scroll.verticalScrollBar().setValue(scroll.verticalScrollBar().maximum())
        self.app.processEvents()
        self.assertIsNone(active_hover_bubble())

    def test_detail_band_panel_and_settings_buttons_suppress_mouse_focus_rings(self):
        viewer = self.open_viewer()
        viewer.set_appearance_mode("dark")
        viewer.toggle_detail(0)
        detail = viewer.details[0]
        detail.resize(1130, 825)
        detail.activateWindow()
        self.app.processEvents()

        accent = QColor(material_tokens(False)["accent"]).name()

        def has_top_accent_ring(widget):
            img = widget.grab().toImage()
            x = widget.width() // 2
            return img.pixelColor(x, 0).name() == accent or img.pixelColor(x, 1).name() == accent

        for btn in (*detail.mode_group.buttons(), *detail.band_panel.preset.buttons()):
            self.assertIsInstance(btn, MacPushButton)
            if not btn.isVisible():
                continue
            btn.clearFocus()
            self.app.processEvents()
            QTest.mouseClick(btn, Qt.MouseButton.LeftButton)
            self.app.processEvents()
            self.assertFalse(btn.property("keyboardFocus"))
            self.assertFalse(has_top_accent_ring(btn))
            btn.clearFocus()
            self.app.processEvents()
            btn.setFocus(Qt.FocusReason.TabFocusReason)
            self.app.processEvents()
            self.assertTrue(btn.property("keyboardFocus"))
            self.assertTrue(has_top_accent_ring(btn))

        viewer.open_settings()
        dialog = viewer.settings_dialog
        self.assertIsNotNone(dialog)
        dialog.activateWindow()
        self.app.processEvents()
        box = dialog.findChild(QDialogButtonBox)
        self.assertIsNotNone(box)
        ok_btn = box.button(QDialogButtonBox.StandardButton.Ok)
        cancel_btn = box.button(QDialogButtonBox.StandardButton.Cancel)
        for btn in (ok_btn, cancel_btn):
            self.assertEqual(btn.focusPolicy(), Qt.FocusPolicy.TabFocus)
            btn.clearFocus()
            self.app.processEvents()
            QTest.mousePress(btn, Qt.MouseButton.LeftButton)
            self.app.processEvents()
            self.assertFalse(btn.hasFocus())
            self.assertFalse(has_top_accent_ring(btn))
            QTest.mouseRelease(btn, Qt.MouseButton.LeftButton, pos=QPoint(-50, -50))
            self.app.processEvents()
            btn.setFocus(Qt.FocusReason.TabFocusReason)
            self.app.processEvents()
            self.assertTrue(btn.hasFocus())
            self.assertTrue(has_top_accent_ring(btn))
        dialog.reject()
        detail.close()

    def test_toolbar_buttons_use_tab_focus_and_mouse_clicks_do_not_swallow_space_pause(self):
        viewer = self.open_viewer()
        window = viewer.window_handle
        viewer.toggle_detail(0)
        detail = viewer.details[0]

        for button in (*viewer.toolbar_buttons, detail.analysis_button):
            self.assertEqual(button.focusPolicy(), Qt.FocusPolicy.TabFocus)
        detail.close()

        eeg = np.ones((250, 8), dtype=np.float32) * 10.0
        aux = np.zeros((250, 9), dtype=np.float32)
        aux[:, 7] = np.arange(250)
        aux[:, 8] = 1.0
        viewer.buffer.step({"eeg": eeg, "telemetry": aux})
        viewer.refresh()
        self.assertTrue(viewer.freeze.isEnabled())

        window.activateWindow()
        self.app.processEvents()

        # Mouse-clicking inspector toolbar button does not retain focus or swallow Space pause.
        QTest.mouseClick(viewer.inspector_button, Qt.MouseButton.LeftButton)
        self.app.processEvents()
        self.assertFalse(viewer.inspector_button.isChecked())
        self.assertFalse(viewer.inspector_button.hasFocus())
        QTest.keyClick(window.windowHandle(), Qt.Key.Key_Space)
        self.app.processEvents()
        self.assertTrue(viewer.freeze.isChecked())
        self.assertFalse(viewer.inspector_button.isChecked())

        # Mouse-clicking appearance toolbar button or a segment MacPushButton also lets Space pause/resume.
        QTest.mouseClick(viewer.appearance_button, Qt.MouseButton.LeftButton)
        self.app.processEvents()
        mode_after_click = viewer.appearance_mode
        self.assertFalse(viewer.appearance_button.hasFocus())
        QTest.keyClick(window.windowHandle(), Qt.Key.Key_Space)
        self.app.processEvents()
        self.assertFalse(viewer.freeze.isChecked())
        self.assertEqual(viewer.appearance_mode, mode_after_click)

        QTest.mouseClick(viewer.traces_view_button, Qt.MouseButton.LeftButton)
        self.app.processEvents()
        QTest.keyClick(window.windowHandle(), Qt.Key.Key_Space)
        self.app.processEvents()
        self.assertTrue(viewer.freeze.isChecked())

        # Explicit keyboard Tab focus on a ToolbarButton still activates that button on Space without toggling pause.
        viewer.inspector_button.setFocus(Qt.FocusReason.TabFocusReason)
        self.app.processEvents()
        self.assertTrue(viewer.inspector_button.hasFocus())
        QTest.keyClick(window.windowHandle(), Qt.Key.Key_Space)
        self.app.processEvents()
        self.assertTrue(viewer.inspector_button.isChecked())
        self.assertTrue(viewer.freeze.isChecked())



