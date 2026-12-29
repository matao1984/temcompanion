import os
import threading
import unittest
from types import MethodType, SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import pyqtgraph as pg

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt5.QtCore import QEventLoop, QPointF, QThread, QTimer
from PyQt5.QtWidgets import QApplication, QDialog, QProgressBar, QWidget

from TemCompanion.stem4d import (
    DiffractionAlignmentWorker,
    DiffractionCanvas,
    DiffractionFrameCanvas,
    PlotCanvas4D,
    VirtualImageCanvas,
)
from TemCompanion.stem4d_functions import _get_origins_batch
from TemCompanion.UI_elements import AlignDiffractionDialog


class AlignmentReceiver(QWidget):
    def __init__(self):
        super().__init__()
        self.controller = None
        self.loop = None
        self.delivered_on = None
        self.progress_updates = []

    def alignment_finished(self):
        self.delivered_on = QThread.currentThread()
        PlotCanvas4D._alignment_finished(self.controller)
        self.loop.quit()

    def alignment_progress(self, completed, total):
        self.progress_updates.append((completed, total, QThread.currentThread()))
        DiffractionCanvas.alignment_progress(self, completed, total)

    def alignment_fitting(self):
        DiffractionCanvas.alignment_fitting(self)


class AlignmentWorkerTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def make_controller(self):
        q_canvas = AlignmentReceiver()
        q_canvas.canvas = SimpleNamespace(
            center_offsetx=None,
            center_offsety=None,
            custom_auto_range=Mock(),
            current_center_offset=lambda: (1, 0),
            scan_position=(1, 1),
        )
        q_canvas.statusBar = SimpleNamespace(showMessage=Mock())
        q_canvas.toggle_progress_bar = Mock()
        q_canvas.progressBar = QProgressBar(q_canvas)
        r_canvas = QWidget()
        controller = SimpleNamespace(
            Q_canvas=q_canvas,
            R_canvas=r_canvas,
            img_data=np.zeros((2, 2, 4, 6)),
            Q_size=(4, 6),
            _alignment_worker=None,
            update_point_detector_diffraction=Mock(),
            update_rectangle_detector_virtualimg=Mock(),
            clear_diffraction_spots=Mock(),
        )
        q_canvas.controller = controller
        q_canvas.loop = QEventLoop()
        return controller

    def test_worker_runs_off_gui_thread_and_applies_result(self):
        controller = self.make_controller()
        release = threading.Event()
        entered = threading.Event()
        origins = (np.full((2, 2), 4.0), np.full((2, 2), 1.0))
        observed = []

        def calculate(*args, **kwargs):
            entered.set()
            if not release.wait(5):
                raise TimeoutError("test worker timed out")
            return origins

        def verify_responsive():
            observed.append(
                (entered.is_set(), controller._alignment_worker.isRunning())
            )
            release.set()

        with patch("TemCompanion.stem4d.get_origins", side_effect=calculate), patch(
            "TemCompanion.stem4d.center_template",
            return_value=(np.ones((3, 3)), 2.0, np.ones((3, 3)), 1.0),
        ), patch("TemCompanion.stem4d.match_origins", return_value=origins):
            PlotCanvas4D._start_alignment_worker(
                controller, (0, 6, 0, 4), 1.5, 2, False
            )
            self.assertFalse(controller.Q_canvas.isEnabled())
            self.assertFalse(controller.R_canvas.isEnabled())
            QTimer.singleShot(100, verify_responsive)
            QTimer.singleShot(6000, controller.Q_canvas.loop.quit)
            controller.Q_canvas.loop.exec_()
        self.assertEqual(observed, [(True, True)])
        self.assertIsNone(controller._alignment_worker)
        self.assertEqual(controller.Q_canvas.delivered_on, self.app.thread())
        self.assertTrue(controller.Q_canvas.isEnabled())
        self.assertEqual(controller.Q_canvas.progressBar.maximum(), 0)
        np.testing.assert_array_equal(
            controller.Q_canvas.canvas.center_offsetx, np.ones((2, 2))
        )
        np.testing.assert_array_equal(
            controller.Q_canvas.canvas.center_offsety, -np.ones((2, 2))
        )
        np.testing.assert_array_equal(
            controller.Q_canvas.canvas.center_probe, np.ones((3, 3))
        )
        self.assertEqual(controller.Q_canvas.canvas.center_probe_radius, 1.0)
        controller.update_point_detector_diffraction.assert_called_once()
        controller.update_rectangle_detector_virtualimg.assert_not_called()

    def test_calibration_selection_starts_square_and_aspect_locked(self):
        canvas = SimpleNamespace(selector=[], viewbox=SimpleNamespace(addItem=Mock()))
        q_canvas = SimpleNamespace(
            img_size=(100, 80),
            scale=1,
            canvas=canvas,
            clean_up=Mock(),
            statusBar=SimpleNamespace(showMessage=Mock()),
            _make_active_selector=Mock(),
        )
        controller = SimpleNamespace(
            _alignment_worker=None,
            worker=None,
            Q_canvas=q_canvas,
            R_canvas=QWidget(),
            Q_center=(50, 40),
            R_size=(2, 2),
            _toggle_alignment_probe_region=Mock(),
        )
        dialog = SimpleNamespace(
            finished=SimpleNamespace(connect=Mock()),
            show=Mock(),
            probe_region_check=SimpleNamespace(toggled=SimpleNamespace(connect=Mock())),
        )
        with patch(
            "TemCompanion.stem4d.AlignDiffractionDialog", return_value=dialog
        ), patch("TemCompanion.stem4d._block_canvas_actions"), patch(
            "TemCompanion.stem4d.pg.RectROI"
        ) as roi_constructor:
            PlotCanvas4D.align_diffraction_patterns(controller)
        size = roi_constructor.call_args.args[1]
        self.assertEqual(size[0], size[1])
        self.assertTrue(roi_constructor.call_args.kwargs["aspectLocked"])
        self.assertEqual(canvas.selector, [roi_constructor.return_value])
        dialog.show.assert_called_once()

    def test_completion_refreshes_rectangular_average_and_virtual_image(self):
        controller = self.make_controller()
        controller.Q_canvas.canvas.scan_position = None
        controller._alignment_worker = SimpleNamespace(
            origins=(np.full((2, 2), 3.0), np.full((2, 2), 2.0)),
            error=None,
            fallback_count=0,
            deleteLater=Mock(),
        )
        PlotCanvas4D._alignment_finished(controller)
        controller.update_rectangle_detector_virtualimg.assert_called_once()
        controller.update_point_detector_diffraction.assert_called_once()

    def test_probe_region_selection_and_dialog_cleanup(self):
        plot = pg.PlotWidget()
        plot.show()
        self.addCleanup(plot.close)
        existing = pg.RectROI([0, 0], [1, 1])
        plot.addItem(existing)
        self.app.processEvents()
        self.assertTrue(existing.isVisible())
        q_canvas = QWidget()
        self.addCleanup(q_canvas.close)
        q_canvas.canvas = SimpleNamespace(selector=[object()])
        q_canvas.crosshair = None
        q_canvas.statusBar = SimpleNamespace(showMessage=Mock())
        q_canvas.point_detector = Mock()
        r_canvas = SimpleNamespace(
            canvas=SimpleNamespace(selector=[existing], viewbox=plot.getViewBox()),
            scale=2,
            statusBar=SimpleNamespace(showMessage=Mock()),
        )
        controller = SimpleNamespace(
            Q_canvas=q_canvas,
            R_canvas=r_canvas,
            R_size=(5, 8),
            worker=None,
            _alignment_worker=object(),
            _alignment_probe_selector=None,
            _alignment_hidden_selectors=[],
            _alignment_crosshair=None,
            _diffraction_refine_region=Mock(return_value=(4, 20, 4, 20)),
            _start_alignment_worker=Mock(),
        )
        for name in ("_toggle_alignment_probe_region", "_alignment_probe_region"):
            setattr(
                controller, name, MethodType(getattr(PlotCanvas4D, name), controller)
            )
        q_canvas.master_handle = controller
        dialog = AlignDiffractionDialog((5, 8), q_canvas)
        self.addCleanup(dialog.close)
        controller._alignment_dialog = dialog
        dialog.probe_region_check.toggled.connect(
            lambda checked: controller._toggle_alignment_probe_region(checked)
        )
        dialog.finished.connect(
            lambda result: PlotCanvas4D._finish_diffraction_alignment(
                controller, dialog, q_canvas.canvas.selector[0], result
            )
        )
        dialog.probe_region_check.setChecked(True)
        self.assertFalse(existing.isVisible())
        dialog.synthetic_check.setChecked(True)
        self.assertFalse(dialog.probe_region_check.isChecked())
        self.assertIsNone(controller._alignment_probe_selector)
        self.assertTrue(existing.isVisible())
        dialog.probe_region_check.setChecked(True)
        self.assertFalse(dialog.synthetic_check.isChecked())
        roi = controller._alignment_probe_selector
        roi.setPos((0, 0))
        roi.setSize((0.2, 0.2))
        with patch("TemCompanion.UI_elements.QMessageBox.warning") as warning:
            dialog.handle_ok()
        warning.assert_called_once()
        controller._start_alignment_worker.assert_not_called()
        roi.setPos((4, 2))
        roi.setSize((4, 4))
        self.assertEqual(
            controller._alignment_probe_region(), (slice(1, 3), slice(2, 4))
        )
        dialog.handle_ok()
        self.assertEqual(
            controller._start_alignment_worker.call_args.args[-1],
            (slice(1, 3), slice(2, 4)),
        )
        self.assertTrue(existing.isVisible())
        self.assertIsNone(controller._alignment_probe_selector)

    def test_probe_region_default_covers_single_pixel_scan(self):
        plot = pg.PlotWidget()
        self.addCleanup(plot.close)
        controller = SimpleNamespace(
            R_canvas=SimpleNamespace(
                canvas=SimpleNamespace(selector=[], viewbox=plot.getViewBox()),
                scale=3,
                statusBar=SimpleNamespace(showMessage=Mock()),
            ),
            R_size=(1, 1),
            _alignment_probe_selector=None,
            _alignment_hidden_selectors=[],
        )
        PlotCanvas4D._toggle_alignment_probe_region(controller, True)
        self.assertEqual(
            PlotCanvas4D._alignment_probe_region(controller), (slice(0, 1), slice(0, 1))
        )
        PlotCanvas4D._toggle_alignment_probe_region(controller, False)

    def test_cancel_calibration_cleans_up_probe_selection(self):
        controller = self.make_controller()
        selector = object()
        controller.Q_canvas.canvas.selector = [selector]
        controller.Q_canvas.crosshair = None
        controller.Q_canvas.point_detector = Mock()
        controller._toggle_alignment_probe_region = Mock()
        controller._start_alignment_worker = Mock()
        dialog = SimpleNamespace(deleteLater=Mock())
        PlotCanvas4D._finish_diffraction_alignment(
            controller, dialog, selector, QDialog.Rejected
        )
        controller._toggle_alignment_probe_region.assert_called_once_with(False)
        controller._start_alignment_worker.assert_not_called()

    def test_synthetic_options_pass_from_dialog_to_worker(self):
        controller = self.make_controller()
        selector = object()
        controller.Q_canvas.canvas.selector = [selector]
        controller.Q_canvas.point_detector = Mock()
        controller.Q_canvas.crosshair = None
        controller.worker = None
        controller._alignment_dialog = None
        controller._alignment_worker = object()
        controller._diffraction_refine_region = Mock(return_value=(4, 20, 4, 20))
        controller._start_alignment_worker = Mock()
        controller._toggle_alignment_probe_region = Mock()
        dialog = SimpleNamespace(
            threshold_value=1.5,
            batch_size_value=2,
            fit_plane=False,
            apply_gaussian=True,
            use_sigmoid=True,
            match_edges=False,
            use_synthetic=True,
            synthetic_radius_value=2.5,
            probe_region_check=SimpleNamespace(isChecked=Mock(return_value=False)),
            deleteLater=Mock(),
        )
        PlotCanvas4D._finish_diffraction_alignment(
            controller, dialog, selector, QDialog.Accepted
        )
        controller._start_alignment_worker.assert_called_once_with(
            (4, 20, 4, 20), 1.5, 2, False, True, True, False, True, 2.5, None
        )

        with patch("TemCompanion.stem4d.DiffractionAlignmentWorker") as worker:
            PlotCanvas4D._start_alignment_worker(
                controller,
                (4, 20, 4, 20),
                1.5,
                2,
                False,
                True,
                True,
                False,
                True,
                2.5,
            )
        self.assertEqual(worker.call_args.args[-3:], (True, 2.5, None))
        worker.return_value.start.assert_called_once()

    def test_display_uses_integer_shift_but_keeps_subpixel_offsets(self):
        parent = QWidget()
        parent.R_size = (1, 1)
        parent.img_size = (8, 8)
        parent.colormap = None
        parent.attribute = {}
        parent.scale = 2
        frame = DiffractionFrameCanvas({"data": np.zeros((8, 8))}, parent)
        frame.scan_position = (0, 0)
        frame.center_offsetx = np.array([[1.4]])
        frame.center_offsety = np.array([[-2.6]])
        frame.center_probe = np.ones((3, 3))
        frame.center_probe_radius = 1.0
        with patch(
            "TemCompanion.UI_elements.MainFrameCanvas.custom_auto_range"
        ) as auto_range:
            frame.custom_auto_range()
        auto_range.assert_called_once_with(offset_x=2, offset_y=-6)
        self.assertEqual(frame.center_offsetx[0, 0], 1.4)
        self.assertEqual(frame.center_offsety[0, 0], -2.6)
        frame.custom_auto_range = Mock()
        frame.clear_center_offsets()
        self.assertIsNone(frame.center_probe)
        self.assertIsNone(frame.center_probe_radius)
        frame.close()
        parent.close()

    def test_off_center_calibration_updates_virtual_image_on_first_run(self):
        controller = self.make_controller()
        y, x = np.indices((32, 32))
        centers_x = np.array([[20, 21], [19, 20]])
        centers_y = np.array([[11, 12], [10, 11]])
        controller.img_data = np.exp(
            -(
                (x[None, None] - centers_x[:, :, None, None]) ** 2
                + (y[None, None] - centers_y[:, :, None, None]) ** 2
            )
            / 8
        )
        controller.Q_size = (32, 32)
        frame = controller.Q_canvas.canvas
        frame.scan_position = (0, 0)
        frame.current_center_offset = lambda: (
            frame.center_offsetx[0, 0],
            frame.center_offsety[0, 0],
        )
        frame.selector = [
            SimpleNamespace(pos=lambda: QPointF(20, 11), size=lambda: QPointF(0, 0))
        ]
        controller.Q_canvas.scale = 1
        controller.R_canvas.canvas = SimpleNamespace(update_img=Mock())
        controller._detector_offsets = lambda: PlotCanvas4D._detector_offsets(
            controller
        )
        controller.update_point_detector_diffraction = (
            lambda: PlotCanvas4D.update_point_detector_diffraction(controller)
        )

        PlotCanvas4D._start_alignment_worker(controller, (16, 25, 7, 16), 0.5, 1, False)
        QTimer.singleShot(6000, controller.Q_canvas.loop.quit)
        controller.Q_canvas.loop.exec_()

        np.testing.assert_allclose(frame.center_offsetx, centers_x - 16)
        np.testing.assert_allclose(frame.center_offsety, centers_y - 16)
        np.testing.assert_allclose(
            controller.R_canvas.canvas.update_img.call_args.args[0], 1
        )

    def test_worker_failure_is_reported_without_replacing_calibration(self):
        controller = self.make_controller()
        controller.Q_canvas.canvas.center_offsetx = np.ones((2, 2))
        with patch(
            "TemCompanion.stem4d.get_origins", side_effect=ValueError("test error")
        ), patch("TemCompanion.stem4d.QMessageBox.warning") as warning, self.assertLogs(
            level="ERROR"
        ):
            PlotCanvas4D._start_alignment_worker(controller, (0, 6, 0, 4), 1.5, 2, True)
            QTimer.singleShot(6000, controller.Q_canvas.loop.quit)
            controller.Q_canvas.loop.exec_()
        warning.assert_called_once()
        self.assertIn("test error", warning.call_args.args[2])
        self.assertIsNone(controller._alignment_worker)
        np.testing.assert_array_equal(
            controller.Q_canvas.canvas.center_offsetx, np.ones((2, 2))
        )
        controller.update_point_detector_diffraction.assert_not_called()
        controller.update_rectangle_detector_virtualimg.assert_not_called()

    def test_invalid_origins_are_reported(self):
        controller = self.make_controller()
        origins = (np.array([[np.nan]]), np.array([[0.0]]))
        with patch("TemCompanion.stem4d.get_origins", return_value=origins), patch(
            "TemCompanion.stem4d.QMessageBox.warning"
        ) as warning, self.assertLogs(level="ERROR"):
            PlotCanvas4D._start_alignment_worker(controller, (0, 6, 0, 4), 1.5, 2, True)
            QTimer.singleShot(6000, controller.Q_canvas.loop.quit)
            controller.Q_canvas.loop.exec_()
        self.assertIn("no valid detected center", warning.call_args.args[2])
        self.assertIsNone(controller.Q_canvas.canvas.center_offsetx)

    def test_progress_reports_pattern_count_on_gui_thread(self):
        controller = self.make_controller()
        controller.img_data = np.zeros((5, 3, 4, 6))
        controller.img_data[:, :, 2, 3] = 10
        PlotCanvas4D._start_alignment_worker(controller, (0, 6, 0, 4), 1.5, 2, True)
        self.assertEqual(controller.Q_canvas.progressBar.maximum(), 15)
        QTimer.singleShot(6000, controller.Q_canvas.loop.quit)
        controller.Q_canvas.loop.exec_()
        updates = controller.Q_canvas.progress_updates
        self.assertEqual(
            [(done, total) for done, total, _ in updates],
            [(0, 15), (6, 15), (12, 15), (15, 15), (6, 15), (12, 15), (15, 15)],
        )
        self.assertTrue(all(thread == self.app.thread() for _, _, thread in updates))
        self.assertIsNone(controller._alignment_worker)
        controller.Q_canvas.statusBar.showMessage.assert_any_call(
            "Fitting diffraction center planes..."
        )
        self.assertEqual(controller.Q_canvas.progressBar.maximum(), 0)

    def test_worker_refines_rough_centers_before_fitting(self):
        data = np.zeros((2, 2, 32, 32))
        rough = (np.full((2, 2), 20.0), np.full((2, 2), 11.0))
        refined = (np.full((2, 2), 22.0), np.full((2, 2), 13.0))
        final = (np.full((2, 2), 23.0), np.full((2, 2), 14.0))
        initial_x, initial_y = np.ones((2, 2)), np.zeros((2, 2))
        worker = DiffractionAlignmentWorker(
            data,
            (16, 25, 7, 16),
            0.5,
            1,
            True,
            initial_x,
            initial_y,
            apply_gaussian=True,
        )
        events = []
        template = np.ones((3, 3))
        with patch(
            "TemCompanion.stem4d.get_origins",
            side_effect=lambda *a, **k: events.append("rough") or rough,
        ) as detect, patch(
            "TemCompanion.stem4d.center_template",
            side_effect=lambda *a, **k: events.append("template")
            or (template, 4.0, np.ones((3, 3)), 1.0),
        ) as make_template, patch(
            "TemCompanion.stem4d.match_origins",
            side_effect=lambda *a, **k: events.append("match") or refined,
        ) as match, patch(
            "TemCompanion.stem4d.fit_origins_plane",
            side_effect=lambda origins: events.append("fit") or final,
        ):
            worker.run()
        self.assertIsNone(worker.error)
        self.assertEqual(events, ["rough", "template", "match", "fit"])
        self.assertIs(worker.origins, final)
        self.assertIs(detect.call_args.kwargs["offset_x"], initial_x)
        self.assertIs(detect.call_args.kwargs["offset_y"], initial_y)
        self.assertTrue(detect.call_args.kwargs["apply_gaussian"])
        self.assertIs(make_template.call_args.kwargs["origins"], rough)
        self.assertIs(match.call_args.args[1], template)
        self.assertTrue(match.call_args.kwargs["apply_gaussian"])

    def test_worker_single_pass_and_optional_plane_fitting(self):
        data = np.zeros((2, 2, 8, 8))
        origins = (np.full((2, 2), 4.0), np.full((2, 2), 4.0))
        for fit_plane in (False, True):
            with self.subTest(fit_plane=fit_plane):
                worker = DiffractionAlignmentWorker(
                    data, (2, 7, 2, 7), 1.5, 2, fit_plane
                )
                with patch(
                    "TemCompanion.stem4d.get_origins", return_value=origins
                ) as detect, patch(
                    "TemCompanion.stem4d.center_template",
                    return_value=(np.ones((3, 3)), 2.0, np.ones((3, 3)), 1.0),
                ), patch(
                    "TemCompanion.stem4d.match_origins", return_value=origins
                ), patch(
                    "TemCompanion.stem4d.fit_origins_plane", return_value=origins
                ) as fit:
                    worker.run()
                self.assertIsNone(worker.error)
                self.assertEqual(detect.call_count, 1)
                self.assertEqual(fit.call_count, int(fit_plane))

    def test_template_matching_failure_preserves_existing_calibration(self):
        controller = self.make_controller()
        old_x = np.ones((2, 2))
        old_y = np.zeros((2, 2))
        controller.Q_canvas.canvas.center_offsetx = old_x
        controller.Q_canvas.canvas.center_offsety = old_y
        origins = (np.full((2, 2), 3.0), np.full((2, 2), 2.0))
        with patch("TemCompanion.stem4d.get_origins", return_value=origins), patch(
            "TemCompanion.stem4d.center_template",
            return_value=(np.ones((3, 3)), 2.0, np.ones((3, 3)), 1.0),
        ), patch(
            "TemCompanion.stem4d.match_origins",
            side_effect=ValueError("matching failed"),
        ), patch("TemCompanion.stem4d.QMessageBox.warning") as warning, self.assertLogs(
            level="ERROR"
        ):
            PlotCanvas4D._start_alignment_worker(
                controller, (0, 6, 0, 4), 1.5, 2, False
            )
            QTimer.singleShot(6000, controller.Q_canvas.loop.quit)
            controller.Q_canvas.loop.exec_()
        self.assertIn("matching failed", warning.call_args.args[2])
        self.assertIs(controller.Q_canvas.canvas.center_offsetx, old_x)
        self.assertIs(controller.Q_canvas.canvas.center_offsety, old_y)

    def test_center_pixel_produces_zero_offsets_for_even_and_odd_sizes(self):
        for height, width in ((128, 128), (7, 9), (8, 11)):
            with self.subTest(shape=(height, width)):
                controller = self.make_controller()
                controller.img_data = np.zeros((2, 2, height, width))
                controller.img_data[:, :, height // 2, width // 2] = 10
                controller.Q_size = (height, width)
                region = (
                    width // 2 - 2,
                    width // 2 + 3,
                    height // 2 - 2,
                    height // 2 + 3,
                )
                PlotCanvas4D._start_alignment_worker(controller, region, 1.5, 1, False)
                QTimer.singleShot(6000, controller.Q_canvas.loop.quit)
                controller.Q_canvas.loop.exec_()
                np.testing.assert_array_equal(
                    controller.Q_canvas.canvas.center_offsetx, np.zeros((2, 2))
                )
                np.testing.assert_array_equal(
                    controller.Q_canvas.canvas.center_offsety, np.zeros((2, 2))
                )

    def test_existing_offsets_are_referenced_to_current_selection(self):
        controller = self.make_controller()
        controller.Q_canvas.canvas.center_offsetx = np.ones((2, 2))
        controller.Q_canvas.canvas.center_offsety = np.zeros((2, 2))
        with patch("TemCompanion.stem4d.DiffractionAlignmentWorker") as worker:
            PlotCanvas4D._start_alignment_worker(
                controller, (1, 5, 0, 4), 1.5, 2, False
            )
        self.assertEqual(worker.call_args.args[1], (0, 4, 0, 4))
        np.testing.assert_array_equal(worker.call_args.args[5], np.ones((2, 2)))

    def test_second_pass_improves_partially_clipped_center(self):
        controller = self.make_controller()
        y, x = np.indices((21, 21))
        pattern = np.exp(-((x - 13) ** 2 + (y - 10) ** 2) / 8)
        controller.img_data = np.broadcast_to(pattern, (2, 2, 21, 21))
        controller.Q_size = (21, 21)
        region = (6, 12, 7, 14)
        first_x = _get_origins_batch(pattern[None], region, threshold=0.5)[0, 0]
        PlotCanvas4D._start_alignment_worker(controller, region, 0.5, 1, False)
        QTimer.singleShot(6000, controller.Q_canvas.loop.quit)
        controller.Q_canvas.loop.exec_()
        refined_x = controller.Q_canvas.canvas.center_offsetx + 10
        self.assertTrue(np.all(np.abs(refined_x - 13) < np.abs(first_x - 13)))

    def test_both_windows_reject_close_during_alignment(self):
        window = SimpleNamespace(
            master_handle=SimpleNamespace(_alignment_worker=object()),
            statusBar=SimpleNamespace(showMessage=Mock()),
        )
        for canvas_type in (DiffractionCanvas, VirtualImageCanvas):
            event = Mock()
            canvas_type.closeEvent(window, event)
            event.ignore.assert_called_once()


if __name__ == "__main__":
    unittest.main()
