import os
import unittest
from concurrent.futures import ThreadPoolExecutor
from types import MethodType, SimpleNamespace
from unittest.mock import Mock, patch

import dask.array as da
import numpy as np
import pyqtgraph as pg
from scipy.special import erf

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from PyQt5.QtWidgets import (
    QAction,
    QApplication,
    QMainWindow,
    QProgressBar,
    QPushButton,
    QToolBar,
    QWidget,
)
from PyQt5.QtCore import QEventLoop, QPointF, QTimer

from TemCompanion.stem4d import (
    DiffractionAlignmentWorker,
    DiffractionCanvas,
    DiffractionSpotWorker,
    PlotCanvas4D,
)
from TemCompanion.stem4d_functions import (
    find_diffraction_spots,
    get_origins,
    make_template,
    match_origins,
)


def blob_template(variance, half, gaussian=False, edges=False):
    yy, xx = np.indices((41, 41))
    blob = np.exp(-((xx - 20) ** 2 + (yy - 20) ** 2) / variance)
    return make_template(blob, (20, 20), half, gaussian, edges)


class SpotReceiver(QWidget):
    def __init__(self):
        super().__init__()
        self.loop = QEventLoop()
        self.progressBar = QProgressBar(self)
        self.statusBar = SimpleNamespace(showMessage=Mock())
        self.toggle_progress_bar = Mock()
        self.point_detector = Mock()

    def spot_progress(self, completed, total):
        self.progressBar.setValue(completed)

    def spot_finished(self):
        PlotCanvas4D._spot_finished(self.controller)
        self.loop.quit()


class SpotController(SimpleNamespace):
    pass


class DiffractionSpotsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def test_detects_spots_using_correlation_scores(self):
        rng = np.random.default_rng(42)
        yy, xx = np.indices((64, 64))
        image = rng.normal(100, 2, (64, 64))
        image += 40 * np.exp(-((xx - 42) ** 2 + (yy - 32) ** 2) / 2)
        image[42, 32] = 150
        vectors = np.array([[10, 0], [0, -10], [0, 10], [80, 80]])
        positions, scores = find_diffraction_spots(
            image, (32, 32), vectors, 4, blob_template(2, 6)
        )
        np.testing.assert_allclose(positions[0], (42, 32), atol=0.5)
        self.assertGreaterEqual(scores[0], 0.5)
        self.assertTrue(np.isnan(positions[3]).all())
        self.assertTrue(np.isnan(scores[3]))
        strict, _ = find_diffraction_spots(
            image, (32, 32), vectors, 4, blob_template(2, 6), min_correlation=1
        )
        self.assertTrue(np.isnan(strict).all())

    def test_weak_matching_spot_is_not_rejected_by_snr(self):
        rng = np.random.default_rng(42)
        yy, xx = np.indices((41, 41))
        image = 100 + rng.normal(0, 0.4, (41, 41))
        image += 1.1 * np.exp(-((xx - 20) ** 2 + (yy - 20) ** 2) / 8)
        distance = (xx - 20) ** 2 + (yy - 20) ** 2
        background = image[(distance > 25) & (distance <= 100)]
        noise = 1.4826 * np.median(np.abs(background - np.median(background)))
        self.assertLess(
            (image[distance <= 25].max() - np.median(background)) / noise, 5
        )
        positions, scores = find_diffraction_spots(
            image,
            (20, 20),
            np.array([[0, 0]]),
            5,
            blob_template(8, 7),
            min_correlation=0.5,
        )
        self.assertGreaterEqual(scores[0], 0.5)
        self.assertTrue(np.isfinite(positions[0]).all())

    def test_constant_region_is_rejected_at_zero_threshold(self):
        positions, scores = find_diffraction_spots(
            np.ones((41, 41)),
            (20, 20),
            np.array([[0, 0]]),
            5,
            blob_template(4, 7),
            min_correlation=0,
        )
        self.assertTrue(np.isnan(positions).all())
        self.assertEqual(scores[0], 0)

    def test_template_matching_is_subpixel_and_rejects_poor_correlation(self):
        yy, xx = np.indices((41, 41))
        image = 10 + 40 * np.exp(-((xx - 21.4) ** 2 + (yy - 19.7) ** 2) / 4)
        vectors = np.array([[0, 0]])
        for gaussian, edges in (
            (False, False),
            (True, False),
            (False, True),
            (True, True),
        ):
            with self.subTest(gaussian=gaussian, edges=edges):
                template = blob_template(4, 7, gaussian, edges)
                positions, _ = find_diffraction_spots(
                    image,
                    (20, 20),
                    vectors,
                    5,
                    template,
                    apply_gaussian=gaussian,
                    match_edges=edges,
                )
                np.testing.assert_allclose(positions[0], (21.4, 19.7), atol=0.03)
        other = np.zeros((15, 15))
        other[:, :7] = 1
        rejected, score = find_diffraction_spots(image, (20, 20), vectors, 5, other)
        self.assertTrue(np.isnan(rejected).all())
        self.assertLess(score[0], 0.5)
        with self.assertRaisesRegex(ValueError, "minimum correlation"):
            find_diffraction_spots(
                image, (20, 20), vectors, 5, other, min_correlation=np.nan
            )

    def test_matching_ignores_nonfinite_pixels(self):
        yy, xx = np.indices((41, 41))
        image = 10 + 40 * np.exp(-((xx - 21) ** 2 + (yy - 20) ** 2) / 4)
        image[17, 18] = np.nan
        with np.errstate(divide="raise", invalid="raise"):
            result, _ = find_diffraction_spots(
                image,
                (20, 20),
                np.array([[0, 0]]),
                5,
                blob_template(4, 7),
                apply_gaussian=True,
            )
        np.testing.assert_allclose(result[0], (21, 20), atol=0.1)

    def test_center_template_matching_finds_uneven_disks(self):
        yy, xx = np.indices((64, 64))
        centers = 32 + np.random.default_rng(3).uniform(-2, 2, (3, 4, 2))
        data = np.array(
            [
                [50 * (1 - erf(np.hypot(xx - cx, yy - cy) - 6)) + 1 for cx, cy in row]
                for row in centers
            ]
        )
        for dataset in (data, da.from_array(data, chunks=(1, 2, 64, 64))):
            worker = DiffractionAlignmentWorker(
                dataset,
                (20, 45, 20, 45),
                1.5,
                2,
                False,
            )
            worker.run()
            self.assertIsNone(worker.error)
            errors = np.stack(worker.origins, axis=-1) - centers
            # A constant offset cancels with the spot template.
            self.assertLess(np.abs(errors - errors.mean(axis=(0, 1))).max(), 0.1)
            self.assertLess(np.abs(errors.mean(axis=(0, 1))).max(), 0.3)

    def test_failed_center_matching_falls_back_to_com(self):
        yy, xx = np.indices((64, 64))
        pattern = 50 * (1 - erf(np.hypot(xx - 33, yy - 31) - 6)) + 1
        data = np.tile(pattern, (2, 3, 1, 1))

        def fail_one(*args, **kwargs):
            origins_x, origins_y = match_origins(*args, **kwargs)
            origins_x[1, 2] = origins_y[1, 2] = np.nan
            return origins_x, origins_y

        worker = DiffractionAlignmentWorker(
            data,
            (20, 45, 20, 45),
            1.5,
            2,
            False,
        )
        with patch("TemCompanion.stem4d.match_origins", side_effect=fail_one):
            worker.run()
        self.assertIsNone(worker.error)
        self.assertEqual(worker.fallback_count, 1)
        rough = get_origins(data, (20, 45, 20, 45), 1.5)
        for axis, com in zip(worker.origins, rough):
            self.assertEqual(axis[1, 2], com[1, 2])

    def test_worker_handles_numpy_and_dask_and_scan_dependent_centers(self):
        yy, xx = np.indices((48, 48))
        offsets = np.array([[0, 2], [-1, 1]])
        data = np.empty((2, 2, 48, 48))
        for y, x in np.ndindex(2, 2):
            cx, cy = 24 + offsets[y, x], 24
            data[y, x] = 10 + 30 * np.exp(-((xx - cx - 8) ** 2 + (yy - cy) ** 2) / 2)
        vectors = np.array([[8, 0]])
        for dataset in (data, da.from_array(data, chunks=(1, 1, 48, 48))):
            with self.subTest(backend=type(dataset)):
                worker = DiffractionSpotWorker(
                    dataset,
                    24 + offsets,
                    np.full((2, 2), 24),
                    vectors,
                    4,
                    blob_template(2, 6),
                )
                progress = []
                worker.progress.connect(
                    lambda completed, total: progress.append((completed, total))
                )
                worker.run()
                self.assertIsNone(worker.error)
                np.testing.assert_allclose(worker.positions[..., 0, 0], 32 + offsets)
                np.testing.assert_allclose(worker.positions[..., 0, 1], 24)
                self.assertEqual(progress[-1], (4, 4))
                self.assertEqual([completed for completed, _ in progress], [2, 4])

    def test_default_worker_count_uses_available_cpus_even_for_small_scans(self):
        data = np.ones((20, 1, 8, 8))
        for cpus, platform, expected in (
            (12, "darwin", 11),
            (100, "win32", 20),
            (2, "darwin", 1),
        ):
            with self.subTest(cpus=cpus, platform=platform):
                worker = DiffractionSpotWorker(
                    data,
                    np.zeros((20, 1)),
                    np.zeros((20, 1)),
                    np.array([[0, 0]]),
                    2,
                    blob_template(2, 3),
                )
                with patch(
                    "TemCompanion.stem4d.os.cpu_count", return_value=cpus
                ), patch("TemCompanion.stem4d.sys.platform", platform), patch(
                    "TemCompanion.stem4d.ProcessPoolExecutor",
                    side_effect=lambda max_workers, mp_context: ThreadPoolExecutor(
                        max_workers
                    ),
                ) as pool:
                    worker.run()
                self.assertIsNone(worker.error)
                if expected == 1:
                    pool.assert_not_called()
                else:
                    self.assertEqual(pool.call_args.kwargs["max_workers"], expected)

    def test_default_worker_count_respects_windows_process_limit(self):
        worker = DiffractionSpotWorker(
            np.ones((62, 1, 8, 8)),
            np.zeros((62, 1)),
            np.zeros((62, 1)),
            np.array([[0, 0]]),
            2,
            blob_template(2, 3),
        )
        with patch("TemCompanion.stem4d.os.cpu_count", return_value=100), patch(
            "TemCompanion.stem4d.sys.platform", "win32"
        ), patch(
            "TemCompanion.stem4d.ProcessPoolExecutor",
            side_effect=lambda max_workers, mp_context: ThreadPoolExecutor(max_workers),
        ) as pool:
            worker.run()
        self.assertIsNone(worker.error)
        self.assertEqual(pool.call_args.kwargs["max_workers"], 61)

    def test_worker_matches_single_pattern_with_refinement_settings(self):
        yy, xx = np.indices((41, 41))
        image = 10 + 40 * np.exp(-((xx - 21.4) ** 2 + (yy - 19.7) ** 2) / 3)
        image += 12 * np.exp(-((xx - 23) ** 2 + (yy - 20) ** 2) / 2)
        vectors = np.array([[0, 0]])
        template = blob_template(3, 7, True, True)
        expected, scores = find_diffraction_spots(
            image, (20, 20), vectors, 5, template, 0.3, True, True
        )
        for data in (
            image[None, None],
            da.from_array(image[None, None], chunks=(1, 1, 41, 41)),
        ):
            worker = DiffractionSpotWorker(
                data,
                np.array([[20]]),
                np.array([[20]]),
                vectors,
                5,
                template,
                0.3,
                True,
                True,
            )
            worker.run()
            self.assertIsNone(worker.error)
            np.testing.assert_array_equal(worker.positions[0, 0], expected)
            np.testing.assert_array_equal(worker.scores[0, 0], scores)

    def test_parallel_worker_matches_serial_for_numpy_and_dask(self):
        rng = np.random.default_rng(42)
        yy, xx = np.indices((32, 32))
        data = rng.normal(100, 1, (3, 5, 32, 32))
        offsets = np.array([[0, 1, -1, 0, 1], [1, 0, 1, -1, 0], [0, -1, 0, 1, -1]])
        for y, x in np.ndindex(offsets.shape):
            data[y, x] += 50 * np.exp(
                -((xx - 16 - offsets[y, x]) ** 2 + (yy - 16) ** 2) / 3
            )
        data[1, 1, 15, 15] = np.nan
        vectors = np.array([[0, 0], [30, 30], [5, 0]])
        for backend in (data, da.from_array(data, chunks=(1, 2, 32, 32))):
            for gaussian in (False, True):
                with self.subTest(backend=type(backend), gaussian=gaussian):
                    args = (
                        backend,
                        16 + offsets,
                        np.full((3, 5), 16),
                        vectors,
                        4,
                        blob_template(3, 6),
                        0.7,
                        gaussian,
                    )
                    serial = DiffractionSpotWorker(*args, max_workers=1)
                    parallel = DiffractionSpotWorker(*args, max_workers=2)
                    progress = []
                    parallel.progress.connect(
                        lambda completed, total: progress.append((completed, total))
                    )
                    serial.run()
                    parallel.run()
                    self.assertIsNone(serial.error)
                    self.assertIsNone(parallel.error)
                    np.testing.assert_array_equal(parallel.positions, serial.positions)
                    np.testing.assert_array_equal(parallel.scores, serial.scores)
                    self.assertEqual(progress[-1], (15, 15))
                    self.assertEqual(
                        [p[0] for p in progress], sorted(p[0] for p in progress)
                    )

    def test_parallel_worker_reports_process_failure(self):
        worker = DiffractionSpotWorker(
            np.ones((2, 1, 8, 8)),
            np.full((2, 1), np.nan),
            np.zeros((2, 1)),
            np.array([[0, 0]]),
            2,
            blob_template(2, 3),
            max_workers=2,
        )
        with self.assertLogs(level="ERROR"):
            worker.run()
        self.assertIn("center must contain two finite coordinates", worker.error)
        self.assertIsNone(worker.positions)

    def test_parallel_processes_run_from_qthread(self):
        yy, xx = np.indices((24, 24))
        image = 10 + 50 * np.exp(-((xx - 12) ** 2 + (yy - 12) ** 2) / 3)
        worker = DiffractionSpotWorker(
            np.broadcast_to(image, (2, 1, 24, 24)),
            np.full((2, 1), 12),
            np.full((2, 1), 12),
            np.array([[0, 0]]),
            4,
            blob_template(3, 6),
            max_workers=2,
        )
        loop = QEventLoop()
        worker.finished.connect(loop.quit)
        worker.start()
        QTimer.singleShot(20000, loop.quit)
        loop.exec_()
        finished = worker.wait(20000)
        self.assertTrue(finished, "parallel worker did not finish")
        self.assertIsNone(worker.error)
        np.testing.assert_allclose(worker.positions[:, 0, 0], [[12, 12], [12, 12]])

    def test_overlay_tracks_scan_and_ignores_missing_points(self):
        points = np.array([[[[5, 6], [np.nan, np.nan]], [[8, 9], [np.nan, np.nan]]]])
        frame = SimpleNamespace(
            scan_position=(0, 0),
            viewbox=SimpleNamespace(addItem=Mock(), removeItem=Mock()),
        )
        controller = SimpleNamespace(
            _spot_overlay=None,
            _spot_positions=points,
            _spot_dialog=None,
            Q_canvas=SimpleNamespace(canvas=frame, scale=2),
        )
        with patch(
            "TemCompanion.stem4d.pg.ScatterPlotItem", side_effect=[object(), object()]
        ) as scatter:
            PlotCanvas4D._show_diffraction_spots(controller)
            np.testing.assert_array_equal(scatter.call_args.kwargs["x"], [11])
            frame.scan_position = (0, 1)
            PlotCanvas4D._show_diffraction_spots(controller)
            np.testing.assert_array_equal(scatter.call_args.kwargs["y"], [19])
            frame.scan_position = None
            PlotCanvas4D._show_diffraction_spots(controller)
        self.assertIsNone(controller._spot_overlay)
        self.assertEqual(frame.viewbox.removeItem.call_count, 2)

    def test_interactive_basis_rois_sync_size_and_start_with_indexed_vectors(self):
        plot = pg.PlotWidget()
        self.addCleanup(plot.close)
        q_canvas = QWidget()
        self.addCleanup(q_canvas.close)
        frame = SimpleNamespace(
            center_offsetx=np.array([[2.0]]),
            center_offsety=np.array([[-1.0]]),
            scan_position=(0, 0),
            current_center_offset=lambda: (2, -1),
            selector=[],
            viewbox=plot.getViewBox(),
            current_img=np.zeros((64, 64)),
        )
        q_canvas.canvas = frame
        q_canvas.scale = 1
        q_canvas.buttons = {"ok": None, "cancel": None}
        q_canvas.toolbar = QToolBar(q_canvas)
        q_canvas.statusBar = SimpleNamespace(showMessage=Mock())

        def clear_selectors(**kwargs):
            if kwargs.get("selector", True):
                for selector in frame.selector:
                    frame.viewbox.removeItem(selector)
                frame.selector = []

        q_canvas.clean_up = Mock(side_effect=clear_selectors)
        q_canvas.point_detector = Mock(side_effect=clear_selectors)
        previous_positions = np.array([[[[12.0, 13.0]], [[14.0, 15.0]]]])
        controller = SpotController(
            Q_canvas=q_canvas,
            R_canvas=Mock(),
            Q_center=(32, 32),
            Q_size=(64, 64),
            _alignment_worker=None,
            _spot_worker=None,
            worker=None,
            _start_spot_worker=Mock(),
            _spot_dialog=None,
            _spot_regions=None,
            _spot_test_overlay=None,
            _spot_overlay=None,
            _spot_positions=previous_positions,
            _spot_test_active=False,
            _spot_mean=None,
            img_data=None,
        )
        rows, cols = np.indices((64, 64))
        controller.img_data = np.exp(-((cols - 34) ** 2 + (rows - 31) ** 2) / 2)[
            None, None
        ]
        for name in (
            "_spot_template",
            "_spot_parameters",
            "_clear_spot_test",
            "_update_spot_regions",
            "_test_spot_detection",
            "_proceed_spot_detection",
            "_finish_spot_dialog",
            "_show_diffraction_spots",
        ):
            setattr(
                controller, name, MethodType(getattr(PlotCanvas4D, name), controller)
            )
        controller._show_diffraction_spots()
        self.assertIsNotNone(controller._spot_overlay)
        action = QAction()
        for window in (controller.Q_canvas, controller.R_canvas):
            window.menuBar = Mock(return_value=SimpleNamespace(actions=lambda: []))
            window.toolbar = SimpleNamespace(actions=lambda: [])
        controller.Q_canvas.toolbar = SimpleNamespace(actions=lambda: [action])
        PlotCanvas4D.find_diffraction_spots(controller)
        self.assertFalse(action.isEnabled())
        self.assertIsNone(controller._spot_overlay)
        self.assertEqual(len(frame.selector), 2)
        dialog = controller._spot_dialog
        dialog.dipped_check.setChecked(False)
        self.addCleanup(dialog.close)
        self.assertEqual(len(controller._spot_regions.data), 25)
        dialog.extent.setValue(1)
        self.assertEqual(len(controller._spot_regions.data), 9)
        frame.selector[0].setSize((12, 12))
        self.assertEqual(frame.selector[1].size()[0], 12)
        self.assertEqual(controller._spot_regions.opts["size"], 12)
        frame.selector[0].setPos((38.5, 25.5))
        frame.selector[1].setPos((28.5, 35.5))
        region_xy = np.column_stack(
            (controller._spot_regions.data["x"], controller._spot_regions.data["y"])
        )
        self.assertTrue(np.any(np.all(np.isclose(region_xy, (44.5, 31.5)), axis=1)))
        self.assertTrue(np.any(np.all(np.isclose(region_xy, (34.5, 41.5)), axis=1)))
        yy, xx = np.indices((64, 64))
        frame.current_img = (
            10
            + 50 * np.exp(-((xx - 44) ** 2 + (yy - 31) ** 2) / 2)
            + 50 * np.exp(-((xx - 34) ** 2 + (yy - 41) ** 2) / 2)
        )
        buttons = {button.text(): button for button in dialog.findChildren(QPushButton)}
        buttons["Test current pattern"].click()
        self.assertIsNotNone(controller._spot_test_overlay)
        test_xy = np.column_stack(
            (
                controller._spot_test_overlay.data["x"],
                controller._spot_test_overlay.data["y"],
            )
        )
        self.assertTrue(
            np.any(np.all(np.isclose(test_xy, (44.5, 31.5), atol=0.05), axis=1))
        )
        self.assertTrue(
            np.any(np.all(np.isclose(test_xy, (34.5, 41.5), atol=0.05), axis=1))
        )
        controller._start_spot_worker.assert_not_called()
        dialog.threshold.setValue(7)
        self.assertIsNone(controller._spot_test_overlay)
        self.assertEqual(dialog.threshold_label.text(), "Minimum correlation: 0.07")
        buttons["Test current pattern"].click()
        dialog.gaussian_check.setChecked(True)
        self.assertIsNone(controller._spot_test_overlay)
        with patch(
            "TemCompanion.stem4d.find_diffraction_spots", wraps=find_diffraction_spots
        ) as detect:
            buttons["Test current pattern"].click()
        self.assertEqual(detect.call_args.args[-3:], (0.07, True, False))
        original_vectors = controller._spot_parameters(frame.selector, 1)[1]
        frame.center_offsetx = np.array([[2.0, 3.5]])
        frame.center_offsety = np.array([[-1.0, 1.0]])
        frame.current_center_offset = lambda: (
            frame.center_offsetx[frame.scan_position],
            frame.center_offsety[frame.scan_position],
        )
        new_image = np.roll(frame.current_img, 2, axis=0)
        controller.img_data = np.stack((frame.current_img, new_image))[None, ...]
        q_canvas.pvmin, q_canvas.pvmax = 0, 100
        frame.update_img = Mock(
            side_effect=lambda img, **kwargs: setattr(frame, "current_img", img)
        )
        scan_selector = SimpleNamespace(
            pos=lambda: pg.Point(1, 0), size=lambda: pg.Point(1, 1)
        )
        controller.R_canvas.canvas = SimpleNamespace(selector=[scan_selector])
        controller.R_canvas.scale = 1
        PlotCanvas4D.update_point_detector_virtualimg(controller)
        self.assertIs(controller._spot_dialog, dialog)
        self.assertIsNone(controller._spot_test_overlay)
        np.testing.assert_allclose(
            controller._spot_parameters(frame.selector, 1)[1], original_vectors
        )
        self.assertEqual((dialog.extent.value(), dialog.threshold.value()), (1, 7))
        with patch(
            "TemCompanion.stem4d.find_diffraction_spots", wraps=find_diffraction_spots
        ) as detect:
            buttons["Test current pattern"].click()
        np.testing.assert_array_equal(detect.call_args.args[0], new_image)
        np.testing.assert_allclose(detect.call_args.args[1], (35.5, 33))
        np.testing.assert_allclose(detect.call_args.args[2], original_vectors)
        selected_rois = frame.selector.copy()
        controller._start_spot_worker.return_value = False
        buttons["Find all"].click()
        self.assertIs(controller._spot_dialog, dialog)
        controller._start_spot_worker.return_value = True
        buttons["Find all"].click()
        args = controller._start_spot_worker.call_args.args
        self.assertEqual(args[1:], (1, 0.07, True, False, False))
        self.assertEqual(args[0], selected_rois)
        self.assertIsNone(controller._spot_dialog)
        self.assertIsNone(controller._spot_regions)
        self.assertEqual(frame.selector, [])
        self.assertIs(controller._spot_positions, previous_positions)
        self.assertIsNotNone(controller._spot_overlay)

        PlotCanvas4D.find_diffraction_spots(controller)
        dialog = controller._spot_dialog
        dialog.reject()
        self.assertIsNone(controller._spot_regions)
        self.assertIsNone(controller._spot_test_overlay)
        self.assertEqual(frame.selector, [])
        self.assertIs(controller._spot_positions, previous_positions)
        self.assertIsNotNone(controller._spot_overlay)
        self.assertTrue(action.isEnabled())

    def test_selecting_another_mode_closes_spot_dialog(self):
        dialog = SimpleNamespace(reject=Mock())
        canvas = DiffractionCanvas.__new__(DiffractionCanvas)
        QMainWindow.__init__(canvas)
        self.addCleanup(canvas.deleteLater)
        canvas.master_handle = SimpleNamespace(_spot_dialog=dialog)
        with patch("TemCompanion.stem4d.PlotCanvas.clean_up") as cleanup:
            DiffractionCanvas.clean_up(canvas, selector=True, buttons=True)
        cleanup.assert_called_once_with(
            selector=True, buttons=True, modes=False, status_bar=False
        )
        dialog.reject.assert_called_once()

    def test_changing_scan_position_preserves_spot_dialog_and_vectors(self):
        plot = pg.PlotWidget()
        self.addCleanup(plot.close)
        dialog = SimpleNamespace(reject=Mock(), extent=SimpleNamespace(value=lambda: 1))
        position = [pg.Point(0, 0)]
        selector = SimpleNamespace(pos=lambda: position[0], size=lambda: pg.Point(1, 1))
        offsets_x = np.array([[2.0, -0.5]])
        offsets_y = np.array([[-1.0, 2.0]])
        rois = [pg.CircleROI((38.5, 28.5), 3), pg.CircleROI((28.5, 38.5), 3)]
        for roi in rois:
            plot.getViewBox().addItem(roi)
        frame = SimpleNamespace(
            scan_position=(0, 0),
            selector=rois,
            viewbox=plot.getViewBox(),
        )
        frame.current_center_offset = lambda: (
            offsets_x[frame.scan_position],
            offsets_y[frame.scan_position],
        )
        frame.update_img = Mock(
            side_effect=lambda img, **kwargs: setattr(frame, "current_img", img)
        )
        controller = SpotController(
            R_canvas=SimpleNamespace(
                canvas=SimpleNamespace(selector=[selector]), scale=1
            ),
            Q_canvas=SimpleNamespace(
                canvas=frame,
                pvmin=0,
                pvmax=100,
                scale=1,
                statusBar=SimpleNamespace(showMessage=Mock()),
            ),
            Q_center=(32, 32),
            img_data=np.arange(32).reshape(1, 2, 4, 4),
            _spot_dialog=dialog,
            _spot_selectors=rois,
            _spot_regions=None,
            _spot_test_overlay=pg.ScatterPlotItem(),
            _spot_test_active=True,
            _spot_worker=None,
            _show_diffraction_spots=Mock(),
        )
        for name in ("_spot_parameters", "_clear_spot_test", "_update_spot_regions"):
            setattr(
                controller, name, MethodType(getattr(PlotCanvas4D, name), controller)
            )
        plot.getViewBox().addItem(controller._spot_test_overlay)
        _, vectors_before, _, radius_before = controller._spot_parameters(rois, 1)
        PlotCanvas4D.update_point_detector_virtualimg(controller)
        dialog.reject.assert_not_called()
        self.assertIsNotNone(controller._spot_test_overlay)
        position[0] = pg.Point(1, 0)
        PlotCanvas4D.update_point_detector_virtualimg(controller)
        dialog.reject.assert_not_called()
        self.assertIs(controller._spot_dialog, dialog)
        self.assertEqual(frame.scan_position, (0, 1))
        np.testing.assert_array_equal(frame.current_img, controller.img_data[0, 1])
        self.assertIsNone(controller._spot_test_overlay)
        _, vectors_after, _, radius_after = controller._spot_parameters(rois, 1)
        np.testing.assert_allclose(vectors_after, vectors_before)
        self.assertEqual(radius_after, radius_before)
        self.assertEqual(len(controller._spot_regions.data), 9)

        position[0] = pg.Point(0, 0)
        PlotCanvas4D.update_point_detector_virtualimg(controller)
        np.testing.assert_allclose(
            controller._spot_parameters(rois, 1)[1], vectors_before
        )
        offsets_x[:] = 0
        offsets_y[:] = 0
        positions_before = [pg.Point(roi.pos()) for roi in rois]
        position[0] = pg.Point(1, 0)
        PlotCanvas4D.update_point_detector_virtualimg(controller)
        self.assertEqual([roi.pos() for roi in rois], positions_before)
        self.assertIs(controller._spot_dialog, dialog)

    def test_region_preview_uses_scaled_pixel_centers_and_radius(self):
        viewbox = SimpleNamespace(addItem=Mock(), removeItem=Mock())
        controller = SimpleNamespace(
            _spot_regions=None,
            _clear_spot_test=Mock(),
            _spot_parameters=Mock(
                return_value=(
                    np.array([32.0, 31.0]),
                    np.array([[10.0, 0.0], [0.0, 10.0]]),
                    np.array([[1, 0], [0, 1]]),
                    3.0,
                )
            ),
            Q_canvas=SimpleNamespace(canvas=SimpleNamespace(viewbox=viewbox), scale=2),
        )
        dialog = SimpleNamespace(extent=SimpleNamespace(value=lambda: 1))
        PlotCanvas4D._update_spot_regions(controller, [], dialog)
        np.testing.assert_array_equal(controller._spot_regions.data["x"], [85, 65])
        np.testing.assert_array_equal(controller._spot_regions.data["y"], [63, 83])
        self.assertEqual(controller._spot_regions.opts["size"], 12)

    def test_worker_starts_with_selected_basis_relative_to_calibrated_center(self):
        centers_x = np.array([[2.0, 3.0]])
        centers_y = np.array([[-1.0, 0.0]])
        frame = SimpleNamespace(
            center_offsetx=centers_x,
            center_offsety=centers_y,
            scan_position=(0, 0),
            current_center_offset=lambda: (2, -1),
        )
        selectors = [
            SimpleNamespace(
                pos=lambda: QPointF(40.5, 28.5), size=lambda: pg.Point(6, 6)
            ),
            SimpleNamespace(
                pos=lambda: QPointF(31.5, 38.5), size=lambda: pg.Point(6, 6)
            ),
        ]
        frame.selector = selectors
        canvas = SimpleNamespace(
            canvas=frame,
            scale=1,
            point_detector=Mock(),
            progressBar=Mock(),
            toggle_progress_bar=Mock(),
            setEnabled=Mock(),
            spot_progress=Mock(),
            spot_finished=Mock(),
            statusBar=SimpleNamespace(showMessage=Mock()),
        )
        controller = SimpleNamespace(
            Q_canvas=canvas,
            R_canvas=SimpleNamespace(setEnabled=Mock()),
            Q_center=(32, 32),
            img_data=np.zeros((1, 2, 64, 64)),
            _spot_worker=None,
        )
        controller._spot_parameters = lambda *args: PlotCanvas4D._spot_parameters(
            controller, *args
        )
        controller._spot_template = Mock(return_value=blob_template(4, 5))
        with patch("TemCompanion.stem4d.DiffractionSpotWorker") as worker:
            PlotCanvas4D._start_spot_worker(controller, selectors, 1, 0.7, True)
        args = worker.call_args.args
        np.testing.assert_array_equal(args[1], [[34, 35]])
        np.testing.assert_array_equal(args[2], [[31, 32]])
        np.testing.assert_allclose(args[3][7], [9, 0])
        np.testing.assert_allclose(args[3][5], [0, 10])
        self.assertEqual(args[4], 3)
        self.assertIs(args[5], controller._spot_template.return_value)
        self.assertEqual(args[6:], (0.7, True, False))
        np.testing.assert_array_equal(worker.return_value.indices[7], [1, 0])
        worker.return_value.start.assert_called_once()

    def test_missing_scan_position_is_reported_before_starting(self):
        frame = SimpleNamespace(
            center_offsetx=None,
            center_offsety=None,
            scan_position=None,
            selector=[],
        )
        controller = SimpleNamespace(Q_canvas=SimpleNamespace(canvas=frame))
        controller._spot_parameters = lambda *args: PlotCanvas4D._spot_parameters(
            controller, *args
        )
        controller._spot_template = Mock(return_value=blob_template(4, 5))
        with patch("TemCompanion.stem4d.QMessageBox.warning") as warning:
            PlotCanvas4D._start_spot_worker(controller, [], 1)
        self.assertIn("scan position", warning.call_args.args[2])

    def test_background_worker_applies_and_displays_indexed_spots(self):
        yy, xx = np.indices((64, 64))
        image = 10 + 50 * np.exp(-((xx - 42) ** 2 + (yy - 32) ** 2) / 2)
        image += 50 * np.exp(-((xx - 32) ** 2 + (yy - 42) ** 2) / 2)
        q_canvas = SpotReceiver()
        self.addCleanup(q_canvas.close)
        frame = SimpleNamespace(
            center_offsetx=np.zeros((1, 1)),
            center_offsety=np.zeros((1, 1)),
            scan_position=(0, 0),
            current_center_offset=lambda: (0, 0),
            viewbox=SimpleNamespace(addItem=Mock(), removeItem=Mock()),
        )
        selectors = [
            SimpleNamespace(
                pos=lambda: QPointF(38.5, 28.5), size=lambda: pg.Point(8, 8)
            ),
            SimpleNamespace(
                pos=lambda: QPointF(28.5, 38.5), size=lambda: pg.Point(8, 8)
            ),
        ]
        frame.selector = selectors
        q_canvas.canvas, q_canvas.scale = frame, 1
        controller = SimpleNamespace(
            Q_canvas=q_canvas,
            R_canvas=QWidget(),
            Q_center=(32, 32),
            img_data=image[None, None],
            _spot_worker=None,
            _spot_overlay=None,
            _spot_positions=None,
            _spot_scores=None,
            _spot_indices=None,
            _spot_dialog=None,
        )
        controller._spot_template = Mock(return_value=blob_template(2, 5))
        self.addCleanup(controller.R_canvas.close)
        q_canvas.controller = controller
        controller.clear_diffraction_spots = (
            lambda: PlotCanvas4D.clear_diffraction_spots(controller)
        )
        controller._show_diffraction_spots = (
            lambda: PlotCanvas4D._show_diffraction_spots(controller)
        )
        controller._spot_parameters = lambda *args: PlotCanvas4D._spot_parameters(
            controller, *args
        )
        PlotCanvas4D._start_spot_worker(controller, selectors, 1)
        QTimer.singleShot(5000, q_canvas.loop.quit)
        q_canvas.loop.exec_()
        self.assertIsNone(controller._spot_worker)
        self.assertIsNotNone(controller._spot_overlay)
        for index, expected in (((1, 0), (42, 32)), ((0, 1), (32, 42))):
            spot = np.flatnonzero(np.all(controller._spot_indices == index, axis=1))[0]
            np.testing.assert_allclose(controller._spot_positions[0, 0, spot], expected)
        self.assertTrue(q_canvas.isEnabled())


if __name__ == "__main__":
    unittest.main()
