from PyQt5.QtWidgets import (
    QAction,
    QToolBar,
    QFileDialog,
    QDialog,
    QApplication,
    QMessageBox,
)
from PyQt5.QtCore import Qt, QRectF, QSize, QPointF, QThread, pyqtSignal
from PyQt5.QtGui import QIcon

import pyqtgraph as pg

import numpy as np
import dask.array as da
import os
import sys
import pickle
import json
import logging
import multiprocessing
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from rsciio.usid import file_writer as usid_writer

from .canvas import PlotCanvas, Worker
from .GPA import create_mask
from .DPC import reconstruct_iDPC, reconstruct_dDPC
from .functions import getDirectory, getFileNameType, save_as_tif16, save_with_pil
from .stem4d_functions import (
    get_origin_single_dp,
    get_origins,
    fit_origins_plane,
    generate_vector_pattern,
    find_diffraction_spots,
    find_diffraction_spots_batch,
    center_template,
    match_origins,
    make_template,
    spot_template,
    dipped_spot_template,
    calculate_strain_maps,
    shifted_detector_reduction,
    shifted_diffraction_mean,
    sigmoid_probe_template,
    subpixel_shifted_diffraction_mean,
    shifted_point_detector,
)
from .UI_elements import (
    MainFrameCanvas,
    RemoveNaNDialog,
    AlignDiffractionDialog,
    FindDiffractionSpotsDialog,
    StrainReferenceDialog,
)


def _reject_strain_dialog(master):
    dialog = getattr(master, "_strain_dialog", None)
    if dialog is not None:
        dialog.reject()


def _block_canvas_actions(master):
    """Disable the 4D-STEM menu and toolbar actions while a dialog is open."""
    blocked = []
    for canvas in (master.Q_canvas, master.R_canvas):
        actions = canvas.menuBar().actions() + canvas.toolbar.actions()
        while actions:
            action = actions.pop()
            if action.menu() is not None:
                actions.extend(action.menu().actions())
            elif action.isEnabled():
                action.setEnabled(False)
                blocked.append(action)
    master._blocked_actions = blocked


def _restore_canvas_actions(master):
    for action in getattr(master, "_blocked_actions", []):
        action.setEnabled(True)
    master._blocked_actions = []


def _center_offsets(frame, scan_shape):
    """Calibrated center offsets, or zeros (pattern center) if not calibrated."""
    if frame.center_offsetx is None or frame.center_offsety is None:
        return np.zeros(scan_shape), np.zeros(scan_shape)
    return frame.center_offsetx, frame.center_offsety


class DiffractionSpotWorker(QThread):
    progress = pyqtSignal(int, int)

    def __init__(
        self,
        data,
        centers_x,
        centers_y,
        vectors,
        radius,
        template,
        min_correlation=0.5,
        apply_gaussian=False,
        match_edges=False,
        max_workers=None,
        use_dipped=False,
    ):
        super().__init__()
        self.data = data
        self.centers_x, self.centers_y = centers_x, centers_y
        self.vectors = vectors
        self.radius = radius
        self.template = template
        self.min_correlation = min_correlation
        self.apply_gaussian = apply_gaussian
        self.match_edges = match_edges
        self.use_dipped = use_dipped
        self.max_workers = max_workers
        self.positions = None
        self.scores = None
        self.error = None

    def run(self):
        try:
            ny, nx = self.data.shape[:2]
            positions = np.full((ny, nx, len(self.vectors), 2), np.nan)
            scores = np.full((ny, nx, len(self.vectors)), np.nan)
            frame_bytes = int(np.prod(self.data.shape[2:])) * self.data.dtype.itemsize
            batch_size = max(1, min(16, 8 * 1024 * 1024 // max(frame_bytes, 1)))
            task_count = ny * ((nx + batch_size - 1) // batch_size)
            if self.max_workers is not None:
                workers = self.max_workers
            else:
                workers = max(1, (os.cpu_count() or 1) - 1)
            if workers < 1:
                raise ValueError("max_workers must be positive")
            workers = min(workers, task_count)
            if sys.platform == "win32":
                workers = min(workers, 61)

            def batches():
                for y in range(ny):
                    for x in range(0, nx, batch_size):
                        end = min(x + batch_size, nx)
                        batch = self.data[y, x:end]
                        if hasattr(batch, "compute"):
                            batch = batch.compute()
                        yield y, x, end, np.asarray(batch)

            def arguments(y, x, end, batch):
                return (
                    batch,
                    self.centers_x[y, x:end],
                    self.centers_y[y, x:end],
                    self.vectors,
                    self.radius,
                    self.template,
                    self.min_correlation,
                    self.apply_gaussian,
                    self.match_edges,
                    self.use_dipped,
                )

            completed = 0
            if workers <= 1:
                for y, x, end, batch in batches():
                    positions[y, x:end], scores[y, x:end] = (
                        find_diffraction_spots_batch(*arguments(y, x, end, batch))
                    )
                    completed += end - x
                    self.progress.emit(completed, ny * nx)
            else:
                with ProcessPoolExecutor(
                    max_workers=workers, mp_context=multiprocessing.get_context("spawn")
                ) as executor:
                    pending = {}

                    def collect_completed():
                        nonlocal completed
                        done, _ = wait(pending, return_when=FIRST_COMPLETED)
                        for future in done:
                            row, start, stop = pending.pop(future)
                            positions[row, start:stop], scores[row, start:stop] = (
                                future.result()
                            )
                            completed += stop - start
                            self.progress.emit(completed, ny * nx)

                    for y, x, end, batch in batches():
                        future = executor.submit(
                            find_diffraction_spots_batch, *arguments(y, x, end, batch)
                        )
                        pending[future] = (y, x, end)
                        if len(pending) >= 2 * workers:
                            collect_completed()
                    while pending:
                        collect_completed()
            self.positions, self.scores = positions, scores
        except Exception as exc:
            logging.exception("Diffraction spot detection failed")
            self.error = str(exc) or type(exc).__name__
        finally:
            self.data = None


class DiffractionAlignmentWorker(QThread):
    progress = pyqtSignal(int, int)
    fitting = pyqtSignal()

    def __init__(
        self,
        data,
        region,
        threshold,
        batch_rows,
        fit_plane,
        offset_x=None,
        offset_y=None,
        apply_gaussian=False,
        use_sigmoid=False,
        match_edges=False,
        synthetic_probe=False,
        synthetic_radius=None,
        probe_region=None,
    ):
        super().__init__()
        self.data = data
        self.region = region
        self.threshold = threshold
        self.batch_rows = batch_rows
        self.fit_plane = fit_plane
        self.offset_x = offset_x
        self.offset_y = offset_y
        self.apply_gaussian = apply_gaussian
        self.use_sigmoid = use_sigmoid
        self.match_edges = match_edges
        self.synthetic_probe = synthetic_probe
        self.synthetic_radius = synthetic_radius
        self.probe_region = probe_region
        self.origins = None
        self.probe = None
        self.probe_radius = None
        self.error = None
        self.fallback_count = 0  # patterns using CoM after a failed match

    def run(self):
        try:
            self.progress.emit(0, self.data.shape[0] * self.data.shape[1])
            rough = get_origins(
                self.data,
                self.region,
                self.threshold,
                self.batch_rows,
                progress_callback=self.progress.emit,
                offset_x=self.offset_x,
                offset_y=self.offset_y,
                apply_gaussian=self.apply_gaussian,
            )
            if not all(np.isfinite(axis).all() for axis in rough):
                raise ValueError(
                    "Some diffraction patterns have no valid detected center."
                )
            template, search_radius, self.probe, self.probe_radius = center_template(
                self.data,
                self.region,
                self.threshold,
                self.offset_x,
                self.offset_y,
                self.apply_gaussian,
                match_edges=self.match_edges,
                use_sigmoid=self.use_sigmoid,
                origins=rough,
                synthetic_probe=self.synthetic_probe,
                synthetic_radius=self.synthetic_radius,
                probe_region=self.probe_region,
            )
            matched = match_origins(
                self.data,
                template,
                search_radius,
                *rough,
                apply_gaussian=self.apply_gaussian,
                match_edges=self.match_edges,
                batch_rows=self.batch_rows,
                progress_callback=self.progress.emit,
            )
            failed = ~np.isfinite(matched).all(axis=0)
            self.fallback_count = int(failed.sum())
            origins = tuple(
                np.where(failed, rough_axis, matched_axis)
                for rough_axis, matched_axis in zip(rough, matched)
            )
            if self.fit_plane:
                self.fitting.emit()
                origins = fit_origins_plane(origins)
            if not all(np.isfinite(axis).all() for axis in origins):
                raise ValueError("The fitted diffraction centers are not finite.")
            self.origins = origins
        except Exception as exc:
            logging.exception("Diffraction center calibration failed")
            self.error = str(exc) or type(exc).__name__
        finally:
            self.data = None


class DiffractionFrameCanvas(MainFrameCanvas):
    def __init__(self, data, parent=None):
        self.scan_position = (parent.R_size[0] // 2, parent.R_size[1] // 2)
        self.center_offsetx = None
        self.center_offsety = None
        self.center_probe = None
        self.center_probe_radius = None
        super().__init__(data, parent=parent)

    def current_center_offset(self):
        if self.scan_position is None or self.center_offsetx is None:
            return 0.0, 0.0
        y, x = self.scan_position
        return self.center_offsetx[y, x], self.center_offsety[y, x]

    def custom_auto_range(self):
        if self.scan_position is None or self.center_offsetx is None:
            super().custom_auto_range()
            return
        offset_x, offset_y = self.current_center_offset()
        scale = self.parent().scale
        super().custom_auto_range(
            offset_x=np.rint(offset_x) * scale,
            offset_y=np.rint(offset_y) * scale,
        )

    def clear_center_offsets(self):
        self.center_offsetx = None
        self.center_offsety = None
        self.center_probe = None
        self.center_probe_radius = None
        master = getattr(self.parent(), "master_handle", None)
        if master is not None:
            if getattr(master, "_spot_dialog", None) is not None:
                master._spot_dialog.reject()
            master.clear_diffraction_spots()
        self.custom_auto_range()


class DiffractionCanvas(PlotCanvas):
    def __init__(self, img4d, master_handle, parent=None):
        self.img4d = img4d  # Store the image dict with 4D data
        # Reformat the 4D image dict to fit the PlotCanvas class
        self.R_size = img4d["data"].shape[0], img4d["data"].shape[1]
        self.Q_size = img4d["data"].shape[2], img4d["data"].shape[3]
        q_img_data = img4d["data"][self.R_size[0] // 2, self.R_size[1] // 2, :, :]
        if hasattr(q_img_data, "compute"):
            q_img_data = (
                q_img_data.compute()
            )  # Compute the dask array if it's lazy-loaded
        q_img = {
            "data": q_img_data,
            "metadata": img4d["metadata"],
            "axes": [img4d["axes"][2], img4d["axes"][3]],
        }
        if "original_metadata" in img4d.keys():
            q_img["original_metadata"] = img4d["original_metadata"]
        super().__init__(
            q_img,
            parent=parent,
            canvas_type=DiffractionFrameCanvas,
        )
        self.pvmin = self.attribute.get("4dstem_pvmin", 0.1)
        self.pvmax = self.attribute.get("4dstem_pvmax", 99)
        self.canvas.update_img(
            q_img_data, pvmin=self.pvmin, pvmax=self.pvmax
        )  # Update the image with the specified pvmin and pvmax for 4D-STEM diffraction
        # Store the PlotCanvas4D object as the master handle to allow communication between the diffraction canvas and the virtual image canvas
        self.master_handle = master_handle
        self.setWindowTitle("Diffraction")

    def display_coordinates(self, x, y):
        offset_x, offset_y = self.canvas.current_center_offset()
        return x - offset_x * self.scale, y - offset_y * self.scale

    def clean_up(self, selector=False, buttons=False, modes=False, status_bar=False):
        if selector:
            _reject_strain_dialog(getattr(self, "master_handle", None))
        super().clean_up(
            selector=selector, buttons=buttons, modes=modes, status_bar=status_bar
        )
        master = getattr(self, "master_handle", None)
        dialog = getattr(master, "_spot_dialog", None)
        if selector and dialog is not None:
            dialog.reject()

    def closeEvent(self, event):
        if (
            self.master_handle._alignment_worker is not None
            or getattr(self.master_handle, "_spot_worker", None) is not None
        ):
            self.statusBar.showMessage("Wait for diffraction analysis to finish.")
            event.ignore()
            return
        if self.master_handle._spot_dialog is not None:
            self.master_handle._spot_dialog.reject()
        _reject_strain_dialog(self.master_handle)
        self.parent().preview_dict.pop(self.canvas.canvas_name, None)
        R_canvas_name = self.master_handle.R_canvas.canvas.canvas_name
        if R_canvas_name in self.parent().preview_dict:
            self.parent().preview_dict[
                R_canvas_name
            ].close()  # Close the virtual image canvas if it's still open
            self.parent().preview_dict.pop(R_canvas_name, None)
        self.master_handle.teardown()
        self.master_handle = None  # Remove reference to master handle to allow garbage collection of the virtual image canvas if it's still open

    def alignment_finished(self):
        self.master_handle._alignment_finished()

    def alignment_progress(self, completed, total):
        if self.progressBar.maximum() != total:
            self.progressBar.setRange(0, total)
        self.progressBar.setValue(completed)
        self.statusBar.showMessage(
            f"Calculating diffraction centers: {completed}/{total} patterns"
        )

    def alignment_fitting(self):
        self.progressBar.setRange(0, 0)
        self.statusBar.showMessage("Fitting diffraction center planes...")

    def spot_progress(self, completed, total):
        self.progressBar.setValue(completed)
        self.statusBar.showMessage(
            f"Finding diffraction spots: {completed}/{total} patterns"
        )

    def spot_finished(self):
        self.master_handle._spot_finished()

    def create_menubar(self):
        menubar = self.menuBar()
        # menubar.clear()  # Clear existing menu items if any

        # File menu and actions
        file_menu = menubar.addMenu("&File")
        save_action = QAction("&Save as", self)
        save_action.setShortcut("ctrl+s")
        save_action.triggered.connect(self.save_figure)
        file_menu.addAction(save_action)
        copy_action = QAction("&Copy Image to Clipboard", self)
        copy_action.setShortcut("ctrl+alt+c")
        copy_action.triggered.connect(self.copy_img)
        file_menu.addAction(copy_action)
        copy_img_action = QAction("&New Image from Display", self)
        copy_img_action.triggered.connect(self.new_img_from_display)
        file_menu.addAction(copy_img_action)
        imagesetting_action = QAction("&Image Settings", self)
        imagesetting_action.setShortcut("ctrl+o")
        imagesetting_action.triggered.connect(self.image_settings)
        file_menu.addAction(imagesetting_action)
        close_action = QAction("&Close", self)
        close_action.setShortcut("ctrl+x")
        close_action.triggered.connect(self.close)
        file_menu.addAction(close_action)
        close_all_action = QAction("&Close all", self)
        close_all_action.setShortcut("ctrl+shift+x")
        close_all_action.triggered.connect(self.close_all)
        file_menu.addAction(close_all_action)

        # Edit menu and actions
        edit_menu = menubar.addMenu("&Process")
        crop_action = QAction("&Crop", self)
        crop_action.setShortcut("ctrl+shift+c")
        crop_action.triggered.connect(self.crop)
        edit_menu.addAction(crop_action)

        fliplr_action = QAction("Flip horizontal", self)
        fliplr_action.triggered.connect(self.flip_horizontal)
        edit_menu.addAction(fliplr_action)
        flipud_action = QAction("Flip vertical", self)
        flipud_action.triggered.connect(self.flip_vertical)
        edit_menu.addAction(flipud_action)
        remove_nan_action = QAction("Remove bad pixels", self)
        remove_nan_action.triggered.connect(self.remove_nan)
        edit_menu.addAction(remove_nan_action)

        # Analyze menu and actions
        analyze_menu = menubar.addMenu("&Analyze")
        calibrate_center_action = QAction("Calibrate Center", self)
        calibrate_center_action.triggered.connect(self.calibrate_center)
        analyze_menu.addAction(calibrate_center_action)
        find_spots_action = QAction("Find Diffraction Spots", self)
        find_spots_action.triggered.connect(
            lambda: self.master_handle.find_diffraction_spots()
        )
        analyze_menu.addAction(find_spots_action)
        clear_spots_action = QAction("Clear Diffraction Spots", self)
        clear_spots_action.triggered.connect(
            lambda: self.master_handle.clear_diffraction_spots()
        )
        analyze_menu.addAction(clear_spots_action)
        strain_action = QAction("Get Strain Map", self)
        strain_action.triggered.connect(lambda: self.master_handle.get_strain_map())
        analyze_menu.addAction(strain_action)
        setscale_action = QAction("Set Scale", self)
        setscale_action.triggered.connect(self.setscale)
        analyze_menu.addAction(setscale_action)
        measure_action = QAction("Measure", self)
        measure_action.triggered.connect(self.measure)
        analyze_menu.addAction(measure_action)
        measure_angle_action = QAction("Measure Angle", self)
        measure_angle_action.triggered.connect(self.measure_angle)
        analyze_menu.addAction(measure_angle_action)
        measure_fft_action = QAction("Measure Diffraction/FFT", self)
        measure_fft_action.triggered.connect(self.measure_fft)
        analyze_menu.addAction(measure_fft_action)
        lineprofile_action = QAction("Line Profile", self)
        lineprofile_action.triggered.connect(self.lineprofile)
        analyze_menu.addAction(lineprofile_action)
        radial_integration_action = QAction("Radial Integration", self)
        radial_integration_action.triggered.connect(self.radial_integration)
        analyze_menu.addAction(radial_integration_action)

        # Detector menu and actions
        detector_menu = menubar.addMenu("&Detector")
        point_action = QAction("Point", self)
        point_action.setShortcut("ctrl+shift+p")
        point_action.triggered.connect(self.point_detector)
        detector_menu.addAction(point_action)

        circle_action = QAction("Circle", self)
        circle_action.setShortcut("ctrl+shift+o")
        circle_action.triggered.connect(self.circle_detector)
        detector_menu.addAction(circle_action)

        annular_action = QAction("Annular", self)
        annular_action.setShortcut("ctrl+shift+a")
        annular_action.triggered.connect(self.annular_detector)
        detector_menu.addAction(annular_action)

        dpc_menu = detector_menu.addMenu("DPC")
        dpc_action = QAction("DPC", self)
        dpc_action.triggered.connect(self.dpc)
        dpc_menu.addAction(dpc_action)
        idpc_action = QAction("iDPC", self)
        idpc_action.triggered.connect(self.idpc)
        dpc_menu.addAction(idpc_action)
        ddpc_action = QAction("dDPC", self)
        ddpc_action.triggered.connect(self.ddpc)
        dpc_menu.addAction(ddpc_action)

        com_menu = detector_menu.addMenu("CoM")
        com_action = QAction("CoM", self)
        com_action.triggered.connect(self.com)
        com_menu.addAction(com_action)
        icom_action = QAction("iCoM", self)
        icom_action.triggered.connect(self.icom)
        com_menu.addAction(icom_action)
        dcom_action = QAction("dCoM", self)
        dcom_action.triggered.connect(self.dcom)
        com_menu.addAction(dcom_action)

        # Info menu
        info_menu = menubar.addMenu("&Info")
        info_action = QAction("&Image Info", self)
        info_action.setShortcut("ctrl+i")
        info_action.triggered.connect(self.show_info)
        info_menu.addAction(info_action)
        about_action = QAction("About", self)
        about_action.triggered.connect(self.parent().show_about)
        info_menu.addAction(about_action)

        self.menubar = menubar

    def create_toolbar(self):
        # self.toolbar.clear()  # Close existing toolbar if any

        self.toolbar = QToolBar("Diffraction Toolbar")
        self.toolbar.setIconSize(QSize(16, 16))
        self.toolbar.setToolButtonStyle(Qt.ToolButtonIconOnly)
        self.toolbar.layout().setSpacing(0)  # Sets spacing between items
        self.addToolBar(self.toolbar)

        # Add actions to the toolbar
        home_icon = os.path.join(self.wkdir, "icons/home.png")
        home_action = QAction(QIcon(home_icon), "Home", self)
        home_action.setStatusTip("Auto scale to fit the window")
        home_action.triggered.connect(self.canvas.custom_auto_range)
        self.toolbar.addAction(home_action)

        self.toolbar.addSeparator()

        save_icon = os.path.join(self.wkdir, "icons/save.png")
        save_action = QAction(QIcon(save_icon), "Save", self)
        save_action.setStatusTip("Save the current image")
        save_action.triggered.connect(self.save_figure)
        self.toolbar.addAction(save_action)

        copy_icon = os.path.join(self.wkdir, "icons/copy.png")
        copy_action = QAction(QIcon(copy_icon), "Copy", self)
        copy_action.setStatusTip("Copy the current image")
        copy_action.triggered.connect(self.copy_img)
        self.toolbar.addAction(copy_action)

        setting_icon = os.path.join(self.wkdir, "icons/settings.png")
        setting_action = QAction(QIcon(setting_icon), "Settings", self)
        setting_action.setStatusTip("Open settings")
        setting_action.triggered.connect(self.image_settings)
        self.toolbar.addAction(setting_action)

        self.toolbar.addSeparator()

        crop_icon = os.path.join(self.wkdir, "icons/crop.png")
        crop_action = QAction(QIcon(crop_icon), "Crop", self)
        crop_action.setStatusTip("Crop the diffraction patterns")
        crop_action.triggered.connect(self.crop)
        self.toolbar.addAction(crop_action)

        measure_icon = os.path.join(self.wkdir, "icons/measure.png")
        measure_action = QAction(QIcon(measure_icon), "Measure", self)
        measure_action.setStatusTip("Measure distance and angle")
        measure_action.triggered.connect(self.measure)
        self.toolbar.addAction(measure_action)

        measure_angle_icon = os.path.join(self.wkdir, "icons/angle.png")
        measure_angle_action = QAction(QIcon(measure_angle_icon), "Measure Angle", self)
        measure_angle_action.setStatusTip("Measure angle from three points")
        measure_angle_action.triggered.connect(self.measure_angle)
        self.toolbar.addAction(measure_angle_action)

        measurefft_icon = os.path.join(self.wkdir, "icons/measure_fft.png")
        measurefft_action = QAction(QIcon(measurefft_icon), "Measure FFT", self)
        measurefft_action.setStatusTip("Measure distance and angle in Diffraction/FFT")
        measurefft_action.triggered.connect(self.measure_fft)
        self.toolbar.addAction(measurefft_action)

        lineprofile_icon = os.path.join(self.wkdir, "icons/lineprofile.png")
        lineprofile_action = QAction(QIcon(lineprofile_icon), "Line Profile", self)
        lineprofile_action.setStatusTip("Extract line profile")
        lineprofile_action.triggered.connect(self.lineprofile)
        self.toolbar.addAction(lineprofile_action)

        self.toolbar.addSeparator()

        point_detector_icon = os.path.join(self.wkdir, "icons/point_detector.png")
        point_detector_action = QAction(
            QIcon(point_detector_icon), "Point Detector", self
        )
        point_detector_action.setStatusTip("Add a point detector for the virtual image")
        point_detector_action.triggered.connect(self.point_detector)
        self.toolbar.addAction(point_detector_action)

        circle_detector_icon = os.path.join(self.wkdir, "icons/circle_detector.png")
        circle_detector_action = QAction(
            QIcon(circle_detector_icon), "Circle Detector", self
        )
        circle_detector_action.setStatusTip(
            "Add a circle detector for the virtual image"
        )
        circle_detector_action.triggered.connect(self.circle_detector)
        self.toolbar.addAction(circle_detector_action)

        annular_detector_icon = os.path.join(self.wkdir, "icons/annular_detector.png")
        annular_detector_action = QAction(
            QIcon(annular_detector_icon), "Annular Detector", self
        )
        annular_detector_action.setStatusTip(
            "Add an annular detector for the virtual image"
        )
        annular_detector_action.triggered.connect(self.annular_detector)
        self.toolbar.addAction(annular_detector_action)

        self.toolbar.addSeparator()

        info_icon = os.path.join(self.wkdir, "icons/info.png")
        info_action = QAction(QIcon(info_icon), "Info", self)
        info_action.setStatusTip("Show image info")
        info_action.triggered.connect(self.show_info)
        self.toolbar.addAction(info_action)

    def save_figure(self):
        options = QFileDialog.Options()
        # Remember and reuse last selected save filter (session only)
        last_save_filter = None
        try:
            last_save_filter = self.parent().settings.get(
                "lastSaveFilter", "16-bit TIFF Files (*.tiff)"
            )
        except Exception:
            last_save_filter = "16-bit TIFF Files (*.tiff)"
        save_filters = (
            "16-bit TIFF Files (*.tiff);;"
            "32-bit TIFF Files (*.tiff);;"
            "8-bit Grayscale TIFF Files (*.tiff);;"
            "Grayscale PNG Files (*.png);;"
            "Grayscale JPEG Files (*.jpg);;"
            "Color TIFF Files (*.tiff);;"
            "Color PNG Files (*.png);;"
            "Color JPEG Files (*.jpg);;"
            "USID (*.hdf5);;"
            "Pickle Dictionary Files (*.pkl);;"
            "Numpy Array Files (*.npy)"
        )
        self.file_path, self.selected_type = QFileDialog.getSaveFileName(
            self.parent(),
            "Save Figure",
            "",
            save_filters,
            last_save_filter,
            options=options,
        )
        if self.file_path:
            # Update session-only selected filter for next time
            if self.selected_type:
                try:
                    self.parent().settings["lastSaveFilter"] = self.selected_type
                except Exception:
                    pass
            # Implement custom save logic here

            # Extract the chosen file format
            self.f_name, self.file_type = getFileNameType(self.file_path)
            self.output_dir = getDirectory(self.file_path)
            print(f"Save figure to {self.file_path} with format {self.file_type}")

            if self.selected_type in {
                "Numpy Array Files (*.npy)",
                "Pickle Dictionary Files (*.pkl)",
                "USID (*.hdf5)",
            }:
                self.toggle_progress_bar("ON")
                QApplication.processEvents()
                self._save_worker = Worker(
                    _save_4dstem_dataset,
                    self.file_path,
                    self.selected_type,
                    self.img4d,
                )
                self._save_worker.result.connect(self._on_save_4dstem_finished)
                self._save_worker.finished.connect(self._save_worker.deleteLater)
                self._save_worker.finished.connect(
                    lambda: setattr(self, "_save_worker", None)
                )
                self._save_worker.start()
                return

            img_to_save = {}
            # Save the current data only
            current_img = self.get_img_dict_from_canvas()
            for key in ["data", "axes", "metadata"]:
                if key in current_img.keys():
                    img_to_save[key] = current_img[key]

            if self.selected_type == "16-bit TIFF Files (*.tiff)":
                save_as_tif16(img_to_save, self.f_name, self.output_dir)
            elif self.selected_type == "32-bit TIFF Files (*.tiff)":
                save_as_tif16(
                    img_to_save, self.f_name, self.output_dir, dtype="float32"
                )

            elif self.selected_type in [
                "8-bit Grayscale TIFF Files (*.tiff)",
                "Grayscale PNG Files (*.png)",
                "Grayscale JPEG Files (*.jpg)",
            ]:
                save_with_pil(
                    img_to_save,
                    self.f_name,
                    self.output_dir,
                    self.file_type,
                    scalebar=self.attribute["scalebar"],
                )
            else:
                # Save with pyqtgraph export function
                exporter = pg.exporters.ImageExporter(self.canvas.viewbox)
                exporter.parameters()["width"] = self.img_size[
                    1
                ]  # Set export width to original image width
                # exporter.parameters()['height'] = self.img_size[0]  # Set export height to original image height
                exporter.export(self.file_path)

    def _on_save_4dstem_finished(self, result):
        self.toggle_progress_bar("OFF")
        if isinstance(result, Exception):
            print(f"Save unsuccessful: {result}")

    def remove_nan(self):
        self.master_handle.remove_nan()  # Call the method to remove NaN values from the diffraction image

    def point_detector(self):
        self.clean_up(
            selector=True, buttons=True
        )  # Clean up existing selectors before adding a new one
        # Add a circle ROI to the diffraction canvas at the center of the Q space
        self.master_handle.point_detector_diffraction()  # Call the method to add the point detector to the diffraction canvas

    def circle_detector(self):
        self.clean_up(
            selector=True, buttons=True
        )  # Clean up existing selectors before adding a new one
        self.master_handle.circle_detector_diffraction(
            function=self.master_handle.update_detector_diffraction
        )  # Call the method to add the circle detector to the diffraction canvas

    def annular_detector(self):
        self.clean_up(
            selector=True, buttons=True
        )  # Clean up existing selectors before adding a new one
        self.master_handle.annular_detector_diffraction(
            function=self.master_handle.update_annular_detector_diffraction
        )  # Call the method to add the annular detector to the diffraction canvas

    def dpc(self):
        self.clean_up(
            selector=True, buttons=True
        )  # Clean up existing selectors before adding a new one
        self.master_handle.dpc()  # Call the method to perform DPC reconstruction from 4D-STEM data

    def idpc(self):
        self.clean_up(
            selector=True, buttons=True
        )  # Clean up existing selectors before adding a new one
        self.master_handle.idpc()  # Call the method to perform iDPC reconstruction from 4D-STEM data

    def ddpc(self):
        self.clean_up(
            selector=True, buttons=True
        )  # Clean up existing selectors before adding a new one
        self.master_handle.ddpc()  # Call the method to perform dDPC reconstruction from 4D-STEM data

    def com(self):
        self.clean_up(
            selector=True, buttons=True
        )  # Clean up existing selectors before adding a new one
        self.master_handle.com()  # Call the method to perform CoM reconstruction from 4D-STEM data

    def icom(self):
        self.clean_up(
            selector=True, buttons=True
        )  # Clean up existing selectors before adding a new one
        self.master_handle.icom()  # Call the method to perform iCoM reconstruction from 4D-STEM data

    def dcom(self):
        self.clean_up(
            selector=True, buttons=True
        )  # Clean up existing selectors before adding a new one
        self.master_handle.dcom()  # Call the method to perform dCoM reconstruction from 4D-STEM data

    def crop(self):
        self.clean_up(
            selector=True, buttons=True, modes=True, status_bar=True
        )  # Clean up any existing modes or selectors

        # Display a message in the status bar
        self.statusBar.showMessage("Drag the rectangle to crop.")

        # Initial rectangle position %37.5 from the left and top, 25% of the width, square
        x_range = self.img_size[-1] * self.scale
        y_range = self.img_size[-2] * self.scale
        x0 = x_range * 0.375
        y0 = y_range * 0.375
        selector = pg.RectROI(
            [x0, y0],
            [x_range * 0.25, x_range * 0.25],
            pen=pg.mkPen("r", width=5),
            movable=True,
            resizable=True,
            sideScalers=True,
            rotatable=False,
            maxBounds=QRectF(0, 0, x_range, y_range),
        )

        self.canvas.selector.append(selector)
        self._make_active_selector(selector)
        self.canvas.viewbox.addItem(selector)

        # Add buttons for confirm, cancel, and manual input
        OK_icon = os.path.join(self.wkdir, "icons/OK.png")
        self.buttons["ok"] = QAction(QIcon(OK_icon), "Confirm Crop", parent=self)
        self.buttons["ok"].setShortcut("Return")
        self.buttons["ok"].setStatusTip("Confirm Crop (Enter)")
        self.buttons["ok"].triggered.connect(self.master_handle.crop_Q)
        self.toolbar.addAction(self.buttons["ok"])
        cancel_icon = os.path.join(self.wkdir, "icons/cancel.png")
        self.buttons["cancel"] = QAction(QIcon(cancel_icon), "Cancel Crop", parent=self)
        self.buttons["cancel"].setShortcut("Esc")
        self.buttons["cancel"].setStatusTip("Cancel Crop (Esc)")
        self.buttons["cancel"].triggered.connect(self.cancel_crop)
        self.toolbar.addAction(self.buttons["cancel"])

        hand_icon = os.path.join(self.wkdir, "icons/hand.png")
        self.buttons["hand"] = QAction(QIcon(hand_icon), "Manual Input", parent=self)
        self.buttons["hand"].setStatusTip("Manual Input of Crop Coordinates")
        self.buttons["hand"].triggered.connect(self.manual_crop)
        self.toolbar.addAction(self.buttons["hand"])

        self.canvas.setFocus()  # Ensure the canvas has focus to receive key events

    def flip_horizontal(self):
        self.master_handle.flip_horizontal_Q()  # Call the method to flip the diffraction image horizontally

    def flip_vertical(self):
        self.master_handle.flip_vertical_Q()  # Call the method to flip the diffraction image vertically

    def calibrate_center(self):
        # Rectangle selector for the diffraction pattern center calibration
        self.master_handle.align_diffraction_patterns()  # Call the method to align diffraction patterns and calibrate the center


class VirtualImageCanvas(PlotCanvas):
    def __init__(self, img4d, master_handle, parent=None):
        self.img4d = img4d  # Store the image dict with 4D data
        # Reformat the 4D image dict to fit the PlotCanvas class
        self.R_size = img4d["data"].shape[0], img4d["data"].shape[1]
        self.Q_size = img4d["data"].shape[2], img4d["data"].shape[3]
        v_img_data = img4d["data"][:, :, self.Q_size[0] // 2, self.Q_size[1] // 2]
        if hasattr(v_img_data, "compute"):
            v_img_data = (
                v_img_data.compute()
            )  # Compute the dask array if it's lazy-loaded
        v_img = {
            "data": v_img_data,
            "metadata": img4d["metadata"],
            "axes": [img4d["axes"][0], img4d["axes"][1]],
        }
        if "original_metadata" in img4d.keys():
            v_img["original_metadata"] = img4d["original_metadata"]
        super().__init__(v_img, parent=parent)
        self.master_handle = master_handle
        self.setWindowTitle("Virtual Image")

    def clean_up(self, selector=False, buttons=False, modes=False, status_bar=False):
        if selector:
            _reject_strain_dialog(getattr(self, "master_handle", None))
        super().clean_up(
            selector=selector, buttons=buttons, modes=modes, status_bar=status_bar
        )

    def closeEvent(self, event):
        if (
            self.master_handle._alignment_worker is not None
            or getattr(self.master_handle, "_spot_worker", None) is not None
        ):
            self.statusBar.showMessage("Wait for diffraction analysis to finish.")
            event.ignore()
            return
        _reject_strain_dialog(self.master_handle)
        self.parent().preview_dict.pop(self.canvas.canvas_name, None)
        Q_canvas_name = self.master_handle.Q_canvas.canvas.canvas_name
        if Q_canvas_name in self.parent().preview_dict:
            self.parent().preview_dict[
                Q_canvas_name
            ].close()  # Close the diffraction canvas if it's still open
            self.parent().preview_dict.pop(Q_canvas_name, None)
        self.master_handle.teardown()
        self.master_handle = None  # Remove reference to master handle to allow garbage collection of the diffraction canvas if it's still open

    def create_menubar(self):
        menubar = self.menuBar()
        # menubar.clear()  # Clear existing menu items if any

        # File menu and actions
        file_menu = menubar.addMenu("&File")
        save_action = QAction("&Save as", self)
        save_action.setShortcut("ctrl+s")
        save_action.triggered.connect(self.save_figure)
        file_menu.addAction(save_action)
        copy_action = QAction("&Copy Image to Clipboard", self)
        copy_action.setShortcut("ctrl+alt+c")
        copy_action.triggered.connect(self.copy_img)
        file_menu.addAction(copy_action)
        copy_img_action = QAction("&New Image from Display", self)
        copy_img_action.triggered.connect(self.new_img_from_display)
        file_menu.addAction(copy_img_action)
        imagesetting_action = QAction("&Image Settings", self)
        imagesetting_action.setShortcut("ctrl+o")
        imagesetting_action.triggered.connect(self.image_settings)
        file_menu.addAction(imagesetting_action)
        close_action = QAction("&Close", self)
        close_action.setShortcut("ctrl+x")
        close_action.triggered.connect(self.close)
        file_menu.addAction(close_action)
        close_all_action = QAction("&Close all", self)
        close_all_action.setShortcut("ctrl+shift+x")
        close_all_action.triggered.connect(self.close_all)
        file_menu.addAction(close_all_action)

        # Edit menu and actions
        edit_menu = menubar.addMenu("&Process")
        crop_action = QAction("&Crop", self)
        crop_action.setShortcut("ctrl+shift+c")
        crop_action.triggered.connect(self.crop)
        edit_menu.addAction(crop_action)

        fliplr_action = QAction("Flip horizontal", self)
        fliplr_action.triggered.connect(self.flip_horizontal)
        edit_menu.addAction(fliplr_action)
        flipud_action = QAction("Flip vertical", self)
        flipud_action.triggered.connect(self.flip_vertical)
        edit_menu.addAction(flipud_action)

        remove_nan_action = QAction("Remove bad pixels", self)
        remove_nan_action.triggered.connect(self.remove_nan)
        edit_menu.addAction(remove_nan_action)

        # Analyze menu and actions
        analyze_menu = menubar.addMenu("&Analyze")
        setscale_action = QAction("Set Scale", self)
        setscale_action.triggered.connect(self.setscale)
        analyze_menu.addAction(setscale_action)
        measure_action = QAction("Measure", self)
        measure_action.triggered.connect(self.measure)
        analyze_menu.addAction(measure_action)
        measure_angle_action = QAction("Measure Angle", self)
        measure_angle_action.triggered.connect(self.measure_angle)
        analyze_menu.addAction(measure_angle_action)

        lineprofile_action = QAction("Line Profile", self)
        lineprofile_action.triggered.connect(self.lineprofile)
        analyze_menu.addAction(lineprofile_action)

        # Detector menu and actions
        detector_menu = menubar.addMenu("&Detector")
        point_action = QAction("Point", self)
        point_action.setShortcut("ctrl+shift+p")
        point_action.triggered.connect(self.point_detector)
        detector_menu.addAction(point_action)

        rectangle_action = QAction("Rectangle", self)
        rectangle_action.setShortcut("ctrl+shift+r")
        rectangle_action.triggered.connect(self.rectangle_detector)
        detector_menu.addAction(rectangle_action)

        # FFT menu
        fft_menu = menubar.addMenu("&FFT")
        fft_action = QAction("&FFT", self)
        fft_action.setShortcut("ctrl+f")
        fft_action.triggered.connect(self.fft)
        fft_menu.addAction(fft_action)
        windowedfft_action = QAction("Windowed FFT", self)
        windowedfft_action.triggered.connect(self.windowedfft)
        fft_menu.addAction(windowedfft_action)
        livefft_action = QAction("&Live FFT", self)
        livefft_action.setShortcut("ctrl+shift+f")
        livefft_action.triggered.connect(self.live_fft)
        fft_menu.addAction(livefft_action)

        # Info menu
        info_menu = menubar.addMenu("&Info")
        # axes_action = QAction('Image Axes', self)
        # axes_action.triggered.connect(self.show_axes)
        # info_menu.addAction(axes_action)
        info_action = QAction("&Image Info", self)
        info_action.setShortcut("ctrl+i")
        info_action.triggered.connect(self.show_info)
        info_menu.addAction(info_action)
        about_action = QAction("About", self)
        about_action.triggered.connect(self.parent().show_about)
        info_menu.addAction(about_action)

        self.menubar = menubar

    def create_toolbar(self):
        self.toolbar = QToolBar("Virtual Image Toolbar")
        self.toolbar.setIconSize(QSize(16, 16))
        self.toolbar.setToolButtonStyle(Qt.ToolButtonIconOnly)
        self.addToolBar(self.toolbar)

        # Add actions to the toolbar
        home_icon = os.path.join(self.wkdir, "icons/home.png")
        home_action = QAction(QIcon(home_icon), "Home", self)
        home_action.setStatusTip("Auto scale to fit the window")
        home_action.triggered.connect(self.canvas.custom_auto_range)
        self.toolbar.addAction(home_action)

        save_icon = os.path.join(self.wkdir, "icons/save.png")
        save_action = QAction(QIcon(save_icon), "Save", self)
        save_action.setStatusTip("Save the current image")
        save_action.triggered.connect(self.save_figure)
        self.toolbar.addAction(save_action)

        copy_icon = os.path.join(self.wkdir, "icons/copy.png")
        copy_action = QAction(QIcon(copy_icon), "Copy", self)
        copy_action.setStatusTip("Copy the current image")
        copy_action.triggered.connect(self.copy_img)
        self.toolbar.addAction(copy_action)

        setting_icon = os.path.join(self.wkdir, "icons/settings.png")
        setting_action = QAction(QIcon(setting_icon), "Settings", self)
        setting_action.setStatusTip("Open settings")
        setting_action.triggered.connect(self.image_settings)
        self.toolbar.addAction(setting_action)

        self.toolbar.addSeparator()
        crop_icon = os.path.join(self.wkdir, "icons/crop.png")
        crop_action = QAction(QIcon(crop_icon), "Crop", self)
        crop_action.setStatusTip("Crop the real space")
        crop_action.triggered.connect(self.crop)
        self.toolbar.addAction(crop_action)

        measure_icon = os.path.join(self.wkdir, "icons/measure.png")
        measure_action = QAction(QIcon(measure_icon), "Measure", self)
        measure_action.setStatusTip("Measure distance and angle")
        measure_action.triggered.connect(self.measure)
        self.toolbar.addAction(measure_action)

        measure_angle_icon = os.path.join(self.wkdir, "icons/angle.png")
        measure_angle_action = QAction(QIcon(measure_angle_icon), "Measure Angle", self)
        measure_angle_action.setStatusTip("Measure angle from three points")
        measure_angle_action.triggered.connect(self.measure_angle)
        self.toolbar.addAction(measure_angle_action)

        lineprofile_icon = os.path.join(self.wkdir, "icons/lineprofile.png")
        lineprofile_action = QAction(QIcon(lineprofile_icon), "Line Profile", self)
        lineprofile_action.setStatusTip("Extract line profile")
        lineprofile_action.triggered.connect(self.lineprofile)
        self.toolbar.addAction(lineprofile_action)

        self.toolbar.addSeparator()

        point_detector_icon = os.path.join(self.wkdir, "icons/point_detector.png")
        point_detector_action = QAction(
            QIcon(point_detector_icon), "Point Detector", self
        )
        point_detector_action.setStatusTip("Add a point detector for diffraction")
        point_detector_action.triggered.connect(self.point_detector)
        self.toolbar.addAction(point_detector_action)

        rectangle_detector_icon = os.path.join(
            self.wkdir, "icons/rectangle_detector.png"
        )
        rectangle_detector_action = QAction(
            QIcon(rectangle_detector_icon), "Rectangle Detector", self
        )
        rectangle_detector_action.setStatusTip(
            "Add a rectangle detector for mean diffraction"
        )
        rectangle_detector_action.triggered.connect(self.rectangle_detector)
        self.toolbar.addAction(rectangle_detector_action)

        self.toolbar.addSeparator()

        info_icon = os.path.join(self.wkdir, "icons/info.png")
        info_action = QAction(QIcon(info_icon), "Info", self)
        info_action.setStatusTip("Show image info")
        info_action.triggered.connect(self.show_info)
        self.toolbar.addAction(info_action)

    def save_figure(self):
        options = QFileDialog.Options()
        # Remember and reuse last selected save filter (session only)
        last_save_filter = None
        try:
            last_save_filter = self.parent().settings.get(
                "lastSaveFilter", "16-bit TIFF Files (*.tiff)"
            )
        except Exception:
            last_save_filter = "16-bit TIFF Files (*.tiff)"
        save_filters = (
            "16-bit TIFF Files (*.tiff);;"
            "32-bit TIFF Files (*.tiff);;"
            "8-bit Grayscale TIFF Files (*.tiff);;"
            "Grayscale PNG Files (*.png);;"
            "Grayscale JPEG Files (*.jpg);;"
            "Color TIFF Files (*.tiff);;"
            "Color PNG Files (*.png);;"
            "Color JPEG Files (*.jpg);;"
            "USID (*.hdf5);;"
            "Pickle Dictionary Files (*.pkl);;"
            "Numpy Array Files (*.npy)"
        )
        self.file_path, self.selected_type = QFileDialog.getSaveFileName(
            self.parent(),
            "Save Figure",
            "",
            save_filters,
            last_save_filter,
            options=options,
        )
        if self.file_path:
            # Update session-only selected filter for next time
            if self.selected_type:
                try:
                    self.parent().settings["lastSaveFilter"] = self.selected_type
                except Exception:
                    pass
            # Implement custom save logic here

            # Extract the chosen file format
            self.f_name, self.file_type = getFileNameType(self.file_path)
            self.output_dir = getDirectory(self.file_path)
            print(f"Save figure to {self.file_path} with format {self.file_type}")

            if self.selected_type in {
                "Numpy Array Files (*.npy)",
                "Pickle Dictionary Files (*.pkl)",
                "USID (*.hdf5)",
            }:
                self.toggle_progress_bar("ON")
                QApplication.processEvents()
                self._save_worker = Worker(
                    _save_4dstem_dataset,
                    self.file_path,
                    self.selected_type,
                    self.img4d,
                )
                self._save_worker.result.connect(self._on_save_4dstem_finished)
                self._save_worker.finished.connect(self._save_worker.deleteLater)
                self._save_worker.finished.connect(
                    lambda: setattr(self, "_save_worker", None)
                )
                self._save_worker.start()
                return

            img_to_save = {}
            # Save the current data only
            current_img = self.get_img_dict_from_canvas()
            for key in ["data", "axes", "metadata"]:
                if key in current_img.keys():
                    img_to_save[key] = current_img[key]

            if self.selected_type == "16-bit TIFF Files (*.tiff)":
                save_as_tif16(img_to_save, self.f_name, self.output_dir)
            elif self.selected_type == "32-bit TIFF Files (*.tiff)":
                save_as_tif16(
                    img_to_save, self.f_name, self.output_dir, dtype="float32"
                )

            elif self.selected_type in [
                "8-bit Grayscale TIFF Files (*.tiff)",
                "Grayscale PNG Files (*.png)",
                "Grayscale JPEG Files (*.jpg)",
            ]:
                save_with_pil(
                    img_to_save,
                    self.f_name,
                    self.output_dir,
                    self.file_type,
                    scalebar=self.attribute["scalebar"],
                )
            else:
                # Save with pyqtgraph export function
                exporter = pg.exporters.ImageExporter(self.canvas.viewbox)
                exporter.parameters()["width"] = self.img_size[
                    1
                ]  # Set export width to original image width
                # exporter.parameters()['height'] = self.img_size[0]  # Set export height to original image height
                exporter.export(self.file_path)

    def _on_save_4dstem_finished(self, result):
        self.toggle_progress_bar("OFF")
        if isinstance(result, Exception):
            print(f"Save unsuccessful: {result}")

    def remove_nan(self):
        self.master_handle.remove_nan()  # Call the method to remove NaN values from the virtual image

    def point_detector(self):
        self.clean_up(
            selector=True
        )  # Clean up existing selectors before adding a new one
        # Add a circle ROI to the diffraction canvas at the center of the Q space
        self.master_handle.point_detector_virtualimg()  # Call the method to add the point detector to the virtual image canvas

    def rectangle_detector(self):
        self.clean_up(
            selector=True
        )  # Clean up existing selectors before adding a new one
        self.master_handle.rectangle_detector_virtualimg()  # Call the method to add the rectangle detector to

    def crop(self):
        self.clean_up(
            selector=True, buttons=True, modes=True, status_bar=True
        )  # Clean up any existing modes or selectors

        # Display a message in the status bar
        self.statusBar.showMessage("Drag the rectangle to crop.")

        # Initial rectangle position %37.5 from the left and top, 25% of the width, square
        x_range = self.img_size[-1] * self.scale
        y_range = self.img_size[-2] * self.scale
        x0 = x_range * 0.375
        y0 = y_range * 0.375
        selector = pg.RectROI(
            [x0, y0],
            [x_range * 0.25, x_range * 0.25],
            pen=pg.mkPen("r", width=5),
            movable=True,
            resizable=True,
            sideScalers=True,
            rotatable=False,
            maxBounds=QRectF(0, 0, x_range, y_range),
        )

        self.canvas.selector.append(selector)
        self._make_active_selector(selector)
        self.canvas.viewbox.addItem(selector)

        # Add buttons for confirm, cancel, and manual input
        OK_icon = os.path.join(self.wkdir, "icons/OK.png")
        self.buttons["ok"] = QAction(QIcon(OK_icon), "Confirm Crop", parent=self)
        self.buttons["ok"].setShortcut("Return")
        self.buttons["ok"].setStatusTip("Confirm Crop (Enter)")
        self.buttons["ok"].triggered.connect(self.master_handle.crop_R)
        self.toolbar.addAction(self.buttons["ok"])
        cancel_icon = os.path.join(self.wkdir, "icons/cancel.png")
        self.buttons["cancel"] = QAction(QIcon(cancel_icon), "Cancel Crop", parent=self)
        self.buttons["cancel"].setShortcut("Esc")
        self.buttons["cancel"].setStatusTip("Cancel Crop (Esc)")
        self.buttons["cancel"].triggered.connect(self.cancel_crop)
        self.toolbar.addAction(self.buttons["cancel"])

        hand_icon = os.path.join(self.wkdir, "icons/hand.png")
        self.buttons["hand"] = QAction(QIcon(hand_icon), "Manual Input", parent=self)
        self.buttons["hand"].setStatusTip("Manual Input of Crop Coordinates")
        self.buttons["hand"].triggered.connect(self.manual_crop)
        self.toolbar.addAction(self.buttons["hand"])

        self.canvas.setFocus()  # Ensure the canvas has focus to receive key events

    def flip_horizontal(self):
        self.master_handle.flip_horizontal_R()  # Call the method to flip the virtual image horizontally

    def flip_vertical(self):
        self.master_handle.flip_vertical_R()  # Call the method to flip the virtual image vertically


class PlotCanvas4D:
    def __init__(self, img, parent=None):
        self.img4d = img  # Store the original 4D image dict
        self.img_data = img["data"]
        if self.img_data.ndim != 4:
            print("Error: The image data must be 4D.")
            return
        self.data_type = "4D-STEM"
        self.R_size = img["data"].shape[0], img["data"].shape[1]
        self.Q_size = img["data"].shape[2], img["data"].shape[3]
        self.R_center = self.R_size[0] // 2, self.R_size[1] // 2
        self.Q_center = self.Q_size[0] // 2, self.Q_size[1] // 2
        self.R_canvas = VirtualImageCanvas(
            self.img4d, master_handle=self, parent=parent
        )
        self.Q_canvas = DiffractionCanvas(self.img4d, master_handle=self, parent=parent)
        self.worker = None
        self._alignment_worker = None
        self._alignment_probe_selector = None
        self._alignment_hidden_selectors = []
        self._spot_worker = None
        self._spot_positions = None
        self._spot_scores = None
        self._spot_indices = None
        self._spot_overlay = None
        self._spot_dialog = None
        self._spot_regions = None
        self._spot_test_overlay = None
        self._spot_test_active = False
        self._spot_selectors = None
        self._spot_mean = None
        self._spot_settings = None
        self._strain_dialog = None
        self._strain_regions = None

        self.point_detector_diffraction()  # Initialize the point detector on the diffraction canvas
        self.point_detector_virtualimg()  # Initialize the point detector on the virtual image canvas

    def show(self):
        self.R_canvas.show()
        self.R_canvas.position_window("center left")
        self.Q_canvas.show()
        self.Q_canvas.position_window("center right")

    def _set_apply_action_enabled(self, enabled):
        try:
            action = self.Q_canvas.buttons.get("ok")
        except Exception:
            action = None
        if action is not None:
            try:
                action.setEnabled(enabled)
            except RuntimeError:
                # QAction may already be deleted when a window is closing.
                pass

    def _start_virtual_worker(self, func, *args, **kwargs):
        # Avoid launching overlapping heavy jobs from repeated Apply clicks.
        if self.worker is not None:
            try:
                if self.worker.isRunning():
                    return
            except RuntimeError:
                self.worker = None

        self.worker = Worker(func, *args, **kwargs)
        self._set_apply_action_enabled(False)
        self.R_canvas.toggle_progress_bar("ON")
        self.worker.finished.connect(lambda: self.R_canvas.toggle_progress_bar("OFF"))
        self.worker.finished.connect(lambda: self._set_apply_action_enabled(True))
        self.worker.finished.connect(self.worker.deleteLater)
        self.worker.result.connect(self._on_com_result)
        self.worker.finished.connect(lambda: setattr(self, "worker", None))
        self.worker.start()

    def teardown(self):
        """Release large data references on close. The guard makes multiple
        calls (one per canvas closeEvent) safe."""
        if self.img4d is None:
            return  # Already torn down
        worker_running = False
        if self.worker is not None:
            try:
                worker_running = self.worker.isRunning()
            except RuntimeError:
                # Qt already deleted the C++ Worker object; treat as finished.
                self.worker = None
        if worker_running:
            # Worker holds img_data; free after it finishes.
            self.worker.finished.connect(self._deferred_teardown)
        else:
            self._deferred_teardown()

    def _deferred_teardown(self):
        self.img4d = None
        self.img_data = None
        self.worker = None

    def remove_nan(self):
        # Remove NaN values from the 4D image data and update both canvases
        dialog = RemoveNaNDialog(self.R_canvas)
        if dialog.exec_() == QDialog.Accepted:
            method = dialog.method
            # Find bad frames on the virtual image. NaN diffraction patterns will lead to NaN values in the virtual image.
            virtual_img = self.R_canvas.canvas.current_img
            nan_mask = np.isnan(virtual_img)
            nan_indices = np.argwhere(nan_mask)
            for idx in nan_indices:
                y, x = idx
                if method == "zero":
                    self.img_data[y, x, :, :] = 0
                elif method == "average":
                    # Define a local neighborhood around the NaN pixel
                    y_min = max(0, y - 1)
                    y_max = min(self.R_size[0], y + 2)
                    x_min = max(0, x - 1)
                    x_max = min(self.R_size[1], x + 2)
                    # Find these neighboring patterns and average
                    neighbor_patterns = self.img_data[y_min:y_max, x_min:x_max, :, :]
                    self.img_data[y, x, :, :] = np.nanmean(
                        neighbor_patterns, axis=(0, 1)
                    )

            self.Q_canvas.canvas.clear_center_offsets()
            self.update_point_detector_diffraction()  # Update diffraction canvas with new data
            self.update_point_detector_virtualimg()  # Update virtual image canvas with new data

    def remove_roi_Q(self, roi):
        if self._spot_dialog is not None and roi in self.Q_canvas.canvas.selector:
            self._spot_dialog.reject()
            return
        if roi in self.Q_canvas.canvas.selector:
            self.Q_canvas.canvas.selector.remove(roi)
            self.Q_canvas.canvas.active_selector = None
            self.Q_canvas.canvas.viewbox.removeItem(roi)

        if len(self.Q_canvas.canvas.selector) == 0:
            self.Q_canvas.clean_up(
                buttons=True
            )  # Clean up any buttons related to the selector

    def remove_roi_R(self, roi):
        if roi in self.R_canvas.canvas.selector:
            self.R_canvas.canvas.selector.remove(roi)
            self.R_canvas.canvas.active_selector = None
            self.R_canvas.canvas.viewbox.removeItem(roi)

    def point_detector_diffraction(self):
        # Add a circle ROI to the diffraction canvas at the center of the Q space
        x_range = self.Q_canvas.img_size[-1] * self.Q_canvas.scale
        y_range = self.Q_canvas.img_size[-2] * self.Q_canvas.scale
        x0 = self.Q_center[1] * self.Q_canvas.scale
        y0 = self.Q_center[0] * self.Q_canvas.scale
        selector = pg.CircleROI(
            [x0, y0],
            radius=1 * self.Q_canvas.scale,
            pen=pg.mkPen("red", width=5),
            movable=True,
            rotatable=False,
            resizable=False,
            removable=True,
            maxBounds=QRectF(0, 0, x_range, y_range),
        )

        self.Q_canvas.canvas.selector.append(selector)
        self.Q_canvas._make_active_selector(selector)
        self.Q_canvas.canvas.viewbox.addItem(selector)
        h0 = selector.getHandles()[0]  # remove default scale handle
        selector.removeHandle(h0)
        selector.addTranslateHandle([0.5, 0.5])
        selector.sigRegionChanged.connect(self.update_point_detector_diffraction)
        selector.sigRemoveRequested.connect(lambda roi: self.remove_roi_Q(roi))

    def update_point_detector_diffraction(self):
        selector = self.Q_canvas.canvas.selector[
            0
        ]  # Assuming only one selector for point detector
        pos = (
            selector.pos() + selector.size() * 0.5
        )  # Get the center position of the circle ROI
        qx = pos.x() / self.Q_canvas.scale
        qy = pos.y() / self.Q_canvas.scale
        # Update the virtual image based on the new position in Q space
        offsets = self._detector_offsets()
        if offsets is None:
            v_img_data = self.img_data[:, :, int(qy), int(qx)]
        else:
            v_img_data = shifted_point_detector(
                self.img_data, int(qx), int(qy), *offsets
            )
        if hasattr(v_img_data, "compute"):
            v_img_data = (
                v_img_data.compute()
            )  # Compute the dask array if it's lazy-loaded
        self.R_canvas.canvas.update_img(v_img_data)

    def point_detector_virtualimg(self):
        # Add a circle ROI to the diffraction canvas at the center of the Q space
        x_range = self.R_canvas.img_size[-1] * self.R_canvas.scale
        y_range = self.R_canvas.img_size[-2] * self.R_canvas.scale
        x0 = self.R_center[1] * self.R_canvas.scale
        y0 = self.R_center[0] * self.R_canvas.scale
        selector = pg.CircleROI(
            [x0, y0],
            radius=1 * self.R_canvas.scale,
            pen=pg.mkPen("red", width=5),
            movable=True,
            rotatable=False,
            resizable=False,
            removable=True,
            maxBounds=QRectF(0, 0, x_range, y_range),
        )

        self.R_canvas.canvas.selector.append(selector)
        self.R_canvas._make_active_selector(selector)
        self.R_canvas.canvas.viewbox.addItem(selector)
        h0 = selector.getHandles()[0]  # remove default scale handle
        selector.removeHandle(h0)
        selector.addTranslateHandle([0.5, 0.5])
        selector.sigRegionChanged.connect(self.update_point_detector_virtualimg)
        selector.sigRemoveRequested.connect(lambda roi: self.remove_roi_R(roi))

    def update_point_detector_virtualimg(self):
        selector = self.R_canvas.canvas.selector[
            0
        ]  # Assuming only one selector for point detector
        pos = (
            selector.pos() + selector.size() * 0.5
        )  # Get the center position of the circle ROI
        x = pos.x() / self.R_canvas.scale
        y = pos.y() / self.R_canvas.scale
        # Update the diffraction image based on the new position in R space
        scan_y, scan_x = int(y), int(x)
        q_img_data = self.img_data[scan_y, scan_x, :, :]
        if hasattr(q_img_data, "compute"):
            q_img_data = (
                q_img_data.compute()
            )  # Compute the dask array if it's lazy-loaded
        pvmin = self.Q_canvas.pvmin
        pvmax = self.Q_canvas.pvmax
        frame = self.Q_canvas.canvas
        changed = frame.scan_position != (scan_y, scan_x)
        old_offset = (
            frame.current_center_offset()
            if self._spot_dialog is not None and changed
            else None
        )
        frame.scan_position = (scan_y, scan_x)
        frame.update_img(q_img_data, pvmin=pvmin, pvmax=pvmax)
        if old_offset is not None:
            new_offset = frame.current_center_offset()
            delta = (
                QPointF(new_offset[0] - old_offset[0], new_offset[1] - old_offset[1])
                * self.Q_canvas.scale
            )
            for roi in self._spot_selectors:
                was_blocked = roi.blockSignals(True)
                try:
                    roi.setPos(roi.pos() + delta)
                finally:
                    roi.blockSignals(was_blocked)
            self._update_spot_regions(self._spot_selectors, self._spot_dialog)
        self._show_diffraction_spots()

    def rectangle_detector_virtualimg(self):
        # Add a rectangle ROI to the virtual image canvas at the center of the R space
        x_range = self.R_canvas.img_size[-1] * self.R_canvas.scale
        y_range = self.R_canvas.img_size[-2] * self.R_canvas.scale
        x0 = self.R_center[1] * self.R_canvas.scale
        y0 = self.R_center[0] * self.R_canvas.scale
        size = 0.2 * min(x_range, y_range)
        selector = pg.RectROI(
            [x0 - size / 2, y0 - size / 2],
            [size, size],
            pen=pg.mkPen("yellow", width=5),
            movable=True,
            rotatable=False,
            resizable=True,
            removable=True,
            maxBounds=QRectF(0, 0, x_range, y_range),
        )
        self.R_canvas.canvas.selector.append(selector)
        self.R_canvas._make_active_selector(selector)
        self.R_canvas.canvas.viewbox.addItem(selector)

        selector.sigRegionChangeFinished.connect(
            self.update_rectangle_detector_virtualimg
        )
        selector.sigRemoveRequested.connect(lambda roi: self.remove_roi_R(roi))

    def update_rectangle_detector_virtualimg(self):
        selector = self.R_canvas.canvas.selector[
            0
        ]  # Assuming only one selector for rectangle detector
        pos = selector.pos()  # Get the top-left position of the rectangle ROI
        size = selector.size()  # Get the size of the rectangle ROI
        x_start = max(0, int(pos.x() / self.R_canvas.scale))
        y_start = max(0, int(pos.y() / self.R_canvas.scale))
        x_end = int((pos.x() + size.x()) / self.R_canvas.scale)
        y_end = int((pos.y() + size.y()) / self.R_canvas.scale)
        if x_end <= x_start or y_end <= y_start:
            if getattr(self, "_strain_dialog", None) is not None:
                self._clear_strain_regions()
            return
        # Update the diffraction image to be the mean of the selected region in R space
        scan_data = self.img_data[y_start:y_end, x_start:x_end, :, :]
        frame = self.Q_canvas.canvas
        if frame.center_offsetx is None:
            q_img_data = np.mean(scan_data, axis=(0, 1))
        else:
            q_img_data = shifted_diffraction_mean(
                scan_data,
                frame.center_offsetx[y_start:y_end, x_start:x_end],
                frame.center_offsety[y_start:y_end, x_start:x_end],
            )
        if hasattr(q_img_data, "compute"):
            q_img_data = (
                q_img_data.compute()
            )  # Compute the dask array if it's lazy-loaded
        pvmin = self.Q_canvas.pvmin
        pvmax = self.Q_canvas.pvmax
        if self._spot_dialog is not None:
            self._spot_dialog.reject()
        self.Q_canvas.canvas.scan_position = None
        self.Q_canvas.canvas.update_img(q_img_data, pvmin=pvmin, pvmax=pvmax)
        self._show_diffraction_spots()
        if getattr(self, "_strain_dialog", None) is not None:
            self._show_strain_regions()

    def circle_detector_diffraction(self, function):
        # Add a resizable circle ROI to the diffraction canvas at the center of the Q space
        x_range = self.Q_canvas.img_size[-1] * self.Q_canvas.scale
        y_range = self.Q_canvas.img_size[-2] * self.Q_canvas.scale
        x0 = self.Q_center[1] * self.Q_canvas.scale
        y0 = self.Q_center[0] * self.Q_canvas.scale
        radius = 0.05 * min(
            x_range, y_range
        )  # Default radius as 5% of the smaller dimension of the canvas
        selector = pg.CircleROI(
            [x0 - radius, y0 - radius],
            radius=radius,
            pen=pg.mkPen("yellow", width=5),
            movable=True,
            rotatable=False,
            resizable=True,
            removable=True,
            maxBounds=QRectF(0, 0, x_range, y_range),
        )

        self.Q_canvas.canvas.selector.append(selector)
        self.Q_canvas._make_active_selector(selector)
        self.Q_canvas.canvas.viewbox.addItem(selector)
        selector.addTranslateHandle([0.5, 0.5])

        # # Change colors of the side handles
        h = selector.getHandles()
        for handle in h:
            handle.pen = pg.mkPen("red", width=5)
            handle.hoverPen = pg.mkPen("red", width=2)
            handle.currentPen = handle.pen
            handle.update()

        # Add apply button to update
        if (
            self.Q_canvas.buttons["ok"] is None
        ):  # Only add the button if it doesn't already exist
            OK_icon = os.path.join(self.Q_canvas.wkdir, "icons/OK.png")
            self.Q_canvas.buttons["ok"] = QAction(
                QIcon(OK_icon), "Apply Virtual Detector", parent=self.Q_canvas
            )
            self.Q_canvas.buttons["ok"].setShortcut("Return")
            self.Q_canvas.buttons["ok"].setStatusTip("Apply Virtual Detector (Enter)")
            self.Q_canvas.buttons["ok"].triggered.connect(function)
            self.Q_canvas.toolbar.addAction(self.Q_canvas.buttons["ok"])

        selector.sigRemoveRequested.connect(lambda roi: self.remove_roi_Q(roi))

        # Add an "Add" action to the selector context menu
        add_action = QAction("Add ROI", self.Q_canvas)
        add_action.triggered.connect(self.add_circle_detector_diffraction)
        menu = selector.getMenu()
        menu.addAction(add_action)

    def add_circle_detector_diffraction(self):
        # This method can be called to add a new circle detector without removing the existing one
        self.circle_detector_diffraction(function=self.update_detector_diffraction)

    def update_detector_diffraction(self):
        # Update the virtual image with all selectors
        centers = []
        radii = []
        if not self.Q_canvas.canvas.selector:
            return  # No selectors, do not update the virtual image
        for selector in self.Q_canvas.canvas.selector:
            pos = (
                selector.pos() + selector.size() * 0.5
            )  # Get the center position of the circle ROI
            radius = int(
                selector.size().x() / 2 / self.Q_canvas.scale
            )  # Assuming the size is the diameter of the circle
            x_center = pos.x() / self.Q_canvas.scale
            y_center = pos.y() / self.Q_canvas.scale
            centers.append((x_center, y_center))
            radii.append(radius)
        mask = create_mask(self.Q_size, centers, radii, edge_blur=0)
        self._start_virtual_worker(
            self.get_virtual_image_with_mask, mask, self._detector_offsets()
        )

    def annular_detector_diffraction(self, function):
        # Add a resizable annular ROI to the diffraction canvas at the center of the Q space
        x_range = self.Q_canvas.img_size[-1] * self.Q_canvas.scale
        y_range = self.Q_canvas.img_size[-2] * self.Q_canvas.scale
        x0 = self.Q_center[1] * self.Q_canvas.scale
        y0 = self.Q_center[0] * self.Q_canvas.scale
        inner_radius = 0.1 * min(x_range, y_range)
        outer_radius = 0.3 * min(x_range, y_range)
        selector = AnnularROI(
            [x0, y0],
            inner_radius=inner_radius,
            outer_radius=outer_radius,
            pen=pg.mkPen("yellow", width=5),
            movable=True,
            rotatable=False,
            resizable=True,
            removable=True,
            aspectLocked=True,
            maxBounds=QRectF(0, 0, x_range, y_range),
        )
        self.Q_canvas.canvas.selector.append(selector)
        self.Q_canvas._make_active_selector(selector)
        self.Q_canvas.canvas.viewbox.addItem(selector)

        # Add apply button to update
        OK_icon = os.path.join(self.Q_canvas.wkdir, "icons/OK.png")
        self.Q_canvas.buttons["ok"] = QAction(
            QIcon(OK_icon), "Apply Virtual Detector", parent=self.Q_canvas
        )
        self.Q_canvas.buttons["ok"].setShortcut("Return")
        self.Q_canvas.buttons["ok"].setStatusTip("Apply Virtual Detector (Enter)")
        self.Q_canvas.buttons["ok"].triggered.connect(function)
        self.Q_canvas.toolbar.addAction(self.Q_canvas.buttons["ok"])

        selector.sigRemoveRequested.connect(lambda roi: self.remove_roi_Q(roi))

    def _detector_offsets(self):
        frame = self.Q_canvas.canvas
        if frame.center_offsetx is None:
            return None
        reference_x, reference_y = frame.current_center_offset()
        return (
            frame.center_offsetx - reference_x,
            frame.center_offsety - reference_y,
        )

    def get_virtual_image_with_mask(self, mask, offsets=None):
        # This method can be called to get the virtual image based on a custom mask
        # Use contraction to avoid allocating a full 4D temporary (img_data * mask).
        if offsets is not None:
            return shifted_detector_reduction(self.img_data, mask, *offsets)
        virtualimg = np.tensordot(self.img_data, mask, axes=([2, 3], [0, 1]))
        if hasattr(virtualimg, "compute"):
            virtualimg = (
                virtualimg.compute()
            )  # Compute the dask array if it's lazy-loaded
        return virtualimg

    def get_annular_mask(self, size, center, inner_radius, outer_radius):
        mask = np.zeros(size)
        y, x = np.ogrid[: size[0], : size[1]]
        dist2 = (x - center[0]) ** 2 + (y - center[1]) ** 2
        inner2 = inner_radius * inner_radius
        outer2 = outer_radius * outer_radius
        mask[(dist2 >= inner2) & (dist2 <= outer2)] = True
        return mask

    def update_annular_detector_diffraction(self):
        # Update the virtual image with all selectors
        selector = self.Q_canvas.canvas.selector[
            0
        ]  # Assuming only one selector for annular detector
        Q_scale = self.Q_canvas.scale
        center = selector.center
        inner_radius = selector.inner_radius
        outer_radius = selector.outer_radius
        x_center = center[0] / Q_scale
        y_center = center[1] / Q_scale
        inner_radius_px = inner_radius / Q_scale
        outer_radius_px = outer_radius / Q_scale

        mask = self.get_annular_mask(
            self.Q_size, (x_center, y_center), inner_radius_px, outer_radius_px
        )
        self._start_virtual_worker(
            self.get_virtual_image_with_mask, mask, self._detector_offsets()
        )

    def com(self):
        self.circle_detector_diffraction(lambda: self.update_com(signal="CoM"))
        # Set the circle non-removable
        roi = self.Q_canvas.canvas.selector[0]
        roi.removable = False
        if roi.menu is not None and hasattr(roi.menu, "remAct"):
            roi.menu.removeAction(roi.menu.remAct)
            roi.menu.remAct.deleteLater()
            del roi.menu.remAct

    def icom(self):
        self.circle_detector_diffraction(lambda: self.update_com(signal="iCoM"))
        roi = self.Q_canvas.canvas.selector[0]
        roi.removable = False
        if roi.menu is not None and hasattr(roi.menu, "remAct"):
            roi.menu.removeAction(roi.menu.remAct)
            roi.menu.remAct.deleteLater()
            del roi.menu.remAct

    def dcom(self):
        self.circle_detector_diffraction(lambda: self.update_com(signal="dCoM"))
        roi = self.Q_canvas.canvas.selector[0]
        roi.removable = False
        if roi.menu is not None and hasattr(roi.menu, "remAct"):
            roi.menu.removeAction(roi.menu.remAct)
            roi.menu.remAct.deleteLater()
            del roi.menu.remAct

    def update_com(self, signal="CoM"):
        selector = self.Q_canvas.canvas.selector[0]  # Only the first selector for CoM
        pos = (
            selector.pos() + selector.size() * 0.5
        )  # Get the center position of the circle ROI
        radius = int(
            selector.size().x() / 2 / self.Q_canvas.scale
        )  # Assuming the size is the diameter of the circle
        x_center = pos.x() / self.Q_canvas.scale
        y_center = pos.y() / self.Q_canvas.scale

        # Calculate CoM with a separate thread
        self.worker = Worker(
            self.calculate_com,
            self.img_data,
            (x_center, y_center),
            radius,
            mode=signal,
            offsets=self._detector_offsets(),
        )
        self.R_canvas.toggle_progress_bar("ON")
        self.worker.finished.connect(lambda: self.R_canvas.toggle_progress_bar("OFF"))
        self.worker.finished.connect(self.worker.deleteLater)
        self.worker.result.connect(self._on_com_result)
        self.worker.start()

    def _on_com_result(self, virtualimg):
        # Worker signals are delivered to the GUI thread, so UI updates are safe here.
        self.R_canvas.canvas.img_data = virtualimg
        if np.iscomplexobj(virtualimg):
            self.R_canvas.canvas.data_type = "Complex Image"
            self.R_canvas.attribute["complex_display"] = "Phase"
        else:
            self.R_canvas.canvas.data_type = "Image"
        self.R_canvas.canvas.update_img(virtualimg)

    def calculate_com(self, data, center, radius, mode="CoM", offsets=None):
        x_center, y_center = center
        Q_size = data.shape[2], data.shape[3]
        fp_dtype = data.dtype if np.issubdtype(data.dtype, np.floating) else np.float32
        if isinstance(radius, (int, float)):
            mask = create_mask(
                Q_size, [(int(x_center), int(y_center))], [radius], edge_blur=0
            )
        elif isinstance(radius, (tuple, list)) and len(radius) == 2:
            mask = self.get_annular_mask(Q_size, center, radius[0], radius[1])
            # get_annular_mask already returns bool

        # Coord arrays match data dtype; bool*float = float so no upcast of data in tensordot.
        yy = np.arange(Q_size[0], dtype=fp_dtype)[:, None]  # axis=2
        xx = np.arange(Q_size[1], dtype=fp_dtype)[None, :]  # axis=3
        if offsets is None:
            mass = np.tensordot(data, mask, axes=([2, 3], [0, 1]))
            com_y_num = np.tensordot(data, mask * yy, axes=([2, 3], [0, 1]))
            com_x_num = np.tensordot(data, mask * xx, axes=([2, 3], [0, 1]))
        else:
            mass, com_x_num, com_y_num = shifted_detector_reduction(
                data, mask, *offsets, moments=True
            )

        # Avoid divide-by-zero
        eps = 1e-12
        com_y = com_y_num / np.maximum(mass, eps)
        com_x = com_x_num / np.maximum(mass, eps)

        # The com is to the image center, need to subtract the center coordinates
        self.com_y = com_y - y_center
        self.com_x = com_x - x_center
        if hasattr(self.com_x, "compute"):
            self.com_x = (
                self.com_x.compute()
            )  # Compute the dask array if it's lazy-loaded
        if hasattr(self.com_y, "compute"):
            self.com_y = (
                self.com_y.compute()
            )  # Compute the dask array if it's lazy-loaded

        if mode == "CoM":
            virtualimg = self.com_x + 1j * self.com_y
        elif mode == "iCoM":
            virtualimg = reconstruct_iDPC(self.com_x, self.com_y)
        elif mode == "dCoM":
            virtualimg = reconstruct_dDPC(self.com_x, self.com_y)
        if hasattr(virtualimg, "compute"):
            virtualimg = (
                virtualimg.compute()
            )  # Compute the dask array if it's lazy-loaded

        return virtualimg

    def dpc(self):
        self.annular_detector_diffraction(lambda: self.update_dpc(signal="CoM"))

    def idpc(self):
        self.annular_detector_diffraction(lambda: self.update_dpc(signal="iCoM"))

    def ddpc(self):
        self.annular_detector_diffraction(lambda: self.update_dpc(signal="dCoM"))

    def update_dpc(self, signal="CoM"):
        # This method can be called to update the DPC image based on the current CoM shifts
        selector = self.Q_canvas.canvas.selector[
            0
        ]  # Assuming only one selector for annular detector
        Q_scale = self.Q_canvas.scale
        center = selector.center
        inner_radius = selector.inner_radius
        outer_radius = selector.outer_radius
        x_center = center[0] / Q_scale
        y_center = center[1] / Q_scale
        inner_radius_px = inner_radius / Q_scale
        outer_radius_px = outer_radius / Q_scale

        # Calculate CoM with a separate thread (uses single-worker guard)
        self._start_virtual_worker(
            self.calculate_com,
            self.img_data,
            (x_center, y_center),
            (inner_radius_px, outer_radius_px),
            mode=signal,
            offsets=self._detector_offsets(),
        )

    def crop_R(self):
        # This method can be called to crop the R image based on the current rectangle selector
        selector = self.R_canvas.canvas.selector[
            0
        ]  # Assuming only one selector for cropping
        pos = selector.pos()  # Get the top-left position of the rectangle ROI
        size = selector.size()  # Get the size of the rectangle ROI
        x_start = round(pos.x() / self.R_canvas.scale)
        y_start = round(pos.y() / self.R_canvas.scale)
        x_end = round((pos.x() + size.x()) / self.R_canvas.scale)
        y_end = round((pos.y() + size.y()) / self.R_canvas.scale)
        # Crop the 4D data in place
        self.img_data = self.img_data[y_start:y_end, x_start:x_end, :, :]
        self.Q_canvas.canvas.clear_center_offsets()
        # Update the img4d dictionary to reflect the cropped data
        self.R_size = self.img_data.shape[0], self.img_data.shape[1]
        self.R_center = self.R_size[0] // 2, self.R_size[1] // 2
        self.R_canvas.img_size = self.R_size
        self.img4d["data"] = self.img_data
        self.img4d["axes"][0]["size"] = self.R_size[0]
        self.img4d["axes"][1]["size"] = self.R_size[1]

        # Update the virtual image canvas with the cropped data
        v_img_data = self.img_data[:, :, self.Q_center[0], self.Q_center[1]]
        if hasattr(v_img_data, "compute"):
            v_img_data = (
                v_img_data.compute()
            )  # Compute the dask array if it's lazy-loaded
        self.R_canvas.canvas.update_img(v_img_data)

        # Update the process history
        self.R_canvas.update_metadata(
            "Real space cropped to x:[{}:{}], y:[{}:{}]".format(
                x_start, x_end, y_start, y_end
            )
        )

        # Clean up the selector and buttons after cropping
        self.R_canvas.clean_up(selector=True, buttons=True, modes=True, status_bar=True)

        self.R_canvas.point_detector()  # Re-add the point detector to the virtual image canvas after cropping

    def crop_Q(self):
        # This method can be called to crop the Q image based on the current rectangle selector
        selector = self.Q_canvas.canvas.selector[
            0
        ]  # Assuming only one selector for cropping
        pos = selector.pos()  # Get the top-left position of the rectangle ROI
        size = selector.size()  # Get the size of the rectangle ROI
        x_start = round(pos.x() / self.Q_canvas.scale)
        y_start = round(pos.y() / self.Q_canvas.scale)
        x_end = round((pos.x() + size.x()) / self.Q_canvas.scale)
        y_end = round((pos.y() + size.y()) / self.Q_canvas.scale)
        # Crop the 4D data in place
        self.img_data = self.img_data[:, :, y_start:y_end, x_start:x_end]
        self.Q_canvas.canvas.clear_center_offsets()
        # Update the img4d dictionary to reflect the cropped data
        self.Q_size = self.img_data.shape[2], self.img_data.shape[3]
        self.Q_center = self.Q_size[0] // 2, self.Q_size[1] // 2
        self.Q_canvas.img_size = self.Q_size
        self.img4d["data"] = self.img_data
        self.img4d["axes"][2]["size"] = self.Q_size[1]
        self.img4d["axes"][3]["size"] = self.Q_size[0]

        # # Update the diffraction image canvas with the cropped data
        q_img_data = self.img_data[self.R_center[0], self.R_center[1], :, :]
        if hasattr(q_img_data, "compute"):
            q_img_data = (
                q_img_data.compute()
            )  # Compute the dask array if it's lazy-loaded
        pvmin = self.Q_canvas.pvmin
        pvmax = self.Q_canvas.pvmax
        self.Q_canvas.canvas.scan_position = self.R_center
        self.Q_canvas.canvas.update_img(q_img_data, pvmin=pvmin, pvmax=pvmax)

        # Update the process history
        self.Q_canvas.update_metadata(
            "Reciprocal space cropped to qx:[{}:{}], qy:[{}:{}]".format(
                x_start, x_end, y_start, y_end
            )
        )

        # Clean up the selector and buttons after cropping
        self.Q_canvas.clean_up(selector=True, buttons=True, modes=True, status_bar=True)

        self.Q_canvas.point_detector()  # Re-add the point detector to the diffraction canvas after cropping

    def flip_horizontal_R(self):
        # This method can be called to flip the R image horizontally
        self.img_data = self.img_data[:, ::-1, :, :]
        self.Q_canvas.canvas.clear_center_offsets()
        self.img4d["data"] = self.img_data
        # Update the virtual image canvas with the flipped data
        self.update_point_detector_diffraction()
        # Update the process history
        self.R_canvas.update_metadata("Real space flipped horizontally")

    def flip_vertical_R(self):
        # This method can be called to flip the R image vertically
        self.img_data = self.img_data[::-1, :, :, :]
        self.Q_canvas.canvas.clear_center_offsets()
        self.img4d["data"] = self.img_data
        # Update the virtual image canvas with the flipped data
        self.update_point_detector_diffraction()
        # Update the process history
        self.R_canvas.update_metadata("Real space flipped vertically")

    def flip_horizontal_Q(self):
        # This method can be called to flip the Q image horizontally
        self.img_data = self.img_data[:, :, :, ::-1]
        self.Q_canvas.canvas.clear_center_offsets()
        self.img4d["data"] = self.img_data
        # Update the diffraction image canvas with the flipped data
        self.update_point_detector_virtualimg()
        # Update the process history
        self.Q_canvas.update_metadata("Reciprocal space flipped horizontally")

    def flip_vertical_Q(self):
        # This method can be called to flip the Q image vertically
        self.img_data = self.img_data[:, :, ::-1, :]
        self.Q_canvas.canvas.clear_center_offsets()
        self.img4d["data"] = self.img_data
        # Update the diffraction image canvas with the flipped data
        self.update_point_detector_virtualimg()
        # Update the process history
        self.Q_canvas.update_metadata("Reciprocal space flipped vertically")

    def clear_diffraction_spots(self):
        _reject_strain_dialog(self)
        self._spot_settings = None
        self._spot_mean = None
        if self._spot_overlay is not None:
            self.Q_canvas.canvas.viewbox.removeItem(self._spot_overlay)
        self._spot_overlay = None
        self._spot_positions = None
        self._spot_scores = None
        self._spot_indices = None

    def _show_diffraction_spots(self):
        if self._spot_overlay is not None:
            self.Q_canvas.canvas.viewbox.removeItem(self._spot_overlay)
            self._spot_overlay = None
        scan_position = self.Q_canvas.canvas.scan_position
        if (
            self._spot_dialog is not None
            or self._spot_positions is None
            or scan_position is None
        ):
            return
        positions = self._spot_positions[scan_position]
        positions = positions[np.isfinite(positions).all(axis=1)]
        if len(positions):
            coordinates = (positions + 0.5) * self.Q_canvas.scale
            self._spot_overlay = pg.ScatterPlotItem(
                x=coordinates[:, 0],
                y=coordinates[:, 1],
                size=7,
                pen=pg.mkPen("y"),
                brush=pg.mkBrush("y"),
                pxMode=True,
            )
            self.Q_canvas.canvas.viewbox.addItem(self._spot_overlay)

    def find_diffraction_spots(self):
        frame = self.Q_canvas.canvas
        _reject_strain_dialog(self)
        if self._spot_dialog is not None:
            self._spot_dialog.raise_()
            return
        if getattr(self, "_alignment_dialog", None) is not None:
            QMessageBox.warning(
                self.Q_canvas,
                "Find Diffraction Spots",
                "Finish center calibration first.",
            )
            return
        if (
            self._alignment_worker is not None
            or self._spot_worker is not None
            or (self.worker is not None and self.worker.isRunning())
        ):
            QMessageBox.warning(
                self.Q_canvas,
                "Find Diffraction Spots",
                "Wait for the current calculation to finish.",
            )
            return
        if frame.scan_position is None:
            QMessageBox.warning(
                self.Q_canvas,
                "Find Diffraction Spots",
                "Select a single scan position first.",
            )
            return
        self.Q_canvas.clean_up(selector=True, buttons=True, modes=True, status_bar=True)
        if self._spot_overlay is not None:
            frame.viewbox.removeItem(self._spot_overlay)
            self._spot_overlay = None
        scale = self.Q_canvas.scale
        center_x = self.Q_center[1] + frame.current_center_offset()[0] + 0.5
        center_y = self.Q_center[0] + frame.current_center_offset()[1] + 0.5
        radius = max(2, min(self.Q_size) * 0.03) * scale
        bounds = QRectF(0, 0, self.Q_size[1] * scale, self.Q_size[0] * scale)
        selectors = []
        for dx, dy, color in (
            (0.15 * self.Q_size[1], 0, "r"),
            (0, 0.15 * self.Q_size[0], "g"),
        ):
            roi = pg.CircleROI(
                [(center_x + dx) * scale - radius, (center_y + dy) * scale - radius],
                radius=radius,
                pen=pg.mkPen(color, width=3),
                movable=True,
                resizable=True,
                maxBounds=bounds,
            )
            roi.addTranslateHandle([0.5, 0.5])
            frame.viewbox.addItem(roi)
            frame.selector.append(roi)
            selectors.append(roi)

        def synchronize(source):
            target = selectors[1] if source is selectors[0] else selectors[0]
            if target.size()[0] == source.size()[0]:
                return
            center = target.pos() + target.size() * 0.5
            target.blockSignals(True)
            try:
                target.setSize(source.size())
                target.setPos(center - target.size() * 0.5)
            finally:
                target.blockSignals(False)

        for roi in selectors:
            roi.sigRegionChanged.connect(synchronize)

        dialog = FindDiffractionSpotsDialog(self.Q_canvas)
        self._spot_dialog = dialog
        self._spot_mean = None
        self._spot_selectors = selectors
        for roi in selectors:
            roi.sigRegionChanged.connect(
                lambda: self._update_spot_regions(selectors, dialog)
            )
        dialog.extent.valueChanged.connect(
            lambda: self._update_spot_regions(selectors, dialog)
        )
        dialog.threshold.valueChanged.connect(self._clear_spot_test)
        dialog.gaussian_check.toggled.connect(self._clear_spot_test)
        dialog.dipped_check.toggled.connect(self._clear_spot_test)
        dialog.edge_check.toggled.connect(self._clear_spot_test)
        dialog.test_requested.connect(
            lambda: self._test_spot_detection(selectors, dialog)
        )
        dialog.proceed_requested.connect(
            lambda: self._proceed_spot_detection(selectors, dialog)
        )
        dialog.finished.connect(
            lambda result: self._finish_spot_dialog(dialog, selectors)
        )
        self._update_spot_regions(selectors, dialog)
        _block_canvas_actions(self)
        dialog.show()
        self.Q_canvas.statusBar.showMessage(
            "Place the red circle on (1, 0) and the green circle on (0, 1)."
        )

    def _spot_parameters(self, selectors, extent):
        frame = self.Q_canvas.canvas
        if frame.scan_position is None or any(
            roi not in frame.selector for roi in selectors
        ):
            raise ValueError("Select both basis spots at a single scan position.")
        scale = self.Q_canvas.scale
        offset_x, offset_y = frame.current_center_offset()
        center = np.array([self.Q_center[1] + offset_x, self.Q_center[0] + offset_y])
        vectors = []
        for roi in selectors:
            point = (roi.pos() + roi.size() * 0.5) / scale
            vectors.append(np.array([point.x() - 0.5, point.y() - 0.5]) - center)
        if abs(np.linalg.det(np.asarray(vectors))) < 1e-8:
            raise ValueError("Select two non-collinear basis vectors.")
        radius = selectors[0].size()[0] / (2 * scale)
        if radius < 1:
            raise ValueError("The fitting radius must be at least one pixel.")
        vectors, indices = generate_vector_pattern(vectors[0], vectors[1], extent)
        return center, vectors, indices, radius

    def _clear_spot_test(self):
        if self._spot_test_overlay is not None:
            self.Q_canvas.canvas.viewbox.removeItem(self._spot_test_overlay)
            self._spot_test_overlay = None
        if self._spot_test_active:
            self._spot_test_active = False
            if self._spot_worker is None:
                self.Q_canvas.statusBar.showMessage(
                    "Test preview cleared; test again to see updated results."
                )

    def _update_spot_regions(self, selectors, dialog):
        self._clear_spot_test()
        if self._spot_regions is not None:
            self.Q_canvas.canvas.viewbox.removeItem(self._spot_regions)
            self._spot_regions = None
        try:
            center, vectors, _, radius = self._spot_parameters(
                selectors, dialog.extent.value()
            )
        except ValueError:
            return
        points = (vectors + center + 0.5) * self.Q_canvas.scale
        self._spot_regions = pg.ScatterPlotItem(
            x=points[:, 0],
            y=points[:, 1],
            size=2 * radius * self.Q_canvas.scale,
            symbol="o",
            pen=pg.mkPen((100, 200, 255, 180), width=1),
            brush=None,
            pxMode=False,
        )
        self.Q_canvas.canvas.viewbox.addItem(self._spot_regions)

    def _spot_template(self, radius, apply_gaussian, use_dipped, match_edges=False):
        """Template cut from the average center disk of all patterns."""
        frame = self.Q_canvas.canvas
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            probe = getattr(frame, "center_probe", None)
            if probe is not None:
                if use_dipped:
                    return sigmoid_probe_template(probe, frame.center_probe_radius)
                center = (probe.shape[1] // 2, probe.shape[0] // 2)
                half = min(
                    max(
                        3,
                        int(np.ceil(1.4 * min(radius, frame.center_probe_radius))) + 1,
                    ),
                    *center,
                )
                return make_template(probe, center, half, apply_gaussian, match_edges)
            if self._spot_mean is None:
                offsets = _center_offsets(frame, self.img_data.shape[:2])
                self._spot_mean = subpixel_shifted_diffraction_mean(
                    self.img_data, *offsets
                )
            if use_dipped:
                return dipped_spot_template(
                    self._spot_mean,
                    radius,
                    frame.center_offsetx is not None,
                    apply_gaussian,
                )
            return spot_template(
                self._spot_mean,
                radius,
                frame.center_offsetx is not None,
                apply_gaussian,
                match_edges,
            )
        finally:
            QApplication.restoreOverrideCursor()

    def _test_spot_detection(self, selectors, dialog):
        self._clear_spot_test()
        try:
            center, vectors, _, radius = self._spot_parameters(
                selectors, dialog.extent.value()
            )
            gaussian = dialog.gaussian_check.isChecked()
            use_dipped = dialog.dipped_check.isChecked()
            match_edges = dialog.edge_check.isChecked()
            positions, _ = find_diffraction_spots(
                self.Q_canvas.canvas.current_img,
                center,
                vectors,
                radius,
                self._spot_template(radius, gaussian, use_dipped, match_edges),
                dialog.threshold.value() / 100,
                gaussian,
                match_edges,
                use_dipped=use_dipped,
            )
        except ValueError as exc:
            QMessageBox.warning(self.Q_canvas, "Find Diffraction Spots", str(exc))
            return
        positions = positions[np.isfinite(positions).all(axis=1)]
        if len(positions):
            points = (positions + 0.5) * self.Q_canvas.scale
            self._spot_test_overlay = pg.ScatterPlotItem(
                x=points[:, 0],
                y=points[:, 1],
                size=7,
                pen=pg.mkPen("y"),
                brush=pg.mkBrush("y"),
                pxMode=True,
            )
            self.Q_canvas.canvas.viewbox.addItem(self._spot_test_overlay)
        self._spot_test_active = True
        self.Q_canvas.statusBar.showMessage(
            f"Test: found {len(positions)} of {len(vectors)} predicted spots."
        )

    def _proceed_spot_detection(self, selectors, dialog):
        if self._start_spot_worker(
            selectors,
            dialog.extent.value(),
            dialog.threshold.value() / 100,
            dialog.gaussian_check.isChecked(),
            dialog.dipped_check.isChecked(),
            dialog.edge_check.isChecked(),
        ):
            dialog.accept()

    def _finish_spot_dialog(self, dialog, selectors):
        _restore_canvas_actions(self)
        self._spot_dialog = None
        self._spot_selectors = None
        self._clear_spot_test()
        if self._spot_regions is not None:
            self.Q_canvas.canvas.viewbox.removeItem(self._spot_regions)
            self._spot_regions = None
        if any(roi in self.Q_canvas.canvas.selector for roi in selectors):
            self.Q_canvas.point_detector()
        self._show_diffraction_spots()
        dialog.deleteLater()

    def _start_spot_worker(
        self,
        selectors,
        extent,
        min_correlation=0.5,
        apply_gaussian=False,
        use_dipped=False,
        match_edges=False,
    ):
        frame = self.Q_canvas.canvas
        try:
            _, vectors, indices, radius = self._spot_parameters(selectors, extent)
            template = self._spot_template(
                radius, apply_gaussian, use_dipped, match_edges
            )
        except ValueError as exc:
            QMessageBox.warning(self.Q_canvas, "Find Diffraction Spots", str(exc))
            return False
        offsets_x, offsets_y = _center_offsets(frame, self.img_data.shape[:2])
        centers_x = offsets_x + self.Q_center[1]
        centers_y = offsets_y + self.Q_center[0]
        worker = DiffractionSpotWorker(
            self.img_data,
            centers_x,
            centers_y,
            vectors,
            radius,
            template,
            min_correlation,
            apply_gaussian,
            match_edges,
            use_dipped=use_dipped,
        )
        worker.indices = indices
        self._spot_worker = worker
        total = self.img_data.shape[0] * self.img_data.shape[1]
        self.Q_canvas.progressBar.setRange(0, total)
        self.Q_canvas.progressBar.setValue(0)
        self.Q_canvas.toggle_progress_bar("ON")
        self.Q_canvas.statusBar.showMessage(
            f"Finding diffraction spots: 0/{total} patterns"
        )
        self.Q_canvas.setEnabled(False)
        self.R_canvas.setEnabled(False)
        worker.progress.connect(self.Q_canvas.spot_progress)
        worker.finished.connect(self.Q_canvas.spot_finished)
        worker.start()
        return True

    def _spot_finished(self):
        worker = self._spot_worker
        self._spot_worker = None
        self.Q_canvas.setEnabled(True)
        self.R_canvas.setEnabled(True)
        self.Q_canvas.toggle_progress_bar("OFF")
        self.Q_canvas.progressBar.setRange(0, 0)
        if worker.error is not None:
            self.Q_canvas.statusBar.showMessage("Diffraction spot detection failed.")
            QMessageBox.warning(self.Q_canvas, "Find Diffraction Spots", worker.error)
        else:
            self.clear_diffraction_spots()
            self._spot_positions, self._spot_scores, self._spot_indices = (
                worker.positions,
                worker.scores,
                worker.indices,
            )
            self._spot_settings = (
                worker.vectors,
                worker.radius,
                worker.template,
                worker.min_correlation,
                worker.apply_gaussian,
                worker.use_dipped,
                worker.match_edges,
            )
            self._show_diffraction_spots()
            self.Q_canvas.statusBar.showMessage("Diffraction spot detection complete.")
        worker.deleteLater()

    def get_strain_map(self):
        if self._strain_dialog is not None:
            self._strain_dialog.raise_()
            return
        if (
            self._spot_dialog is not None
            or getattr(self, "_alignment_dialog", None) is not None
            or self._alignment_worker is not None
            or self._spot_worker is not None
            or (self.worker is not None and self.worker.isRunning())
        ):
            QMessageBox.warning(
                self.Q_canvas, "Get Strain Map", "Finish the current operation first."
            )
            return
        frame = self.Q_canvas.canvas
        if self._spot_positions is None:
            QMessageBox.warning(
                self.Q_canvas,
                "Get Strain Map",
                'Run "Find Diffraction Spots" with "Find all" first.',
            )
            return

        previous_position = frame.scan_position
        self.Q_canvas.clean_up(selector=True, buttons=True, modes=True, status_bar=True)
        self.R_canvas.clean_up(selector=True, buttons=True, modes=True, status_bar=True)
        self.rectangle_detector_virtualimg()
        dialog = StrainReferenceDialog(self.Q_canvas)
        self._strain_dialog = dialog
        dialog.proceed_requested.connect(lambda: self._proceed_strain_map(dialog))
        dialog.finished.connect(
            lambda result: self._finish_strain_dialog(dialog, previous_position)
        )
        self.update_rectangle_detector_virtualimg()
        self.R_canvas.statusBar.showMessage("Select reference region")
        _block_canvas_actions(self)
        dialog.show()

    def _strain_reference_region(self):
        if not self.R_canvas.canvas.selector:
            raise ValueError(
                "The reference rectangle was removed. Cancel and start again."
            )
        selector = self.R_canvas.canvas.selector[0]
        start = selector.pos() / self.R_canvas.scale
        end = (selector.pos() + selector.size()) / self.R_canvas.scale
        region = (
            slice(max(0, int(start.y())), min(self.R_size[0], int(end.y()))),
            slice(max(0, int(start.x())), min(self.R_size[1], int(end.x()))),
        )
        if any(part.stop <= part.start for part in region):
            raise ValueError(
                "The reference region must contain at least one scan position."
            )
        return region

    def _show_strain_regions(self):
        self._clear_strain_regions()
        vectors, radius = self._spot_settings[:2]
        scale = self.Q_canvas.scale
        # The reference pattern is aligned to the pattern center.
        points = (vectors + (self.Q_center[1], self.Q_center[0]) + 0.5) * scale
        self._strain_regions = pg.ScatterPlotItem(
            x=points[:, 0],
            y=points[:, 1],
            size=2 * radius * scale,
            symbol="o",
            pen=pg.mkPen((100, 200, 255, 180), width=1),
            brush=None,
            pxMode=False,
        )
        self.Q_canvas.canvas.viewbox.addItem(self._strain_regions)

    def _clear_strain_regions(self):
        if self._strain_regions is not None:
            self.Q_canvas.canvas.viewbox.removeItem(self._strain_regions)
            self._strain_regions = None

    def _proceed_strain_map(self, dialog):
        (
            vectors,
            radius,
            template,
            min_correlation,
            apply_gaussian,
            use_dipped,
            match_edges,
        ) = self._spot_settings
        frame = self.Q_canvas.canvas
        try:
            region = self._strain_reference_region()
            offsets_x, offsets_y = _center_offsets(frame, self.R_size)
            QApplication.setOverrideCursor(Qt.WaitCursor)
            try:
                pattern = subpixel_shifted_diffraction_mean(
                    self.img_data[region], offsets_x[region], offsets_y[region]
                )
            finally:
                QApplication.restoreOverrideCursor()
            reference_center = (self.Q_center[1], self.Q_center[0])
            reference, _ = find_diffraction_spots(
                pattern,
                reference_center,
                vectors,
                radius,
                template,
                min_correlation,
                apply_gaussian,
                match_edges,
                use_dipped=use_dipped,
            )
            centers = np.stack(
                (offsets_x + self.Q_center[1], offsets_y + self.Q_center[0]),
                axis=-1,
            )
            strains = calculate_strain_maps(
                self._spot_positions,
                reference,
                centers,
                reference_center,
                dialog.dp_rotation.value(),
            )
            if not np.isfinite(strains[0]).any():
                raise ValueError(
                    "No scan position shares two non-collinear spots with the reference. "
                    "Choose another region or repeat spot detection."
                )
        except ValueError as exc:
            QMessageBox.warning(self.R_canvas, "Get Strain Map", str(exc))
            return
        found = np.isfinite(reference).all(axis=1).sum()
        dialog.accept()
        self.R_canvas.display_gpa_result(
            strains, dialog.strain_limit.value(), dialog.rotation_limit.value()
        )
        omega_name = self.R_canvas.canvas.canvas_name + "_oxy"
        self.R_canvas.parent().preview_dict[omega_name].setWindowTitle(
            "Omega (degrees)"
        )
        self.Q_canvas.statusBar.showMessage(
            f"Strain map calculated with {found} reference spots."
        )

    def _finish_strain_dialog(self, dialog, previous_position):
        _restore_canvas_actions(self)
        self._strain_dialog = None
        self._clear_strain_regions()
        self.R_canvas.point_detector()
        if previous_position is not None:
            selector = self.R_canvas.canvas.selector[0]
            y, x = previous_position
            center = QPointF(x + 0.5, y + 0.5) * self.R_canvas.scale
            selector.setPos(center - selector.size() * 0.5)
        self.update_point_detector_virtualimg()
        self.Q_canvas.point_detector()
        self.R_canvas.statusBar.showMessage("Ready")
        dialog.deleteLater()

    def align_diffraction_patterns(self):
        if self._alignment_worker is not None:
            self.Q_canvas.statusBar.showMessage(
                "Diffraction center calibration is already running."
            )
            return
        if self.worker is not None and self.worker.isRunning():
            QMessageBox.warning(
                self.Q_canvas,
                "Calibrate Center",
                "Wait for the virtual image calculation to finish before calibrating.",
            )
            return
        if getattr(self, "_alignment_dialog", None) is not None:
            self._alignment_dialog.raise_()
            return
        self.Q_canvas.clean_up(selector=True, buttons=True, modes=True, status_bar=True)
        self.Q_canvas.statusBar.showMessage(
            "Drag the square to select the diffraction pattern center."
        )
        x_range = self.Q_canvas.img_size[-1] * self.Q_canvas.scale
        y_range = self.Q_canvas.img_size[-2] * self.Q_canvas.scale
        x0 = self.Q_center[1] * self.Q_canvas.scale
        y0 = self.Q_center[0] * self.Q_canvas.scale
        size = 0.1 * min(x_range, y_range)
        selector = pg.RectROI(
            [x0 - size / 2, y0 - size / 2],
            [size, size],
            pen=pg.mkPen("yellow", width=5),
            movable=True,
            rotatable=False,
            resizable=True,
            removable=True,
            aspectLocked=True,
            maxBounds=QRectF(0, 0, x_range, y_range),
        )

        self.Q_canvas.canvas.selector.append(selector)
        self.Q_canvas._make_active_selector(selector)
        self.Q_canvas.canvas.viewbox.addItem(selector)

        dialog = AlignDiffractionDialog(scan_size=self.R_size, parent=self.Q_canvas)
        self._alignment_dialog = dialog
        self._alignment_selector = selector
        self._alignment_crosshair = None
        dialog.probe_region_check.toggled.connect(self._toggle_alignment_probe_region)
        _block_canvas_actions(self)
        dialog.finished.connect(
            lambda result: self._finish_diffraction_alignment(dialog, selector, result)
        )
        dialog.show()

    def _toggle_alignment_probe_region(self, enabled):
        frame = self.R_canvas.canvas
        if not enabled:
            selector = getattr(self, "_alignment_probe_selector", None)
            if selector is not None:
                frame.viewbox.removeItem(selector)
                self._alignment_probe_selector = None
                self.R_canvas.statusBar.showMessage("Ready")
            for existing, visible in getattr(self, "_alignment_hidden_selectors", []):
                existing.setVisible(visible)
            self._alignment_hidden_selectors = []
            return
        self._alignment_hidden_selectors = [
            (existing, existing.isVisible()) for existing in frame.selector
        ]
        for existing, _ in self._alignment_hidden_selectors:
            existing.setVisible(False)
        width = self.R_size[1] * self.R_canvas.scale
        height = self.R_size[0] * self.R_canvas.scale
        selection_width = max(self.R_canvas.scale, width * 0.5)
        selection_height = max(self.R_canvas.scale, height * 0.5)
        selector = pg.RectROI(
            [(width - selection_width) * 0.5, (height - selection_height) * 0.5],
            [selection_width, selection_height],
            pen=pg.mkPen("yellow", width=3),
            movable=True,
            resizable=True,
            sideScalers=True,
            rotatable=False,
            maxBounds=QRectF(0, 0, width, height),
        )
        frame.viewbox.addItem(selector)
        self._alignment_probe_selector = selector
        self.R_canvas.statusBar.showMessage("Select the probe template region.")

    def _alignment_probe_region(self):
        selector = self._alignment_probe_selector
        if selector is None:
            raise ValueError("Select a probe template region on the virtual image.")
        start = selector.pos() / self.R_canvas.scale
        end = (selector.pos() + selector.size()) / self.R_canvas.scale
        region = (
            slice(max(0, int(start.y())), min(self.R_size[0], int(end.y()))),
            slice(max(0, int(start.x())), min(self.R_size[1], int(end.x()))),
        )
        if any(part.stop <= part.start for part in region):
            raise ValueError(
                "The probe region must contain at least one scan position."
            )
        return region

    def _diffraction_refine_region(self, selector):
        pos = selector.pos()
        size = selector.size()
        scale = self.Q_canvas.scale
        return (
            round(pos.x() / scale),
            round((pos.x() + size.x()) / scale),
            round(pos.y() / scale),
            round((pos.y() + size.y()) / scale),
        )

    def test_diffraction_center(
        self,
        threshold,
        apply_gaussian=False,
    ):
        selector = self._alignment_selector
        if selector not in self.Q_canvas.canvas.selector:
            QMessageBox.warning(
                self.Q_canvas,
                "Calibrate Center",
                "The calibration selection is no longer available.",
            )
            return
        region = self._diffraction_refine_region(selector)
        if region[0] >= region[1] or region[2] >= region[3]:
            QMessageBox.warning(
                self.Q_canvas, "Calibrate Center", "Select a non-empty region."
            )
            return
        frame = self.Q_canvas.canvas
        x, y = get_origin_single_dp(
            frame.current_img,
            refine_region=region,
            threshold=threshold,
            apply_gaussian=apply_gaussian,
        )
        if not np.isfinite(x) or not np.isfinite(y):
            QMessageBox.warning(
                self.Q_canvas, "Calibrate Center", "No center was detected."
            )
            return
        self.Q_canvas.show_crosshair((x, y))
        self._alignment_crosshair = self.Q_canvas.crosshair
        self.Q_canvas.statusBar.showMessage(
            f"Rough CoM center: x={x:.2f}, y={y:.2f} px"
        )

    def _finish_diffraction_alignment(self, dialog, selector, result):
        _restore_canvas_actions(self)
        self._alignment_dialog = None
        self._alignment_selector = None
        probe_region = None
        probe_error = None
        if result == QDialog.Accepted and dialog.probe_region_check.isChecked():
            try:
                probe_region = self._alignment_probe_region()
            except ValueError as exc:
                probe_error = str(exc)
        self._toggle_alignment_probe_region(False)
        crosshair = getattr(self, "_alignment_crosshair", None)
        if crosshair is not None and self.Q_canvas.crosshair is crosshair:
            for line in crosshair:
                self.Q_canvas.canvas.plot.removeItem(line)
            self.Q_canvas.crosshair = None
        self._alignment_crosshair = None
        if result == QDialog.Accepted:
            # if dialog.shift_dp:
            #     QMessageBox.warning(
            #         self.Q_canvas, "Calibrate Center",
            #         "Shifting diffraction data is not implemented. Disable this option to calibrate the view.",
            #     )
            if probe_error is not None:
                QMessageBox.warning(self.Q_canvas, "Calibrate Center", probe_error)
            elif self.worker is not None and self.worker.isRunning():
                QMessageBox.warning(
                    self.Q_canvas,
                    "Calibrate Center",
                    "Wait for the virtual image calculation to finish before calibrating.",
                )
            elif selector not in self.Q_canvas.canvas.selector:
                QMessageBox.warning(
                    self.Q_canvas,
                    "Calibrate Center",
                    "The calibration selection is no longer available.",
                )
            else:
                region = self._diffraction_refine_region(selector)
                if region[0] >= region[1] or region[2] >= region[3]:
                    QMessageBox.warning(
                        self.Q_canvas, "Calibrate Center", "Select a non-empty region."
                    )
                else:
                    self._start_alignment_worker(
                        region,
                        dialog.threshold_value,
                        dialog.batch_size_value,
                        dialog.fit_plane,
                        dialog.apply_gaussian,
                        dialog.use_sigmoid,
                        dialog.match_edges,
                        dialog.use_synthetic,
                        dialog.synthetic_radius_value,
                        probe_region,
                    )
        if selector in self.Q_canvas.canvas.selector:
            self.Q_canvas.point_detector()
        if self._alignment_worker is None:
            self.Q_canvas.statusBar.showMessage("Ready")
        dialog.deleteLater()

    def _start_alignment_worker(
        self,
        region,
        threshold,
        batch_rows,
        fit_plane,
        apply_gaussian=False,
        use_sigmoid=False,
        match_edges=False,
        synthetic_probe=False,
        synthetic_radius=None,
        probe_region=None,
    ):
        frame = self.Q_canvas.canvas
        offset_x = frame.center_offsetx
        offset_y = frame.center_offsety
        if offset_x is not None:
            reference_x, reference_y = frame.current_center_offset()
            region = (
                region[0] - round(reference_x),
                region[1] - round(reference_x),
                region[2] - round(reference_y),
                region[3] - round(reference_y),
            )
        self._alignment_worker = DiffractionAlignmentWorker(
            self.img_data,
            region,
            threshold,
            batch_rows,
            fit_plane,
            offset_x,
            offset_y,
            apply_gaussian,
            use_sigmoid,
            match_edges,
            synthetic_probe,
            synthetic_radius,
            probe_region,
        )
        total = self.img_data.shape[0] * self.img_data.shape[1]
        self.Q_canvas.progressBar.setRange(0, total)
        self.Q_canvas.progressBar.setValue(0)
        self.Q_canvas.toggle_progress_bar("ON")
        self.Q_canvas.statusBar.showMessage(
            f"Calculating diffraction centers: 0/{total} patterns"
        )
        self.Q_canvas.setEnabled(False)
        self.R_canvas.setEnabled(False)
        self._alignment_worker.progress.connect(self.Q_canvas.alignment_progress)
        self._alignment_worker.fitting.connect(self.Q_canvas.alignment_fitting)
        self._alignment_worker.finished.connect(self.Q_canvas.alignment_finished)
        self._alignment_worker.start()

    def _alignment_finished(self):
        worker = self._alignment_worker
        self._alignment_worker = None
        self.Q_canvas.setEnabled(True)
        self.R_canvas.setEnabled(True)
        self.Q_canvas.toggle_progress_bar("OFF")
        self.Q_canvas.progressBar.setRange(0, 0)
        if worker.error is not None:
            self.Q_canvas.statusBar.showMessage(
                "Diffraction center calibration failed."
            )
            QMessageBox.warning(self.Q_canvas, "Calibrate Center", worker.error)
        else:
            origins_x, origins_y = worker.origins
            self.clear_diffraction_spots()
            q_height, q_width = self.Q_size
            self.Q_canvas.canvas.center_probe = getattr(worker, "probe", None)
            self.Q_canvas.canvas.center_probe_radius = getattr(
                worker, "probe_radius", None
            )
            self.Q_canvas.canvas.center_offsetx = origins_x - q_width // 2
            self.Q_canvas.canvas.center_offsety = origins_y - q_height // 2
            if self.Q_canvas.canvas.scan_position is None:
                self.update_rectangle_detector_virtualimg()
            self.Q_canvas.canvas.custom_auto_range()
            self.update_point_detector_diffraction()
            message = "Diffraction center calibration complete."
            if worker.fallback_count:
                message += (
                    f" Template matching failed for {worker.fallback_count} of "
                    f"{origins_x.size} patterns; center of mass was used for them."
                )
            self.Q_canvas.statusBar.showMessage(message)
        worker.deleteLater()


# ================= 4D-STEM dataset saving ============================
def _save_4dstem_dataset(file_path, selected_type, img4d):
    try:
        img_to_save = {}
        if selected_type == "Numpy Array Files (*.npy)":
            data = img4d["data"]
            if hasattr(data, "compute"):
                out = np.lib.format.open_memmap(
                    file_path,
                    mode="w+",
                    dtype=np.dtype(data.dtype),
                    shape=tuple(data.shape),
                )
                da.store(data, out, lock=False)
                out.flush()
                del out
            else:
                np.save(file_path, data)
            # Save metadata in a separate JSON file
            metadata = {
                key: img4d[key]
                for key in ["axes", "metadata", "original_metadata"]
                if key in img4d.keys()
            }
            metadata_path = file_path.rsplit(".", 1)[0] + ".json"
            with open(metadata_path, "w") as jfile:
                json.dump(metadata, jfile, indent=4)
        elif selected_type == "Pickle Dictionary Files (*.pkl)":
            data = img4d["data"]
            if hasattr(data, "compute"):
                data = data.compute()  # Compute the dask array if it's lazy-loaded
            img_to_save["data"] = data
            for key in ["axes", "metadata", "original_metadata"]:
                if key in img4d.keys():
                    img_to_save[key] = img4d[key]
            with open(file_path, "wb") as f:
                pickle.dump(img_to_save, f)
            del img_to_save["data"]  # Remove the data from memory after saving
        elif selected_type == "USID (*.hdf5)":
            for key in ["data", "axes", "metadata", "original_metadata"]:
                if key in img4d.keys():
                    img_to_save[key] = img4d[key]
            if os.path.exists(file_path):
                os.remove(file_path)  # Remove existing file to avoid appending to it
            usid_writer(file_path, img_to_save)
        return None
    except Exception as exc:
        return exc


# ================== Annular selector ROI ============================
class AnnularROI(pg.CircleROI):
    sigAnnulusChangeFinished = pyqtSignal(object)

    def __init__(self, center, inner_radius, outer_radius, **kwargs):
        # center: tuple/list of (x, y) in scene coordinates
        self.inner_radius = float(inner_radius)
        self.outer_radius = float(outer_radius)
        self.center = (float(center[0]), float(center[1]))

        pos_inner = (
            self.center[0] - self.inner_radius,
            self.center[1] - self.inner_radius,
        )
        super().__init__(pos_inner, radius=self.inner_radius, **kwargs)

        pen = kwargs.get("pen", pg.mkPen("yellow", width=5))
        movable = kwargs.get("movable", True)
        rotatable = kwargs.get("rotatable", False)
        resizable = kwargs.get("resizable", True)
        # Add a translate handle to the inner circle for moving the entire annulus
        self.addTranslateHandle([0.5, 0.5])

        # Change handle colors of the inner circle
        handles = self.getHandles()
        handle_pen = pg.mkPen("red", width=5)
        for handle in handles:
            handle.pen = handle_pen
            handle.hoverPen = pg.mkPen("red", width=2)
            handle.currentPen = handle.pen
            handle.update()

        # Outer ring is visual-only; parented so the annulus is one add/remove ROI item.
        self.outer_circle = pg.CircleROI(
            [0, 0],
            radius=self.outer_radius,
            pen=pen,
            movable=movable,
            rotatable=rotatable,
            resizable=resizable,
        )
        self.outer_circle.setParentItem(self)
        self.outer_circle.setZValue(-1)
        self._syncing = False
        # Change handle colors of the outer circle
        outer_handles = self.outer_circle.getHandles()
        for handle in outer_handles:
            handle.pen = handle_pen
            handle.hoverPen = pg.mkPen("red", width=2)
            handle.currentPen = handle.pen
            handle.update()

        self.sigRegionChanged.connect(self.update_outer_circle)
        self.outer_circle.sigRegionChanged.connect(self.update_inner_from_outer)
        self.sigRegionChangeFinished.connect(self._on_inner_change_finished)
        self.outer_circle.sigRegionChangeFinished.connect(
            self._on_outer_change_finished
        )
        self.update_outer_circle()

    def update_outer_circle(self):
        if self._syncing:
            return
        self._syncing = True

        # Parent-local alignment: keep both circles concentric.
        inner_radius = self.size().x() / 2.0
        local_offset = inner_radius - self.outer_radius
        self.outer_circle.blockSignals(True)
        try:
            self.outer_circle.setPos(local_offset, local_offset)
            self.outer_circle.setSize(
                (2.0 * self.outer_radius, 2.0 * self.outer_radius)
            )
        finally:
            self.outer_circle.blockSignals(False)

        pos = self.pos()
        self.inner_radius = inner_radius
        self.center = (pos.x() + inner_radius, pos.y() + inner_radius)

        self._syncing = False

    def update_inner_from_outer(self):
        if self._syncing:
            return
        self._syncing = True

        # Outer circle geometry is in parent-local coordinates.
        outer_pos = self.outer_circle.pos()
        outer_radius = self.outer_circle.size().x() / 2.0

        inner_radius = self.size().x() / 2.0
        center_local = QPointF(
            outer_pos.x() + outer_radius, outer_pos.y() + outer_radius
        )
        inner_center_local = QPointF(inner_radius, inner_radius)
        delta = center_local - inner_center_local

        # Suppress inner ROI signals while it follows the outer ROI.
        self.blockSignals(True)
        try:
            # Move inner circle by center delta; this avoids frame-mixing errors.
            self.setPos(self.pos() + delta)

            # Persist updated annulus geometry.
            self.outer_radius = outer_radius
            pos = self.pos()
            self.center = (pos.x() + inner_radius, pos.y() + inner_radius)

            # Re-anchor outer ring around the new parent origin.
            self.outer_circle.setPos(
                inner_radius - self.outer_radius, inner_radius - self.outer_radius
            )
            self.outer_circle.setSize(
                (2.0 * self.outer_radius, 2.0 * self.outer_radius)
            )
        finally:
            self.blockSignals(False)

        self._syncing = False

    def _on_inner_change_finished(self, _roi=None):
        if self._syncing:
            return
        self.sigAnnulusChangeFinished.emit(self)

    def _on_outer_change_finished(self, _roi=None):
        # Ensure final geometry is synchronized, then emit one finished signal for the annular ROI.
        self.update_inner_from_outer()
        self.sigAnnulusChangeFinished.emit(self)
