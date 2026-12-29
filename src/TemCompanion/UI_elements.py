from PyQt5 import QtWidgets

from PyQt5.QtWidgets import (
    QApplication,
    QMainWindow,
    QVBoxLayout,
    QWidget,
    QPushButton,
    QMessageBox,
    QFileDialog,
    QDialog,
    QAction,
    QHBoxLayout,
    QLineEdit,
    QLabel,
    QComboBox,
    QCheckBox,
    QGroupBox,
    QFormLayout,
    QDialogButtonBox,
    QSlider,
    QMenu,
    QSizePolicy,
    QRadioButton,
    QListWidget,
    QListWidgetItem,
    QTreeWidget,
    QTreeWidgetItem,
    QSpinBox,
    QDoubleSpinBox,
)
from PyQt5.QtCore import Qt, pyqtSignal, QSize, QTimer
from PyQt5.QtGui import (
    QFontMetrics,
    QImage,
    QPixmap,
    QIcon,
    QFont,
    QBrush,
    QIntValidator,
    QDoubleValidator,
    QValidator,
)

import pyqtgraph as pg
import pyqtgraph.exporters
import pyqtgraph.functions as fn
import numpy as np
import copy
import pickle
import json
import os

from skimage.color import hsv2rgb

# Internal modules
from .functions import (
    gamma_correct_lut,
    find_img_by_title,
    calculate_angle_from_3_points,
    norm_img,
)
from .DPC import (
    reconstruct_iDPC,
    reconstruct_dDPC,
    find_rotation_ang_max_contrast,
    find_rotation_ang_min_curl,
)


def Open4DSTEMFileDialog(parent, title, filters, selected_filter="", directory=""):
    """Open a 4D-STEM file dialog with an optional Lazy-load checkbox.

    Returns
    -------
    tuple
        (file_path, selected_name_filter, lazy_enabled)
    """
    dialog = QFileDialog(parent, title, directory)
    dialog.setFileMode(QFileDialog.ExistingFile)
    dialog.setNameFilter(filters)
    if selected_filter:
        dialog.selectNameFilter(selected_filter)

    # Non-native dialog is required to inject custom widgets on all platforms.
    dialog.setOption(QFileDialog.DontUseNativeDialog, True)

    lazy_checkbox = QCheckBox("Do not load data into memory (for large files)")
    lazy_checkbox.setChecked(False)

    layout = dialog.layout()
    row = layout.rowCount()
    layout.addWidget(lazy_checkbox, row, 0, 1, layout.columnCount())

    if dialog.exec_() == QDialog.Accepted:
        files = dialog.selectedFiles()
        file_path = files[0] if files else None
        return file_path, dialog.selectedNameFilter(), lazy_checkbox.isChecked()

    return None, selected_filter, False


# =========== Scale bar class used with pyqtgraph ==============================================
class CustomScaleBar(pg.ScaleBar):
    def __init__(self, parent, dx=1e-9, units="nm", power=1):
        self.parse_units(units, power)
        # # Always receive dx in nm or 1/nm. But internally it uses m or 1/m
        # if units == 'nm' and power == 1:
        #     self.units = 'm'
        # elif units == '1/nm' and power == -1:
        #     self.units = f'm{self.to_superscript(power)}'
        # else: # other units like px
        #     self.units = units
        self.power = power
        # Create a scalebar object with 1 nm or 1/nm default length
        super().__init__(dx, suffix=self.units)
        self.setParentItem(parent)

    def to_superscript(self, text):
        superscript_map = {
            "0": "⁰",
            "1": "¹",
            "2": "²",
            "3": "³",
            "4": "⁴",
            "5": "⁵",
            "6": "⁶",
            "7": "⁷",
            "8": "⁸",
            "9": "⁹",
            "a": "ᵃ",
            "b": "ᵇ",
            "c": "ᶜ",
            "d": "ᵈ",
            "e": "ᵉ",
            "f": "ᶠ",
            "g": "ᵍ",
            "h": "ʰ",
            "i": "ⁱ",
            "j": "ʲ",
            "k": "ᵏ",
            "l": "ˡ",
            "m": "ᵐ",
            "n": "ⁿ",
            "o": "ᵒ",
            "p": "ᵖ",
            "q": "ᑫ",
            "r": "ʳ",
            "s": "ˢ",
            "t": "ᵗ",
            "u": "ᵘ",
            "v": "ᵛ",
            "w": "ʷ",
            "x": "ˣ",
            "y": "ʸ",
            "z": "ᶻ",
            "+": "⁺",
            "-": "⁻",
        }
        return "".join(superscript_map.get(char, char) for char in str(text))

    def parse_units(self, units, power):
        # Always receive dx in nm or 1/nm. But internally it uses m or 1/m
        if units == "nm" and power == 1:
            self.units = "m"
        elif units == "1/nm" and power == -1:
            self.units = f"m{self.to_superscript(power)}"
        else:  # other units like px
            self.units = units

    def make_inverse_units(self):
        if self.units != "px":
            self.power = -self.power
            # Units can only be 'm' or 'm^(-1)' or px
            if self.units == "m":
                self.units = f"m{self.to_superscript(self.power)}"
            elif self.units == "m⁻¹":
                self.units = "m"

    def set_properties(self, font_size, color, location):
        font = QFont()
        font.setPointSize(font_size)
        text_label = self.text
        text_label.setFont(font)
        text_label.setColor(color)
        self.bar.setBrush(pg.mkBrush(color))

        if location == "lower left":
            loc = (0, 1), (0.2, 0.95)
        elif location == "lower right":
            loc = (1, 1), (0.95, 0.95)
        elif location == "upper right":
            loc = (1, 0), (0.95, 0.08)
        elif location == "upper left":
            loc = (0, 0), (0.2, 0.08)
        self.anchor(loc[0], loc[1])

    def update_scale(self, dx):
        # dx is always in nm or 1/nm or px
        if self.units != "px":
            si_dx = dx * 1e-9 if self.power == 1 else dx / 1e-9
            text = fn.siFormat(si_dx, suffix=self.units, power=self.power)
        else:
            text = f"{dx} {self.units}"
        self.text.setText(text)
        self.size = dx
        self.updateBar()

    def toggle_visibility(self, show):
        if show:
            self.show()
        else:
            self.hide()


# =========== Main frame widget to take the image item and maintain the aspect ratio ===========
class MainFrameCanvas(QWidget):
    """A widget that maintains a specified aspect ratio."""

    def __init__(self, data, parent=None):
        # Image canvas that keeps the aspect ratio
        # data is the image dictionary
        super().__init__(parent)
        self.data = data
        # self.img_size = self.parent().img_size

        if len(self.img_size) == 2 and np.isrealobj(self.data["data"]):
            self.data_type = "Image"
        elif len(self.img_size) == 2 and np.iscomplexobj(self.data["data"]):
            self.data_type = "Complex Image"
        elif len(self.img_size) == 3 and np.isrealobj(self.data["data"]):
            self.data_type = "Image Stack"
        else:
            QMessageBox.warning(
                self, "Open File", "Data type and/or dimension not supported!"
            )
            return

        # Load colormap
        self.colormap = self.parent().colormap

        self.ratio = self.img_size[-1] / self.img_size[-2]
        self.img_data = self.data["data"]
        self.center = self.img_size[-1] // 2, self.img_size[-2] // 2
        self.offset_x = 0
        self.offset_y = 0

        # ROI
        self.selector = []
        self.active_selector = None

        self.image_item = None
        self.idx = None
        self.slider = None
        self.colorbar = None
        self.cb_width = 0

        # Playback control for stack images
        self.isPlaying = False
        self.timer = QTimer()
        self.timer.timeout.connect(self.next_frame)

        self.plot = pg.PlotWidget()
        self.plot.setBackground("white")
        self.plot.plotItem.showAxis("left", False)
        self.plot.plotItem.showAxis("bottom", False)
        self.plot.plotItem.setContentsMargins(0, 0, 0, 0)
        self.plot.plotItem.setMenuEnabled(False, enableViewBoxMenu=True)
        self.plot.disableAutoRange()
        self.plot.hideButtons()

        self.viewbox = self.plot.getViewBox()
        self.viewbox.setDefaultPadding(0)
        self.viewbox.enableAutoRange(enable=False)

        self.layout = QVBoxLayout()
        self.layout.setContentsMargins(0, 0, 0, 0)
        self.layout.setSpacing(0)

        if self.data_type == "Image Stack":
            self.stack_size = self.img_data.shape[0]
            self.idx = 0
            self.current_img = self.img_data[self.idx]

            # Slider bar
            self.sh = 34  # Slider height
            self.slider = QSlider(Qt.Horizontal)
            self.slider.setFixedHeight(self.sh)
            self.slider.setRange(0, self.stack_size - 1)
            slider_layout = QHBoxLayout()
            slider_layout.addWidget(self.slider)
            self.frame = QLabel()
            self.frame.setText(f"{self.idx + 1}")
            slider_layout.addWidget(self.frame)
            slider_layout.setContentsMargins(0, 0, 0, 0)
            slider_layout.setSpacing(0)

            self.layout.addLayout(slider_layout)
            self.slider.valueChanged.connect(self.update_frame)

        elif self.data_type == "Image":
            self.current_img = self.img_data
            self.sh = 0

        elif self.data_type == "Complex Image":
            # For complex images, display the phase and amplitude by default, and allow users to switch
            self.current_img = self.complex_to_rgb(self.img_data)
            self.sh = 0

        self.setLayout(self.layout)
        self.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Ignored)
        self._resize_event(self.size())

        self.attribute = self.parent().attribute

    @property
    def img_size(self):
        return self.parent().img_size

    @img_size.setter
    def img_size(self, value):
        self.parent().img_size = value

    def complex_to_rgb(self, img):
        """
        Convert complex array to RGB using hue for phase and saturation for magnitude.

        Parameters:
        img: complex array
        """
        # Get magnitude and phase
        mag = np.abs(img)
        phase = np.angle(img)

        # Normalize magnitude to [0, 1]
        mag_norm = norm_img(mag)

        # Create HSV array: hue = phase, saturation = magnitude, value = 1
        h = (phase + np.pi) / (2 * np.pi)  # Convert phase from [-π, π] to [0, 1]
        s = np.ones_like(h)  # Saturation set to 1
        v = mag_norm  # Brightness based on normalized magnitude

        # Convert HSV to RGB
        hsv = np.stack([h, s, v], axis=-1)
        rgb = hsv2rgb(hsv)

        return rgb

    def keyPressEvent(self, event):
        if event.key() == Qt.Key_Space and self.data_type == "Image Stack":
            self.toggle_play()
        if event.key() == Qt.Key_Comma and self.data_type == "Image Stack":
            if self.slider.value() > 1:
                self.slider.setValue(self.slider.value() - 1)
            else:
                self.slider.setValue(self.slider.maximum())
        if event.key() == Qt.Key_Period and self.data_type == "Image Stack":
            if self.slider.value() < self.slider.maximum():
                self.slider.setValue(self.slider.value() + 1)
            else:
                self.slider.setValue(0)

        # Key events for moving the selector ROI
        if event.key() == Qt.Key_Up:
            if self.active_selector is not None:
                selector_box = self.active_selector.parentBounds()
                x0 = selector_box.x()
                y0 = selector_box.y()
                x1 = x0 + selector_box.width()
                y1 = y0 + selector_box.height()
                step = 1 * self.parent().scale
                if y0 >= step:
                    self.active_selector.setPos([x0, y0 - step])

        elif event.key() == Qt.Key_Down:
            if self.active_selector is not None:
                selector_box = self.active_selector.parentBounds()
                x0 = selector_box.x()
                y0 = selector_box.y()
                x1 = x0 + selector_box.width()
                y1 = y0 + selector_box.height()
                step = 1 * self.parent().scale
                if y1 <= (self.img_size[0] * self.parent().scale - step):
                    self.active_selector.setPos([x0, y0 + step])

        elif event.key() == Qt.Key_Left:
            if self.active_selector is not None:
                selector_box = self.active_selector.parentBounds()
                x0 = selector_box.x()
                y0 = selector_box.y()
                x1 = x0 + selector_box.width()
                y1 = y0 + selector_box.height()
                step = 1 * self.parent().scale
                if x0 >= step:
                    self.active_selector.setPos([x0 - step, y0])

        elif event.key() == Qt.Key_Right:
            if self.active_selector is not None:
                selector_box = self.active_selector.parentBounds()
                x0 = selector_box.x()
                y0 = selector_box.y()
                x1 = x0 + selector_box.width()
                y1 = y0 + selector_box.height()
                step = 1 * self.parent().scale
                if x1 <= (self.img_size[1] * self.parent().scale - step):
                    self.active_selector.setPos([x0 + step, y0])

        elif event.key() == Qt.Key_Plus or event.key() == Qt.Key_Equal:
            if (
                self.active_selector is not None
                and self.parent().mode_control["lineprofile"]
            ):
                size = self.active_selector.size()
                length, width = size.x(), size.y()
                step = 1 * self.parent().scale
                width += step
                self.active_selector.setSize([length, width])

        elif event.key() == Qt.Key_Minus or event.key() == Qt.Key_Underscore:
            if (
                self.active_selector is not None
                and self.parent().mode_control["lineprofile"]
            ):
                size = self.active_selector.size()
                length, width = size.x(), size.y()
                step = 1 * self.parent().scale
                if width > step:
                    width -= step
                    self.active_selector.setSize([length, width])

    def toggle_play(self):
        self.isPlaying = not self.isPlaying
        t = self.parent().attribute.get("playback_speed", 100)
        if self.isPlaying:
            self.timer.start(t)
        else:
            self.timer.stop()

    def next_frame(self):
        if self.slider.value() < self.slider.maximum():
            self.slider.setValue(self.slider.value() + 1)
        else:
            self.slider.setValue(0)

    def create_img(self, cmap="gray", pvmin=0.1, pvmax=99.9, gamma=1.0):
        scale = self.parent().scale
        self.center = self.img_size[-1] // 2, self.img_size[-2] // 2
        self.offset_x = (
            self.data["axes"][-1]["offset"]
            if len(self.data["axes"]) > 1 and "offset" in self.data["axes"][-1].keys()
            else 0
        )
        self.offset_y = (
            self.data["axes"][-2]["offset"]
            if len(self.data["axes"]) > 1 and "offset" in self.data["axes"][-2].keys()
            else 0
        )

        # Clear previous image item if exists
        if self.image_item is not None:
            self.viewbox.removeItem(self.image_item)
            self.image_item = None

        if self.data_type in ["Image", "Image Stack", "FFT"]:
            # Calculate vmin and vmax with percentile
            if self.data_type == "Image Stack":
                # For stacks, calculate vmin and vmax based on the entire stack
                self.attribute["vmin"] = np.percentile(self.img_data, pvmin)
                self.attribute["vmax"] = np.percentile(self.img_data, pvmax)
            else:
                self.attribute["vmin"] = np.percentile(self.current_img, pvmin)
                self.attribute["vmax"] = np.percentile(self.current_img, pvmax)

            # Create image item
            self.image_item = pg.ImageItem(
                self.current_img,
                axisOrder="row-major",
                autoLevels=False,
                levels=(self.attribute["vmin"], self.attribute["vmax"]),
            )

            lut = self.colormap[cmap]
            lut = gamma_correct_lut(lut, gamma)
            self.image_item.setLookupTable(lut)

        elif self.data_type == "Complex Image":
            self.attribute["complex_display"] = "Phase"
            self.current_img = self.complex_to_rgb(self.img_data)
            self.image_item = pg.ImageItem(
                self.current_img, axisOrder="row-major", autoLevels=False, levels=(0, 1)
            )  # For RGB images, levels are typically [0, 255] or [0, 1]. Here we use [0, 1] since it's normalized.

        self.image_item.setScale(scale)
        self.viewbox.addItem(self.image_item)

        self.viewbox.invertY(True)  # To match the image coordinate system
        self.viewbox.setAspectLocked(True)
        # self.viewbox.setLimits(xMin=0, xMax=self.img_size[-1]*scale, yMin=0, yMax=self.img_size[-2]*scale)
        # Redefined autorange button
        self.custom_auto_range()
        # Create the wheel for complex images
        self.create_wheel()

    def create_wheel(self):
        # Create a wheel to show angle and magnitude
        scale = self.parent().scale
        # Use spatial dimensions for wheel size. For stacks, img_size[0] is frame count.
        wheel_size = max(2, min(self.img_size[-2], self.img_size[-1]) // 10)
        y, x = np.indices((wheel_size, wheel_size))
        center = wheel_size // 2, wheel_size // 2
        x = x - center[0]
        y = y - center[1]
        rho = np.hypot(y, x)  # calculate sqrt(x**2 + y**2)
        phi = np.arctan2(y, x)
        wheel = rho * np.exp(1j * phi)

        self.complex_wheel = self.complex_to_rgb(wheel)
        # Rotate the wheel by 180 degrees to match the phase direction in the image
        self.complex_wheel = np.rot90(self.complex_wheel, 2)
        # Add alpha channel to make the background transparent
        alpha = np.zeros((wheel_size, wheel_size, 1), dtype=np.uint8)
        alpha[rho > wheel_size // 2] = 0
        alpha[rho <= wheel_size // 2] = 255
        self.complex_wheel = np.dstack((self.complex_wheel, alpha))

        self.wheel_item = pg.ImageItem(
            self.complex_wheel, axisOrder="row-major", autoLevels=False, levels=(0, 1)
        )
        self.wheel_item.setScale(scale)

        self.viewbox.addItem(self.wheel_item)

        if self.image_item is not None:
            self.wheel_item.setZValue(
                self.image_item.zValue() + 1
            )  # Ensure the wheel is on top of the image
        self.wheel_item.hide()  # Hide the wheel by default

    def toggle_colorbar(self, show):
        self.attribute["colorbar"] = show
        # Create a colorbar on the right side of the image
        if show:
            if self.colorbar is None:
                if self.image_item is not None:
                    cb_width = 25
                    lut = self.colormap[self.attribute["cmap"]]
                    lut = gamma_correct_lut(lut, self.attribute["gamma"])
                    cm = pg.ColorMap(pos=np.linspace(0, 1, 256), color=lut)
                    self.colorbar = pg.ColorBarItem(
                        values=(self.attribute["vmin"], self.attribute["vmax"]),
                        width=cb_width,
                        colorMap=cm,
                        interactive=False,
                    )
                    self.colorbar.setImageItem(
                        self.image_item, insert_in=self.plot.plotItem
                    )

                    # Set the colorbar text color
                    axis = self.colorbar.axis
                    axis.setTextPen(pg.mkPen("black"))
                    axis.setPen(pg.mkPen("black"))

                    # Inset the bar so the end labels stay within the image height
                    pad = QFontMetrics(QApplication.font()).height() // 2
                    self.colorbar.setContentsMargins(0, pad, 0, pad)

                    layout = self.plot.plotItem.layout
                    layout.setColumnFixedWidth(5, cb_width + 40)
                    self.cb_width = 77
                    self._resize_event(self.size())
        else:
            if self.colorbar is not None:
                self.plot.plotItem.layout.removeItem(self.colorbar)
                self.colorbar = None
                self.cb_width = 0
                self._resize_event(self.size())

    def update_img(self, img, pvmin=0.1, pvmax=99.9):
        # Update the image display with new image data
        # img must match the original image data dimension
        scale = self.parent().scale if hasattr(self.parent(), "scale") else 1
        if self.image_item is not None:
            if np.isrealobj(img):
                self.current_img = img
                self.attribute["vmin"] = np.percentile(img, pvmin)
                self.attribute["vmax"] = np.percentile(img, pvmax)
                self.image_item.setImage(
                    img,
                    axisOrder="row-major",
                    autoLevels=False,
                    levels=(self.attribute["vmin"], self.attribute["vmax"]),
                )
                if self.wheel_item is not None:
                    self.wheel_item.hide()  # Hide the wheel if the image is not complex anymore

            elif np.iscomplexobj(img):
                self.current_img = self.complex_to_rgb(
                    img
                )  # Show phase and magnitude for complex images
                self.image_item.setImage(
                    self.current_img,
                    axisOrder="row-major",
                    autoLevels=False,
                    levels=(0, 1),
                )
                if self.wheel_item is not None:
                    self.wheel_item.show()

            self.image_item.setScale(scale)
            self.custom_auto_range()

    def resizeEvent(self, event):
        self._resize_event(event.size())

    def _resize_event(self, size):
        w, h = size.width(), size.height()

        current_ratio = (w - self.cb_width) / (h - self.sh)
        # Horizontal space for colorbar

        if current_ratio > self.ratio:
            # Container is too wide, adjust width
            target_w = np.ceil((h - self.sh) * self.ratio) + self.cb_width
            h_margin = (w - target_w) / 2
            h_margin0 = int(h_margin)
            h_margin1 = int(w - target_w - h_margin0)
            self.layout.setContentsMargins(h_margin0, 0, h_margin1, 0)
        else:
            # Container is too tall, adjust height
            target_h = np.ceil((w - self.cb_width) / self.ratio + self.sh)
            v_margin = (h - target_h) / 2
            v_margin0 = int(v_margin)
            v_margin1 = int(h - target_h - v_margin0)
            self.layout.setContentsMargins(0, v_margin0, 0, v_margin1)

        # Ensure the contained widget is added last
        if self.layout.itemAt(1) is None:
            self.layout.addWidget(self.plot)

    def custom_auto_range(self, offset_x=0, offset_y=0):
        img = self.image_item.image
        scale = self.parent().scale if hasattr(self.parent(), "scale") else 1

        if img is not None:
            vb = self.plot.getPlotItem().getViewBox()
            vb.setRange(
                xRange=(offset_x, img.shape[1] * scale + offset_x),
                yRange=(offset_y, img.shape[0] * scale + offset_y),
                padding=0,
                update=True,
            )

    def update_frame(self):
        # For 3D image stacks, change to the frame specified
        if self.slider is not None:
            self.idx = self.slider.value()
            self.frame.setText(f"{self.idx + 1}")
            self.current_img = self.img_data[self.idx]
            self.image_item.setImage(self.current_img, axisOrder="row-major")

            # Update live FFT if in live FFT mode
            if self.parent().mode_control["Live_FFT"]:
                self.parent().update_live_fft()


# ========= SimpleLevelsWidget ================================================
class SimpleLevelsWidget(QtWidgets.QWidget):
    """Minimal histogram + level control for an ImageItem."""

    sigLevelsChanged = pyqtSignal(object)
    sigLevelChangeFinished = pyqtSignal(object)

    def __init__(self, image_item, orientation="horizontal", bins=512, parent=None):
        super().__init__(parent)
        self.item = self  # for compatibility with previous self.lut.item usage
        self.image_item = image_item
        self.orientation = orientation
        self.bins = bins

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)

        self.plot = pg.PlotWidget(parent=self)
        self.plot.setBackground("k")
        self.plot_item = self.plot.getPlotItem()
        self.plot_item.hideButtons()
        self.plot_item.setContentsMargins(0, 0, 0, 0)
        self.plot_item.vb.setMenuEnabled(False)
        self.plot_item.showAxis("top", True)
        self.plot_item.hideAxis("bottom")
        self.plot_item.hideAxis("left")
        self.plot.setMouseEnabled(x=True, y=False)

        self.curve = self.plot.plot(pen=pg.mkPen((200, 200, 200, 100), width=1))
        layout.addWidget(self.plot)

        # LinearRegionItem along X to select min/max levels
        region_orientation = "vertical"  # x-axis range selection
        self.region = pg.LinearRegionItem(
            orientation=region_orientation, movable=True, swapMode="block"
        )
        self.plot.addItem(self.region)

        # Connect signals
        self.region.sigRegionChanged.connect(self._region_changing)
        self.region.sigRegionChangeFinished.connect(self._region_changed)

        # Track image changes to refresh histogram
        if hasattr(self.image_item, "sigImageChanged"):
            self.image_item.sigImageChanged.connect(self.update_histogram)

        # Init histogram and region range
        self.update_histogram()
        levels = self.image_item.getLevels()
        if levels[0] is not None and levels[1] is not None:
            self.region.setRegion(levels)
        else:
            # fall back to data bounds
            mn, mx = self._data_min_max()
            self.region.setRegion([mn, mx])

        # Disable any context menu on the widget itself
        self.setContextMenuPolicy(Qt.NoContextMenu)

    # API compatibility with HistogramLUTItem
    def getLevels(self):
        return tuple(self.region.getRegion())

    def setLevels(self, min=None, max=None, rgba=None):
        if min is None or max is None:
            if rgba is not None and rgba[0] is not None:
                min, max = rgba[0]
            else:
                raise ValueError("Must specify min and max levels")
        self.region.setRegion((min, max))
        # Immediately push to image
        if self.image_item is not None:
            self.image_item.setLevels((min, max))
        self.sigLevelChangeFinished.emit(self)

    # Internal slots
    def _region_changing(self):
        if self.image_item is not None:
            self.image_item.setLevels(self.getLevels())
        self.sigLevelsChanged.emit(self)

    def _region_changed(self):
        if self.image_item is not None:
            self.image_item.setLevels(self.getLevels())
        self.sigLevelChangeFinished.emit(self)

    # Helpers
    def _data_min_max(self):
        img = getattr(self.image_item, "image", None)
        if img is None:
            return (0.0, 1.0)
        arr = np.asarray(img)
        if arr.size == 0:
            return (0.0, 1.0)
        arr = arr[np.isfinite(arr)]
        if arr.size == 0:
            return (0.0, 1.0)
        return (float(arr.min()), float(arr.max()))

    def update_histogram(self):
        h = self.image_item.getHistogram()
        self.curve.setData(*h)
        # Fill the curve
        self.curve.setFillLevel(0)
        self.curve.setBrush(pg.mkBrush(100, 100, 200))


# ========= Image settings dialog =============================
class CustomSettingsDialog(QDialog):
    def __init__(self, image_item, parent):
        # parent should be the PlotCanvas object
        super().__init__(parent)
        self.image_item = image_item
        self.img_data = self.parent().canvas.img_data

        self.setWindowTitle("Image Settings")
        self.attribute = self.parent().canvas.attribute
        self.colormap = self.parent().canvas.colormap

        self.colorbar = QCheckBox("Colorbar", self)
        if self.attribute["colorbar"]:
            self.colorbar.setChecked(True)
        else:
            self.colorbar.setChecked(False)
        self.colorbar.stateChanged.connect(self.set_colorbar)

        self.original_settings = copy.copy(self.attribute)

        # Create the layout
        layout = QVBoxLayout()

        display_group = QGroupBox("Display Adjustment", self)
        display_layout = QVBoxLayout()

        # Insert a LUT adjustment
        levels = self.image_item.getLevels()
        vmin, vmax = levels[0], levels[1]
        self.original_settings["vmin"] = vmin
        self.original_settings["vmax"] = vmax

        self.lut = SimpleLevelsWidget(
            self.image_item, orientation="horizontal", bins=512, parent=self
        )
        self.lut.item.setLevels(vmin, vmax)
        self.lut.setMinimumHeight(100)

        self.lut.item.sigLevelsChanged.connect(self.update_colorbar_levels)
        self.lut.item.sigLevelsChanged.connect(self.update_level_labels)
        display_layout.addWidget(self.lut)

        # for comparison
        # self.pglut = pg.HistogramLUTWidget(parent=self, image=self.image_item, orientation='horizontal')
        # self.pglut.item.setLevels(vmin, vmax)
        # display_layout.addWidget(self.pglut)

        # vmin and vmax inputs
        h_layout_vmin = QHBoxLayout()
        vmin_label = QLabel("Vmin:")
        self.vmin_input = QLineEdit()
        self.vmin_set = QPushButton("Set")
        h_layout_vmin.addWidget(vmin_label)
        h_layout_vmin.addWidget(self.vmin_input)
        h_layout_vmin.addWidget(self.vmin_set)
        display_layout.addLayout(h_layout_vmin)

        h_layout_vmax = QHBoxLayout()
        vmax_label = QLabel("Vmax:")
        self.vmax_input = QLineEdit()
        self.vmax_set = QPushButton("Set")
        h_layout_vmax.addWidget(vmax_label)
        h_layout_vmax.addWidget(self.vmax_input)
        h_layout_vmax.addWidget(self.vmax_set)
        display_layout.addLayout(h_layout_vmax)

        self.vmin_set.clicked.connect(self.set_levels)
        self.vmax_set.clicked.connect(self.set_levels)

        # Set initial vmin and vmax
        self.vmin_input.setText(f"{vmin:.4g}")
        self.vmax_input.setText(f"{vmax:.4g}")

        # Gamma correction
        h_layout_gamma = QHBoxLayout()
        gamma_label = QLabel("Gamma:")
        self.gamma_slider = QSlider(Qt.Horizontal)
        self.gamma_slider.setMinimum(1)
        self.gamma_slider.setMaximum(20)
        self.gamma_slider.setValue(int(self.attribute["gamma"] * 10))
        self.gamma_value_label = QLabel(f"{self.attribute['gamma']:.1f}")
        h_layout_gamma.addWidget(gamma_label)
        h_layout_gamma.addWidget(self.gamma_slider)
        h_layout_gamma.addWidget(self.gamma_value_label)
        display_layout.addLayout(h_layout_gamma)
        self.gamma_slider.valueChanged.connect(self.update_gamma)

        display_group.setLayout(display_layout)
        layout.addWidget(display_group)

        # Colormap dropdown
        v_layout_cmap = QVBoxLayout()
        h_layout_cmap = QHBoxLayout()
        self.cmap_label = QLabel("Preset Maps:")
        self.cmap_combobox = QComboBox()
        self.cmap_combobox.setIconSize(QSize(80, 20))
        colormaps = [
            "viridis",
            "plasma",
            "inferno",
            "magma",
            "cividis",
            "gray",
            "spring",
            "summer",
            "autumn",
            "winter",
            "cool",
            "Wistia",
            "hot",
            "Red",
            "Orange",
            "Yellow",
            "Green",
            "Cyan",
            "Lime",
            "Purple",
            "Magenta",
            "Pink",
            "Blue",
            "Maize",
            "jet",
            "rainbow",
            "turbo",
            "hsv",
            "seismic",
        ]
        for cmap_name in colormaps:
            icon = self.create_colormap_icon(cmap_name)
            self.cmap_combobox.addItem(icon, cmap_name)
        #  self.cmap_combobox.addItems(colormaps)
        h_layout_cmap.addWidget(self.cmap_label)
        h_layout_cmap.addWidget(self.cmap_combobox)
        h_layout_cmap.addWidget(self.colorbar)
        v_layout_cmap.addLayout(h_layout_cmap)

        cmap_group = QGroupBox("Colormap", self)
        cmap_group.setLayout(v_layout_cmap)

        layout.addWidget(cmap_group)

        if (
            self.parent().canvas.data_type == "Complex Image"
        ):  # Special settings for complex images
            # Add a complex group for display and colorwheel
            complex_group = QGroupBox("Complex Image Settings", self)
            complex_layout = QVBoxLayout()
            self.complex_display_combo = QComboBox()
            self.complex_display_combo.addItems(
                ["Phase", "Magnitude", "Real", "Imaginary"]
            )
            self.complex_display_combo.setCurrentText(
                self.attribute.get("complex_display", "Phase")
            )
            self.complex_display_combo.currentTextChanged.connect(
                self.update_complex_display
            )
            complex_layout.addWidget(self.complex_display_combo)

            self.wheel_check = QCheckBox("Show color wheel", self)
            self.wheel_check.setChecked(self.attribute.get("colorwheel", True))
            self.wheel_check.stateChanged.connect(self.update_colorwheel)
            complex_layout.addWidget(self.wheel_check)
            complex_group.setLayout(complex_layout)
            layout.addWidget(complex_group)

        # Set current colormap
        cmap = self.attribute["cmap"]
        self.cmap_combobox.setCurrentText(cmap)

        # Scalebar customization

        scalebar_group = QGroupBox("Scalebar Customization", self)
        scalebar_layout = QVBoxLayout()

        self.scalebar_check = QCheckBox("Add scalebar to image")
        self.scalebar_check.setChecked(self.attribute["scalebar"])
        scalebar_layout.addWidget(self.scalebar_check)

        h_layout_scalebar = QHBoxLayout()
        self.sbcolor_label = QLabel("Scalebar color")
        self.sbcolor_combobox = pg.ColorButton()
        self.sbcolor_combobox.setColor(pg.mkColor(self.attribute["color"]))

        h_layout_scalebar.addWidget(self.sbcolor_label)
        h_layout_scalebar.addWidget(self.sbcolor_combobox)
        scalebar_layout.addLayout(h_layout_scalebar)

        h_layout_loc = QHBoxLayout()
        self.sbloc_label = QLabel("Scalebar location")
        self.sblocation_combox = QComboBox()
        sbloc = ["lower left", "lower right", "upper left", "upper right"]
        self.sblocation_combox.addItems(sbloc)
        self.sblocation_combox.setCurrentText(self.attribute["location"])
        h_layout_loc.addWidget(self.sbloc_label)
        h_layout_loc.addWidget(self.sblocation_combox)
        scalebar_layout.addLayout(h_layout_loc)

        h_layout_size = QHBoxLayout()
        self.sbsize_label = QLabel("Font size")
        self.sbsize_combobox = QComboBox()
        sizes = [
            "4",
            "6",
            "8",
            "10",
            "12",
            "14",
            "16",
            "18",
            "20",
            "22",
            "24",
            "26",
            "28",
            "30",
            "32",
            "36",
            "40",
            "44",
            "48",
            "52",
            "56",
            "60",
        ]
        self.sbsize_combobox.addItems(sizes)
        self.sbsize_combobox.setCurrentText(f"{self.attribute.get('scale_size', 20)}")
        h_layout_size.addWidget(self.sbsize_label)
        h_layout_size.addWidget(self.sbsize_combobox)
        scalebar_layout.addLayout(h_layout_size)

        scalebar_group.setLayout(scalebar_layout)
        layout.addWidget(scalebar_group)

        # Connect all functions
        self.cmap_combobox.currentTextChanged.connect(self.update_colormap)
        self.sbcolor_combobox.sigColorChanged.connect(self.update_scalebar)
        self.scalebar_check.stateChanged.connect(self.update_scalebar)
        self.sblocation_combox.currentTextChanged.connect(self.update_scalebar)
        self.sbsize_combobox.currentTextChanged.connect(self.update_scalebar)

        # Apply button
        buttons = QDialogButtonBox(QDialogButtonBox.Reset | QDialogButtonBox.Ok)
        self.reset_button = buttons.button(QDialogButtonBox.Reset)
        self.reset_button.clicked.connect(self.reset_settings)
        self.ok_button = buttons.button(QDialogButtonBox.Ok)
        self.ok_button.clicked.connect(self.accept)
        layout.addWidget(buttons)

        # Disable gamma, colormap for complex images
        if (
            self.parent().canvas.data_type == "Complex Image"
            and self.attribute["complex_display"] == "Phase"
        ):
            self.gamma_slider.setEnabled(False)
            self.cmap_combobox.setEnabled(False)
            self.colorbar.setEnabled(False)

        self.setLayout(layout)

    def create_colormap_icon(self, cmap_name):
        lut = self.colormap[cmap_name]
        width = 40
        strip = np.repeat(lut[None, :, :], width, axis=0)
        qimg = QImage(strip, 256, width, 256 * 4, QImage.Format.Format_RGBA8888)
        pixmap = QPixmap.fromImage(qimg)
        icon = QIcon(pixmap)
        return icon

    def update_level_labels(self):
        levels = self.lut.item.getLevels()
        vmin, vmax = levels[0], levels[1]
        self.vmin_input.setText(f"{vmin:.4g}")
        self.vmax_input.setText(f"{vmax:.4g}")

    def set_levels(self):
        try:
            vmin = float(self.vmin_input.text())
            vmax = float(self.vmax_input.text())
            if vmin >= vmax:
                QMessageBox.warning(
                    self, "Invalid Input", "Vmin must be less than Vmax."
                )
                return
            self.lut.item.setLevels(min=vmin, max=vmax)
        except ValueError as e:
            QMessageBox.warning(
                self, "Invalid Input", f"Invalid input for vmin/vmax: {e}"
            )

    def update_gamma(self):
        gamma_value = self.gamma_slider.value() / 10.0
        self.gamma_value_label.setText(f"{gamma_value:.1f}")
        self.parent().canvas.attribute["gamma"] = gamma_value
        # Apply gamma to LUT
        self.update_colormap()

    def set_colorbar(self):
        if self.colorbar.isChecked():
            self.parent().canvas.toggle_colorbar(True)
        else:
            self.parent().canvas.toggle_colorbar(False)

    def update_colorbar_levels(self):
        if self.parent().canvas.colorbar is not None:
            self.parent().canvas.colorbar.setLevels(self.lut.item.getLevels())

    def update_colormap(self):
        # Apply colormap
        self.cmap_name = self.cmap_combobox.currentText()
        lut = self.colormap[self.cmap_name]
        # Apply gamma correction
        g = self.gamma_slider.value() / 10.0
        lut = gamma_correct_lut(lut, g)

        self.parent().canvas.image_item.setLookupTable(lut)
        self.parent().canvas.attribute["cmap"] = self.cmap_name
        # Update the LUT widget
        # cmap = pg.ColorMap(pos=np.linspace(0, 1, 256), color=lut)
        # self.lut.item.gradient.setColorMap(cmap)
        # Update the colorbar if exists
        if self.parent().canvas.colorbar is not None:
            cmap = pg.ColorMap(pos=np.linspace(0, 1, 256), color=lut)
            self.parent().canvas.colorbar.setColorMap(cmap)

    def update_scalebar(self):
        # Apply scalebar styles
        self.parent().canvas.attribute["scalebar"] = self.scalebar_check.isChecked()
        self.parent().canvas.attribute["color"] = self.sbcolor_combobox.color()
        self.parent().canvas.attribute["location"] = (
            self.sblocation_combox.currentText()
        )
        self.parent().canvas.attribute["scale_size"] = int(
            self.sbsize_combobox.currentText()
        )

        self.parent().update_scalebar()

    def update_colorwheel(self):
        self.parent().canvas.attribute["colorwheel"] = self.wheel_check.isChecked()
        if self.wheel_check.isChecked():
            self.parent().canvas.wheel_item.show()
        else:
            self.parent().canvas.wheel_item.hide()

    def update_complex_display(self):
        display_mode = self.complex_display_combo.currentText()
        self.parent().canvas.attribute["complex_display"] = display_mode
        if display_mode == "Phase":
            self.parent().canvas.current_img = self.parent().canvas.complex_to_rgb(
                self.parent().canvas.img_data
            )
            self.parent().canvas.update_img(self.parent().canvas.current_img)
            # self.parent().canvas.image_item.setImage(self.parent().canvas.current_img, axisOrder='row-major', levels=(0, 1))
            self.wheel_check.setEnabled(True)
            self.wheel_check.setChecked(self.original_settings.get("colorwheel", True))
            self.gamma_slider.setEnabled(False)
            self.cmap_combobox.setEnabled(False)
            self.colorbar.setEnabled(False)

        elif display_mode == "Magnitude":
            mag = np.abs(self.parent().canvas.img_data)
            self.parent().canvas.update_img(mag)
            self.wheel_check.setChecked(False)
            self.wheel_check.setEnabled(False)
            self.gamma_slider.setEnabled(True)
            self.cmap_combobox.setEnabled(True)
            self.colorbar.setEnabled(True)

        elif display_mode == "Real":
            real = np.real(self.parent().canvas.img_data)
            self.parent().canvas.update_img(real)
            self.wheel_check.setChecked(False)
            self.wheel_check.setEnabled(False)
            self.gamma_slider.setEnabled(True)
            self.cmap_combobox.setEnabled(True)
            self.colorbar.setEnabled(True)

        elif display_mode == "Imaginary":
            imag = np.imag(self.parent().canvas.img_data)
            self.parent().canvas.update_img(imag)
            self.wheel_check.setChecked(False)
            self.wheel_check.setEnabled(False)
            self.gamma_slider.setEnabled(True)
            self.cmap_combobox.setEnabled(True)
            self.colorbar.setEnabled(True)

    def reset_settings(self):
        # Reset scalebar
        self.scalebar_check.setChecked(self.original_settings["scalebar"])
        self.colorbar.setChecked(self.original_settings["colorbar"])
        self.sbcolor_combobox.setColor(pg.mkColor(self.original_settings["color"]))
        self.sblocation_combox.setCurrentText(self.original_settings["location"])
        self.sbsize_combobox.setCurrentText(f"{self.original_settings['scale_size']}")
        if hasattr(self, "wheel_check"):
            self.wheel_check.setChecked(self.original_settings["colorwheel"])

        # Reset vmin vmax
        self.lut.item.setLevels(
            min=self.original_settings["vmin"], max=self.original_settings["vmax"]
        )
        # Reset colormap
        self.gamma_slider.setValue(int(self.original_settings["gamma"] * 10))
        cmap = self.original_settings["cmap"]
        self.cmap_combobox.setCurrentText(cmap)

    def position_window(self, pos="center"):
        # Set the window pop up position
        # Possible positions are:
        # 'center': screen center
        # 'center left': left side with the right edge on the screen center
        # 'center right': right side with the left edge on the screen
        # 'next to parent': the left edge next to its parent window
        # tuple (x, y): specific position of screen fraction (0-1)

        # Get screen resolution
        screen_geometry = QApplication.primaryScreen().availableGeometry()
        width = screen_geometry.width()
        height = screen_geometry.height()
        screen_top = screen_geometry.top()
        screen_left = screen_geometry.left()
        frame_size = self.frameGeometry()

        if pos == "center":
            x = screen_left + (width - frame_size.width()) // 2
            y = screen_top + (height - frame_size.height()) // 2

        elif pos == "center left":
            x = screen_left + (width // 2 - frame_size.width())
            y = screen_top + (height - frame_size.height()) // 2

        elif pos == "center right":
            x = screen_left + (width // 2)
            y = screen_top + (height - frame_size.height()) // 2

        elif pos == "next to parent":
            if self.parent() is not None:
                parent = self.parent()
                parent_geometry = parent.frameGeometry()
                x = parent_geometry.x() + parent_geometry.width()
                y = parent_geometry.y()

        else:
            # Handle tuple case
            if isinstance(pos, tuple) and len(pos) == 2:
                x = int(width * pos[0])
                y = int(height * pos[1])

        # Clamp coordinates to screen bounds (including top screen offset)

        x = max(screen_left, min(x, screen_left + width - frame_size.width()))
        y = max(screen_top, min(y, screen_top + height - frame_size.height()))

        self.move(x, y)


# ============ Filter settings dialog for plot canvas ===========================
class FilterSettingDialog(QDialog):
    # Same as FilterSettingBatchConvert but without apply to check boxes
    def __init__(self, parameters, parent):
        super().__init__(parent)
        self.setWindowTitle("Filter Settings")
        layout = QVBoxLayout()

        default_values = parameters
        self.parameters = {}

        # Create validators
        delta_validator = QIntValidator(1, 99, self)
        order_validator = QIntValidator(1, 12, self)
        cutoff_validator = QDoubleValidator(0.00, 1.00, 3, self)
        cutoff_validator.setNotation(QDoubleValidator.StandardNotation)
        cycles_validator = QIntValidator(1, 100, self)

        # Wiener Filter Section
        self.wiener_group = QGroupBox("Wiener Filter Settings", self)
        form_layout = QFormLayout()
        self.delta_wf = QLabel("WF Delta")
        self.delta_wf.setToolTip(
            "Threashold for diffraction spots removal. Smaller delta gives smoothier averaging background but takes more time."
        )
        self.delta_wf_input = QLineEdit()
        self.delta_wf_input.setText(default_values["WF Delta"])
        self.delta_wf_input.setValidator(delta_validator)
        form_layout.addRow(self.delta_wf, self.delta_wf_input)
        self.order_wf = QLabel("WF Bw-order")
        self.order_wf.setToolTip(
            "The order of the lowpass Butterworth filter. Bigger number gives a steeper cutoff."
        )
        self.order_wf_input = QLineEdit()
        self.order_wf_input.setText(default_values["WF Bw-order"])
        self.order_wf_input.setValidator(order_validator)
        form_layout.addRow(self.order_wf, self.order_wf_input)
        self.cutoff_wf = QLabel("WF Bw-cutoff")
        self.cutoff_wf.setToolTip(
            "Fraction of radius in reciprocal space from where the taper of the lowpass starts. Must be between 0-1."
        )
        self.cutoff_wf_input = QLineEdit()
        self.cutoff_wf_input.setText(default_values["WF Bw-cutoff"])
        self.cutoff_wf_input.setValidator(cutoff_validator)
        form_layout.addRow(self.cutoff_wf, self.cutoff_wf_input)
        self.wiener_group.setLayout(form_layout)
        self.wiener_group.setEnabled(True)
        layout.addWidget(self.wiener_group)

        # ABS Filter Section
        self.absf_group = QGroupBox("ABS Filter Settings", self)
        form_layout = QFormLayout()
        self.delta_absf = QLabel("ABSF Delta")
        self.delta_absf.setToolTip(
            "Threashold for diffraction spots removal. Smaller delta gives smoothier averaging background but takes more time."
        )
        self.delta_absf_input = QLineEdit()
        self.delta_absf_input.setText(default_values["ABSF Delta"])
        self.delta_absf_input.setValidator(delta_validator)
        form_layout.addRow(self.delta_absf, self.delta_absf_input)
        self.order_absf = QLabel("ABSF Bw-order")
        self.order_absf.setToolTip(
            "The order of the lowpass Butterworth filter. Bigger number gives a steeper cutoff."
        )
        self.order_absf_input = QLineEdit()
        self.order_absf_input.setText(default_values["ABSF Bw-order"])
        self.order_absf_input.setValidator(order_validator)
        form_layout.addRow(self.order_absf, self.order_absf_input)
        self.cutoff_absf = QLabel("ABSF Bw-cutoff")
        self.cutoff_absf.setToolTip(
            "Fraction of radius in reciprocal space from where the taper of the lowpass starts. Must be between 0-1."
        )
        self.cutoff_absf_input = QLineEdit()
        self.cutoff_absf_input.setText(default_values["ABSF Bw-cutoff"])
        self.cutoff_absf_input.setValidator(cutoff_validator)
        form_layout.addRow(self.cutoff_absf, self.cutoff_absf_input)
        self.absf_group.setLayout(form_layout)
        # self.absf_group.setLayout(self.create_form_layout(["ABSF Delta", "ABSF Bw-order", "ABSF Bw-cutoff"], default_values, self.parameters))
        self.absf_group.setEnabled(True)
        # self.absf_check.stateChanged.connect(lambda: self.absf_group.setEnabled(self.absf_check.isChecked()))
        layout.addWidget(self.absf_group)

        # Non-Linear Filter Section
        self.nl_group = QGroupBox("Non-Linear Filter Settings", self)
        form_layout = QFormLayout()
        self.N = QLabel("NL Cycles")
        self.N.setToolTip(
            "Repetition of Wiener-Lowpass filter cycles. More repetition gives stronger filtering effect but takes more time."
        )
        self.N_input = QLineEdit()
        self.N_input.setText(default_values["NL Cycles"])
        self.N_input.setValidator(cycles_validator)
        form_layout.addRow(self.N, self.N_input)
        self.delta_nl = QLabel("NL Delta")
        self.delta_nl.setToolTip(
            "Threashold for diffraction spots removal. Smaller delta gives smoothier averaging background but taks more time."
        )
        self.delta_nl_input = QLineEdit()
        self.delta_nl_input.setText(default_values["NL Delta"])
        self.delta_nl_input.setValidator(delta_validator)
        form_layout.addRow(self.delta_nl, self.delta_nl_input)
        self.order_nl = QLabel("NL Bw-order")
        self.order_nl.setToolTip(
            "The order of the lowpass Butterworth filter. Bigger number gives a steeper cutoff."
        )
        self.order_nl_input = QLineEdit()
        self.order_nl_input.setText(default_values["NL Bw-order"])
        self.order_nl_input.setValidator(order_validator)
        form_layout.addRow(self.order_nl, self.order_nl_input)
        self.cutoff_nl = QLabel("NL Lowpass-cutoff")
        self.cutoff_nl.setToolTip(
            "Fraction of radius in reciprocal space from where the taper of the lowpass starts. Must be between 0-1."
        )
        self.cutoff_nl_input = QLineEdit()
        self.cutoff_nl_input.setText(default_values["NL Bw-cutoff"])
        self.cutoff_nl_input.setValidator(cutoff_validator)
        form_layout.addRow(self.cutoff_nl, self.cutoff_nl_input)
        self.nl_group.setLayout(form_layout)
        # self.nl_group.setLayout(self.create_form_layout(["NL Cycles", "NL Delta", "NL Bw-order", "NL Bw-cutoff"], default_values, self.parameters))
        self.nl_group.setEnabled(True)
        # self.nl_check.stateChanged.connect(lambda: self.nl_group.setEnabled(self.nl_check.isChecked()))
        layout.addWidget(self.nl_group)

        # Butterworth filter Section
        self.bw_group = QGroupBox("Butterworth Filter Settings", self)
        form_layout = QFormLayout()
        self.order_bw = QLabel("Bw-order")
        self.order_bw.setToolTip(
            "The order of the lowpass Butterworth filter. Bigger number gives a steeper cutoff."
        )
        self.order_bw_input = QLineEdit()
        self.order_bw_input.setText(default_values["Bw-order"])
        self.order_bw_input.setValidator(order_validator)
        form_layout.addRow(self.order_bw, self.order_bw_input)
        self.cutoff_bw = QLabel("Bw-cutoff")
        self.cutoff_bw.setToolTip(
            "Fraction of radius in reciprocal space from where the taper of the lowpass starts. Must be between 0-1."
        )
        self.cutoff_bw_input = QLineEdit()
        self.cutoff_bw_input.setText(default_values["Bw-cutoff"])
        self.cutoff_bw_input.setValidator(cutoff_validator)
        form_layout.addRow(self.cutoff_bw, self.cutoff_bw_input)
        self.bw_group.setLayout(form_layout)
        self.bw_group.setEnabled(True)
        layout.addWidget(self.bw_group)

        # Gaussian filter Section
        self.gaussian_group = QGroupBox("Gaussian Filter Settings", self)
        form_layout = QFormLayout()
        self.hp_cutoff_gaussian = QLabel("High-pass Gaussian cutoff")
        self.hp_cutoff_gaussian.setToolTip(
            "Fraction of radius in reciprocal space from where the highpass starts. Must be between 0-1. Set to 0 for no highpass."
        )
        self.hp_cutoff_gaussian_input = QLineEdit()
        self.hp_cutoff_gaussian_input.setText(default_values["GS-hp-cutoff"])
        self.hp_cutoff_gaussian_input.setValidator(cutoff_validator)
        form_layout.addRow(self.hp_cutoff_gaussian, self.hp_cutoff_gaussian_input)
        self.cutoff_gaussian = QLabel("Low-pass Gaussian cutoff")
        self.cutoff_gaussian.setToolTip(
            "Fraction of radius in reciprocal space from where the taper of the lowpass starts. Must be between 0-1. Set to 1 for no lowpass."
        )
        self.cutoff_gaussian_input = QLineEdit()
        self.cutoff_gaussian_input.setText(default_values["GS-cutoff"])
        self.cutoff_gaussian_input.setValidator(cutoff_validator)
        form_layout.addRow(self.cutoff_gaussian, self.cutoff_gaussian_input)
        self.gaussian_group.setLayout(form_layout)
        self.gaussian_group.setEnabled(True)
        layout.addWidget(self.gaussian_group)

        # Dialog Buttons (OK and Cancel)
        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.accepted.connect(self.handle_ok)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

        self.setLayout(layout)

    def handle_ok(self):
        # Validate all inputs before accepting
        inputs_to_validate = [
            (self.delta_wf_input, "WF Delta", "1-99"),
            (self.order_wf_input, "WF Bw-order", "1-12"),
            (self.cutoff_wf_input, "WF Bw-cutoff", "0.0-1.0"),
            (self.delta_absf_input, "ABSF Delta", "1-99"),
            (self.order_absf_input, "ABSF Bw-order", "1-12"),
            (self.cutoff_absf_input, "ABSF Bw-cutoff", "0.0-1.0"),
            (self.N_input, "NL Cycles", "1-100"),
            (self.delta_nl_input, "NL Delta", "1-99"),
            (self.order_nl_input, "NL Bw-order", "1-12"),
            (self.cutoff_nl_input, "NL Bw-cutoff", "0.0-1.0"),
            (self.order_bw_input, "Bw-order", "1-12"),
            (self.cutoff_bw_input, "Bw-cutoff", "0.0-1.0"),
            (self.hp_cutoff_gaussian_input, "GS-hp-cutoff", "0.0-1.0"),
            (self.cutoff_gaussian_input, "GS-cutoff", "0.0-1.0"),
        ]

        for input_field, field_name, valid_range in inputs_to_validate:
            if input_field.validator():
                state = input_field.validator().validate(input_field.text(), 0)[0]
                if state != QValidator.Acceptable:
                    QMessageBox.warning(
                        self,
                        "Invalid Input",
                        f"Please enter a valid value for {field_name}.\n"
                        f"Current value: '{input_field.text()}'\n"
                        f"Valid range: {valid_range}",
                    )
                    input_field.setFocus()
                    return

        parameters = {
            "WF Delta": self.delta_wf_input.text(),
            "WF Bw-order": self.order_wf_input.text(),
            "WF Bw-cutoff": self.cutoff_wf_input.text(),
            "ABSF Delta": self.delta_absf_input.text(),
            "ABSF Bw-order": self.order_absf_input.text(),
            "ABSF Bw-cutoff": self.cutoff_absf_input.text(),
            "NL Cycles": self.N_input.text(),
            "NL Delta": self.delta_nl_input.text(),
            "NL Bw-order": self.order_nl_input.text(),
            "NL Bw-cutoff": self.cutoff_nl_input.text(),
            "Bw-order": self.order_bw_input.text(),
            "Bw-cutoff": self.cutoff_bw_input.text(),
            "GS-hp-cutoff": self.hp_cutoff_gaussian_input.text(),
            "GS-cutoff": self.cutoff_gaussian_input.text(),
        }

        self.parameters = parameters

        self.accept()


# ============ Define a dialogue for filter settings for batch convert ===========================
class FilterSettingBatchConvert(QDialog):
    def __init__(
        self,
        apply_wf,
        apply_absf,
        apply_nl,
        apply_bw,
        apply_gaussian,
        parameters,
        parent=None,
    ):
        super().__init__(parent)
        self.setWindowTitle("Filter Settings")
        layout = QVBoxLayout()

        default_values = parameters
        self.parameters = {}

        # Create validators
        delta_validator = QIntValidator(1, 99, self)
        order_validator = QIntValidator(1, 12, self)
        cutoff_validator = QDoubleValidator(0.00, 1.00, 3, self)
        cycles_validator = QIntValidator(1, 100, self)

        # Wiener Filter Section
        self.wiener_check = QCheckBox("Apply Wiener Filter")
        self.wiener_check.setChecked(apply_wf)

        self.wiener_group = QGroupBox("Wiener Filter Settings", self)
        form_layout = QFormLayout()
        self.delta_wf = QLabel("WF Delta")
        self.delta_wf.setToolTip(
            "Threashold for diffraction spots removal. Smaller delta gives smoothier averaging background but takes more time."
        )
        self.delta_wf_input = QLineEdit()
        self.delta_wf_input.setText(default_values["WF Delta"])
        self.delta_wf_input.setValidator(delta_validator)
        form_layout.addRow(self.delta_wf, self.delta_wf_input)
        self.order_wf = QLabel("WF Bw-order")
        self.order_wf.setToolTip(
            "The order of the lowpass Butterworth filter. Bigger number gives a steeper cutoff."
        )
        self.order_wf_input = QLineEdit()
        self.order_wf_input.setText(default_values["WF Bw-order"])
        self.order_wf_input.setValidator(order_validator)
        form_layout.addRow(self.order_wf, self.order_wf_input)
        self.cutoff_wf = QLabel("WF Bw-cutoff")
        self.cutoff_wf.setToolTip(
            "Fraction of radius in reciprocal space from where the taper of the lowpass starts. Must be between 0-1."
        )
        self.cutoff_wf_input = QLineEdit()
        self.cutoff_wf_input.setText(default_values["WF Bw-cutoff"])
        self.cutoff_wf_input.setValidator(cutoff_validator)
        form_layout.addRow(self.cutoff_wf, self.cutoff_wf_input)
        self.wiener_group.setLayout(form_layout)
        self.wiener_group.setEnabled(apply_wf)
        self.wiener_check.stateChanged.connect(
            lambda: self.wiener_group.setEnabled(self.wiener_check.isChecked())
        )
        layout.addWidget(self.wiener_check)
        layout.addWidget(self.wiener_group)

        # ABS Filter Section
        self.absf_check = QCheckBox("Apply ABS Filter")
        self.absf_check.setChecked(apply_absf)
        self.absf_group = QGroupBox("ABS Filter Settings", self)
        form_layout = QFormLayout()
        self.delta_absf = QLabel("ABSF Delta")
        self.delta_absf.setToolTip(
            "Threashold for diffraction spots removal. Smaller delta gives smoothier averaging background but takes more time."
        )
        self.delta_absf_input = QLineEdit()
        self.delta_absf_input.setText(default_values["ABSF Delta"])
        self.delta_absf_input.setValidator(delta_validator)
        form_layout.addRow(self.delta_absf, self.delta_absf_input)
        self.order_absf = QLabel("ABSF Bw-order")
        self.order_absf.setToolTip(
            "The order of the lowpass Butterworth filter. Bigger number gives a steeper cutoff."
        )
        self.order_absf_input = QLineEdit()
        self.order_absf_input.setText(default_values["ABSF Bw-order"])
        self.order_absf_input.setValidator(order_validator)
        form_layout.addRow(self.order_absf, self.order_absf_input)
        self.cutoff_absf = QLabel("ABSF Bw-cutoff")
        self.cutoff_absf.setToolTip(
            "Fraction of radius in reciprocal space from where the taper of the lowpass starts. Must be between 0-1."
        )
        self.cutoff_absf_input = QLineEdit()
        self.cutoff_absf_input.setText(default_values["ABSF Bw-cutoff"])
        self.cutoff_absf_input.setValidator(cutoff_validator)
        form_layout.addRow(self.cutoff_absf, self.cutoff_absf_input)
        self.absf_group.setLayout(form_layout)
        self.absf_group.setEnabled(apply_absf)
        self.absf_check.stateChanged.connect(
            lambda: self.absf_group.setEnabled(self.absf_check.isChecked())
        )
        layout.addWidget(self.absf_check)
        layout.addWidget(self.absf_group)

        # Non-Linear Filter Section
        self.nl_check = QCheckBox("Apply Non-Linear Filter")
        self.nl_check.setChecked(apply_nl)
        self.nl_group = QGroupBox("Non-Linear Filter Settings", self)
        form_layout = QFormLayout()
        self.N = QLabel("NL Cycles")
        self.N.setToolTip(
            "Repetition of Wiener-Lowpass filter cycles. More repetition gives stronger filtering effect but takes more time."
        )
        self.N_input = QLineEdit()
        self.N_input.setText(default_values["NL Cycles"])
        self.N_input.setValidator(cycles_validator)
        form_layout.addRow(self.N, self.N_input)
        self.delta_nl = QLabel("NL Delta")
        self.delta_nl.setToolTip(
            "Threashold for diffraction spots removal. Smaller delta gives smoothier averaging background but taks more time."
        )
        self.delta_nl_input = QLineEdit()
        self.delta_nl_input.setText(default_values["NL Delta"])
        self.delta_nl_input.setValidator(delta_validator)
        form_layout.addRow(self.delta_nl, self.delta_nl_input)
        self.order_nl = QLabel("NL Bw-order")
        self.order_nl.setToolTip(
            "The order of the lowpass Butterworth filter. Bigger number gives a steeper cutoff."
        )
        self.order_nl_input = QLineEdit()
        self.order_nl_input.setText(default_values["NL Bw-order"])
        self.order_nl_input.setValidator(order_validator)
        form_layout.addRow(self.order_nl, self.order_nl_input)
        self.cutoff_nl = QLabel("NL Lowpass-cutoff")
        self.cutoff_nl.setToolTip(
            "Fraction of radius in reciprocal space from where the taper of the lowpass starts. Must be between 0-1."
        )
        self.cutoff_nl_input = QLineEdit()
        self.cutoff_nl_input.setText(default_values["NL Bw-cutoff"])
        self.cutoff_nl_input.setValidator(cutoff_validator)
        form_layout.addRow(self.cutoff_nl, self.cutoff_nl_input)
        self.nl_group.setLayout(form_layout)
        self.nl_group.setEnabled(apply_nl)
        self.nl_check.stateChanged.connect(
            lambda: self.nl_group.setEnabled(self.nl_check.isChecked())
        )
        layout.addWidget(self.nl_check)
        layout.addWidget(self.nl_group)

        # Butterworth filter
        self.bw_check = QCheckBox("Apply Butterworth Filter")
        self.bw_check.setChecked(apply_bw)
        self.bw_group = QGroupBox("Butterworth Filter Settings", self)
        form_layout = QFormLayout()
        self.order_bw = QLabel("Bw-order")
        self.order_bw.setToolTip(
            "The order of the lowpass Butterworth filter. Bigger number gives a steeper cutoff."
        )
        self.order_bw_input = QLineEdit()
        self.order_bw_input.setText(default_values["Bw-order"])
        self.order_bw_input.setValidator(order_validator)
        form_layout.addRow(self.order_bw, self.order_bw_input)
        self.cutoff_bw = QLabel("Bw-cutoff")
        self.cutoff_bw.setToolTip(
            "Fraction of radius in reciprocal space from where the taper of the lowpass starts. Must be between 0-1."
        )
        self.cutoff_bw_input = QLineEdit()
        self.cutoff_bw_input.setText(default_values["Bw-cutoff"])
        self.cutoff_bw_input.setValidator(cutoff_validator)
        form_layout.addRow(self.cutoff_bw, self.cutoff_bw_input)
        self.bw_group.setLayout(form_layout)
        self.bw_group.setEnabled(apply_bw)
        self.bw_check.stateChanged.connect(
            lambda: self.bw_group.setEnabled(self.bw_check.isChecked())
        )
        layout.addWidget(self.bw_check)
        layout.addWidget(self.bw_group)

        # Gaussian filter
        self.gaussian_check = QCheckBox("Apply Gaussian Filter")
        self.gaussian_check.setChecked(apply_gaussian)
        self.gaussian_group = QGroupBox("Gaussian Filter Settings", self)
        form_layout = QFormLayout()
        self.hp_cutoff_gaussian = QLabel("High-pass Gaussian cutoff")
        self.hp_cutoff_gaussian.setToolTip(
            "Fraction of radius in reciprocal space from where the highpass starts. Must be between 0-1. Set to 0 for no highpass."
        )
        self.hp_cutoff_gaussian_input = QLineEdit()
        self.hp_cutoff_gaussian_input.setText(default_values["GS-hp-cutoff"])
        self.hp_cutoff_gaussian_input.setValidator(cutoff_validator)
        form_layout.addRow(self.hp_cutoff_gaussian, self.hp_cutoff_gaussian_input)
        self.cutoff_gaussian = QLabel("Low-pass Gaussian cutoff")
        self.cutoff_gaussian.setToolTip(
            "Fraction of radius in reciprocal space from where the taper of the lowpass starts. Must be between 0-1. Set to 1 for no lowpass."
        )
        self.cutoff_gaussian_input = QLineEdit()
        self.cutoff_gaussian_input.setText(default_values["GS-cutoff"])
        self.cutoff_gaussian_input.setValidator(cutoff_validator)
        form_layout.addRow(self.cutoff_gaussian, self.cutoff_gaussian_input)
        self.gaussian_group.setLayout(form_layout)
        self.gaussian_group.setEnabled(apply_gaussian)
        self.gaussian_check.stateChanged.connect(
            lambda: self.gaussian_group.setEnabled(self.gaussian_check.isChecked())
        )
        layout.addWidget(self.gaussian_check)
        layout.addWidget(self.gaussian_group)

        # Dialog Buttons (OK and Cancel)
        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.accepted.connect(self.handle_ok)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

        self.setLayout(layout)

    def handle_ok(self):
        # Validate all inputs before accepting
        inputs_to_validate = [
            (self.delta_wf_input, "WF Delta", "1-99"),
            (self.order_wf_input, "WF Bw-order", "1-12"),
            (self.cutoff_wf_input, "WF Bw-cutoff", "0.0-1.0"),
            (self.delta_absf_input, "ABSF Delta", "1-99"),
            (self.order_absf_input, "ABSF Bw-order", "1-12"),
            (self.cutoff_absf_input, "ABSF Bw-cutoff", "0.0-1.0"),
            (self.N_input, "NL Cycles", "1-100"),
            (self.delta_nl_input, "NL Delta", "1-99"),
            (self.order_nl_input, "NL Bw-order", "1-12"),
            (self.cutoff_nl_input, "NL Bw-cutoff", "0.0-1.0"),
            (self.order_bw_input, "Bw-order", "1-12"),
            (self.cutoff_bw_input, "Bw-cutoff", "0.0-1.0"),
            (self.hp_cutoff_gaussian_input, "GS-hp-cutoff", "0.0-1.0"),
            (self.cutoff_gaussian_input, "GS-cutoff", "0.0-1.0"),
        ]

        for input_field, field_name, valid_range in inputs_to_validate:
            if input_field.validator():
                state = input_field.validator().validate(input_field.text(), 0)[0]
                if state != QValidator.Acceptable:
                    QMessageBox.warning(
                        self,
                        "Invalid Input",
                        f"Please enter a valid value for {field_name}.\n"
                        f"Current value: '{input_field.text()}'\n"
                        f"Valid range: {valid_range}",
                    )
                    input_field.setFocus()
                    return

        parameters = {}

        self.apply_wf = self.wiener_check.isChecked()
        self.apply_absf = self.absf_check.isChecked()
        self.apply_nl = self.nl_check.isChecked()
        self.apply_bw = self.bw_check.isChecked()
        self.apply_gaussian = self.gaussian_check.isChecked()
        parameters = {
            "WF Delta": self.delta_wf_input.text(),
            "WF Bw-order": self.order_wf_input.text(),
            "WF Bw-cutoff": self.cutoff_wf_input.text(),
            "ABSF Delta": self.delta_absf_input.text(),
            "ABSF Bw-order": self.order_absf_input.text(),
            "ABSF Bw-cutoff": self.cutoff_absf_input.text(),
            "NL Cycles": self.N_input.text(),
            "NL Delta": self.delta_nl_input.text(),
            "NL Bw-order": self.order_nl_input.text(),
            "NL Bw-cutoff": self.cutoff_nl_input.text(),
            "Bw-order": self.order_bw_input.text(),
            "Bw-cutoff": self.cutoff_bw_input.text(),
            "GS-cutoff": self.cutoff_gaussian_input.text(),
            "GS-hp-cutoff": self.hp_cutoff_gaussian_input.text(),
        }

        self.parameters = parameters

        self.accept()


# =========== Apply filter dialogue ==================================
class ApplyFilterDialog(QDialog):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Apply Filter")
        layout = QVBoxLayout()
        label1 = QLabel("Apply filter to:")
        layout.addWidget(label1)
        layout2 = QHBoxLayout()
        self.apply_current = QPushButton("Current frame")
        self.apply_current.clicked.connect(self.apply_current_clicked)
        self.apply_stack = QPushButton("Entire stack")
        self.apply_stack.clicked.connect(self.apply_stack_clicked)
        layout2.addWidget(self.apply_current)
        layout2.addWidget(self.apply_stack)
        layout.addLayout(layout2)
        self.setLayout(layout)

    def apply_current_clicked(self):
        self.apply_to = "current"
        self.accept()

    def apply_stack_clicked(self):
        self.apply_to = "stack"
        self.accept()


# =========== Rotate image dialogue ==================================
class RotateImageDialog(QDialog):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Rotate image")
        layout = QVBoxLayout()
        self.rotate_ang = None

        # Create validator for angle (0-360 degrees)
        angle_validator = QDoubleValidator(0.0, 360.0, 2, self)
        angle_validator.setNotation(QDoubleValidator.StandardNotation)

        self.angle_input = QLineEdit(self)
        self.angle_input.setPlaceholderText("Enter angle in degrees")
        self.angle_input.setValidator(angle_validator)
        layout.addWidget(self.angle_input)

        # Dialog Buttons (OK and Cancel)
        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.accepted.connect(self.handle_ok)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

        self.setLayout(layout)

    def handle_ok(self):
        # Validate angle input
        if self.angle_input.validator():
            state = self.angle_input.validator().validate(self.angle_input.text(), 0)[0]
            if state != QValidator.Acceptable:
                QMessageBox.warning(
                    self,
                    "Invalid Input",
                    f"Please enter a valid rotation angle.\n"
                    f"Current value: '{self.angle_input.text()}'\n"
                    f"Valid range: 0.0-360.0 degrees",
                )
                self.angle_input.setFocus()
                return

        self.rotate_ang = self.angle_input.text()
        self.accept()


# ============== Manual crop dialog ================================
class ManualCropDialog(QDialog):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Input crop range")
        self.x_range = None
        self.y_range = None
        layout = QVBoxLayout()
        x_layout = QHBoxLayout()
        x_label = QLabel("x range")
        self.x_min = QLineEdit()
        self.x_min.setPlaceholderText("xmin")
        x_label2 = QLabel(":")
        self.x_max = QLineEdit()
        self.x_max.setPlaceholderText("xmax")
        x_layout.addWidget(x_label)
        x_layout.addWidget(self.x_min)
        x_layout.addWidget(x_label2)
        x_layout.addWidget(self.x_max)
        y_layout = QHBoxLayout()
        y_label = QLabel("y range")
        self.y_min = QLineEdit()
        self.y_min.setPlaceholderText("ymin")
        y_label2 = QLabel(":")
        self.y_max = QLineEdit()
        self.y_max.setPlaceholderText("ymax")
        y_layout.addWidget(y_label)
        y_layout.addWidget(self.y_min)
        y_layout.addWidget(y_label2)
        y_layout.addWidget(self.y_max)

        layout.addLayout(x_layout)
        layout.addLayout(y_layout)

        # Dialog Buttons (OK and Cancel)
        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.accepted.connect(self.handle_ok)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

        self.setLayout(layout)

    def handle_ok(self):
        # Validate the inputs
        try:
            xmin = int(self.x_min.text())
            xmax = int(self.x_max.text())
            ymin = int(self.y_min.text())
            ymax = int(self.y_max.text())
        except Exception:
            QMessageBox.warning(
                self, "Manual Input", "Invalid crop range. Index must be integers!"
            )
            return

        img_size = self.parent().img_size
        if xmin < 0 or xmax < 0 or ymin < 0 or ymax < 0:
            QMessageBox.warning(
                self, "Manual Input", "Invalid crop range. Index must be positive!"
            )
            return

        elif xmax > img_size[-1] or ymax > img_size[-2]:
            QMessageBox.warning(
                self,
                "Manual Input",
                "Invalid crop range. Index must be smaller than the image size!",
            )
            return

        elif xmin > xmax or ymin > ymax:
            QMessageBox.warning(
                self,
                "Manual Input",
                "Invalid crop range. Min must be greater than max!",
            )
            return

        elif xmax - xmin < 5 or ymax - ymin < 5:
            QMessageBox.warning(
                self,
                "Manual Input",
                "Invalid crop range. Crop range must be at least 5 pixels!",
            )
            return

        else:
            self.x_range = xmin, xmax
            self.y_range = ymin, ymax
        self.accept()


# ============ Set scale dialogue ==================================
class SetScaleDialog(QDialog):
    def __init__(self, scale, units, parent=None):
        super().__init__(parent)

        self.setWindowTitle("Set pixel scale")
        layout = QVBoxLayout()
        scale_layout = QHBoxLayout()
        scale_label = QLabel("Pixel size:")
        self.scale_input = QLineEdit(self)
        self.scale_input.setText(f"{scale:.4g}")
        self.scale_input.setValidator(QDoubleValidator(0.000001, 1e9, 9, self))
        scale_layout.addWidget(scale_label)
        scale_layout.addWidget(self.scale_input)
        layout.addLayout(scale_layout)
        unit_layout = QHBoxLayout()
        unit_label = QLabel("Unit:")
        self.unit_input = QComboBox(self)
        self.unit_input.addItems(
            ["pm", "nm", "um", "mm", "m", "1/pm", "1/nm", "1/um", "1/mm", "1/m"]
        )
        self.unit_input.insertSeparator(5)
        self.unit_input.setCurrentText(str(units))
        unit_layout.addWidget(unit_label)
        unit_layout.addWidget(self.unit_input)
        layout.addLayout(unit_layout)

        # Dialog Buttons (OK and Cancel)
        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.accepted.connect(self.handle_ok)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

        self.setLayout(layout)

    def handle_ok(self):
        self.scale = self.scale_input.text()
        self.units = self.unit_input.currentText()
        self.accept()


# ================= Align Stack dialogue =====================================
class AlignStackDialog(QDialog):
    def __init__(self, parent=None):
        super().__init__(parent)

        self.setWindowTitle("Align stack parameters")
        layout = QVBoxLayout()

        self.apply_window_check = QCheckBox("Apply a Hann window filter")
        self.apply_window_check.setChecked(True)
        self.crop_img_check = QCheckBox("Crop to common area")
        self.crop_img_check.setChecked(True)
        self.crop_to_square_check = QCheckBox("Crop to the biggest square")
        self.crop_to_square_check.setEnabled(True)
        self.crop_img_check.stateChanged.connect(self.crop_to_square_change)
        self.crop_to_square_check.setChecked(False)
        self.normalization_check = QCheckBox("Normalize intensities before alignment")
        self.normalization_check.setChecked(False)
        self.phase_correlation_check = QCheckBox("Use phase correlation")
        self.phase_correlation_check.setChecked(False)
        layout.addWidget(self.apply_window_check)
        layout.addWidget(self.crop_img_check)
        layout.addWidget(self.crop_to_square_check)
        layout.addWidget(self.normalization_check)
        layout.addWidget(self.phase_correlation_check)

        # Dialog Buttons (OK and Cancel)
        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.accepted.connect(self.handle_ok)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

        self.setLayout(layout)

    def crop_to_square_change(self):
        enable = not self.crop_to_square_check.isEnabled()
        self.crop_to_square_check.setEnabled(enable)
        if not enable:
            self.crop_to_square_check.setChecked(False)

    def handle_ok(self):
        # self.get_algorithm()
        self.crop_to_square = False
        self.apply_window = self.apply_window_check.isChecked()
        self.crop_img = self.crop_img_check.isChecked()
        self.normalize = self.normalization_check.isChecked()
        self.phase_correlation = self.phase_correlation_check.isChecked()
        if self.crop_img:
            self.crop_to_square = self.crop_to_square_check.isChecked()

        self.accept()


# ==============Alignment with optical flow dialog==================
class AlignStackOFDialog(QDialog):
    def __init__(self, parent=None):
        super().__init__(parent)

        self.setWindowTitle("Optical flow parameters")
        layout = QVBoxLayout()

        self.window_size_label = QLabel("Window size: 15")
        layout.addWidget(self.window_size_label)

        self.window_size = QSlider(self)
        self.window_size.setOrientation(Qt.Horizontal)
        self.window_size.setMinimum(3)
        self.window_size.setMaximum(100)
        self.window_size.setValue(15)
        self.window_size.setToolTip(
            "Radius of the window considered around each pixel."
        )
        self.window_size.valueChanged.connect(self.update_window_size_label)

        self.prefilter_check = QCheckBox("Prefilter before alignment")
        self.prefilter_check.setToolTip(
            "Apply a median filter with window size 3. This helps to remove potential outliers."
        )
        self.prefilter_check.setChecked(False)

        self.gaussian_check = QCheckBox("Integrate with Gaussian kernel")
        self.gaussian_check.setChecked(False)
        self.gaussian_check.setToolTip(
            "Use Gaussian kernel to integrate the optical flow field. This helps to smooth the displacement field."
        )

        layout.addWidget(self.window_size_label)
        layout.addWidget(self.window_size)
        layout.addWidget(self.prefilter_check)
        layout.addWidget(self.gaussian_check)

        # Dialog Buttons (OK and Cancel)
        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.accepted.connect(self.handle_ok)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

        self.setLayout(layout)

    def update_window_size_label(self):
        self.window_size_label.setText(f"Window size: {self.window_size.value()}")

    def handle_ok(self):
        self.window_size_value = self.window_size.value()
        self.prefilter = self.prefilter_check.isChecked()
        self.gaussian = self.gaussian_check.isChecked()
        self.accept()


# =============== Export GIF dialogue ===========================
class ExportGIFDialog(QDialog):
    def __init__(self, parent):
        # Must pass the plotcanvas as parent
        super().__init__(parent)
        self.setWindowTitle("Export as GIF")
        layout = QVBoxLayout()

        delay_layout = QHBoxLayout()
        delay_label = QLabel("Frame time (ms):")
        self.delay_input = QLineEdit(self)
        self.delay_input.setText("200")
        self.delay_input.setValidator(QIntValidator(1, 10000, self))
        delay_layout.addWidget(delay_label)
        delay_layout.addWidget(self.delay_input)

        label_layout = QHBoxLayout()
        label = QLabel("Custom label:")
        self.label_input = QLineEdit(self)
        self.label_input.setPlaceholderText("e.g., Frame {fn}")
        self.label_input.setToolTip(
            "Optional custom label for each frame. Use '{fn}' as a placeholder for the frame number. Leave blank for no labels."
        )
        label_layout.addWidget(label)
        label_layout.addWidget(self.label_input)

        path_layout = QHBoxLayout()
        path_label = QLabel("Save path:")
        self.path_input = QLineEdit(self)
        file_path = os.path.splitext(self.parent().process["File Name"])[0] + ".gif"
        self.path_input.setText(file_path)
        self.path_input.setToolTip(
            "Path to save the exported GIF. Click the '...' button to browse and select a location."
        )
        self.browse_button = QPushButton("...")
        self.browse_button.clicked.connect(self.browse_file)
        path_layout.addWidget(path_label)
        path_layout.addWidget(self.path_input)
        path_layout.addWidget(self.browse_button)

        layout.addLayout(delay_layout)
        layout.addLayout(label_layout)
        layout.addLayout(path_layout)

        # Dialog Buttons (OK and Cancel)
        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.accepted.connect(self.handle_ok)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

        self.setLayout(layout)

    def browse_file(self):
        options = QFileDialog.Options()
        # options |= QFileDialog.DontConfirmOverwrite
        # options |= QFileDialog.DontUseNativeDialog
        file_path, _ = QFileDialog.getSaveFileName(
            self,
            "Select Save Location",
            self.path_input.text(),
            "GIF Files (*.gif)",
            options=options,
        )
        if file_path:
            if not file_path.lower().endswith(".gif"):
                file_path += ".gif"
            self.path_input.setText(file_path)

    def handle_ok(self):
        if self.delay_input.validator():
            state = self.delay_input.validator().validate(self.delay_input.text(), 0)[0]
            if state != QValidator.Acceptable:
                QMessageBox.warning(
                    self,
                    "Invalid Input",
                    f"Please enter a valid frame time.\n"
                    f"Current value: '{self.delay_input.text()}'\n"
                    f"Valid range: 1-10000 ms",
                )
                self.delay_input.setFocus()
                return

        self.delay_time = int(self.delay_input.text())
        if self.label_input.text():
            self.custom_label = self.label_input.text()
        else:
            self.custom_label = None
        self.save_path = self.path_input.text()
        # if os.path.exists(self.save_path):
        #     reply = QMessageBox.question(self, 'File Exists', f"The file '{self.save_path}' already exists. Do you want to overwrite it?", QMessageBox.Yes | QMessageBox.No, QMessageBox.No)
        #     if reply == QMessageBox.No:
        #         return
        self.accept()


# =============== Display metadata window ===========================
class MetadataViewer(QMainWindow):
    def __init__(self, metadata, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Metadata Viewer")
        self.setGeometry(100, 100, 800, 600)

        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        layout = QVBoxLayout(central_widget)

        self.metadata = metadata
        self.create_menubar()

        # Create DataTreeWidget and set the data
        self.data_tree_widget = pg.DataTreeWidget()
        self.data_tree_widget.setData(metadata)
        self.data_tree_widget.setColumnHidden(1, True)  # Hide the 'Type' column
        layout.addWidget(self.data_tree_widget)

    def create_menubar(self):
        menubar = self.menuBar()  # Create a menu bar

        # File menu and actions
        file_menu = menubar.addMenu("File")
        save_action = QAction("Export", self)
        save_action.triggered.connect(self.export)
        file_menu.addAction(save_action)
        close_action = QAction("Close", self)
        close_action.triggered.connect(self.close)
        file_menu.addAction(close_action)

    def export(self):
        options = QFileDialog.Options()
        self.file_path, self.selected_type = QFileDialog.getSaveFileName(
            self.parent(),
            "Export Metadata",
            "",
            "JSON Files (*.json);;Pickle Dictionary Files (*.pkl)",
            options=options,
        )
        if self.file_path:
            # Implement custom save logic here
            if self.selected_type == "JSON Files (*.json)":
                with open(self.file_path, "w") as f:
                    json.dump(self.metadata, f, indent=4)

            if self.selected_type == "Pickle Dictionary Files (*.pkl)":
                with open(self.file_path, "wb") as f:
                    pickle.dump(self.metadata, f)

            print(f"Exported metadata to {self.file_path} as {self.selected_type}.")


# ================= Spectrum plot settings dialog ===================
class PlotSettingDialog(QDialog):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Plot Settings")

        layout = QVBoxLayout()

        # Plot title input
        h_layout_title = QHBoxLayout()
        title_label = QLabel("Title:")
        self.title_input = QLineEdit()
        h_layout_title.addWidget(title_label)
        h_layout_title.addWidget(self.title_input)
        layout.addLayout(h_layout_title)

        # Set current title
        current_title = self.parent().plot.getPlotItem().titleLabel.text
        self.title_input.setText(current_title)

        # X label input
        h_layout_xlabel = QHBoxLayout()
        xlabel_label = QLabel("X Label:")
        self.xlabel_input = QLineEdit()
        h_layout_xlabel.addWidget(xlabel_label)
        h_layout_xlabel.addWidget(self.xlabel_input)
        layout.addLayout(h_layout_xlabel)

        # Set current x label
        current_xlabel = self.parent().plot.getPlotItem().getAxis("bottom").labelText
        self.xlabel_input.setText(current_xlabel)

        # X axis range inputs
        h_layout_xmin = QHBoxLayout()
        xmin_label = QLabel("Xmin:")
        self.xmin_input = QLineEdit()
        h_layout_xmin.addWidget(xmin_label)
        h_layout_xmin.addWidget(self.xmin_input)
        layout.addLayout(h_layout_xmin)

        h_layout_xmax = QHBoxLayout()
        xmax_label = QLabel("Xmax:")
        self.xmax_input = QLineEdit()
        h_layout_xmax.addWidget(xmax_label)
        h_layout_xmax.addWidget(self.xmax_input)
        layout.addLayout(h_layout_xmax)

        # Y axis label input
        h_layout_ylabel = QHBoxLayout()
        ylabel_label = QLabel("Y Label:")
        self.ylabel_input = QLineEdit()
        h_layout_ylabel.addWidget(ylabel_label)
        h_layout_ylabel.addWidget(self.ylabel_input)
        layout.addLayout(h_layout_ylabel)

        # Set current y label
        current_ylabel = self.parent().plot.getPlotItem().getAxis("left").labelText
        self.ylabel_input.setText(current_ylabel)

        # Y axis range inputs

        h_layout_ymin = QHBoxLayout()
        ymin_label = QLabel("Ymin:")
        self.ymin_input = QLineEdit()
        h_layout_ymin.addWidget(ymin_label)
        h_layout_ymin.addWidget(self.ymin_input)
        layout.addLayout(h_layout_ymin)

        h_layout_ymax = QHBoxLayout()
        ymax_label = QLabel("Ymax:")
        self.ymax_input = QLineEdit()
        h_layout_ymax.addWidget(ymax_label)
        h_layout_ymax.addWidget(self.ymax_input)
        layout.addLayout(h_layout_ymax)

        # Set current range
        viewbox = self.parent().plot.getViewBox()
        view_range = viewbox.viewRange()
        xmin, xmax = view_range[0]
        ymin, ymax = view_range[1]
        self.xmin_input.setText(f"{xmin:.2f}")
        self.xmax_input.setText(f"{xmax:.2f}")
        self.ymin_input.setText(f"{ymin:.2f}")
        self.ymax_input.setText(f"{ymax:.2f}")

        # Line color dropdown
        h_layout_color = QHBoxLayout()
        color_label = QLabel("Line Color:")
        self.color_combobox = pg.ColorButton(parent=self)
        # colors = ['black', 'white', 'gray', 'brown', 'red', 'orange', 'yellow', 'green', 'cyan', 'blue', 'purple']
        # self.color_combobox.addItems(colors)
        h_layout_color.addWidget(color_label)
        h_layout_color.addWidget(self.color_combobox)
        layout.addLayout(h_layout_color)

        # Set current color
        line = self.parent().plot_data_item
        line_color = line.opts["pen"].color()
        self.color_combobox.setColor(line_color)

        # Line width input
        h_layout_linewidth = QHBoxLayout()
        linewidth_label = QLabel("Line Width:")
        self.linewidth_input = QLineEdit()
        h_layout_linewidth.addWidget(linewidth_label)
        h_layout_linewidth.addWidget(self.linewidth_input)
        layout.addLayout(h_layout_linewidth)

        # Set current line width
        line_width = line.opts["pen"].width()
        self.linewidth_input.setText(str(line_width))

        # Background color dropdown
        h_layout_bgcolor = QHBoxLayout()
        bgcolor_label = QLabel("Background Color:")
        self.bgcolor_combobox = pg.ColorButton(parent=self)
        h_layout_bgcolor.addWidget(bgcolor_label)
        h_layout_bgcolor.addWidget(self.bgcolor_combobox)
        layout.addLayout(h_layout_bgcolor)

        # Set current background color
        bg_color = self.parent().plot._background
        self.bgcolor_combobox.setColor(pg.mkColor(bg_color))

        # Axis color dropdown
        h_layout_axcolor = QHBoxLayout()
        axcolor_label = QLabel("Axis Color:")
        self.axcolor_combobox = pg.ColorButton(parent=self)
        h_layout_axcolor.addWidget(axcolor_label)
        h_layout_axcolor.addWidget(self.axcolor_combobox)
        layout.addLayout(h_layout_axcolor)

        # Set current axis color
        ax_color = self.parent().plot.getPlotItem().getAxis("bottom").pen().color()
        self.axcolor_combobox.setColor(ax_color)

        # Turn on/off grid
        self.grid_on = self.parent().plot.getPlotItem().getAxis("bottom").grid
        self.grid_check = QCheckBox("Show Grid")
        self.grid_check.setChecked(self.grid_on)
        layout.addWidget(self.grid_check)

        # Apply button
        buttons = QDialogButtonBox(QDialogButtonBox.Apply | QDialogButtonBox.Ok)
        self.apply_button = buttons.button(QDialogButtonBox.Apply)
        self.apply_button.clicked.connect(self.apply_settings)
        self.ok_button = buttons.button(QDialogButtonBox.Ok)
        self.ok_button.clicked.connect(self.handle_ok)

        layout.addWidget(buttons)

        self.setLayout(layout)

    def apply_settings(self):
        plot = self.parent().plot
        line = self.parent().plot_data_item

        # Apply title
        title = self.title_input.text()
        plot.setTitle(title)

        # Apply axis labels
        xlabel = self.xlabel_input.text()
        ylabel = self.ylabel_input.text()
        plot.setLabel("bottom", xlabel)
        plot.setLabel("left", ylabel)

        # Apply axes ranges
        try:
            xmin = float(self.xmin_input.text())
            xmax = float(self.xmax_input.text())
            ymin = float(self.ymin_input.text())
            ymax = float(self.ymax_input.text())

        except ValueError:
            QMessageBox.warning(self, "Plot settings", "Invalid min or max values!")
            return

        viewbox = self.parent().plot.getViewBox()
        viewbox.setRange(xRange=(xmin, xmax), yRange=(ymin, ymax), padding=0)

        # Apply color and width
        line_color = self.color_combobox.color()
        linewidth = int(self.linewidth_input.text())
        pen = pg.mkPen(color=line_color, width=linewidth)
        line.setPen(pen)

        # Apply background color
        bg_color = self.bgcolor_combobox.color()
        plot.setBackground(bg_color)

        # Apply axis color
        ax_color = self.axcolor_combobox.color()
        x_axis = plot.getPlotItem().getAxis("bottom")
        y_axis = plot.getPlotItem().getAxis("left")
        x_axis.setPen(ax_color)
        y_axis.setPen(ax_color)
        x_axis.setTextPen(ax_color)
        y_axis.setTextPen(ax_color)

        # Apply grid
        self.grid_on = self.grid_check.isChecked()
        plot.showGrid(x=self.grid_on, y=self.grid_on)

    def handle_ok(self):
        self.apply_settings()
        self.accept()

    def position_window(self, pos="center"):
        # Set the window pop up position
        # Possible positions are:
        # 'center': screen center
        # 'center left': left side with the right edge on the screen center
        # 'center right': right side with the left edge on the screen
        # 'next to parent': the left edge next to its parent window
        # tuple (x, y): specific position of screen fraction (0-1)

        # Get screen resolution
        screen_geometry = QApplication.primaryScreen().availableGeometry()
        width = screen_geometry.width()
        height = screen_geometry.height()
        screen_top = screen_geometry.top()
        screen_left = screen_geometry.left()
        frame_size = self.frameGeometry()

        if pos == "center":
            x = screen_left + (width - frame_size.width()) // 2
            y = screen_top + (height - frame_size.height()) // 2

        elif pos == "center left":
            x = screen_left + (width // 2 - frame_size.width())
            y = screen_top + (height - frame_size.height()) // 2

        elif pos == "center right":
            x = screen_left + (width // 2)
            y = screen_top + (height - frame_size.height()) // 2

        elif pos == "next to parent":
            if self.parent() is not None:
                parent = self.parent()
                parent_geometry = parent.frameGeometry()
                x = parent_geometry.x() + parent_geometry.width()
                y = parent_geometry.y()

        else:
            # Handle tuple case
            if isinstance(pos, tuple) and len(pos) == 2:
                x = int(width * pos[0])
                y = int(height * pos[1])

        # Clamp coordinates to screen bounds (including top screen offset)

        x = max(screen_left, min(x, screen_left + width - frame_size.width()))
        y = max(screen_top, min(y, screen_top + height - frame_size.height()))

        self.move(x, y)


# #==============Radial Integration Dialog===================================
# class RadialIntegrationDialog(QDialog):
#     def __init__(self, parent):
#         # Parent must be the image window
#         super().__init__(parent)
#         self.setWindowTitle("Radial Integration")
#         self.center = self.parent().canvas.center
#         self.img_dict = self.parent().get_img_dict_from_canvas()

#         layout = QVBoxLayout()
#         label = QLabel("Select the center for radial integration:")
#         self.center_label = QLabel(f"Center: {self.center}")
#         layout.addWidget(label)
#         layout.addWidget(self.center_label)

#         buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
#         self.cancel_button = buttons.button(QDialogButtonBox.Cancel)
#         self.cancel_button.clicked.connect(self.handle_cancel)
#         self.ok_button = buttons.button(QDialogButtonBox.Ok)
#         self.ok_button.clicked.connect(self.handle_ok)
#         layout.addWidget(buttons)

#         self.setLayout(layout)


#     def handle_ok(self):
#         # Handle the OK button press
#         self.calculate_radial_integration(self.center)
#         self.accept()

#     def handle_cancel(self):
#         self.parent().clean_up(selector=True, modes=True, status_bar=True)
#         self.reject()

#     def update_center(self, center):
#         self.center = center
#         self.center_label.setText(f"Center: {self.center}")

#     def calculate_radial_integration(self, center):
#         # Perform radial integration calculation
#         img = copy.deepcopy(self.img_dict['data'])
#         original_center = img.shape[1]//2, img.shape[0]//2
#         # Shift image to center
#         if center != original_center:
#             offset = (int(center[0] - original_center[0]), int(center[1] - original_center[1]))
#             x_span = int(min(center[0], img.shape[1]-center[0]))
#             new_x_start = center[0] - x_span
#             new_x_end = new_x_start + 2 * x_span
#             y_span = int(min(center[1], img.shape[0]-center[1]))
#             new_y_start = center[1] - y_span
#             new_y_end = new_y_start + 2 * y_span
#             img = img[new_y_start:new_y_end, new_x_start:new_x_end]
#             if img.shape[0] != img.shape[1]:
#                 img = filters.crop_to_square(img)
#             print(f'Original center: {original_center}')
#             print(f'New center: {center}')
#             print(f"Cropping image to {new_y_start}:{new_y_end}, {new_x_start}:{new_x_end}")
#             print(f'New image shape: {img.shape}')

#         radial_x, radial_y = filters.radial_integration(img)
#         scale = self.img_dict['axes'][1]['scale']
#         # unit = self.img_dict['axes'][1]['units']
#         calibrated_x = radial_x * scale
#         self.x_data = calibrated_x
#         self.y_data = radial_y

# # Plot the radial profile
# preview_name = self.parent().windowTitle() + f'_radial_profile from {self.center}'
# x_label = f'Radial Distance ({unit})'
# y_label = 'Integrated Intensity (Counts)'
# plot = PlotCanvasSpectrum(calibrated_x, radial_y, parent=self.parent())
# plot.create_plot(xlabel=x_label, ylabel=y_label, title=preview_name)
# plot.canvas.canvas_name = preview_name
# UI_TemCompanion.preview_dict[preview_name] = plot
# UI_TemCompanion.preview_dict[preview_name].show()

# print(f'Performed radial integration on {self.parent().windowTitle()} from the center: {self.center}.')


# ==============GPA setting dialog===================================
class gpaSettings(QDialog):
    def __init__(
        self,
        masksize,
        edgesmooth,
        step,
        sigma,
        algorithm,
        vmin=-0.1,
        vmax=0.1,
        parent=None,
    ):
        super().__init__(parent)
        self.setWindowTitle("GPA Settings")
        self.masksize = masksize
        self.edgesmooth = edgesmooth
        self.stepsize = step
        self.sigma = sigma
        self.vmin = vmin
        self.vmax = vmax
        self.gpa = algorithm

        # Create validators
        masksize_validator = QIntValidator(1, 100, self)
        edgesmooth_validator = QDoubleValidator(0.0, 1.0, 3, self)
        edgesmooth_validator.setNotation(QDoubleValidator.StandardNotation)
        windowsize_validator = QIntValidator(1, 100, self)
        # step and sigma validators will be created with dynamic ranges based on windowsize

        layout = QVBoxLayout()
        self.standard_radio = QRadioButton("Standard GPA")
        self.standard_radio.toggled.connect(self.enable_settings)

        self.adaptive_radio = QRadioButton("Adaptive GPA (SLOW)")

        layout.addWidget(self.standard_radio)
        layout.addWidget(self.adaptive_radio)

        masksize_layout = QHBoxLayout()
        masksize_label = QLabel("Mask radius (px):")
        self.masksize_input = QLineEdit()
        self.masksize_input.setText(str(self.masksize))
        self.masksize_input.setValidator(masksize_validator)
        self.masksize_input.setToolTip(
            "The extent around the k vectors used to calculate strains. Smaller mask gives smoothier stain maps but loses spatial resolution and vice versa."
        )
        self.masksize_input.setFixedSize(50, 20)
        self.masksize_input.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Preferred)
        masksize_layout.addWidget(masksize_label)
        masksize_layout.addWidget(self.masksize_input)
        layout.addLayout(masksize_layout)

        edgesmooth_layout = QHBoxLayout()
        edgesmooth_label = QLabel("Edge smooth (0-1):")
        self.edgesmooth_input = QLineEdit()
        self.edgesmooth_input.setText(str(self.edgesmooth))
        self.edgesmooth_input.setValidator(edgesmooth_validator)
        self.edgesmooth_input.setToolTip(
            "The ratio of the outside edge that is smoothed with a cosine function. This is to reduce the edge effect."
        )
        self.edgesmooth_input.setFixedSize(50, 20)
        self.edgesmooth_input.setSizePolicy(
            QSizePolicy.Preferred, QSizePolicy.Preferred
        )
        edgesmooth_layout.addWidget(edgesmooth_label)
        edgesmooth_layout.addWidget(self.edgesmooth_input)
        layout.addLayout(edgesmooth_layout)

        layout.addWidget(self.adaptive_radio)
        windowsize_layout = QHBoxLayout()
        windowsize_lable = QLabel("Window size (px):")
        self.windowsize_input = QLineEdit()
        self.windowsize_input.setFixedSize(50, 20)
        self.windowsize_input.setSizePolicy(
            QSizePolicy.Preferred, QSizePolicy.Preferred
        )
        self.windowsize_input.setText(str(self.masksize))
        self.windowsize_input.setValidator(windowsize_validator)
        self.windowsize_input.setToolTip(
            'Window size used for the WFR. The algorithm searches the max value of windowed Fourier transform, "ridge", around the selected k vectors.'
        )
        windowsize_layout.addWidget(windowsize_lable)
        windowsize_layout.addWidget(self.windowsize_input)
        layout.addLayout(windowsize_layout)

        step_layout = QHBoxLayout()
        step_lable = QLabel("Step size (px):")
        self.step_input = QLineEdit()
        # step = max(self.masksize*2//5, 2)
        self.step_input.setText(str(self.stepsize))
        self.step_input.setFixedSize(50, 20)
        self.step_input.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Preferred)
        self.step_input.setToolTip(
            "Step for the ridge search in WFR algorithm. Smaller step size will significantly increase the processing time."
        )
        # Validator will be checked dynamically in handle_ok based on windowsize
        step_layout.addWidget(step_lable)
        step_layout.addWidget(self.step_input)
        layout.addLayout(step_layout)

        sigma_layout = QHBoxLayout()
        sigma_lable = QLabel("Sigma:")
        self.sigma_input = QLineEdit()
        self.sigma_input.setText(str(self.sigma))
        self.sigma_input.setFixedSize(50, 20)
        self.sigma_input.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Preferred)
        self.sigma_input.setToolTip(
            "The sigma for the Gaussian window used for the Windowed Fourier Transform."
        )
        # Validator will be checked dynamically in handle_ok based on windowsize
        sigma_layout.addWidget(sigma_lable)
        sigma_layout.addWidget(self.sigma_input)
        layout.addLayout(sigma_layout)

        range_layout = QVBoxLayout()
        range_label = QLabel("Limit display range:")
        setrang_layout = QHBoxLayout()
        minlabel = QLabel("min:")
        self.min_input = QLineEdit()
        self.min_input.setText(str(self.vmin))
        self.min_input.setFixedSize(50, 20)
        self.min_input.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Preferred)
        maxlabel = QLabel("max:")
        self.max_input = QLineEdit()
        self.max_input.setText(str(self.vmax))
        self.max_input.setFixedSize(50, 20)
        self.max_input.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Preferred)
        setrang_layout.addWidget(minlabel)
        setrang_layout.addWidget(self.min_input)
        setrang_layout.addWidget(maxlabel)
        setrang_layout.addWidget(self.max_input)
        range_layout.addWidget(range_label)
        range_layout.addLayout(setrang_layout)
        layout.addLayout(range_layout)

        # Apply button
        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        self.cancel_button = buttons.button(QDialogButtonBox.Cancel)
        self.cancel_button.clicked.connect(self.reject)
        self.ok_button = buttons.button(QDialogButtonBox.Ok)
        self.ok_button.clicked.connect(self.handle_ok)

        layout.addWidget(buttons)

        self.setLayout(layout)

        if self.gpa == "standard":
            self.standard_radio.setChecked(True)
        else:
            self.adaptive_radio.setChecked(True)

    def enable_settings(self):
        standardgroup = [self.masksize_input, self.edgesmooth_input]
        adaptivegroup = [self.windowsize_input, self.step_input, self.sigma_input]
        if self.standard_radio.isChecked():
            for line in standardgroup:
                line.setEnabled(True)
            for line in adaptivegroup:
                line.setEnabled(False)
        else:
            for line in standardgroup:
                line.setEnabled(False)
            for line in adaptivegroup:
                line.setEnabled(True)

    def handle_ok(self):
        try:
            self.vmin = float(self.min_input.text())
            self.vmax = float(self.max_input.text())
        except Exception:
            QMessageBox.warning(self, "GPA Settings", "Invalid display range!")
            return
        if self.vmin > self.vmax:
            QMessageBox.warning(self, "GPA Settings", "Invalid display range!")
            return

        if self.standard_radio.isChecked():
            self.gpa = "standard"

            # Validate masksize
            if self.masksize_input.validator():
                state = self.masksize_input.validator().validate(
                    self.masksize_input.text(), 0
                )[0]
                if state != QValidator.Acceptable:
                    QMessageBox.warning(
                        self,
                        "Invalid Input",
                        f"Please enter a valid mask size.\n"
                        f"Current value: '{self.masksize_input.text()}'\n"
                        f"Valid range: 1-100",
                    )
                    self.masksize_input.setFocus()
                    return

            # Validate edgesmooth
            if self.edgesmooth_input.validator():
                state = self.edgesmooth_input.validator().validate(
                    self.edgesmooth_input.text(), 0
                )[0]
                if state != QValidator.Acceptable:
                    QMessageBox.warning(
                        self,
                        "Invalid Input",
                        f"Please enter a valid edge smooth value.\n"
                        f"Current value: '{self.edgesmooth_input.text()}'\n"
                        f"Valid range: 0.0-1.0",
                    )
                    self.edgesmooth_input.setFocus()
                    return

            try:
                self.masksize = abs(int(self.masksize_input.text()))
            except Exception:
                QMessageBox.warning(self, "GPA Settings", "Mask size must be integer!")
                return
            try:
                self.edgesmooth = float(self.edgesmooth_input.text())
            except Exception:
                QMessageBox.warning(
                    self, "GPA Settings", "Smooth factor must be between 0-1!"
                )
                return
            if self.edgesmooth < 0 or self.edgesmooth > 1:
                QMessageBox.warning(
                    self, "GPA Settings", "Smooth factor must be between 0-1!"
                )
                return

        if self.adaptive_radio.isChecked():
            self.gpa = "adaptive"

            # Validate windowsize
            if self.windowsize_input.validator():
                state = self.windowsize_input.validator().validate(
                    self.windowsize_input.text(), 0
                )[0]
                if state != QValidator.Acceptable:
                    QMessageBox.warning(
                        self,
                        "Invalid Input",
                        f"Please enter a valid window size.\n"
                        f"Current value: '{self.windowsize_input.text()}'\n"
                        f"Valid range: 1-100",
                    )
                    self.windowsize_input.setFocus()
                    return

            try:
                windowsize = abs(int(self.windowsize_input.text()))
            except Exception:
                QMessageBox.warning(
                    self, "GPA Settings", "Window size must be integer!"
                )
                return

            # Validate step size (2 to windowsize)
            try:
                stepsize = int(self.step_input.text())
            except Exception:
                QMessageBox.warning(self, "GPA Settings", "Step size must be integer!")
                return

            if stepsize < 2 or stepsize > windowsize:
                QMessageBox.warning(
                    self,
                    "Invalid Input",
                    f"Please enter a valid step size.\n"
                    f"Current value: '{stepsize}'\n"
                    f"Valid range: 2-{windowsize} (based on window size)",
                )
                self.step_input.setFocus()
                return

            # Validate sigma (1 to windowsize)
            try:
                sigma_val = abs(float(self.sigma_input.text()))
            except Exception:
                QMessageBox.warning(self, "GPA Settings", "Sigma must be a number!")
                return

            if sigma_val < 1 or sigma_val > windowsize:
                QMessageBox.warning(
                    self,
                    "Invalid Input",
                    f"Please enter a valid sigma value.\n"
                    f"Current value: '{sigma_val}'\n"
                    f"Valid range: 1-{windowsize} (based on window size)",
                )
                self.sigma_input.setFocus()
                return

            self.masksize = windowsize
            self.stepsize = stepsize
            self.sigma = sigma_val

        self.accept()


# =======================Simple math dialog====================================
class SimpleMathDialog(QDialog):
    def __init__(self, img_list, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Simple Math")
        layout = QVBoxLayout()
        layout1 = QHBoxLayout()
        im1_label = QLabel("Signal 1:")
        self.im1_select = QComboBox()
        # img_list = [canvas.canvas.canvas_name for canvas in UI_TemCompanion.preview_dict.values()]
        self.im1_select.addItems(img_list)
        layout1.addWidget(im1_label)
        layout1.addWidget(self.im1_select)
        layout.addLayout(layout1)

        layout2 = QHBoxLayout()
        operator_lable = QLabel("Operator:")
        self.operator = QComboBox()
        operator_list = ["Add", "Subtract", "Multiply", "Divide", "Inverse"]
        self.operator.addItems(operator_list)
        layout2.addWidget(operator_lable)
        layout2.addWidget(self.operator)
        layout.addLayout(layout2)

        layout3 = QHBoxLayout()
        im2_label = QLabel("Signal 2:")
        self.im2_select = QComboBox()
        self.im2_select.addItems(img_list)
        layout3.addWidget(im2_label)
        layout3.addWidget(self.im2_select)
        layout.addLayout(layout3)

        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.accepted.connect(self.handle_ok)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

        self.setLayout(layout)

    def handle_ok(self):
        self.signal1 = self.im1_select.currentText()
        self.signal2 = self.im2_select.currentText()
        self.operation = self.operator.currentText()

        self.accept()


# ======================DPC Dialog=============================================
class DPCDialog(QDialog):
    def __init__(self, img_list, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Reconstruct DPC")
        self.img_list = img_list
        layout = QVBoxLayout()
        self.from4_img = QRadioButton(
            "Reconstruct from quadrant signals A, B, C, and D"
        )
        self.from4_img.setChecked(True)
        self.from4_img.toggled.connect(self.set_combobox_enable)
        layout.addWidget(self.from4_img)
        imA_label = QLabel("Image A:")
        self.imA = QComboBox()
        imB_label = QLabel("Image B:")
        self.imB = QComboBox()
        imC_label = QLabel("Image C:")
        self.imC = QComboBox()
        imD_label = QLabel("Image D:")
        self.imD = QComboBox()
        self.from4group = [self.imA, self.imB, self.imC, self.imD]
        for combobox in self.from4group:
            combobox.addItems(self.img_list)
        layout1 = QHBoxLayout()
        layout1.addWidget(imA_label)
        layout1.addWidget(self.imA)
        layout2 = QHBoxLayout()
        layout2.addWidget(imB_label)
        layout2.addWidget(self.imB)
        layout3 = QHBoxLayout()
        layout3.addWidget(imC_label)
        layout3.addWidget(self.imC)
        layout4 = QHBoxLayout()
        layout4.addWidget(imD_label)
        layout4.addWidget(self.imD)
        layout.addLayout(layout1)
        layout.addLayout(layout2)
        layout.addLayout(layout3)
        layout.addLayout(layout4)

        self.from2_img = QRadioButton("Reconstruct from DPCx and DPCy")
        layout.addWidget(self.from2_img)
        imX_label = QLabel("DPCx:")
        self.imX = QComboBox()
        self.imX.addItems(self.img_list)
        imY_label = QLabel("DPCy:")
        self.imY = QComboBox()
        self.imY.addItems(self.img_list)
        self.from2group = [self.imX, self.imY]
        layout5 = QHBoxLayout()
        layout5.addWidget(imX_label)
        layout5.addWidget(self.imX)
        layout6 = QHBoxLayout()
        layout6.addWidget(imY_label)
        layout6.addWidget(self.imY)
        layout.addLayout(layout5)
        layout.addLayout(layout6)

        layout7 = QHBoxLayout()
        rot_label = QLabel("Scan rotation (degrees):")
        self.rot = QLineEdit()
        self.rot.setText("0")
        self.rot.setToolTip(
            "The angle offset between the quadrant detectors and the scan direction."
        )
        # Validator for rotation angle 0-360
        rot_validator = QDoubleValidator(0.0, 360.0, 2, self)
        rot_validator.setNotation(QDoubleValidator.StandardNotation)
        self.rot.setValidator(rot_validator)
        self.guess_rot_curl = QPushButton("Guess with\n min curl", self)
        self.guess_rot_curl.setToolTip(
            "The DPC signals must be a conservative vector field, so the DPCx and DPCy given by\n the right rotation angle should ideally have zero curls, i.e., dDPCy/dx - dDPCx/dy = 0."
        )
        self.guess_rot_curl.clicked.connect(self.guess_rotation_min_curl)
        self.guess_rot_contrast = QPushButton("Guess with\n max contrast", self)
        self.guess_rot_contrast.setToolTip(
            "Generally the right rotation angle gives the maximum contrast. However, there\n exist two such angles and one gives the inverse contrast. Pick the one that gives\n the correct phase contrast, e.g., atoms are bright."
        )
        self.guess_rot_contrast.clicked.connect(self.guess_rotation_max_contrast)
        layout7.addWidget(rot_label)
        layout7.addWidget(self.rot)
        layout7.addWidget(self.guess_rot_curl)
        layout7.addWidget(self.guess_rot_contrast)
        layout.addLayout(layout7)

        layout8 = QHBoxLayout()
        hp_label = QLabel("High pass cutoff for iDPC:")
        self.hp_cutoff = QLineEdit()
        self.hp_cutoff.setText("0.02")
        self.hp_cutoff.setToolTip(
            "The cutoff for the high pass filter for iDPC, in fraction of reciprocal space. \nGenerally it must be a small number, e.g., 0.02, to filter out the non-uniform \nbackground while maintaining the crystalline information."
        )
        # Validator for high pass cutoff 0.00-1.00
        hp_validator = QDoubleValidator(0.0, 1.0, 3, self)
        hp_validator.setNotation(QDoubleValidator.StandardNotation)
        self.hp_cutoff.setValidator(hp_validator)
        layout8.addWidget(hp_label)
        layout8.addWidget(self.hp_cutoff)
        layout.addLayout(layout8)

        buttons = QHBoxLayout()
        iDPC = QPushButton("Reconstruct iDPC", self)
        iDPC.clicked.connect(self.reconstruct_iDPC)
        dDPC = QPushButton("Reconstruct dDPC", self)
        dDPC.clicked.connect(self.reconstruct_dDPC)
        cancel_button = QPushButton("Close", self)
        cancel_button.clicked.connect(self.reject)
        cancel_button.setDefault(True)
        buttons.addWidget(iDPC)
        buttons.addWidget(dDPC)
        buttons.addWidget(cancel_button)

        layout.addLayout(buttons)

        self.setLayout(layout)
        self.set_combobox_enable()

    def set_combobox_enable(self):
        from4 = self.from4_img.isChecked()
        for box in self.from4group:
            box.setEnabled(from4)
        from2 = self.from2_img.isChecked()
        for box in self.from2group:
            box.setEnabled(from2)

    def prepare_images(self):
        if self.from4_img.isChecked():
            imA = self.imA.currentText()
            imB = self.imB.currentText()
            imC = self.imC.currentText()
            imD = self.imD.currentText()
            A = copy.deepcopy(find_img_by_title(self.img_list, imA).canvas.data)
            B = copy.deepcopy(find_img_by_title(self.img_list, imB).canvas.data)
            C = copy.deepcopy(find_img_by_title(self.img_list, imC).canvas.data)
            D = copy.deepcopy(find_img_by_title(self.img_list, imD).canvas.data)
            if (
                A["data"].shape == B["data"].shape
                and B["data"].shape == C["data"].shape
                and C["data"].shape == D["data"].shape
            ):
                DPCx = A["data"] - C["data"]
                DPCy = B["data"] - D["data"]
            else:
                QMessageBox.warning(
                    self,
                    "Error in DPC reconstruction!",
                    "Sizes of the input images do not match!",
                )
                return None, None, None
        else:
            imX = self.imX.currentText()
            imY = self.imY.currentText()
            A = copy.deepcopy(find_img_by_title(self.img_list, imX).canvas.data)
            B = copy.deepcopy(find_img_by_title(self.img_list, imY).canvas.data)
            if A["data"].shape == B["data"].shape:
                DPCx = A["data"]
                DPCy = B["data"]
            else:
                QMessageBox.warning(
                    self,
                    "Error in DPC reconstruction!",
                    "Sizes of the input images do not match!",
                )
                return None, None, None
        return A, DPCx, DPCy

    def prepare_current_images(self):
        if self.from4_img.isChecked():
            imA = self.imA.currentText()
            imB = self.imB.currentText()
            imC = self.imC.currentText()
            imD = self.imD.currentText()
            A = find_img_by_title(self.img_list, imA).get_img_dict_from_canvas()
            B = find_img_by_title(self.img_list, imB).get_img_dict_from_canvas()
            C = find_img_by_title(self.img_list, imC).get_img_dict_from_canvas()
            D = find_img_by_title(self.img_list, imD).get_img_dict_from_canvas()
            if (
                A["data"].shape == B["data"].shape
                and B["data"].shape == C["data"].shape
                and C["data"].shape == D["data"].shape
            ):
                DPCx = A["data"] - C["data"]
                DPCy = B["data"] - D["data"]
            else:
                QMessageBox.warning(
                    self,
                    "Error in DPC reconstruction!",
                    "Sizes of the input images do not match!",
                )
                return None, None, None
        else:
            imX = self.imX.currentText()
            imY = self.imY.currentText()
            A = find_img_by_title(self.img_list, imX).get_img_dict_from_canvas()
            B = find_img_by_title(self.img_list, imY).get_img_dict_from_canvas()
            if A["data"].shape == B["data"].shape:
                DPCx = A["data"]
                DPCy = B["data"]
            else:
                QMessageBox.warning(
                    self,
                    "Error in DPC reconstruction!",
                    "Sizes of the input images do not match!",
                )
                return None, None, None
        return A, DPCx, DPCy

    def guess_rotation_max_contrast(self):
        _, DPCx, DPCy = self.prepare_current_images()
        if DPCx is None:
            return
        ang1, ang2 = find_rotation_ang_max_contrast(DPCx, DPCy)
        text = f"Two possible rotation angles are {ang1} deg and {ang2} deg. Choose the one that gives the correct contrast!"
        print(text)
        QMessageBox.information(self, "Rotation angle", text)

    def guess_rotation_min_curl(self):
        _, DPCx, DPCy = self.prepare_current_images()
        if DPCx is None:
            return
        ang = find_rotation_ang_min_curl(DPCx, DPCy)
        text = f"The possible rotation angle that gives the minimum curl is {ang} deg."
        print(text)
        QMessageBox.information(self, "Rotation angle", text)

    def reconstruct_iDPC(self):
        A, DPCx, DPCy = self.prepare_images()
        if DPCx is None:
            return
        # Validate rotation angle
        rot_val = float(self.rot.text())
        if rot_val < 0 or rot_val > 360:
            QMessageBox.warning(
                self,
                "Invalid Input",
                f"Rotation angle out of range.\nCurrent value: '{rot_val}'\nValid range: 0-360",
            )
            self.rot.setFocus()
            return
        # Validate high pass cutoff
        hp_val = float(self.hp_cutoff.text())
        if hp_val < 0.0 or hp_val > 1.0:
            QMessageBox.warning(
                self,
                "Invalid Input",
                f"High pass cutoff out of range.\nCurrent value: '{hp_val}'\nValid range: 0.00-1.00",
            )
            self.hp_cutoff.setFocus()
            return
        iDPC_img = copy.deepcopy(A)
        iDPC_img["data"] = reconstruct_iDPC(DPCx, DPCy, rotation=rot_val, cutoff=hp_val)
        preview_name = self.parent().canvas.canvas_name.split(":")[0] + "_iDPC"
        if self.from4_img.isChecked():
            metadata = f"Reconstructed iDPC from {self.imA.currentText()}, {self.imB.currentText()}, {self.imC.currentText()}, and {self.imD.currentText()} by a rotation angle of {self.rot.text()} and high pass filter cutoff of {self.hp_cutoff.text()}."
        else:
            metadata = f"Reconstructed iDPC from {self.imX.currentText()} and {self.imY.currentText()} by a rotation angle of {self.rot.text()} and high pass filter cutoff of {self.hp_cutoff.text()}."
        self.parent().plot_new_image(
            iDPC_img, preview_name, metadata=metadata, position="center"
        )
        print(metadata)

    def reconstruct_dDPC(self):
        A, DPCx, DPCy = self.prepare_images()
        if DPCx is None:
            return
        # Validate rotation angle
        rot_val = float(self.rot.text())
        if rot_val < 0 or rot_val > 360:
            QMessageBox.warning(
                self,
                "Invalid Input",
                f"Rotation angle out of range.\nCurrent value: '{rot_val}'\nValid range: 0-360",
            )
            self.rot.setFocus()
            return
        # Validate high pass cutoff
        hp_val = float(self.hp_cutoff.text())
        if hp_val < 0.0 or hp_val > 1.0:
            QMessageBox.warning(
                self,
                "Invalid Input",
                f"High pass cutoff out of range.\nCurrent value: '{hp_val}'\nValid range: 0.00-1.00",
            )
            self.hp_cutoff.setFocus()
            return
        dDPC_img = copy.deepcopy(A)
        dDPC_img["data"] = reconstruct_dDPC(DPCx, DPCy, rotation=rot_val, cutoff=hp_val)
        preview_name = self.parent().canvas.canvas_name.split(":")[0] + "_dDPC"
        if self.from4_img.isChecked():
            metadata = f"Reconstructed dDPC from {self.imA.currentText()}, {self.imB.currentText()}, {self.imC.currentText()}, and {self.imD.currentText()} by a rotation angle of {self.rot.text()} and high pass filter cutoff of {self.hp_cutoff.text()}."
        else:
            metadata = f"Reconstructed dDPC from {self.imX.currentText()} and {self.imY.currentText()} by a rotation angle of {self.rot.text()} and high pass filter cutoff of {self.hp_cutoff.text()}."
        self.parent().plot_new_image(
            dDPC_img, preview_name, metadata=metadata, position="center"
        )
        print(metadata)


# ======================== list reorder dialog =========================
class ListReorderDialog(QDialog):
    def __init__(self, items):
        super().__init__()

        self.ordered_items_idx = []
        self.item_to_index = {item: idx for idx, item in enumerate(items)}

        self.setWindowTitle("Reorder image stack")
        self.setGeometry(100, 100, 300, 400)

        # Layout
        layout = QVBoxLayout()

        # QListWidget setup
        self.listWidget = QListWidget(self)
        self.listWidget.setDragDropMode(QListWidget.InternalMove)

        # Add items to the QListWidget
        reordered = sorted(items)
        for item in reordered:
            listItem = QListWidgetItem(item)
            self.listWidget.addItem(listItem)

        # Add QListWidget to the layout
        layout.addWidget(self.listWidget)

        # OK button to confirm and close
        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.accepted.connect(self.handle_ok)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

        # Set the layout for the dialog
        self.setLayout(layout)

    def contextMenuEvent(self, event):
        # Check if there is an item at the current mouse position
        item = self.listWidget.itemAt(self.listWidget.mapFromGlobal(event.globalPos()))
        if item:
            # Create context menu
            menu = QMenu(self)
            delete_action = QAction("Delete", self)
            delete_action.triggered.connect(lambda: self.deleteItem(item))
            menu.addAction(delete_action)

            move_to_top_action = QAction("Move to Top", self)
            move_to_top_action.triggered.connect(lambda: self.moveToTop(item))
            menu.addAction(move_to_top_action)

            move_to_bottom_action = QAction("Move to Bottom", self)
            move_to_bottom_action.triggered.connect(lambda: self.moveToBottom(item))
            menu.addAction(move_to_bottom_action)

            # Show context menu
            menu.exec_(event.globalPos())

    def deleteItem(self, item):
        # Remove the item from the list widget
        self.listWidget.takeItem(self.listWidget.row(item))

    def moveToTop(self, item):
        # Get the row of the current item and remove it
        row = self.listWidget.row(item)
        self.listWidget.takeItem(row)
        # Insert it at the top
        self.listWidget.insertItem(0, item)

    def moveToBottom(self, item):
        # Get the row of the current item and remove it
        row = self.listWidget.row(item)
        self.listWidget.takeItem(row)
        # Insert it at the bottom
        self.listWidget.addItem(item)

    def handle_ok(self):
        for index in range(self.listWidget.count()):
            item_text = self.listWidget.item(index).text()
            original_index = self.item_to_index[item_text]
            self.ordered_items_idx.append(original_index)
            self.accept()


class HDF5LoaderDialog(QDialog):
    """Choose one dataset to load and any number of metadata objects from an HDF5 file.

    The file is parsed with hdf5_to_dict (a static method), so all entries are links to the file
    (nothing is read until used). On each Load click `loadRequested` is emitted and these are set:
      data_path      - HDF5 path of the chosen dataset (str)
      data           - the h5py.Dataset for data_path
      metadata_paths - list of HDF5 paths (groups or datasets) checked as metadata
      metadata       - {path: object} for each metadata path (h5py.Dataset or dict)
    """

    PATH_ROLE = Qt.UserRole
    # Emitted each time "Load" is clicked with a valid selection; the dialog stays open
    loadRequested = pyqtSignal()

    def __init__(self, file_path, parent=None, ndims=None):
        super().__init__(parent)
        self.ndims = ndims  # allowed dataset dimensionalities, None for any
        self.setWindowTitle(f"Load HDF5 - {os.path.basename(file_path)}")
        self.resize(900, 500)

        self.tree_dict = self.hdf5_to_dict(file_path)
        self._h5file = self._find_file(self.tree_dict)
        self.data_path = None
        self.data = None
        self.metadata_paths = []
        self.metadata = {}
        self.reshape = None  # target shape of the chosen dataset, None to keep as is
        self.keep_file_open = False  # set when lazy data still reads from the file

        layout = QVBoxLayout(self)
        trees = QHBoxLayout()

        # Created before populating, since selectability depends on the reshape text
        self.reshape_edit = QLineEdit()
        self.reshape_edit.setPlaceholderText(
            "e.g. 256, 256, 128, 128 or -1, 128, 128 (one -1 allowed)"
        )

        self.data_tree = QTreeWidget()
        self.data_tree.setHeaderLabels(
            ["Data (select one)", "Shape", "Type", "Attributes"]
        )
        self.data_tree.setSelectionMode(QTreeWidget.SingleSelection)
        self.meta_tree = QTreeWidget()
        self.meta_tree.setHeaderLabels(
            ["Metadata (check any)", "Shape", "Type", "Attributes"]
        )

        self._populate(self.data_tree, self.tree_dict, None, checkable=False)
        self._populate(self.meta_tree, self.tree_dict, None, checkable=True)
        self.data_tree.expandAll()
        self.meta_tree.expandAll()
        for t in (self.data_tree, self.meta_tree):
            t.setColumnWidth(0, 260)

        trees.addWidget(self.data_tree)
        trees.addWidget(self.meta_tree)
        layout.addLayout(trees)

        reshape_layout = QHBoxLayout()
        reshape_layout.addWidget(QLabel("Reshape data to (optional):"))
        reshape_layout.addWidget(self.reshape_edit)
        self.reshape_edit.textChanged.connect(self._refresh_data_tree)
        self.data_tree.itemSelectionChanged.connect(self._update_reshape_hint)
        self.reshape_hint = QLabel("")
        reshape_layout.addWidget(self.reshape_hint)
        layout.addLayout(reshape_layout)

        buttons = QDialogButtonBox()
        load_button = buttons.addButton("Load", QDialogButtonBox.ActionRole)
        load_button.clicked.connect(self.handle_load)
        buttons.addButton(QDialogButtonBox.Close)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    @staticmethod
    def hdf5_to_dict(file_path):
        """Map an HDF5 file's structure to a nested dict of links (no data copied).

        Groups become dicts keyed by their HDF5 names; datasets are the live
        h5py.Dataset objects, read from the file only when sliced. The file is
        opened read-only and must stay open while they are used.
        """
        import h5py

        def convert(group):
            return {
                key: convert(item) if isinstance(item, h5py.Group) else item
                for key, item in group.items()
            }

        return convert(h5py.File(file_path, "r"))

    @classmethod
    def _find_file(cls, node):
        for value in node.values():
            if isinstance(value, dict):
                f = cls._find_file(value)
                if f is not None:
                    return f
            else:
                return value.file
        return None

    def close_file(self):
        """Close the HDF5 file; datasets obtained from this dialog become invalid."""
        if self._h5file is not None:
            self._h5file.close()
            self._h5file = None

    def _attrs_text(self, path, max_len=80):
        """Return (one-line summary, full multi-line text) of the attributes at path."""
        attrs = self._h5file[path].attrs
        if len(attrs) == 0:
            return "", ""
        pairs = []
        for k, v in attrs.items():
            if isinstance(v, bytes):
                v = v.decode("utf-8", errors="replace")
            pairs.append(
                f"{k} = {np.array2string(v, threshold=10) if isinstance(v, np.ndarray) else v}"
            )
        summary = "; ".join(pairs)
        if len(summary) > max_len:
            summary = summary[: max_len - 3] + "..."
        return summary.replace("\n", " "), "\n".join(pairs)

    def _parse_reshape(self):
        """Return the typed shape as a tuple, None if empty, or False if malformed."""
        text = self.reshape_edit.text().replace("(", "").replace(")", "").strip()
        if not text:
            return None
        try:
            shape = tuple(int(p) for p in text.replace(",", " ").split())
        except ValueError:
            return False
        if (
            not shape
            or sum(s == -1 for s in shape) > 1
            or any(s == 0 or s < -1 for s in shape)
        ):
            return False
        return shape

    @staticmethod
    def resolve_shape(shape, size):
        """Resolve a possible -1 in shape for `size` elements; None if it doesn't fit."""
        known = int(np.prod([s for s in shape if s != -1]))
        if -1 in shape:
            if size % known:
                return None
            return tuple(size // known if s == -1 else s for s in shape)
        return tuple(shape) if known == size else None

    def _target_shape(self, ds):
        """Shape the dataset would have after the requested reshape, or None if invalid."""
        shape = self._parse_reshape()
        if shape is None:
            return tuple(ds.shape)
        if shape is False:
            return None
        return self.resolve_shape(shape, int(np.prod(ds.shape)))

    def _is_loadable(self, ds):
        if ds.dtype.kind not in "uifb":
            return False
        target = self._target_shape(ds)
        return target is not None and (self.ndims is None or len(target) in self.ndims)

    def _refresh_data_tree(self):
        """Re-evaluate which datasets are selectable after the reshape text changed."""
        stack = [
            self.data_tree.topLevelItem(i)
            for i in range(self.data_tree.topLevelItemCount())
        ]
        while stack:
            item = stack.pop()
            stack += [item.child(i) for i in range(item.childCount())]
            ds = self._lookup(item.data(0, self.PATH_ROLE))
            if isinstance(ds, dict):
                continue
            ok = self._is_loadable(ds)
            flags = item.flags()
            item.setFlags(
                flags | Qt.ItemIsSelectable if ok else flags & ~Qt.ItemIsSelectable
            )
            if not ok and item.isSelected():
                item.setSelected(False)
            for col in range(item.columnCount()):
                item.setForeground(col, QBrush(Qt.black if ok else Qt.gray))
        self._update_reshape_hint()

    def _update_reshape_hint(self):
        selected = self.data_tree.selectedItems()
        if not selected:
            self.reshape_hint.setText("")
            return
        ds = self._lookup(selected[0].data(0, self.PATH_ROLE))
        target = self._target_shape(ds)
        self.reshape_hint.setText(
            f"-> {target}" if target is not None else "invalid shape"
        )

    def _populate(self, tree, node, parent_item, checkable, parent_path=""):
        for key, value in node.items():
            path = f"{parent_path}/{key}"
            is_group = isinstance(value, dict)
            if is_group:
                cols = [key, "", "group"]
            else:
                cols = [key, str(value.shape), str(value.dtype)]
            attr_text, attr_tip = self._attrs_text(path)
            item = QTreeWidgetItem(cols + [attr_text])
            if attr_tip:
                item.setToolTip(3, attr_tip)
            item.setData(0, self.PATH_ROLE, path)
            if parent_item is None:
                tree.addTopLevelItem(item)
            else:
                parent_item.addChild(item)
            if checkable:
                item.setFlags(item.flags() | Qt.ItemIsUserCheckable | Qt.ItemIsTristate)
                item.setCheckState(0, Qt.Unchecked)
            elif is_group or not self._is_loadable(value):
                # Grayed out and unselectable, but still enabled so groups can be expanded
                item.setFlags(item.flags() & ~Qt.ItemIsSelectable)
                for col in range(item.columnCount()):
                    item.setForeground(col, QBrush(Qt.gray))
            if is_group:
                self._populate(tree, value, item, checkable, path)

    def _lookup(self, path):
        obj = self.tree_dict
        for part in path.strip("/").split("/"):
            obj = obj[part]
        return obj

    def _checked_paths(self, item):
        """Return the highest fully-checked items, or checked leaves under partial groups."""
        state = item.checkState(0)
        if state == Qt.Checked:
            return [item.data(0, self.PATH_ROLE)]
        paths = []
        if state == Qt.PartiallyChecked:
            for i in range(item.childCount()):
                paths += self._checked_paths(item.child(i))
        return paths

    def done(self, result):
        # Lazy datasets still need the file; otherwise release it on close
        super().done(result)
        if not self.keep_file_open:
            self.close_file()

    def handle_load(self):
        selected = self.data_tree.selectedItems()
        if not selected:
            QMessageBox.warning(self, "No data", "Please select a dataset to load.")
            return
        self.data_path = selected[0].data(0, self.PATH_ROLE)
        self.data = self._lookup(self.data_path)
        target = self._target_shape(self.data)
        if target is None:
            QMessageBox.warning(
                self,
                "Invalid reshape",
                f"Cannot reshape data of shape {self.data.shape} to "
                f"'{self.reshape_edit.text()}'.",
            )
            return
        self.reshape = target if target != tuple(self.data.shape) else None

        self.metadata_paths = []
        for i in range(self.meta_tree.topLevelItemCount()):
            self.metadata_paths += self._checked_paths(self.meta_tree.topLevelItem(i))
        self.metadata = {p: self._lookup(p) for p in self.metadata_paths}
        self.loadRequested.emit()


# =================Angle measurement ROI==========================
class AngleROI(pg.PolyLineROI):
    def __init__(self, positions, **args):
        super().__init__(positions, closed=False, **args)
        self.handle1 = self.getHandles()[0]
        self.handle2 = self.getHandles()[1]
        self.handle3 = self.getHandles()[2]
        # self.text_item = pg.TextItem('', color='yellow', anchor=(0, 0))
        self.angle = 0.0
        self.update_angle()
        self.sigRegionChanged.connect(self.update_angle)

    def update_angle(self):
        p1 = self.handle1.pos()
        p2 = self.handle2.pos()
        p3 = self.handle3.pos()
        # self.angle = self.calculate_angle(p1, p2, p3)
        self.angle = calculate_angle_from_3_points(
            (p1.x(), p1.y()), (p2.x(), p2.y()), (p3.x(), p3.y())
        )
        # self.text_item.setText(f'{self.angle:.2f}°')
        # mid_point = (p1 + p3) / 2
        # self.text_item.setPos(mid_point)

    def segmentClicked(self, segment, ev=None, pos=None):
        pass  # Disable segment click


# ===============Resize 4DSTEM data dialog========================
class Resize4DSTEMDialog(QDialog):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Input scan size")
        layout = QVBoxLayout()

        layout1 = QHBoxLayout()
        x_label = QLabel("Input scan X size:")
        self.x_input = QLineEdit()
        self.x_input.setPlaceholderText("e.g., 256")
        self.x_input.setToolTip(
            "The new size in the X dimension. Must be a positive integer."
        )
        x_validator = QIntValidator(1, 10000, self)
        self.x_input.setValidator(x_validator)
        layout1.addWidget(x_label)
        layout1.addWidget(self.x_input)
        layout.addLayout(layout1)

        layout2 = QHBoxLayout()
        y_label = QLabel("Input scan Y size:")
        self.y_input = QLineEdit()
        self.y_input.setPlaceholderText("e.g., 256")
        self.y_input.setToolTip(
            "The new size in the Y dimension. Must be a positive integer."
        )
        y_validator = QIntValidator(1, 10000, self)
        self.y_input.setValidator(y_validator)
        layout2.addWidget(y_label)
        layout2.addWidget(self.y_input)
        layout.addLayout(layout2)

        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.accepted.connect(self.handle_ok)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

        self.setLayout(layout)

    def handle_ok(self):
        try:
            self.new_x = int(self.x_input.text())
            self.new_y = int(self.y_input.text())
        except ValueError:
            QMessageBox.warning(
                self,
                "Invalid Input",
                "Please enter valid positive integers for scan sizes.",
            )
            return

        if self.new_x <= 0 or self.new_y <= 0:
            QMessageBox.warning(
                self, "Invalid Input", "Scan sizes must be positive integers."
            )
            return

        self.accept()


# ===========================Remove NaN values dialog========================
class RemoveNaNDialog(QDialog):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Remove bad pixels")
        layout = QVBoxLayout()

        self.to_average_radio = QRadioButton("Replace with local average")
        self.to_average_radio.setChecked(True)
        layout.addWidget(self.to_average_radio)

        self.to_zero_radio = QRadioButton("Replace with zeros")
        layout.addWidget(self.to_zero_radio)

        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.accepted.connect(self.handle_ok)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

        self.setLayout(layout)

    def handle_ok(self):
        if self.to_zero_radio.isChecked():
            self.method = "zero"
        else:
            self.method = "average"
        self.accept()


def _move_left_of_parent(dialog):
    """Place a dialog beside its parent window, keeping it on screen."""
    if dialog.parentWidget() is None:
        return
    parent_frame = dialog.parentWidget().window().frameGeometry()
    screen = (
        QApplication.screenAt(parent_frame.center()) or QApplication.primaryScreen()
    )
    available = screen.availableGeometry()
    frame = dialog.frameGeometry()
    x = parent_frame.left() - frame.width()
    y = parent_frame.top()
    x = max(available.left(), min(x, available.right() - frame.width() + 1))
    y = max(available.top(), min(y, available.bottom() - frame.height() + 1))
    dialog.move(x, y)


def _exclusive_matching_options(sigmoid, edges):
    sigmoid.toggled.connect(
        lambda checked: edges.setChecked(False) if checked else None
    )
    edges.toggled.connect(
        lambda checked: sigmoid.setChecked(False) if checked else None
    )


class FindDiffractionSpotsDialog(QDialog):
    test_requested = pyqtSignal()
    proceed_requested = pyqtSignal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Find diffraction spots")
        layout = QVBoxLayout(self)
        layout.addWidget(
            QLabel(
                "Place the red circle on (1, 0) and the green circle on (0, 1).\n"
                "Resize either circle to change the fitting radius."
            )
        )
        form = QFormLayout()
        self.extent = QSpinBox()
        self.extent.setRange(1, 20)
        self.extent.setValue(2)
        form.addRow("Index extent:", self.extent)
        layout.addLayout(form)
        self.threshold_label = QLabel()
        layout.addWidget(self.threshold_label)
        self.threshold = QSlider(Qt.Horizontal)
        self.threshold.setRange(0, 100)
        self.threshold.setValue(50)
        self.threshold.setToolTip(
            "Spots whose correlation with the center disk template is lower are rejected."
        )
        self.threshold.valueChanged.connect(
            lambda value: self.threshold_label.setText(
                f"Minimum correlation: {value / 100:.2f}"
            )
        )
        self.threshold_label.setText(
            f"Minimum correlation: {self.threshold.value() / 100:.2f}"
        )
        layout.addWidget(self.threshold)
        self.gaussian_check = QCheckBox("Apply Gaussian filter before spot refinement")
        self.gaussian_check.setToolTip(
            "Smooth the data with a Gaussian (sigma = 1 pixel) before template matching."
            "This may improve the detection on noisy data."
        )
        layout.addWidget(self.gaussian_check)

        self.dipped_check = QCheckBox("Use Sigmoid kernel")
        self.dipped_check.setToolTip(
            "Subtracts a normalized cosine-squared radial profile from the center"
            "disk template before cross-correlation. "
            "This may improve the detection of weak and uneven spots."
        )
        layout.addWidget(self.dipped_check)

        self.edge_check = QCheckBox("Match edge images")
        self.edge_check.setToolTip(
            "Match Gaussian gradient magnitudes instead of intensities. "
            "This may improve the detection of weak and uneven spots."
            "Cannot be combined with the Sigmoid kernel."
        )
        layout.addWidget(self.edge_check)
        _exclusive_matching_options(self.dipped_check, self.edge_check)

        buttons = QHBoxLayout()
        test = QPushButton("Test current pattern")
        test.clicked.connect(self.test_requested.emit)
        buttons.addWidget(test)
        proceed = QPushButton("Find all")
        proceed.clicked.connect(self.proceed_requested.emit)
        buttons.addWidget(proceed)
        cancel = QPushButton("Cancel")
        cancel.clicked.connect(self.reject)
        buttons.addWidget(cancel)
        layout.addLayout(buttons)

    def showEvent(self, event):
        super().showEvent(event)
        _move_left_of_parent(self)


class StrainReferenceDialog(QDialog):
    proceed_requested = pyqtSignal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Select reference region")
        layout = QVBoxLayout(self)
        layout.addWidget(
            QLabel(
                "Select reference region:\n"
                "drag or resize the rectangle on the virtual image, then press Proceed."
            )
        )
        form = QFormLayout()
        self.dp_rotation = QDoubleSpinBox()
        self.dp_rotation.setRange(-360, 360)
        self.dp_rotation.setDecimals(2)
        self.dp_rotation.setSuffix("\u00b0")
        self.dp_rotation.setToolTip(
            "Rotation of the recorded diffraction pattern relative to the scan image.\n"
            "Positive means the diffraction pattern is rotated counterclockwise from the scan image.\n"
            "The strain components are reported in the scan coordinates."
        )
        form.addRow("Diffraction pattern rotation:", self.dp_rotation)
        self.strain_limit = QDoubleSpinBox()
        self.strain_limit.setDecimals(3)
        self.strain_limit.setRange(0.001, 10)
        self.strain_limit.setSingleStep(0.01)
        self.strain_limit.setValue(0.1)
        self.strain_limit.setPrefix("\u00b1")
        self.strain_limit.setToolTip("Color limits of the Exx, Eyy and Exy maps.")
        form.addRow("Strain display limit:", self.strain_limit)
        self.rotation_limit = QDoubleSpinBox()
        self.rotation_limit.setRange(0.01, 180)
        self.rotation_limit.setSingleStep(0.5)
        self.rotation_limit.setValue(2)
        self.rotation_limit.setPrefix("\u00b1")
        self.rotation_limit.setSuffix("\u00b0")
        self.rotation_limit.setToolTip(
            "Color limits of the Omega (rotation) map, in degrees."
        )
        form.addRow("Rotation display limit:", self.rotation_limit)
        layout.addLayout(form)
        buttons = QHBoxLayout()
        proceed = QPushButton("Proceed")
        proceed.clicked.connect(self.proceed_requested.emit)
        buttons.addWidget(proceed)
        cancel = QPushButton("Cancel")
        cancel.clicked.connect(self.reject)
        buttons.addWidget(cancel)
        layout.addLayout(buttons)

    def showEvent(self, event):
        super().showEvent(event)
        _move_left_of_parent(self)


# ==========================Align diffraction patterns dialog========================
class AlignDiffractionDialog(QDialog):
    def __init__(self, scan_size, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Align diffraction patterns")
        layout = QVBoxLayout()

        help_text = QLabel(
            "Select the center spot. CoM finds rough centers, then template "
            "matching refines them. Keep the selection square and cover the "
            "center spots in all patterns; its size limits the saved probe."
        )
        help_text.setWordWrap(True)
        help_text.setMaximumWidth(420)
        layout.addWidget(help_text)

        self.batch_size_label = QLabel()
        layout.addWidget(self.batch_size_label)
        self.batch_size = QSlider(Qt.Horizontal)
        self.batch_size.setRange(1, scan_size[0])
        self.batch_size.setSingleStep(1)
        self.batch_size.setValue(min(4, scan_size[0]))
        self.batch_size.setToolTip(
            "The number of scan rows to process in each batch. \n"
            "Larger batch sizes may speed up processing but use more memory."
        )
        self.batch_size.valueChanged.connect(
            lambda value: self.batch_size_label.setText(
                f"Batch size (scan rows): {value}"
            )
        )
        self.batch_size_label.setText(
            f"Batch size (scan rows): {self.batch_size.value()}"
        )
        layout.addWidget(self.batch_size)

        self.threshold_label = QLabel()
        layout.addWidget(self.threshold_label)
        self.threshold = QSlider(Qt.Horizontal)
        self.threshold.setRange(-30, 30)
        self.threshold.setSingleStep(1)
        self.threshold.setValue(15)
        self.threshold.setToolTip(
            "The threshold for the rough center of mass detection. \n"
            "Higher values may ignore weaker pixels, while lower values may include noise."
        )
        self.threshold.valueChanged.connect(
            lambda value: self.threshold_label.setText(f"Threshold: {value / 10:.1f}")
        )
        self.threshold_label.setText(f"Threshold: {self.threshold.value() / 10:.1f}")
        layout.addWidget(self.threshold)

        self.gaussian_check = QCheckBox("Apply Gaussian filter before center detection")
        self.gaussian_check.setChecked(True)
        self.gaussian_check.setToolTip(
            "Smooth the patterns with a Gaussian filter (sigma = 1 pixel) "
            "before rough center detection and template matching."
        )
        layout.addWidget(self.gaussian_check)

        self.fit_plane_check = QCheckBox("Fit a plane to the center spot")
        self.fit_plane_check.setChecked(True)
        self.fit_plane_check.setToolTip(
            "Usually the center position shifts systematically with the scan position. \n"
            "This can be corrected by fitting a linear plane."
        )
        layout.addWidget(self.fit_plane_check)

        synthetic_layout = QHBoxLayout()
        self.synthetic_check = QCheckBox("Use synthetic probe")
        self.synthetic_check.setToolTip(
            "Use a synthetic logistic disk with a fixed one-pixel edge width."
        )
        synthetic_layout.addWidget(self.synthetic_check)
        self.synthetic_radius = QDoubleSpinBox()
        self.synthetic_radius.setRange(0, 10000)
        self.synthetic_radius.setDecimals(2)
        self.synthetic_radius.setSingleStep(0.5)
        self.synthetic_radius.setSpecialValueText("Auto")
        self.synthetic_radius.setSuffix(" px")
        self.synthetic_radius.setToolTip(
            "Auto estimates the radius from the averaged center disk. "
            "Otherwise, enter a radius in diffraction pixels."
        )
        self.synthetic_radius.setEnabled(False)
        self.synthetic_check.toggled.connect(self.synthetic_radius.setEnabled)
        synthetic_layout.addWidget(QLabel("Radius:"))
        synthetic_layout.addWidget(self.synthetic_radius)
        layout.addLayout(synthetic_layout)

        self.probe_region_check = QCheckBox("Select a subregion for probe template")
        self.probe_region_check.setToolTip(
            "Average only the selected virtual-image region to build the probe; "
            "calibrate centers across the entire scan."
        )
        layout.addWidget(self.probe_region_check)
        _exclusive_matching_options(self.synthetic_check, self.probe_region_check)

        self.sigmoid_check = QCheckBox("Use Sigmoid kernel")
        self.sigmoid_check.setToolTip(
            "Locate centers by cross-correlation with a cosine-dipped "
            "center-disk kernel."
        )
        layout.addWidget(self.sigmoid_check)

        self.edge_check = QCheckBox("Match edge images")
        self.edge_check.setToolTip(
            "Match Gaussian gradient magnitudes instead of intensities. "
            "Cannot be combined with the Sigmoid kernel."
        )
        layout.addWidget(self.edge_check)
        _exclusive_matching_options(self.sigmoid_check, self.edge_check)

        # self.shift_dp_check = QCheckBox("Shift diffraction data")
        # self.shift_dp_check.setChecked(False)
        # self.shift_dp_check.setToolTip(
        #     "If checked, the diffraction patterns will be shifted."
        # )
        # layout.addWidget(self.shift_dp_check)

        button_layout = QHBoxLayout()

        test_button = QPushButton("Test")
        test_button.setToolTip(
            "Test rough center-of-mass detection on the current diffraction pattern."
        )
        test_button.clicked.connect(self.test_alignment)
        button_layout.addWidget(test_button)

        ok_button = QPushButton("Proceed")
        ok_button.setToolTip("Proceed with the alignment on all diffraction patterns.")
        ok_button.clicked.connect(self.handle_ok)
        button_layout.addWidget(ok_button)

        cancel_button = QPushButton("Cancel")
        cancel_button.clicked.connect(self.reject)
        button_layout.addWidget(cancel_button)

        layout.addLayout(button_layout)

        self.setLayout(layout)

    def showEvent(self, event):
        super().showEvent(event)
        _move_left_of_parent(self)

    def handle_ok(self):
        if self.probe_region_check.isChecked():
            try:
                self.parent().master_handle._alignment_probe_region()
            except ValueError as exc:
                QMessageBox.warning(self, "Calibrate Center", str(exc))
                return
        self.batch_size_value = self.batch_size.value()
        self.threshold_value = self.threshold.value() / 10
        self.fit_plane = self.fit_plane_check.isChecked()
        self.apply_gaussian = self.gaussian_check.isChecked()
        self.use_sigmoid = self.sigmoid_check.isChecked()
        self.match_edges = self.edge_check.isChecked()
        self.use_synthetic = self.synthetic_check.isChecked()
        self.synthetic_radius_value = (
            self.synthetic_radius.value()
            if self.use_synthetic and self.synthetic_radius.value() > 0
            else None
        )
        # self.shift_dp = self.shift_dp_check.isChecked()
        self.accept()

    def test_alignment(self):
        self.threshold_value = self.threshold.value() / 10
        self.parent().master_handle.test_diffraction_center(
            self.threshold_value,
            self.gaussian_check.isChecked(),
        )
