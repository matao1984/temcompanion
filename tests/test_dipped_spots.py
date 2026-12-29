import os
from types import SimpleNamespace
from unittest.mock import Mock, patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest
from PyQt5.QtWidgets import QApplication, QWidget

from TemCompanion.UI_elements import AlignDiffractionDialog, FindDiffractionSpotsDialog
from TemCompanion.stem4d import (
    DiffractionAlignmentWorker,
    DiffractionSpotWorker,
    PlotCanvas4D,
)
from TemCompanion.stem4d_functions import (
    _matching_image,
    center_template,
    disk_center,
    dipped_spot_template,
    find_diffraction_spots,
    find_diffraction_spots_batch,
    match_center_position,
    match_position,
    make_template,
    sigmoid_probe_template,
    shifted_diffraction_mean,
    spot_template,
)


def disk(radius, dx=0, dy=0, size=65, samples=8):
    yy, xx = np.indices((size, size), dtype=float)
    xx -= size // 2 + dx
    yy -= size // 2 + dy
    image = np.zeros_like(xx)
    for oy in (np.arange(samples) + 0.5) / samples - 0.5:
        for ox in (np.arange(samples) + 0.5) / samples - 0.5:
            image += (xx + ox) ** 2 + (yy + oy) ** 2 <= radius**2
    return image / samples**2


def test_sigmoid_kernel_does_not_depend_on_gaussian_option():
    mean = 10 + 100 * disk(3, 0.2, -0.3)
    plain = dipped_spot_template(mean, 4, False, apply_gaussian=False)
    filtered = dipped_spot_template(mean, 4, False, apply_gaussian=True)
    np.testing.assert_array_equal(plain, filtered)
    assert abs(plain.sum()) < 1e-12


def test_sigmoid_kernel_uses_raw_probe_and_outer_radius_rule():
    mean = 10 + 100 * disk(3)
    _, radius = disk_center(mean, (32, 32), 8)
    template = dipped_spot_template(mean, 4, True)
    half = int(np.ceil(3 * radius)) + 1
    probe = make_template(mean, (32, 32), half)
    probe = probe / probe.sum()
    axis = np.arange(-half, half + 1)
    distance = np.hypot(axis[:, None], axis[None, :])
    inner_radius = 1.2 * radius
    outer_radius = min(3 * radius, half)
    phase = np.clip((distance - inner_radius) / (outer_radius - inner_radius), 0, 1)
    taper = np.cos(np.pi * phase / 2) ** 2
    expected = probe - taper / taper.sum()
    np.testing.assert_allclose(template, expected)
    assert template.shape == (2 * half + 1, 2 * half + 1)


def test_center_sigmoid_kernel_uses_unfiltered_aligned_mean():
    data = np.tile(10 + 100 * disk(3, 0.2, -0.3), (2, 2, 1, 1))
    origins = (np.full((2, 2), 32.0), np.full((2, 2), 32.0))
    with patch("TemCompanion.stem4d_functions.get_origins", return_value=origins):
        plain, _, probe, radius = center_template(
            data, (22, 43, 22, 43), 1.5, use_sigmoid=True
        )
        filtered, _, filtered_probe, filtered_radius = center_template(
            data, (22, 43, 22, 43), 1.5, apply_gaussian=True, use_sigmoid=True
        )
    np.testing.assert_array_equal(plain, filtered)
    np.testing.assert_array_equal(probe, filtered_probe)
    assert radius == filtered_radius
    assert probe.shape[0] == probe.shape[1]
    assert probe.shape[0] <= 21
    assert abs(plain.sum()) < 1e-12


@pytest.mark.parametrize("half", [5, 9, 10])
def test_sigmoid_probe_taper_uses_requested_inner_and_outer_radii(half):
    size = 2 * half + 1
    probe = np.arange(1, size * size + 1, dtype=float).reshape(size, size)
    radius = 3.0
    kernel = sigmoid_probe_template(probe, radius)

    axis = np.arange(-half, half + 1)
    distance = np.hypot(axis[:, None], axis[None, :])
    inner_radius = 1.2 * radius
    outer_radius = min(3 * radius, half)
    transition = np.clip(
        (distance - inner_radius) / (outer_radius - inner_radius), 0, 1
    )
    taper = np.cos(np.pi * transition / 2) ** 2
    expected = probe / probe.sum() - taper / taper.sum()
    np.testing.assert_allclose(kernel, expected)
    assert abs(kernel.sum()) < 1e-12


@pytest.mark.parametrize("radius", [2.5, 3.0])
def test_sigmoid_probe_rejects_too_small_selection(radius):
    with pytest.raises(ValueError, match="too small.*sigmoid taper"):
        sigmoid_probe_template(np.ones((7, 7)), radius)


def test_spot_sigmoid_reuses_saved_center_probe():
    app = QApplication.instance() or QApplication([])
    probe = np.arange(1, 21 * 21 + 1, dtype=float).reshape(21, 21)
    frame = SimpleNamespace(center_probe=probe, center_probe_radius=3.0)
    controller = SimpleNamespace(Q_canvas=SimpleNamespace(canvas=frame))
    expected = sigmoid_probe_template(probe, 3.0)
    with patch("TemCompanion.stem4d.subpixel_shifted_diffraction_mean") as sampled_mean:
        template = PlotCanvas4D._spot_template(controller, 4, True, True)
    np.testing.assert_array_equal(template, expected)
    sampled_mean.assert_not_called()
    assert app is not None


@pytest.mark.parametrize(
    "gaussian,edges", [(False, False), (True, False), (False, True), (True, True)]
)
@pytest.mark.parametrize("radius", [2, 20])
def test_spot_template_reuses_saved_center_probe(gaussian, edges, radius):
    app = QApplication.instance() or QApplication([])
    probe = 10 + 100 * disk(3, size=11)
    frame = SimpleNamespace(center_probe=probe, center_probe_radius=3.0)
    controller = SimpleNamespace(Q_canvas=SimpleNamespace(canvas=frame))
    half = min(max(3, int(np.ceil(1.4 * min(radius, 3.0))) + 1), 5)
    expected = make_template(probe, (5, 5), half, gaussian, edges)
    with patch("TemCompanion.stem4d.subpixel_shifted_diffraction_mean") as sampled_mean:
        template = PlotCanvas4D._spot_template(
            controller, radius, gaussian, False, edges
        )
    np.testing.assert_allclose(template, expected)
    sampled_mean.assert_not_called()
    assert app is not None


@pytest.mark.parametrize(
    "use_dipped,match_edges", [(False, False), (False, True), (True, False)]
)
@pytest.mark.parametrize("calibrated", [False, True])
def test_spot_template_averages_all_patterns(use_dipped, match_edges, calibrated):
    app = QApplication.instance() or QApplication([])
    image = 10 + 100 * disk(3, size=15)
    data = np.tile(image, (21, 21, 1, 1))
    data[0, 0, 7, 7] += 441
    offsets_x = np.zeros((21, 21)) if calibrated else None
    offsets_y = np.zeros((21, 21)) if calibrated else None
    if calibrated:
        offsets_x[0, 0] = 1
        data[0, 0] = np.roll(data[0, 0], 1, axis=1)
    frame = SimpleNamespace(
        center_probe=None, center_offsetx=offsets_x, center_offsety=offsets_y
    )
    controller = SimpleNamespace(
        Q_canvas=SimpleNamespace(canvas=frame), img_data=data, _spot_mean=None
    )
    with patch(
        "TemCompanion.stem4d.spot_template", return_value=np.ones((3, 3))
    ) as ordinary, patch(
        "TemCompanion.stem4d.dipped_spot_template", return_value=np.ones((3, 3))
    ) as sigmoid:
        PlotCanvas4D._spot_template(controller, 4, True, use_dipped, match_edges)
        PlotCanvas4D._spot_template(controller, 4, False, use_dipped, match_edges)
    expected_mean = image.copy()
    expected_mean[7, 7] += 1
    if calibrated:
        expected_mean[:, -1] -= image[:, -1] / 441
    np.testing.assert_allclose(controller._spot_mean, expected_mean, atol=1e-12)
    constructor = sigmoid if use_dipped else ordinary
    assert constructor.call_count == 2
    assert constructor.call_args.args[0] is controller._spot_mean
    assert app is not None


def test_spot_template_averages_all_lazy_patterns():
    da = pytest.importorskip("dask.array")
    app = QApplication.instance() or QApplication([])
    image = 10 + 100 * disk(3, size=15)
    data = np.tile(image, (21, 21, 1, 1))
    data[0, 0, 7, 7] += 441
    lazy = da.from_array(data, chunks=(4, 21, 15, 15))
    frame = SimpleNamespace(center_probe=None, center_offsetx=None, center_offsety=None)
    controller = SimpleNamespace(
        Q_canvas=SimpleNamespace(canvas=frame), img_data=lazy, _spot_mean=None
    )
    with patch("TemCompanion.stem4d.spot_template", return_value=np.ones((3, 3))):
        PlotCanvas4D._spot_template(controller, 4, False, False)
    expected = image.copy()
    expected[7, 7] += 1
    np.testing.assert_allclose(controller._spot_mean, expected)
    assert app is not None


def test_center_probe_crop_is_limited_to_selected_square():
    image = 10 + 100 * disk(3)
    data = np.tile(image, (2, 2, 1, 1))
    origins = (np.full((2, 2), 32.0), np.full((2, 2), 32.0))
    with patch("TemCompanion.stem4d_functions.get_origins", return_value=origins):
        _, _, probe, _ = center_template(data, (29, 36, 29, 36), 1.5)
    assert probe.shape == (7, 7)
    np.testing.assert_allclose(probe, image[29:36, 29:36])


@pytest.mark.parametrize("manual_radius", [None, 2.5])
@pytest.mark.parametrize(
    "use_sigmoid,match_edges", [(False, False), (True, False), (False, True)]
)
def test_synthetic_center_probe_matches_requested_mode(
    manual_radius, use_sigmoid, match_edges
):
    image = 10 + 100 * disk(3, 0.3, -0.4)
    data = np.tile(image, (2, 2, 1, 1))
    origins = (np.full((2, 2), 32.0), np.full((2, 2), 32.0))
    estimated_radius = 3.0
    with patch(
        "TemCompanion.stem4d_functions.disk_center",
        return_value=((32, 32), estimated_radius),
    ) as locate:
        template, search_radius, probe, radius = center_template(
            data,
            (22, 43, 22, 43),
            1.5,
            apply_gaussian=True,
            origins=origins,
            synthetic_probe=True,
            synthetic_radius=manual_radius,
            use_sigmoid=use_sigmoid,
            match_edges=match_edges,
        )
    assert locate.call_count == (manual_radius is None)
    assert radius == (estimated_radius if manual_radius is None else manual_radius)
    assert search_radius == max(4.0, radius)
    half = probe.shape[0] // 2
    axis = np.arange(-half, half + 1)
    distance = np.hypot(axis[:, None], axis[None, :])
    expected_probe = 1 / (1 + np.exp(4 * (distance - radius)))
    np.testing.assert_allclose(probe, expected_probe, rtol=1e-14)
    if use_sigmoid:
        expected = sigmoid_probe_template(probe, radius)
    else:
        template_half = template.shape[0] // 2
        processed = _matching_image(probe, True, match_edges)
        expected = processed[
            half - template_half : half + template_half + 1,
            half - template_half : half + template_half + 1,
        ]
    np.testing.assert_allclose(template, expected)


def test_synthetic_auto_radius_matches_measured_radius():
    data = np.tile(10 + 100 * disk(3, 0.3, -0.4), (2, 2, 1, 1))
    origins = (np.full((2, 2), 32.0), np.full((2, 2), 32.0))
    _, _, measured_probe, measured_radius = center_template(
        data, (22, 43, 22, 43), 1.5, origins=origins
    )
    _, _, synthetic_probe, synthetic_radius = center_template(
        data, (22, 43, 22, 43), 1.5, origins=origins, synthetic_probe=True
    )
    assert synthetic_radius == measured_radius
    assert synthetic_probe.shape == measured_probe.shape
    assert not np.allclose(synthetic_probe, measured_probe)


@pytest.mark.parametrize("radius", [-1, 0, np.nan, np.inf, 11])
def test_synthetic_probe_rejects_invalid_or_oversized_radius(radius):
    data = np.tile(10 + 100 * disk(3), (2, 2, 1, 1))
    origins = (np.full((2, 2), 32.0), np.full((2, 2), 32.0))
    with pytest.raises(ValueError, match="synthetic probe radius"):
        center_template(
            data,
            (22, 43, 22, 43),
            1.5,
            origins=origins,
            synthetic_probe=True,
            synthetic_radius=radius,
        )


@pytest.mark.parametrize(
    "use_sigmoid,match_edges", [(False, False), (True, False), (False, True)]
)
def test_synthetic_calibration_worker_and_spot_probe_reuse(use_sigmoid, match_edges):
    app = QApplication.instance() or QApplication([])
    image = 10 + 100 * disk(3, 0.3, -0.4)
    data = np.tile(image, (2, 2, 1, 1))
    worker = DiffractionAlignmentWorker(
        data,
        (22, 43, 22, 43),
        1.5,
        1,
        False,
        apply_gaussian=True,
        use_sigmoid=use_sigmoid,
        match_edges=match_edges,
        synthetic_probe=True,
        synthetic_radius=3,
    )
    worker.run()
    assert worker.error is None
    assert worker.fallback_count == 0
    assert worker.probe_radius == 3
    frame = SimpleNamespace(
        center_probe=worker.probe, center_probe_radius=worker.probe_radius
    )
    controller = SimpleNamespace(Q_canvas=SimpleNamespace(canvas=frame))
    np.testing.assert_allclose(
        PlotCanvas4D._spot_template(controller, 4, True, True),
        sigmoid_probe_template(worker.probe, 3),
    )
    assert app is not None


def test_center_sigmoid_reports_selection_too_small_for_taper():
    image = 10 + 100 * disk(3)
    data = np.tile(image, (2, 2, 1, 1))
    origins = (np.full((2, 2), 32.0), np.full((2, 2), 32.0))
    with patch("TemCompanion.stem4d_functions.get_origins", return_value=origins):
        with pytest.raises(
            ValueError, match="Enlarge the center calibration selection"
        ):
            center_template(data, (29, 36, 29, 36), 1.5, use_sigmoid=True)


def test_center_template_averages_integer_shifted_rough_centers():
    data = np.tile(10 + 100 * disk(3), (2, 2, 1, 1))
    origins = (
        np.array([[32.2, 32.6], [31.5, 33.4]]),
        np.array([[31.6, 32.2], [32.5, 30.7]]),
    )
    with patch(
        "TemCompanion.stem4d_functions.get_origins", return_value=origins
    ), patch("TemCompanion.stem4d_functions.disk_center", wraps=disk_center) as locate:
        center_template(data, (22, 43, 22, 43), 1.5)
    expected = shifted_diffraction_mean(
        data,
        np.rint(origins[0]) - 32,
        np.rint(origins[1]) - 32,
    )
    np.testing.assert_array_equal(locate.call_args.args[0], expected)


@pytest.mark.parametrize("supply_origins", [False, True])
@pytest.mark.parametrize("gaussian", [False, True])
def test_center_probe_averages_every_original_pattern(supply_origins, gaussian):
    yy, xx = np.indices((15, 15))
    image = 10 + 100 * np.exp(-((xx - 7) ** 2 + (yy - 7) ** 2) / 4)
    data = np.tile(image, (21, 21, 1, 1))
    data[0, 0, 7, 7] += 441
    origins = (np.full((21, 21), 7.0), np.full((21, 21), 7.0))
    with patch(
        "TemCompanion.stem4d_functions.get_origins", return_value=origins
    ) as detect, patch(
        "TemCompanion.stem4d_functions.disk_center", return_value=((7, 7), 2.0)
    ) as locate:
        _, _, probe, _ = center_template(
            data,
            (2, 13, 2, 13),
            1.5,
            apply_gaussian=gaussian,
            origins=origins if supply_origins else None,
        )
    expected_mean = data.mean(axis=(0, 1))
    np.testing.assert_allclose(locate.call_args.args[0], expected_mean)
    np.testing.assert_allclose(probe, make_template(expected_mean, (7, 7), 5))
    assert probe[5, 5] == pytest.approx(image[7, 7] + 1)
    if supply_origins:
        detect.assert_not_called()
    else:
        assert detect.call_args.args[0] is data
        assert detect.call_args.kwargs["apply_gaussian"] is gaussian


@pytest.mark.parametrize("lazy", [False, True])
@pytest.mark.parametrize("mode", ["intensity", "edge", "sigmoid"])
def test_center_probe_averages_only_selected_scan_region(lazy, mode):
    da = pytest.importorskip("dask.array")
    image = 10 + 100 * disk(3, size=31)
    data = np.tile(image, (3, 4, 1, 1))
    data[1:, 1:3] *= 2
    offsets_x = np.array([[0, 1, 0, -1], [1, -1, 1, 0], [0, 1, -1, 1]])
    offsets_y = np.array([[1, 0, -1, 0], [0, 1, -1, 1], [-1, 0, 1, 0]])
    for row, col in np.ndindex(3, 4):
        data[row, col] = np.roll(
            data[row, col], (offsets_y[row, col], offsets_x[row, col]), axis=(0, 1)
        )
    origins = (15.0 + offsets_x, 15.0 + offsets_y)
    if lazy:
        data = da.from_array(data, chunks=(1, 2, 31, 31))
    with patch(
        "TemCompanion.stem4d_functions.get_origins", return_value=origins
    ) as detect:
        template, _, probe, _ = center_template(
            data,
            (5, 26, 5, 26),
            1.5,
            match_edges=mode == "edge",
            use_sigmoid=mode == "sigmoid",
            probe_region=(slice(1, 3), slice(1, 3)),
        )
    assert detect.call_args.args[0] is data
    expected = 2 * image
    np.testing.assert_allclose(probe, make_template(expected, (15, 15), 10), atol=1e-10)
    assert np.isfinite(template).all()


@pytest.mark.parametrize("mode", ["intensity", "edge", "sigmoid"])
def test_selected_probe_worker_calibrates_full_scan_and_saves_probe(mode):
    app = QApplication.instance() or QApplication([])
    image = 10 + 100 * disk(3, size=31)
    data = np.tile(image, (3, 4, 1, 1))
    data[1:, 1:3] *= 2
    worker = DiffractionAlignmentWorker(
        data,
        (5, 26, 5, 26),
        1.5,
        2,
        False,
        use_sigmoid=mode == "sigmoid",
        match_edges=mode == "edge",
        probe_region=(slice(1, 3), slice(1, 3)),
    )
    worker.run()
    assert worker.error is None
    assert worker.origins[0].shape == (3, 4)
    assert np.isfinite(worker.origins).all()
    np.testing.assert_allclose(
        worker.probe, make_template(2 * image, (15, 15), 10), atol=1e-10
    )
    frame = SimpleNamespace(
        center_probe=worker.probe, center_probe_radius=worker.probe_radius
    )
    controller = SimpleNamespace(Q_canvas=SimpleNamespace(canvas=frame))
    with patch("TemCompanion.stem4d.subpixel_shifted_diffraction_mean") as sampled_mean:
        template = PlotCanvas4D._spot_template(
            controller, 4, False, mode == "sigmoid", mode == "edge"
        )
    sampled_mean.assert_not_called()
    assert np.isfinite(template).all()
    assert app is not None


def test_center_probe_region_rejects_empty_or_synthetic_selection():
    data = np.tile(10 + 100 * disk(3, size=31), (2, 2, 1, 1))
    origins = (np.full((2, 2), 15.0), np.full((2, 2), 15.0))
    with pytest.raises(ValueError, match="non-empty probe subregion"):
        center_template(
            data,
            (5, 26, 5, 26),
            1.5,
            origins=origins,
            probe_region=(slice(0, 0), slice(0, 1)),
        )
    with pytest.raises(ValueError, match="cannot be combined"):
        center_template(
            data,
            (5, 26, 5, 26),
            1.5,
            origins=origins,
            synthetic_probe=True,
            probe_region=(slice(0, 1), slice(0, 1)),
        )


def test_center_probe_averages_all_lazy_patterns():
    da = pytest.importorskip("dask.array")
    image = 10 + 100 * disk(2, size=15)
    data = np.broadcast_to(image, (21, 21, 15, 15)).copy()
    data[0, 0, 7, 7] += 441
    lazy = da.from_array(data, chunks=(4, 21, 15, 15))
    origins = (np.full((21, 21), 7.0), np.full((21, 21), 7.0))
    with patch("TemCompanion.stem4d_functions.disk_center", return_value=((7, 7), 2.0)):
        _, _, probe, _ = center_template(
            lazy, (2, 13, 2, 13), 1.5, origins=origins, apply_gaussian=True
        )
    np.testing.assert_allclose(probe, make_template(data.mean(axis=(0, 1)), (7, 7), 5))


def test_center_probe_rejects_partially_invalid_origins():
    data = np.tile(disk(2, size=15), (21, 21, 1, 1))
    origins_x = np.full((21, 21), 7.0)
    origins_y = np.full((21, 21), 7.0)
    origins_x[0, 0] = np.nan
    with pytest.raises(ValueError, match="Some diffraction patterns"):
        center_template(data, (2, 13, 2, 13), 1.5, origins=(origins_x, origins_y))


@pytest.mark.parametrize("gaussian", [False, True])
@pytest.mark.parametrize("spot_radius", [1.5, 3.0])
def test_dipped_method_finds_smaller_spots_and_applies_correlation(
    gaussian, spot_radius
):
    template = dipped_spot_template(disk(3), 4, True, gaussian)
    assert abs(template.sum()) < 1e-12
    image = 10 + 100 * disk(spot_radius, 0.3, -0.4)
    expected_position, expected_score = match_position(
        image, template, (32, 32), 4, apply_gaussian=gaussian
    )
    position, score = find_diffraction_spots(
        image,
        (32, 32),
        np.array([[0, 0]]),
        4,
        template,
        min_correlation=0,
        apply_gaussian=gaussian,
        use_dipped=True,
    )
    np.testing.assert_allclose(position[0], expected_position)
    np.testing.assert_allclose(score[0], expected_score)
    assert 0 < score[0] <= 1
    rejected, same_score = find_diffraction_spots(
        image,
        (32, 32),
        np.array([[0, 0]]),
        4,
        template,
        min_correlation=score[0] + 1e-4,
        apply_gaussian=gaussian,
        use_dipped=True,
    )
    assert np.isnan(rejected).all()
    np.testing.assert_allclose(score, same_score)


@pytest.mark.parametrize("workers", [1, 2])
def test_batch_and_worker_use_same_method(workers):
    template = dipped_spot_template(disk(3), 4, True)
    image = 10 + 100 * disk(1.5, 0.3, -0.4)
    data = np.stack((image, image))[:, None, :, :]
    vectors = np.array([[0.0, 0.0]])
    positions, scores = find_diffraction_spots_batch(
        data[0],
        np.array([32.0]),
        np.array([32.0]),
        vectors,
        4,
        template,
        0.5,
        use_dipped=True,
    )
    worker = DiffractionSpotWorker(
        data,
        np.array([[32.0], [32.0]]),
        np.array([[32.0], [32.0]]),
        vectors,
        4,
        template,
        0.5,
        max_workers=workers,
        use_dipped=True,
    )
    worker.run()
    assert worker.error is None
    np.testing.assert_allclose(worker.positions[0], positions)
    np.testing.assert_allclose(worker.scores[0], scores)
    np.testing.assert_allclose(worker.positions[1], positions)
    np.testing.assert_allclose(worker.scores[1], scores)


def test_invalid_or_constant_input_does_not_make_a_valid_spot():
    with pytest.raises(ValueError, match="No center disk"):
        dipped_spot_template(np.ones((65, 65)), 4, True)
    template = dipped_spot_template(disk(3), 4, True)
    positions, _ = find_diffraction_spots(
        np.ones((65, 65)),
        (32, 32),
        np.array([[0, 0], [100, 0]]),
        4,
        template,
        min_correlation=0,
        use_dipped=True,
    )
    assert np.isnan(positions).all()


def test_spot_dialog_defaults_and_exclusive_matching_options():
    app = QApplication.instance() or QApplication([])
    dialog = FindDiffractionSpotsDialog()
    assert dialog.dipped_check.text() == "Use Sigmoid kernel"
    assert not dialog.dipped_check.isChecked()
    assert not dialog.edge_check.isChecked()
    dialog.edge_check.setChecked(True)
    assert not dialog.dipped_check.isChecked()
    dialog.dipped_check.setChecked(True)
    assert not dialog.edge_check.isChecked()
    assert dialog.threshold.value() == 50
    dialog.close()
    assert app is not None


@pytest.mark.parametrize("gaussian", [False, True])
def test_center_sigmoid_preview_and_worker_match(gaussian):
    image = 10 + 100 * disk(3, 0.3, -0.4)
    data = np.tile(image, (2, 2, 1, 1))
    template, radius, probe, probe_radius = center_template(
        data, (22, 43, 22, 43), 1.5, apply_gaussian=gaussian, use_sigmoid=True
    )
    assert isinstance(template, np.ndarray)
    assert abs(template.sum()) < 1e-12
    assert probe.shape[0] % 2 == 1
    assert probe.shape[0] <= 21
    assert probe_radius > 0
    position, _ = match_center_position(image, template, (32, 32), radius, gaussian)
    expected, _ = match_position(image, template, (32, 32), radius, gaussian)
    np.testing.assert_array_equal(position, expected)
    worker = DiffractionAlignmentWorker(
        data,
        (22, 43, 22, 43),
        1.5,
        1,
        False,
        apply_gaussian=gaussian,
        use_sigmoid=True,
    )
    worker.run()
    assert worker.error is None
    assert worker.fallback_count == 0
    np.testing.assert_allclose(worker.origins[0], position[0], atol=0.05)
    np.testing.assert_allclose(worker.origins[1], position[1], atol=0.05)


def test_center_sigmoid_falls_back_to_com_on_failed_matches():
    image = 10 + 100 * disk(3, 0.3, -0.4)
    data = np.tile(image, (2, 2, 1, 1))
    worker = DiffractionAlignmentWorker(
        data,
        (22, 43, 22, 43),
        1.5,
        1,
        False,
        use_sigmoid=True,
    )
    with patch(
        "TemCompanion.stem4d.match_origins",
        return_value=(np.full((2, 2), np.nan), np.full((2, 2), np.nan)),
    ):
        worker.run()
    assert worker.error is None
    assert worker.fallback_count == 4
    assert np.isfinite(worker.origins).all()


def test_center_dialog_has_only_matching_options():
    app = QApplication.instance() or QApplication([])
    parent = QWidget()
    parent.master_handle = SimpleNamespace(test_diffraction_center=Mock())
    dialog = AlignDiffractionDialog((2, 2), parent=parent)
    assert not hasattr(dialog, "method")
    assert not hasattr(dialog, "refine_twice_check")
    assert dialog.sigmoid_check.text() == "Use Sigmoid kernel"
    assert not dialog.sigmoid_check.isChecked()
    assert not dialog.edge_check.isChecked()
    assert not dialog.synthetic_check.isChecked()
    assert not dialog.synthetic_radius.isEnabled()
    assert dialog.synthetic_radius.text() == "Auto"
    assert dialog.sizeHint().width() < 500
    dialog.sigmoid_check.setChecked(True)
    dialog.test_alignment()
    parent.master_handle.test_diffraction_center.assert_called_with(1.5, True)
    dialog.edge_check.setChecked(True)
    assert not dialog.sigmoid_check.isChecked()
    dialog.test_alignment()
    parent.master_handle.test_diffraction_center.assert_called_with(1.5, True)
    dialog.sigmoid_check.setChecked(True)
    assert not dialog.edge_check.isChecked()
    dialog.synthetic_check.setChecked(True)
    assert dialog.synthetic_radius.isEnabled()
    dialog.test_alignment()
    parent.master_handle.test_diffraction_center.assert_called_with(1.5, True)
    dialog.synthetic_radius.setValue(2.5)
    dialog.test_alignment()
    parent.master_handle.test_diffraction_center.assert_called_with(1.5, True)
    dialog.handle_ok()
    assert dialog.use_sigmoid is True
    assert dialog.use_synthetic is True
    assert dialog.synthetic_radius_value == 2.5
    dialog.close()
    parent.close()
    assert app is not None


@pytest.mark.parametrize("gaussian", [False, True])
def test_center_edge_matching_is_used_for_worker(gaussian):
    image = 10 + 100 * disk(3, 0.3, -0.4)
    data = np.tile(image, (2, 2, 1, 1))
    template, radius, _, _ = center_template(
        data, (22, 43, 22, 43), 1.5, apply_gaussian=gaussian, match_edges=True
    )
    position, _ = match_center_position(
        image, template, (32, 32), radius, gaussian, match_edges=True
    )
    assert np.isfinite(position).all()
    worker = DiffractionAlignmentWorker(
        data,
        (22, 43, 22, 43),
        1.5,
        1,
        False,
        apply_gaussian=gaussian,
        match_edges=True,
    )
    worker.run()
    assert worker.error is None
    assert worker.fallback_count == 0
    np.testing.assert_allclose(worker.origins[0], position[0], atol=0.1)
    np.testing.assert_allclose(worker.origins[1], position[1], atol=0.1)


def test_spot_edge_worker_and_direct_match_agree():
    template = spot_template(disk(3), 4, True, match_edges=True)
    image = 10 + 100 * disk(3, 0.3, -0.4)
    vectors = np.array([[0.0, 0.0]])
    positions, scores = find_diffraction_spots(
        image, (32, 32), vectors, 4, template, match_edges=True
    )
    np.testing.assert_allclose(positions[0], (32.3, 31.6), atol=0.2)
    worker = DiffractionSpotWorker(
        image[None, None],
        np.array([[32.0]]),
        np.array([[32.0]]),
        vectors,
        4,
        template,
        match_edges=True,
        max_workers=1,
    )
    worker.run()
    assert worker.error is None
    np.testing.assert_allclose(worker.positions[0, 0], positions)
    np.testing.assert_allclose(worker.scores[0, 0], scores)


@pytest.mark.parametrize("gaussian", [False, True])
def test_center_preview_only_checks_current_pattern_com(gaussian):
    app = QApplication.instance() or QApplication([])
    image = 10 + 100 * disk(3, 0.3, -0.4)
    selector = object()
    frame = SimpleNamespace(
        selector=[selector], current_img=image, center_offsetx=None, center_offsety=None
    )
    canvas = SimpleNamespace(
        canvas=frame,
        show_crosshair=Mock(),
        crosshair=object(),
        statusBar=SimpleNamespace(showMessage=Mock()),
    )
    controller = SimpleNamespace(
        _alignment_selector=selector,
        Q_canvas=canvas,
        _diffraction_refine_region=Mock(return_value=(22, 43, 22, 43)),
    )
    with patch("TemCompanion.stem4d.center_template") as make_center_template, patch(
        "TemCompanion.stem4d.get_origin_single_dp", return_value=(32.25, 31.5)
    ) as detect:
        PlotCanvas4D.test_diffraction_center(controller, 1.5, gaussian)
    detect.assert_called_once_with(
        image,
        refine_region=(22, 43, 22, 43),
        threshold=1.5,
        apply_gaussian=gaussian,
    )
    make_center_template.assert_not_called()
    canvas.show_crosshair.assert_called_once_with((32.25, 31.5))
    assert "Rough CoM center" in canvas.statusBar.showMessage.call_args.args[0]
    assert app is not None


def test_center_preview_warns_when_com_is_invalid():
    app = QApplication.instance() or QApplication([])
    selector = object()
    canvas = SimpleNamespace(
        canvas=SimpleNamespace(selector=[selector], current_img=np.zeros((8, 8))),
        show_crosshair=Mock(),
        statusBar=SimpleNamespace(showMessage=Mock()),
    )
    controller = SimpleNamespace(
        _alignment_selector=selector,
        Q_canvas=canvas,
        _diffraction_refine_region=Mock(return_value=(0, 8, 0, 8)),
    )
    with patch(
        "TemCompanion.stem4d.get_origin_single_dp", return_value=(np.nan, np.nan)
    ), patch("TemCompanion.stem4d.QMessageBox.warning") as warning:
        PlotCanvas4D.test_diffraction_center(controller, 1.5)
    warning.assert_called_once_with(
        canvas, "Calibrate Center", "No center was detected."
    )
    canvas.show_crosshair.assert_not_called()
    assert app is not None


@pytest.mark.parametrize("mode", ["intensity", "edge", "sigmoid"])
def test_preview_matches_displayed_pattern_with_saved_probe(mode):
    app = QApplication.instance() or QApplication([])
    image = 10 + 100 * disk(3)
    probe = 10 + 100 * disk(3, size=21)
    frame = SimpleNamespace(
        current_img=image, center_probe=probe, center_probe_radius=3.0
    )
    canvas = SimpleNamespace(
        canvas=frame, statusBar=SimpleNamespace(showMessage=Mock())
    )
    vectors = np.array([[0.0, 0.0]])
    controller = SimpleNamespace(
        Q_canvas=canvas,
        _spot_parameters=Mock(return_value=((32, 32), vectors, None, 4)),
        _clear_spot_test=Mock(),
    )
    controller._spot_template = lambda *args: PlotCanvas4D._spot_template(
        controller, *args
    )
    dialog = FindDiffractionSpotsDialog()
    dialog.edge_check.setChecked(mode == "edge")
    dialog.dipped_check.setChecked(mode == "sigmoid")
    with patch(
        "TemCompanion.stem4d.subpixel_shifted_diffraction_mean"
    ) as sampled_mean, patch(
        "TemCompanion.stem4d.find_diffraction_spots",
        return_value=(np.full((1, 2), np.nan), np.array([0.0])),
    ) as find:
        PlotCanvas4D._test_spot_detection(controller, [], dialog)
    assert find.call_args.args[0] is image
    assert find.call_args.args[4].size > 0
    sampled_mean.assert_not_called()
    dialog.close()
    assert app is not None


def test_preview_and_strain_reference_use_dipped_setting():
    app = QApplication.instance() or QApplication([])
    template = dipped_spot_template(disk(3), 4, True)
    image = 10 + 100 * disk(1.5)
    vectors = np.array([[0.0, 0.0]])
    frame = SimpleNamespace(current_img=image, center_offsetx=None, center_offsety=None)
    canvas = SimpleNamespace(
        canvas=frame, statusBar=SimpleNamespace(showMessage=Mock())
    )
    controller = SimpleNamespace(
        Q_canvas=canvas,
        R_canvas=SimpleNamespace(),
        R_size=(1, 1),
        Q_center=(32, 32),
        img_data=image[None, None],
        _spot_settings=(vectors, 4, template, 0.5, False, True, False),
        _spot_parameters=Mock(return_value=((32, 32), vectors, None, 4)),
        _spot_template=Mock(return_value=template),
        _clear_spot_test=Mock(),
        _strain_reference_region=Mock(return_value=(slice(None), slice(None))),
    )
    dialog = FindDiffractionSpotsDialog()
    dialog.dipped_check.setChecked(True)
    with patch("TemCompanion.stem4d.find_diffraction_spots") as find:
        find.return_value = (np.full((1, 2), np.nan), np.array([0.0]))
        PlotCanvas4D._test_spot_detection(controller, [], dialog)
        assert find.call_args.kwargs["use_dipped"] is True
        controller._spot_template.assert_called_once_with(4, False, True, False)
    with patch("TemCompanion.stem4d.find_diffraction_spots") as find, patch(
        "TemCompanion.stem4d.QMessageBox.warning"
    ):
        find.side_effect = ValueError("stop after verifying reference settings")
        PlotCanvas4D._proceed_strain_map(controller, dialog)
        assert find.call_args.kwargs["use_dipped"] is True
    dialog.close()
    assert app is not None


def test_spot_edge_preview_and_strain_reference_use_edge_setting():
    app = QApplication.instance() or QApplication([])
    image = 10 + 100 * disk(3)
    vectors = np.array([[0.0, 0.0]])
    template = np.ones((7, 7))
    frame = SimpleNamespace(current_img=image, center_offsetx=None, center_offsety=None)
    canvas = SimpleNamespace(
        canvas=frame, statusBar=SimpleNamespace(showMessage=Mock())
    )
    controller = SimpleNamespace(
        Q_canvas=canvas,
        R_canvas=SimpleNamespace(),
        R_size=(1, 1),
        Q_center=(32, 32),
        img_data=image[None, None],
        _spot_settings=(vectors, 4, template, 0.5, False, False, True),
        _spot_parameters=Mock(return_value=((32, 32), vectors, None, 4)),
        _spot_template=Mock(return_value=template),
        _clear_spot_test=Mock(),
        _strain_reference_region=Mock(return_value=(slice(None), slice(None))),
    )
    dialog = FindDiffractionSpotsDialog()
    dialog.edge_check.setChecked(True)
    with patch("TemCompanion.stem4d.find_diffraction_spots") as find:
        find.return_value = (np.full((1, 2), np.nan), np.array([0.0]))
        PlotCanvas4D._test_spot_detection(controller, [], dialog)
        assert find.call_args.args[-1] is True
        assert find.call_args.kwargs["use_dipped"] is False
        controller._spot_template.assert_called_once_with(4, False, False, True)
    with patch("TemCompanion.stem4d.find_diffraction_spots") as find, patch(
        "TemCompanion.stem4d.QMessageBox.warning"
    ):
        find.side_effect = ValueError("stop after verifying reference settings")
        PlotCanvas4D._proceed_strain_map(controller, dialog)
        assert find.call_args.args[-1] is True
        assert find.call_args.kwargs["use_dipped"] is False
    dialog.close()
    assert app is not None
