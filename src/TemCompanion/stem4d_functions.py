# Functions for processing 4D STEM data
import numpy as np
from typing import Callable
from numbers import Integral
from scipy.ndimage import (
    gaussian_filter,
    gaussian_gradient_magnitude,
    label,
    map_coordinates,
    shift,
    spline_filter,
)
from scipy.special import expit


def generate_vector_pattern(
    vector0: tuple[float, float],
    vector1: tuple[float, float],
    n: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate coordinates and integer indices from two 2D basis vectors.

    Every pair ``(h, k)`` from ``-n`` to ``n``, inclusive, is included.
    Its coordinate is ``h * vector0 + k * vector1``. The first index varies
    slowest, and ``(0, 0)`` is included.

    Returns ``(coordinates, indices)`` as arrays of shape ``((2*n+1)**2, 2)``,
    with coordinate columns ``(x, y)`` and index columns ``(h, k)``.

    Raises ``ValueError`` if a vector is not a finite 2D vector or ``n`` is
    not a nonnegative integer.
    """
    if isinstance(n, (bool, np.bool_)) or not isinstance(n, Integral) or n < 0:
        raise ValueError("n must be a nonnegative integer")
    basis = np.asarray((vector0, vector1), dtype=float)
    if basis.shape != (2, 2) or not np.isfinite(basis).all():
        raise ValueError("basis vectors must each contain two finite coordinates")
    values = np.arange(-n, n + 1)
    h, k = np.meshgrid(values, values, indexing="ij")
    indices = np.column_stack((h.ravel(), k.ravel()))
    return indices @ basis, indices


def _matching_image(image, apply_gaussian=False, match_edges=False):
    """Filter an image before template matching; non-finite pixels take the median."""
    image = np.asarray(image, dtype=float)
    finite = np.isfinite(image)
    if not finite.all():
        image = np.where(finite, image, np.median(image[finite]) if finite.any() else 0)
    if apply_gaussian:
        image = gaussian_filter(image, sigma=1)
    if match_edges:
        image = gaussian_gradient_magnitude(image, sigma=1)
    return image


def disk_center(pattern, center, half):
    """Center (x, y) of the disk near ``center``: binary CoM above half maximum.

    Only the window of half-width ``half`` is searched. Returns the center and
    the radius of a circle with the same area.
    """
    cx, cy = int(np.rint(center[0])), int(np.rint(center[1]))
    half = int(np.ceil(half))
    x0, y0 = max(0, cx - half), max(0, cy - half)
    crop = _matching_image(pattern[y0 : cy + half + 1, x0 : cx + half + 1])
    crop = gaussian_filter(crop, sigma=0.7)
    background = np.percentile(crop, 10)
    if not crop.max() > background:
        raise ValueError("No center disk was found to build the template.")
    components, _ = label(
        crop > (crop.max() + background) / 2, structure=np.ones((3, 3))
    )
    component = components == components.flat[np.argmax(crop)]
    y, x = np.nonzero(component)
    return (x.mean() + x0, y.mean() + y0), np.sqrt(component.sum() / np.pi)


def make_template(pattern, center, half, apply_gaussian=False, match_edges=False):
    """Square crop of half-width ``half`` centered at the subpixel ``center`` (x, y).

    The filters are applied before cropping to avoid edge effects in the template.
    """
    offsets = np.arange(-half, half + 1)
    y, x = np.meshgrid(center[1] + offsets, center[0] + offsets, indexing="ij")
    return map_coordinates(
        _matching_image(pattern, apply_gaussian, match_edges),
        [y, x],
        order=3,
        mode="nearest",
    )


def _window_sums(image, height, width):
    total = np.zeros((image.shape[0] + 1, image.shape[1] + 1))
    total[1:, 1:] = image.cumsum(axis=0).cumsum(axis=1)
    return (
        total[height:, width:]
        - total[:-height, width:]
        - total[height:, :-width]
        + total[:-height, :-width]
    )


def _correlation_map(window, template):
    """Normalized cross-correlation of ``template`` at every position in ``window``.

    A direct matrix product is faster than FFTs for these small arrays.
    """
    window = window - window.mean()  # limits round-off in the running sums
    views = np.lib.stride_tricks.sliding_window_view(window, template.shape)
    shape = views.shape[:2]
    centered = template.ravel() - template.mean()
    numerator = views.reshape(shape[0] * shape[1], template.size) @ centered
    squares = _window_sums(window * window, *template.shape)
    variance = squares - _window_sums(window, *template.shape) ** 2 / template.size
    norm = np.sqrt(np.maximum(variance, 0) * (centered @ centered))
    scores = np.zeros(shape)
    np.divide(
        numerator.reshape(shape),
        norm,
        out=scores,
        where=(variance > 1e-10 * squares) & (norm > 0),
    )
    return scores


def match_position(
    pattern,
    template,
    start,
    search_radius,
    apply_gaussian=False,
    match_edges=False,
):
    """Locate ``template`` by normalized cross-correlation around ``start`` (x, y).

    Template centers within ``search_radius`` of ``start`` are searched, and the
    peak is refined by cubic-spline upsampling of the correlation map. Returns
    ``(position, score)``; the position is NaN if the best value in the search
    circle is not a local maximum.
    """
    half = template.shape[0] // 2
    cx, cy = int(np.rint(start[0])), int(np.rint(start[1]))
    reach = int(np.ceil(search_radius)) + 2
    filter_margin = 4 if apply_gaussian or match_edges else 0
    size = reach + half + filter_margin
    pattern = np.asarray(pattern)
    rows = np.clip(np.arange(cy - size, cy + size + 1), 0, pattern.shape[0] - 1)
    cols = np.clip(np.arange(cx - size, cx + size + 1), 0, pattern.shape[1] - 1)
    window = _matching_image(pattern[np.ix_(rows, cols)], apply_gaussian, match_edges)
    if filter_margin:
        window = window[filter_margin:-filter_margin, filter_margin:-filter_margin]
    scores = _correlation_map(window, template)
    offsets = np.arange(-reach, reach + 1)
    allowed = (offsets[None, :] + cx - start[0]) ** 2 + (
        offsets[:, None] + cy - start[1]
    ) ** 2 <= search_radius**2
    row, col = np.unravel_index(
        np.argmax(np.where(allowed, scores, -np.inf)), scores.shape
    )
    score = scores[row, col]
    missing = np.full(2, np.nan), score
    if (
        not allowed[row, col]
        or not (1 <= row < len(offsets) - 1 and 1 <= col < len(offsets) - 1)
        or score < scores[row - 1 : row + 2, col - 1 : col + 2].max()
    ):
        return missing

    coefficients = spline_filter(scores, order=3, mode="mirror")
    peak = np.array([row, col], dtype=float)
    for step in (0.1, 0.01):
        fine = step * np.arange(-10, 11)
        r, c = np.meshgrid(peak[0] + fine, peak[1] + fine, indexing="ij")
        values = map_coordinates(
            coefficients, [r, c], order=3, mode="mirror", prefilter=False
        )
        best = np.unravel_index(np.argmax(values), values.shape)
        peak = np.array([r[best], c[best]])
    return np.array([cx + peak[1] - reach, cy + peak[0] - reach]), score


def spot_template(
    mean_pattern,
    radius,
    calibrated,
    apply_gaussian=False,
    match_edges=False,
):
    """Template for spot finding, cut from the central disk of the aligned mean.

    Calibrated data are already centered on ``(Qx//2, Qy//2)``; otherwise the
    disk near that pixel is located first. The size follows the measured disk,
    limited by the fitting ``radius``, to keep neighboring spots out.
    """
    center = (mean_pattern.shape[1] // 2, mean_pattern.shape[0] // 2)
    found, disk_radius = disk_center(mean_pattern, center, 2 * radius)
    if not calibrated:
        center = found
    half = max(3, int(np.ceil(1.4 * min(radius, disk_radius))) + 1)
    return make_template(mean_pattern, center, half, apply_gaussian, match_edges)


def dipped_spot_template(mean_pattern, radius, calibrated, apply_gaussian=False):
    """Build a cosine-dipped probe template for normalized cross-correlation."""
    origin = (mean_pattern.shape[1] // 2, mean_pattern.shape[0] // 2)
    found, disk_radius = disk_center(mean_pattern, origin, 2 * radius)
    center = origin if calibrated else found
    probe = _probe_crop(mean_pattern, center, disk_radius)
    return sigmoid_probe_template(probe, disk_radius)


def _probe_crop(mean_pattern, center, disk_radius, max_half=None):
    half = max(3, int(np.ceil(3 * disk_radius)) + 1)
    if max_half is not None:
        if max_half < 1:
            raise ValueError("The center selection is too small for a probe template.")
        half = min(half, max_half)
    if 2 * half + 1 > min(mean_pattern.shape):
        raise ValueError(
            "The estimated center disk is too large for the diffraction pattern."
        )
    return make_template(mean_pattern, center, half)


def sigmoid_probe_template(probe, disk_radius):
    """Apply the zero-sum sigmoid profile to a saved square probe crop."""
    probe = np.asarray(probe, dtype=float)
    if probe.ndim != 2 or probe.shape[0] != probe.shape[1] or probe.shape[0] % 2 != 1:
        raise ValueError("The saved probe must be an odd-sized square.")
    if not np.isfinite(disk_radius) or disk_radius <= 0:
        raise ValueError("The estimated center-disk radius must be positive.")
    if not probe.sum() > 0:
        raise ValueError("The center disk template has no positive intensity.")
    half = probe.shape[0] // 2
    inner_radius = 1.2 * disk_radius
    outer_radius = min(3 * disk_radius, half)
    if outer_radius <= inner_radius:
        raise ValueError(
            "The saved probe is too small for the sigmoid taper. "
            "Enlarge the center calibration selection and calibrate again."
        )
    axis = np.arange(-half, half + 1)
    distance = np.hypot(axis[:, None], axis[None, :])
    transition = np.clip(
        (distance - inner_radius) / (outer_radius - inner_radius), 0, 1
    )
    taper = np.cos(np.pi * transition / 2) ** 2
    kernel = probe / probe.sum() - taper / taper.sum()
    return kernel


def center_template(
    data,
    region,
    threshold,
    offsets_x=None,
    offsets_y=None,
    apply_gaussian=False,
    match_edges=False,
    use_sigmoid=False,
    origins=None,
    synthetic_probe=False,
    synthetic_radius=None,
    probe_region=None,
):
    """Template and search radius for center calibration.

    Rough centers are found for all patterns; the aligned, unfiltered probe
    average uses only ``probe_region`` when provided (scan row and column slices).
    """
    if origins is None:
        origins_x, origins_y = get_origins(
            data,
            region,
            threshold,
            apply_gaussian=apply_gaussian,
            offset_x=offsets_x,
            offset_y=offsets_y,
        )
    else:
        origins_x = np.asarray(origins[0])
        origins_y = np.asarray(origins[1])
    valid = np.isfinite(origins_x) & np.isfinite(origins_y)
    if not valid.any():
        raise ValueError("No center was detected. Adjust the selection or threshold.")
    if not valid.all():
        raise ValueError("Some diffraction patterns have no valid detected center.")
    if probe_region is not None:
        if synthetic_probe:
            raise ValueError(
                "A probe subregion cannot be combined with a synthetic probe."
            )
        data = data[probe_region]
        origins_x = origins_x[probe_region]
        origins_y = origins_y[probe_region]
        if not data.shape[0] or not data.shape[1]:
            raise ValueError("Select a non-empty probe subregion.")
    height, width = data.shape[2:]
    mean = shifted_diffraction_mean(
        data,
        origins_x - width // 2,
        origins_y - height // 2,
    )
    selection_half = (min(region[1] - region[0], region[3] - region[2]) - 1) // 2
    if selection_half < 1:
        raise ValueError("The center selection is too small for a probe template.")
    center = (width // 2, height // 2)
    if synthetic_probe and synthetic_radius is not None:
        if not np.isfinite(synthetic_radius) or synthetic_radius <= 0:
            raise ValueError("The synthetic probe radius must be positive.")
        radius = synthetic_radius
    else:
        box_half = max(region[1] - region[0], region[3] - region[2]) / 2
        center, radius = disk_center(mean, center, box_half)
    if synthetic_probe:
        if radius > selection_half:
            raise ValueError(
                "The synthetic probe radius exceeds the center selection. "
                "Enlarge the selection or choose a smaller radius."
            )
        probe_half = min(max(3, int(np.ceil(3 * radius)) + 1), selection_half)
        axis = np.arange(-probe_half, probe_half + 1, dtype=float)
        distance = np.hypot(axis[:, None], axis[None, :])
        probe = expit(-4 * (distance - radius))
    else:
        probe = _probe_crop(mean, center, radius, max_half=selection_half)
    half = min(max(3, int(np.ceil(1.4 * radius)) + 1), selection_half)
    if use_sigmoid:
        if match_edges:
            raise ValueError("Sigmoid and edge matching cannot be combined.")
        template = sigmoid_probe_template(probe, radius)
    elif synthetic_probe:
        processed = _matching_image(probe, apply_gaussian, match_edges)
        probe_half = probe.shape[0] // 2
        template = processed[
            probe_half - half : probe_half + half + 1,
            probe_half - half : probe_half + half + 1,
        ]
    else:
        template = make_template(mean, center, half, apply_gaussian, match_edges)
    return template, max(4.0, radius), probe, radius


def match_center_position(
    pattern, template, start, search_radius, apply_gaussian=False, match_edges=False
):
    """Match a center using local normalized cross-correlation."""
    return match_position(
        pattern, template, start, search_radius, apply_gaussian, match_edges
    )


def match_origins(
    data,
    template,
    search_radius,
    rough_x,
    rough_y,
    apply_gaussian=False,
    match_edges=False,
    batch_rows=4,
    progress_callback=None,
):
    """Refine every pattern center by template matching around the rough centers."""
    ny, nx = data.shape[:2]
    origins = np.full((2, ny, nx), np.nan)
    for y0 in range(0, ny, batch_rows):
        y1 = min(y0 + batch_rows, ny)
        batch = data[y0:y1]
        if hasattr(batch, "compute"):
            batch = batch.compute()
        for y, row in enumerate(np.asarray(batch), y0):
            for x, pattern in enumerate(row):
                if np.isfinite(rough_x[y, x]) and np.isfinite(rough_y[y, x]):
                    origins[:, y, x], _ = match_center_position(
                        pattern,
                        template,
                        (rough_x[y, x], rough_y[y, x]),
                        search_radius,
                        apply_gaussian,
                        match_edges,
                    )
        if progress_callback is not None:
            progress_callback(y1 * nx, ny * nx)
    return origins[0], origins[1]


def refine_spot_com(crop, inner, component, com_threshold=1.5, apply_gaussian=False):
    """Thresholded binary CoM of one spot (not used; kept for comparison).

    Returns (x, y) in crop pixels, or NaN if no pixel passes the threshold.
    """
    if apply_gaussian:
        finite = np.isfinite(crop)
        weights = gaussian_filter(finite.astype(float), sigma=1)
        smoothed = gaussian_filter(np.where(finite, crop, 0), sigma=1)
        refinement = np.zeros_like(smoothed)
        np.divide(smoothed, weights, out=refinement, where=weights > 0)
    else:
        refinement = crop
    threshold = refinement[inner].mean() + com_threshold * refinement[inner].std()
    selected = component & (refinement > threshold)
    if not selected.any():
        return np.full(2, np.nan)
    y, x = np.nonzero(selected)
    return np.array([x.mean(), y.mean()])


def find_diffraction_spots(
    pattern: np.ndarray,
    center: tuple[float, float] | np.ndarray,
    vectors: np.ndarray,
    radius: float,
    template: np.ndarray,
    min_correlation: float = 0.5,
    apply_gaussian: bool = False,
    match_edges: bool = False,
    use_dipped: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Find predicted spots by normalized template matching.

    ``vectors`` contains predicted (x, y) displacements from ``center``.
    ``template`` is the selected intensity, sigmoid-modified, or edge template.
    Return positions and correlation scores; positions are NaN for candidates
    outside the pattern, without a clear peak, or below ``min_correlation``.
    A zero score is rejected because normalized correlation is undefined for
    a constant patch.
    """
    pattern = np.asarray(pattern)
    vectors = np.asarray(vectors, dtype=float)
    center = np.asarray(center, dtype=float)
    if pattern.ndim != 2 or not np.isrealobj(pattern):
        raise ValueError("pattern must be a real 2D array")
    if vectors.ndim != 2 or vectors.shape[1] != 2 or not np.isfinite(vectors).all():
        raise ValueError("vectors must be a finite array of shape (N, 2)")
    if center.shape != (2,) or not np.isfinite(center).all():
        raise ValueError("center must contain two finite coordinates")
    if not np.isfinite(radius) or radius < 1:
        raise ValueError("radius must be at least one pixel")
    if not np.isfinite(min_correlation):
        raise ValueError("minimum correlation must be finite")

    positions = np.full((len(vectors), 2), np.nan)
    scores = np.full(len(vectors), np.nan)
    if use_dipped:
        if match_edges:
            raise ValueError("Sigmoid and edge matching cannot be combined.")
    height, width = pattern.shape
    for i, (cx, cy) in enumerate(vectors + center):
        if not (0 <= cx < width and 0 <= cy < height):
            continue
        position, correlation = match_position(
            pattern,
            template,
            (cx, cy),
            radius,
            apply_gaussian,
            match_edges,
        )
        scores[i] = correlation
        if correlation > 0 and correlation >= min_correlation:
            positions[i] = position
    return positions, scores


def find_diffraction_spots_batch(
    patterns,
    centers_x,
    centers_y,
    vectors,
    radius,
    template,
    min_correlation=0.5,
    apply_gaussian=False,
    match_edges=False,
    use_dipped=False,
):
    """Detect spots in a batch of patterns using the single-pattern algorithm."""
    positions = np.full((len(patterns), len(vectors), 2), np.nan)
    scores = np.full((len(patterns), len(vectors)), np.nan)
    for x, pattern in enumerate(patterns):
        positions[x], scores[x] = find_diffraction_spots(
            pattern,
            (centers_x[x], centers_y[x]),
            vectors,
            radius,
            template,
            min_correlation,
            apply_gaussian,
            match_edges,
            use_dipped,
        )
    return positions, scores


def _shift_slices(size, shift):
    """Return matching destination and source slices for a non-wrapping shift."""
    start = max(0, -shift)
    stop = min(size, size - shift)
    if stop <= start:
        return slice(0, 0), slice(0, 0)
    return slice(start, stop), slice(start + shift, stop + shift)


def _shift_batches(data, offsets_x, offsets_y, batch_rows=4):
    """Yield materialized scan batches grouped by their integer (x, y) shifts."""
    if (
        data.ndim != 4
        or offsets_x.shape != data.shape[:2]
        or offsets_y.shape != data.shape[:2]
    ):
        raise ValueError("offset arrays must match the 4D dataset's scan shape")
    if not (np.isfinite(offsets_x).all() and np.isfinite(offsets_y).all()):
        raise ValueError("diffraction offsets must be finite")
    for y0 in range(0, data.shape[0], batch_rows):
        y1 = min(y0 + batch_rows, data.shape[0])
        batch = data[y0:y1]
        if hasattr(batch, "compute"):
            batch = batch.compute()
        batch = np.asarray(batch).reshape(-1, *data.shape[2:])
        shifts = np.column_stack(
            (np.rint(offsets_x[y0:y1]).ravel(), np.rint(offsets_y[y0:y1]).ravel())
        ).astype(np.int64)
        unique, inverse = np.unique(shifts, axis=0, return_inverse=True)
        yield y0, y1, batch, unique, inverse


def shifted_detector_reduction(data, mask, offsets_x, offsets_y, moments=False):
    """Apply a detector shifted per scan position, without wrapping at the edges.

    Offsets are in pixels and rounded to the nearest integer. When ``moments``
    is true, also return X and Y first moments in the unshifted detector frame.
    NumPy and Dask arrays are processed in bounded scan-row batches.
    """
    if mask.shape != data.shape[2:]:
        raise ValueError("detector mask must match the diffraction pattern shape")
    shape = data.shape[:2]
    dtype = np.result_type(data.dtype, mask.dtype, np.float32)
    mass = np.zeros(shape, dtype=dtype)
    moment_x = np.zeros(shape, dtype=dtype) if moments else None
    moment_y = np.zeros(shape, dtype=dtype) if moments else None
    qy, qx = mask.shape
    for y0, y1, batch, shifts, inverse in _shift_batches(data, offsets_x, offsets_y):
        batch_mass = mass[y0:y1].reshape(-1)
        batch_x = moment_x[y0:y1].reshape(-1) if moments else None
        batch_y = moment_y[y0:y1].reshape(-1) if moments else None
        for i, (dx, dy) in enumerate(shifts):
            target_y, source_y = _shift_slices(qy, dy)
            target_x, source_x = _shift_slices(qx, dx)
            selection = np.flatnonzero(inverse == i)
            weights = mask[target_y, target_x]
            if not weights.size:
                continue
            patterns = batch[selection, source_y, source_x]
            batch_mass[selection] = np.einsum(
                "ijk,jk->i", patterns, weights, dtype=dtype
            )
            if moments:
                x = np.arange(target_x.start, target_x.stop, dtype=dtype)
                y = np.arange(target_y.start, target_y.stop, dtype=dtype)
                batch_x[selection] = np.einsum(
                    "ijk,jk,k->i", patterns, weights, x, dtype=dtype
                )
                batch_y[selection] = np.einsum(
                    "ijk,jk,j->i", patterns, weights, y, dtype=dtype
                )
    if moments:
        return mass, moment_x, moment_y
    return mass


def shifted_point_detector(data, qx, qy, offsets_x, offsets_y):
    """Sample an integer-shifted detector point at each scan position."""
    if (
        data.ndim != 4
        or offsets_x.shape != data.shape[:2]
        or offsets_y.shape != data.shape[:2]
    ):
        raise ValueError("offset arrays must match the 4D dataset's scan shape")
    if not (np.isfinite(offsets_x).all() and np.isfinite(offsets_y).all()):
        raise ValueError("diffraction offsets must be finite")
    scan_y, scan_x = np.indices(data.shape[:2])
    x = qx + np.rint(offsets_x).astype(np.int64)
    y = qy + np.rint(offsets_y).astype(np.int64)
    valid = (x >= 0) & (x < data.shape[3]) & (y >= 0) & (y < data.shape[2])
    x = np.clip(x, 0, data.shape[3] - 1)
    y = np.clip(y, 0, data.shape[2] - 1)
    indices = tuple(a.ravel() for a in (scan_y, scan_x, y, x))
    values = data.vindex[indices] if hasattr(data, "vindex") else data[indices]
    if hasattr(values, "compute"):
        values = values.compute()
    return np.where(valid, np.asarray(values).reshape(data.shape[:2]), 0)


def calculate_strain_maps(
    positions, reference, centers, reference_center, dp_rotation=0.0
):
    """Fit strain and rotation at each scan position from diffraction spots.

    ``positions`` is (Ny, Nx, N, 2) and ``reference`` is (N, 2), in detector
    (x, y) pixels with NaN for missing spots. Only spots found in both are used.
    ``centers`` (Ny, Nx, 2) and ``reference_center`` (2,) are the calibrated
    pattern centers in the same coordinates. ``dp_rotation`` is the angle in
    degrees by which the recorded diffraction pattern is rotated relative to
    the scan image. With y pointing down, positive is counterclockwise on screen.
    The strain is returned in scan coordinates.

    At each scan position, ``spot - center = M @ (ref - reference_center)`` is
    fitted by least squares, without a shift term. Diffraction spots are reciprocal vectors, so the real-space
    deformation is ``F = inv(M).T``. Polar decomposition ``F = R @ U`` gives the
    strain ``U - I`` (reference coordinates) and the rotation ``R``.

    Returns ``(exx, eyy, exy, omega)``, with omega in degrees using the GPA sign
    (positive is counter-clockwise on screen). Positions without two common spots
    in non-collinear directions from the center are NaN.
    """
    positions = np.asarray(positions, dtype=float) - np.asarray(centers)[:, :, None, :]
    reference = np.asarray(reference, dtype=float) - reference_center
    reference_valid = np.isfinite(reference).all(axis=1)
    deformation = np.full(positions.shape[:2] + (2, 2), np.nan)

    for index in np.ndindex(positions.shape[:2]):
        spots = positions[index]
        common = reference_valid & np.isfinite(spots).all(axis=1)
        if common.sum() < 2:
            continue
        # rcond rejects spots that are collinear apart from measurement noise.
        solution, _, rank, _ = np.linalg.lstsq(
            reference[common], spots[common], rcond=0.05
        )
        matrix = solution.T
        if rank == 2 and np.linalg.det(matrix) > 1e-6:
            deformation[index] = np.linalg.inv(matrix).T

    # Closed-form 2x2 polar decomposition.
    theta = np.arctan2(
        deformation[..., 1, 0] - deformation[..., 0, 1],
        deformation[..., 0, 0] + deformation[..., 1, 1],
    )
    rotation = np.stack(
        (np.cos(theta), -np.sin(theta), np.sin(theta), np.cos(theta)), axis=-1
    ).reshape(deformation.shape)
    stretch = np.swapaxes(rotation, -1, -2) @ deformation
    phi = np.deg2rad(dp_rotation)
    coord_rotation = np.array([[np.cos(phi), -np.sin(phi)], [np.sin(phi), np.cos(phi)]])
    stretch = coord_rotation @ stretch @ coord_rotation.T
    return (
        stretch[..., 0, 0] - 1,
        stretch[..., 1, 1] - 1,
        stretch[..., 0, 1],
        -np.degrees(theta),
    )


def subpixel_shifted_diffraction_mean(data, offsets_x, offsets_y):
    """Average patterns after moving each center exactly to ``(Qx//2, Qy//2)``.

    Each pattern is shifted by ``-offset`` with linear interpolation, which keeps
    spot centroids. Missing pixels contribute zero.
    """
    if data.shape[0] == 0 or data.shape[1] == 0:
        raise ValueError("scan selection must not be empty")
    if offsets_x.shape != data.shape[:2] or offsets_y.shape != data.shape[:2]:
        raise ValueError("offset arrays must match the 4D dataset's scan shape")
    if not (np.isfinite(offsets_x).all() and np.isfinite(offsets_y).all()):
        raise ValueError("diffraction offsets must be finite")
    result = np.zeros(data.shape[2:])
    for y in range(data.shape[0]):
        row = data[y]
        if hasattr(row, "compute"):
            row = row.compute()
        for pattern, dx, dy in zip(
            np.asarray(row, dtype=float), offsets_x[y], offsets_y[y]
        ):
            result += shift(pattern, (-dy, -dx), order=1, mode="constant")
    return result / (data.shape[0] * data.shape[1])


def shifted_diffraction_mean(data, offsets_x, offsets_y):
    """Average scan patterns after integer alignment; missing pixels contribute zero."""
    if data.shape[0] == 0 or data.shape[1] == 0:
        raise ValueError("scan selection must not be empty")
    dtype = data.dtype if np.issubdtype(data.dtype, np.inexact) else np.float64
    result = np.zeros(data.shape[2:], dtype=dtype)
    for _, _, batch, shifts, inverse in _shift_batches(data, offsets_x, offsets_y):
        for i, (dx, dy) in enumerate(shifts):
            target_y, source_y = _shift_slices(data.shape[2], dy)
            target_x, source_x = _shift_slices(data.shape[3], dx)
            if target_y.stop == target_y.start or target_x.stop == target_x.start:
                continue
            result[target_y, target_x] += batch[inverse == i, source_y, source_x].sum(
                axis=0
            )
    return result / (data.shape[0] * data.shape[1])


def _get_origins_batch(
    diffraction_patterns: np.ndarray,
    refine_region: tuple | None,
    threshold: float,
    apply_gaussian: bool = False,
) -> np.ndarray:
    """Calculate origins for a batch of 2D diffraction patterns.

    Parameters
    ----------
    diffraction_patterns : np.ndarray
        Patterns with shape ``(n_patterns, Qy, Qx)``.
    refine_region : tuple[int, int, int, int] or None
        Optional half-open crop ``(x0, x1, y0, y1)`` used for thresholding.
        Returned coordinates are translated back to the full pattern.
    threshold : float
        Multiplier for the standard deviation in the binary cutoff:
        ``mean(pattern) + threshold * std(pattern)``.
    apply_gaussian : bool
        Smooth each selected region with a Gaussian of sigma 1 pixel before
        thresholding. Patterns are filtered independently.
    Returns
    -------
    np.ndarray
        Origins with shape ``(n_patterns, 2)`` in ``(x, y)`` order. Patterns
        with no pixels above threshold receive ``NaN`` coordinates.
    """
    if refine_region is not None:
        x0, x1, y0, y1 = refine_region
        diffraction_patterns = diffraction_patterns[:, y0:y1, x0:x1]
    else:
        x0 = y0 = 0

    if apply_gaussian:
        diffraction_patterns = gaussian_filter(
            diffraction_patterns.astype(np.float64), sigma=(0, 1, 1)
        )

    qy, qx = diffraction_patterns.shape[1:]
    binary_thresholds = np.mean(
        diffraction_patterns, axis=(1, 2), keepdims=True
    ) + threshold * np.std(diffraction_patterns, axis=(1, 2), keepdims=True)
    binary_patterns = diffraction_patterns > binary_thresholds

    counts = binary_patterns.sum(axis=(1, 2))
    y_coords = np.arange(y0, y0 + qy)
    x_coords = np.arange(x0, x0 + qx)
    sum_y = binary_patterns.sum(axis=2) @ y_coords
    sum_x = binary_patterns.sum(axis=1) @ x_coords

    origins = np.full((len(diffraction_patterns), 2), np.nan, dtype=float)
    np.divide(sum_x, counts, out=origins[:, 0], where=counts != 0)
    np.divide(sum_y, counts, out=origins[:, 1], where=counts != 0)
    return origins


def get_origin_single_dp(
    dp: np.ndarray,
    refine_region: tuple | None = None,
    threshold: float = 1.5,
    offset_x: float = 0,
    offset_y: float = 0,
    apply_gaussian: bool = False,
) -> tuple[float, float]:
    """Find the origin of one diffraction pattern using a thresholded center of mass.

    Parameters
    ----------
    dp : np.ndarray
        A 2D diffraction pattern with shape ``(Qy, Qx)``.
    refine_region : tuple[int, int, int, int] or None
        Optional half-open crop ``(x0, x1, y0, y1)`` in which to calculate the
        origin. If omitted, the entire pattern is used.
    threshold : float, default=1.5
        Multiplier for the standard deviation in the binary cutoff:
        ``mean(pattern) + threshold * std(pattern)``.
    offset_x, offset_y : float, default=0
        Shift the refinement box in pixels, rounded to the nearest integer.
    apply_gaussian : bool, default=False
        Smooth the selected region with a Gaussian of sigma 1 pixel before
        thresholding.

    Returns
    -------
    tuple[float, float]
        Origin coordinates in ``(x, y)`` order. Returns ``(nan, nan)`` if no
        pixels are above the threshold.
    """
    if not (np.isfinite(offset_x) and np.isfinite(offset_y)):
        raise ValueError("center offsets must be finite")
    if refine_region is not None:
        x0, x1, y0, y1 = refine_region
        dx, dy = int(np.rint(offset_x)), int(np.rint(offset_y))
        refine_region = (
            max(0, x0 + dx),
            min(dp.shape[1], x1 + dx),
            max(0, y0 + dy),
            min(dp.shape[0], y1 + dy),
        )
        if refine_region[0] >= refine_region[1] or refine_region[2] >= refine_region[3]:
            return (float("nan"), float("nan"))
    origin = _get_origins_batch(
        dp[np.newaxis, ...], refine_region, threshold, apply_gaussian
    )[0]
    return tuple(origin)


def get_origins(
    dataset: np.ndarray,
    refine_region: tuple | None = None,
    threshold: float = 1.5,
    batch_rows: int = 4,
    progress_callback: Callable[[int, int], None] | None = None,
    offset_x: np.ndarray | None = None,
    offset_y: np.ndarray | None = None,
    apply_gaussian: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Find the origin of every diffraction pattern in a 4D dataset.

    Parameters
    ----------
    dataset : np.ndarray or dask.array.Array
        Data with shape ``(Ny, Nx, Qy, Qx)``. Dask row batches are computed
        before processing.
    refine_region : tuple[int, int, int, int] or None
        Optional half-open diffraction-space crop ``(x0, x1, y0, y1)`` used
        for origin calculation. Coordinates are returned relative to the full
        diffraction pattern.
    threshold : float, default=1.5
        Multiplier for the standard deviation in the binary cutoff:
        ``mean(pattern) + threshold * std(pattern)``.
    batch_rows : int, default=4
        Number of scan rows to load and process at a time. Larger values may
        improve throughput but use more memory; must be positive.
    progress_callback : callable or None
        Called after each batch with the number of patterns completed and the
        total number of patterns.
    offset_x, offset_y : np.ndarray or None
        Per-scan shifts of the selected box, with shape ``(Ny, Nx)``.
        Both must be supplied together. Shifts are rounded to the nearest integer.
    apply_gaussian : bool, default=False
        Smooth each selected region with a Gaussian of sigma 1 pixel before
        thresholding.

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        X and Y origin arrays, each with shape ``(Ny, Nx)``. Coordinates are
        ``NaN`` when no pixels in a pattern exceed the threshold.

    Raises
    ------
    ValueError
        If ``dataset`` is not 4D or ``batch_rows`` is less than one.
    """
    if dataset.ndim != 4:
        raise ValueError("dataset must have shape (Ny, Nx, Qy, Qx)")
    if batch_rows < 1:
        raise ValueError("batch_rows must be a positive integer")

    ny, nx, _, _ = dataset.shape
    if (offset_x is None) != (offset_y is None):
        raise ValueError("both X and Y offsets are required")
    if offset_x is not None and offset_y is not None:
        if offset_x.shape != (ny, nx) or offset_y.shape != (ny, nx):
            raise ValueError("offset arrays must match the scan shape")
        if not (np.isfinite(offset_x).all() and np.isfinite(offset_y).all()):
            raise ValueError("center offsets must be finite")
    total = ny * nx
    origins_x = np.full((ny, nx), np.nan, dtype=float)
    origins_y = np.full((ny, nx), np.nan, dtype=float)
    for y0 in range(0, ny, batch_rows):
        y1 = min(y0 + batch_rows, ny)
        batch = dataset[y0:y1]
        if hasattr(batch, "compute"):
            batch = batch.compute()
        batch = np.asarray(batch).reshape(-1, dataset.shape[2], dataset.shape[3])
        if refine_region is None or offset_x is None:
            origins = _get_origins_batch(
                batch, refine_region, threshold, apply_gaussian
            )
        else:
            x_shifts = offset_x[y0:y1].ravel()
            y_shifts = offset_y[y0:y1].ravel()
            shifts = np.column_stack((np.rint(x_shifts), np.rint(y_shifts))).astype(
                np.int64
            )
            unique, inverse = np.unique(shifts, axis=0, return_inverse=True)
            origins = np.full((len(batch), 2), np.nan, dtype=float)
            x0, x1, top, bottom = refine_region
            for i, (dx, dy) in enumerate(unique):
                region = (
                    max(0, x0 + dx),
                    min(dataset.shape[3], x1 + dx),
                    max(0, top + dy),
                    min(dataset.shape[2], bottom + dy),
                )
                if region[0] < region[1] and region[2] < region[3]:
                    indices = np.flatnonzero(inverse == i)
                    origins[indices] = _get_origins_batch(
                        batch[indices], region, threshold, apply_gaussian
                    )
        origins = origins.reshape(y1 - y0, nx, 2)
        origins_x[y0:y1] = origins[:, :, 0]
        origins_y[y0:y1] = origins[:, :, 1]
        if progress_callback is not None:
            progress_callback(y1 * nx, total)
    return origins_x, origins_y


def fit_origins_plane(
    dp_origins: tuple[np.ndarray, np.ndarray],
) -> tuple[np.ndarray, np.ndarray]:
    """Fit scan-coordinate planes to the diffraction-pattern origins.

    Parameters
    ----------
    dp_origins : tuple[np.ndarray, np.ndarray]
        X and Y origin arrays, each with shape ``(Ny, Nx)``, as returned by
        ``get_origins``.

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        Fitted X and Y origin arrays, each with shape ``(Ny, Nx)``.
    """
    origins_x, origins_y = dp_origins
    if origins_x.ndim != 2 or origins_y.shape != origins_x.shape:
        raise ValueError("origin arrays must have matching (Ny, Nx) shapes")

    ny, nx = origins_x.shape
    y, x = np.indices((ny, nx))
    design = np.column_stack((x.ravel(), y.ravel(), np.ones(ny * nx)))
    coefficients_x = np.linalg.lstsq(design, origins_x.ravel(), rcond=None)[0]
    coefficients_y = np.linalg.lstsq(design, origins_y.ravel(), rcond=None)[0]
    fitted_x = (design @ coefficients_x).reshape(ny, nx)
    fitted_y = (design @ coefficients_y).reshape(ny, nx)
    return fitted_x, fitted_y
