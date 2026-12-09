"""Label-free features for 8-connected BS proposals and optional separate targets.

Optical/SAR values retain the existing numerical DN scaling (1/10000, 1/100).
No coordinates, dates, or ``data['mask']`` are used. Ring pixels are assigned to
their nearest retained object, exclude every retained object, and stay in-frame.
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage


LANDCOVER_CLASSES = (10, 20, 30, 40, 50, 60, 70, 80, 90, 95, 100)
BAD_SCL_CLASSES = (0, 1, 2, 3, 8, 9, 10, 11)
OPTICAL_BANDS = (("B2", 0), ("B3", 1), ("B4", 2), ("B8A", 6), ("B11", 7), ("B12", 8))
RING_VARIABLES = ("dNBR", "NBR_post", "post_brightness", "VH_delta")
RING_RADII = (3, 15)


def feature_names() -> list[str]:
    names = ["log_area", "bbox_fill", "bbox_aspect", "perimeter_normalized", "touches_edge"]
    names += ["burn_probability_mean", "burn_probability_std", "burn_probability_max"]
    names += [f"severity_probability_{cls}_mean" for cls in (1, 2, 3)]
    for stage in ("pre", "post"):
        for band, _ in OPTICAL_BANDS:
            names += [f"{band}_{stage}_mean", f"{band}_{stage}_std"]
    for name in ("dNBR", "dNDVI", "dNDMI"):
        names += [f"{name}_mean", f"{name}_std"]
    for band, _ in OPTICAL_BANDS:
        names += [f"{band}_relative_change_mean", f"{band}_relative_change_std"]
    names += ["brightness_relative_change_mean", "brightness_relative_change_std"]
    for band in ("VV", "VH"):
        for stage in ("pre", "post", "delta"):
            names += [f"{band}_{stage}_mean", f"{band}_{stage}_std"]
    names += [f"landcover_{cls}_fraction" for cls in LANDCOVER_CLASSES]
    names += ["bad_SCL_pre_fraction", "bad_SCL_post_fraction"]
    for radius in RING_RADII:
        for variable in RING_VARIABLES:
            names += [f"{variable}_ring_{radius}_mean", f"{variable}_object_minus_ring_{radius}"]
    return names


def _ratio(numerator: np.ndarray, denominator: np.ndarray) -> np.ndarray:
    valid = np.isfinite(numerator) & np.isfinite(denominator) & (np.abs(denominator) > 1e-7)
    return np.divide(numerator, denominator, out=np.full_like(numerator, np.nan), where=valid)


def _validate_data(data):
    layers = {}
    shape = None
    for name, minimum_bands in (("pre", 10), ("post", 10), ("sar_pre", 2), ("sar_post", 2), ("aux", 3)):
        layer = np.asarray(data[name])
        if layer.ndim != 3 or layer.shape[0] < minimum_bands:
            raise ValueError(f"Expected {name}[bands,H,W] with at least {minimum_bands} bands")
        if shape is None:
            shape = layer.shape[1:]
        if layer.shape[1:] != shape or min(shape) < 1:
            raise ValueError("All input layers must have the same nonempty spatial shape")
        if layer.dtype.kind not in "biuf":
            raise ValueError(f"Expected numeric input for {name}")
        layers[name] = layer
    return layers, shape


def extract_objects(data, probabilities, threshold=0.85, minimum_pixels=25):
    """Return (labels int32[H,W], IDs int32[M], X float32[M,96], names).

    IDs remain those of the original 8-connected components and can have gaps.
    Small components become background before ring construction. Geometry uses
    log1p(area), max/min bounding-box aspect, and four-edge perimeter/sqrt(area).
    Relative changes are (post-pre)/(abs(post)+abs(pre)); brightness is mean RGB.
    Missing finite observations and absent rings produce NaN feature values.
    """
    layers, shape = _validate_data(data)
    if not np.isfinite(threshold) or not 0 <= threshold <= 1:
        raise ValueError("threshold must be finite and between 0 and 1")
    if not isinstance(minimum_pixels, (int, np.integer)) or minimum_pixels < 0:
        raise ValueError("minimum_pixels must be a nonnegative integer")
    probability = np.asarray(probabilities, dtype=np.float32)
    if probability.shape != (int(np.prod(shape)), 4):
        raise ValueError("Expected probabilities[N,4] matching the image dimensions")
    if not np.isfinite(probability).all() or np.any((probability < 0) | (probability > 1)):
        raise ValueError("Probabilities must be finite values in [0,1]")
    if not np.allclose(probability.sum(axis=1), 1, rtol=0, atol=1e-4):
        raise ValueError("Each probability row must sum to one")
    burn = (1 - probability[:, 0]).reshape(shape)
    labels, count = ndimage.label(burn >= np.float32(threshold), structure=np.ones((3, 3), dtype=np.uint8))
    labels = labels.astype(np.int32, copy=False)
    areas = np.bincount(labels.ravel(), minlength=count + 1)
    retained = (areas >= minimum_pixels) & (np.arange(count + 1) > 0)
    object_ids = np.flatnonzero(retained).astype(np.int32)
    labels[~retained[labels]] = 0
    names = feature_names()
    if object_ids.size == 0:
        return labels, object_ids, np.empty((0, len(names)), dtype=np.float32), names

    flat_labels = labels.ravel()
    inside = flat_labels > 0
    object_areas = areas[object_ids].astype(np.float64)
    columns = []

    def statistics(values, groups=flat_labels, include=inside):
        flat = np.asarray(values, dtype=np.float64).ravel()
        valid = include & np.isfinite(flat)
        selected_groups = groups[valid]
        selected_values = flat[valid]
        n = np.bincount(selected_groups, minlength=count + 1)[object_ids]
        sums = np.bincount(selected_groups, weights=selected_values, minlength=count + 1)[object_ids]
        squares = np.bincount(selected_groups, weights=selected_values * selected_values, minlength=count + 1)[object_ids]
        mean = np.divide(sums, n, out=np.full(object_ids.size, np.nan), where=n > 0)
        second = np.divide(squares, n, out=np.full(object_ids.size, np.nan), where=n > 0)
        std = np.sqrt(np.maximum(second - mean * mean, 0))
        return mean, std

    boxes = ndimage.find_objects(labels, max_label=count)
    fill, aspect, touches = [], [], []
    for object_id, area in zip(object_ids, object_areas):
        row, col = boxes[int(object_id) - 1]
        height, width = row.stop - row.start, col.stop - col.start
        fill.append(area / (height * width))
        aspect.append(max(height, width) / min(height, width))
        touches.append(row.start == 0 or col.start == 0 or row.stop == shape[0] or col.stop == shape[1])
    padded = np.pad(labels, 1, mode="constant")
    edge_counts = np.zeros(shape, dtype=np.uint8)
    for neighbor in (padded[:-2, 1:-1], padded[2:, 1:-1], padded[1:-1, :-2], padded[1:-1, 2:]):
        edge_counts += ((labels > 0) & (labels != neighbor)).astype(np.uint8)
    perimeter = np.bincount(flat_labels, weights=edge_counts.ravel(), minlength=count + 1)[object_ids]
    columns.extend((np.log1p(object_areas), np.asarray(fill), np.asarray(aspect), perimeter / np.sqrt(object_areas), np.asarray(touches)))
    columns.extend(statistics(burn))
    maximum = np.full(count + 1, -np.inf, dtype=np.float64)
    np.maximum.at(maximum, flat_labels[inside], burn.ravel()[inside])
    columns.append(maximum[object_ids])
    for cls in (1, 2, 3):
        columns.append(statistics(probability[:, cls])[0])

    optical = {stage: layers[stage][:9].astype(np.float32) / 10000 for stage in ("pre", "post")}
    for stage in ("pre", "post"):
        for _, band_index in OPTICAL_BANDS:
            columns.extend(statistics(optical[stage][band_index]))
    indices = {}
    for stage in ("pre", "post"):
        layer = optical[stage]
        for index_name, other_band in (("NBR", 8), ("NDVI", 2), ("NDMI", 7)):
            indices[f"{index_name}_{stage}"] = _ratio(layer[6] - layer[other_band], layer[6] + layer[other_band])
    object_means = {}
    for index_name in ("NBR", "NDVI", "NDMI"):
        difference = indices[f"{index_name}_pre"] - indices[f"{index_name}_post"]
        indices[f"d{index_name}"] = difference
        mean, std = statistics(difference)
        columns.extend((mean, std))
        object_means[f"d{index_name}"] = mean
    for _, band_index in OPTICAL_BANDS:
        before, after = optical["pre"][band_index], optical["post"][band_index]
        columns.extend(statistics(_ratio(after - before, np.abs(after) + np.abs(before))))
    brightness = {stage: optical[stage][:3].mean(axis=0) for stage in ("pre", "post")}
    columns.extend(statistics(_ratio(brightness["post"] - brightness["pre"], np.abs(brightness["post"]) + np.abs(brightness["pre"]))))
    sar = {stage: layers[f"sar_{stage}"][:2].astype(np.float32) / 100 for stage in ("pre", "post")}
    sar_delta = sar["post"] - sar["pre"]
    for band_index in (0, 1):
        for values in (sar["pre"][band_index], sar["post"][band_index], sar_delta[band_index]):
            columns.extend(statistics(values))
    for cls in LANDCOVER_CLASSES:
        columns.append(statistics(layers["aux"][2] == cls)[0])
    for stage in ("pre", "post"):
        scl = layers[stage][9]
        columns.append(statistics(np.isin(scl, BAD_SCL_CLASSES) | ~np.isfinite(scl))[0])

    ring_variables = {"dNBR": indices["dNBR"], "NBR_post": indices["NBR_post"], "post_brightness": brightness["post"], "VH_delta": sar_delta[1]}
    for variable in RING_VARIABLES:
        if variable not in object_means:
            object_means[variable] = statistics(ring_variables[variable])[0]
    # EDT returns the nearest foreground-object pixel for each outside pixel.
    distances, nearest = ndimage.distance_transform_edt(labels == 0, return_indices=True)
    nearest_object = labels[tuple(nearest)].ravel()
    outside = flat_labels == 0
    for radius in RING_RADII:
        ring = outside & (distances.ravel() > 0) & (distances.ravel() <= radius) & (nearest_object > 0)
        for variable in RING_VARIABLES:
            ring_mean = statistics(ring_variables[variable], groups=nearest_object, include=ring)[0]
            columns.extend((ring_mean, object_means[variable] - ring_mean))
    x = np.column_stack(columns).astype(np.float32)
    if x.shape != (object_ids.size, len(names)) or len(set(names)) != len(names):
        raise RuntimeError("Object feature schema is inconsistent")
    x[~np.isfinite(x)] = np.nan
    return labels, object_ids, x, names


def targets_from_labels(labels, object_ids, y):
    """Return (true-burn fractions float32[M], pixel areas int64[M]).

    This optional supervised helper is separate from feature extraction. ``y``
    must contain known classes 0..3; nodata is rejected rather than counted as fire.
    """
    labels = np.asarray(labels)
    object_ids = np.asarray(object_ids)
    truth = np.asarray(y)
    if labels.ndim != 2 or labels.dtype.kind not in "iu" or np.any(labels < 0):
        raise ValueError("labels must be a nonnegative integer [H,W] array")
    if truth.shape != labels.shape or not np.isin(truth, [0, 1, 2, 3]).all():
        raise ValueError("y must match labels and contain only known classes 0..3")
    if object_ids.ndim != 1 or object_ids.dtype.kind not in "iu":
        raise ValueError("object_ids must be a one-dimensional integer array")
    if np.any(object_ids <= 0) or np.unique(object_ids).size != object_ids.size:
        raise ValueError("object_ids must be unique and positive")
    if object_ids.size == 0:
        return np.empty(0, dtype=np.float32), np.empty(0, dtype=np.int64)
    maximum = int(labels.max())
    if np.any(object_ids > maximum):
        raise ValueError("object_ids contains an ID absent from labels")
    areas = np.bincount(labels.ravel(), minlength=maximum + 1)[object_ids].astype(np.int64)
    if np.any(areas == 0):
        raise ValueError("object_ids contains an ID absent from labels")
    burned = np.bincount(labels.ravel(), weights=(truth > 0).ravel(), minlength=maximum + 1)[object_ids]
    return (burned / areas).astype(np.float32), areas
