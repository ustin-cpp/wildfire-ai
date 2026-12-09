"""Original 95 features plus 24 quality-aware, larger-neighborhood features.

Quality flags affect only the added context features. They never mask labels or
predictions, and all original feature values and ordering are preserved.
"""
import importlib.util
from pathlib import Path

import numpy as np
from scipy.ndimage import uniform_filter


BASE_SOURCE_FILE = (Path(__file__).resolve().parents[4] / "wildfire-07546"
                    / "src" / "wildfire" / "bs_features.py")
_spec = importlib.util.spec_from_file_location("_wildfire_original_bs_features", BASE_SOURCE_FILE)
_base = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_base)
PATHS = _base.PATHS
BANDS = _base.BANDS
load = _base.load
BAD_SCL = np.asarray([0, 1, 3, 8, 9, 10, 11])
WINDOWS = (15, 31)


def _window_mean(array, window):
    return uniform_filter(np.asarray(array, dtype=np.float64), size=window,
                          mode="constant", cval=0.0)


def _ratio(numerator, denominator):
    return np.divide(numerator, denominator,
                     out=np.full_like(numerator, np.nan, dtype=np.float64),
                     where=denominator > 1e-12)


def features(data):
    original, original_names = _base.features(data)
    shape = data["pre"].shape[1:]
    quality = {}
    bad_scl = {}
    for period in ("pre", "post"):
        optical = data[period][:9]
        bad_scl[period] = np.isin(data[period][9], BAD_SCL)
        quality[period] = (np.isfinite(optical).all(axis=0)
                           & (optical > 0).all(axis=0) & ~bad_scl[period])
    deltas = {name: original[:, original_names.index("d" + name + "_proxy")].reshape(shape)
              for name in ("NBR", "NDVI", "NDMI")}
    valid = quality["pre"] & quality["post"]
    for delta in deltas.values():
        valid &= np.isfinite(delta)
    denominators = {window: _window_mean(valid, window) for window in WINDOWS}
    support = {window: _window_mean(np.ones(shape, dtype=np.uint8), window)
               for window in WINDOWS}
    extras = []
    extra_names = []

    def add(name, value):
        extras.append(np.asarray(value, dtype=np.float32).ravel())
        extra_names.append(name)

    for name, delta in deltas.items():
        safe = np.where(valid, delta, 0).astype(np.float64)
        for window in WINDOWS:
            denominator = denominators[window]
            mean = _ratio(_window_mean(safe, window), denominator)
            second = _ratio(_window_mean(safe * safe, window), denominator)
            standard_deviation = np.sqrt(np.maximum(second - mean * mean, 0))
            contrast = np.where(valid, delta - mean, np.nan)
            prefix = f"context_d{name}_quality"
            add(f"{prefix}_mean_{window}", mean)
            add(f"{prefix}_std_{window}", standard_deviation)
            add(f"{prefix}_contrast_{window}", contrast)
    for window in WINDOWS:
        add(f"context_joint_usable_fraction_{window}",
            np.clip(_ratio(denominators[window], support[window]), 0, 1))
    for period in ("pre", "post"):
        for window in WINDOWS:
            add(f"context_{period}_SCL_bad_fraction_{window}",
                np.clip(_ratio(_window_mean(bad_scl[period], window), support[window]), 0, 1))
    if len(original_names) != 95 or len(extra_names) != 24:
        raise ValueError("Unexpected context feature count")
    result = np.empty((original.shape[0], 119), dtype=np.float32)
    result[:, :95] = original
    for column, values in enumerate(extras, start=95):
        result[:, column] = values
    result[~np.isfinite(result)] = np.nan
    return result, original_names + extra_names
