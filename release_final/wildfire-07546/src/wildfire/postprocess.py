"""Frozen BS decision rule for the 0.7546 version."""
import numpy as np
from scipy.ndimage import label


def burn_mask(probabilities, shape, threshold, minimum_pixels=125):
    # Float32 and >= are intentional: changing them can alter boundary pixels.
    probabilities = np.asarray(probabilities, dtype=np.float32)
    burning = (1 - probabilities[:, 0] >= threshold).reshape(shape)
    components, _ = label(burning, structure=np.ones((3, 3)))
    sizes = np.bincount(components.ravel())
    return burning & (sizes[components] >= minimum_pixels)


def classify(probabilities, shape, config):
    burning = burn_mask(probabilities, shape, config["threshold"], config["minimum_component_pixels"])
    weighted = np.asarray(probabilities[:, 1:], dtype=np.float32) * np.asarray(config["severity_weights"], dtype=np.float32)
    severity = (1 + weighted.argmax(axis=1)).reshape(shape)
    return np.where(burning, severity, 0).astype(np.uint8)
