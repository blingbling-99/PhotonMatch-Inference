"""Coordinate conversions for the matcher and its pose solver."""
import numpy as np


REFERENCE_WH = np.array([512., 352.])
NATIVE_WH = 1280.
NATIVE_SCALE_SQUARED = np.square(NATIVE_WH / REFERENCE_WH)


def augment(covariance, variance):
    """Add isotropic release-grid variance in native covariance units."""
    values = np.asarray(variance, dtype=np.float64)
    result = covariance.copy()
    result[:, 0, 0] += values * NATIVE_SCALE_SQUARED[0]
    result[:, 1, 1] += values * NATIVE_SCALE_SQUARED[1]
    return result
