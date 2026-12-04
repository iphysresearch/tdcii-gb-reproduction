"""Optional native 1D float64 median with the default SciPy window semantics."""

from ctypes import CDLL, c_int, c_size_t
from functools import lru_cache
from operator import index
from os import environ
from pathlib import Path
from sys import prefix

import numpy as np
from scipy.ndimage import median_filter


@lru_cache(maxsize=1)
def _load_native(library_path):
    try:
        native = CDLL(library_path).tdcii_running_median
    except (OSError, AttributeError):
        return None
    vector = np.ctypeslib.ndpointer(dtype=np.float64, ndim=1, flags=("C_CONTIGUOUS", "ALIGNED"))
    native.argtypes = [vector, c_size_t, c_size_t, vector]
    native.restype = c_int
    return native


def _native():
    library_path = environ.get(
        "TDCII_RUNNING_MEDIAN_LIBRARY",
        Path(prefix) / "lib" / "librunning_median.so",
    )
    return _load_native(str(Path(library_path).resolve()))


def native_available():
    """Return whether the optional C++ library is loaded."""
    return _native() is not None


def running_median(values, size):
    """Match scipy.ndimage.median_filter with mode='reflect' and origin=0."""
    native = _native()
    if native is None:
        return median_filter(values, size=size)

    array = np.asarray(values)
    try:
        width = index(size)
    except TypeError:
        return median_filter(values, size=size)
    # Keep SciPy's own boundary behavior when the footprint exceeds the data.
    if array.ndim != 1 or array.dtype != np.float64 or not 1 <= width <= array.size:
        return median_filter(values, size=size)
    # SciPy's ordering for NaNs and the sign of zero among tied values are opaque.
    if np.isnan(array).any() or np.any((array == 0) & np.signbit(array)):
        return median_filter(values, size=size)

    data = np.require(array, requirements=("C", "A"))
    result = np.empty_like(data)
    if native(data, data.size, width, result) != 0:
        raise MemoryError("The native running median could not allocate its window.")
    return result
