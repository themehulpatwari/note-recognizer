"""Windowing — taper each frame before analysis."""

import numpy as np


def hann_window(size):
    """Return a Hann window of the given length.

    A raw frame is a hard rectangular slice cut out of a longer signal, and
    that abrupt start/stop smears a single tone's energy across neighbouring
    frequencies (spectral leakage). The Hann window tapers both ends smoothly
    to zero, which greatly suppresses that leakage.
    """
    return np.hanning(size)


def apply_window(frame, window):
    """Multiply a frame by a window, element-wise."""
    return np.asarray(frame, dtype=np.float64) * window
