"""Stabilize the raw per-frame pitch estimates into a steady reading.

YIN gives an independent guess every frame. On real audio those guesses jitter,
occasionally jump an octave, or momentarily land on noise. This module smooths
the stream into something worth printing.
"""

import math
from collections import deque

import numpy as np

from . import config


class PitchStabilizer:
    """Range-clamps, octave-corrects, and median-filters the pitch stream."""

    def __init__(self, fmin=config.FMIN, fmax=config.FMAX,
                 median_len=config.MEDIAN_FILTER_LEN):
        self.fmin = fmin
        self.fmax = fmax
        self.history = deque(maxlen=median_len)

    def update(self, f0):
        """Feed one raw f0 (or None); get back the stabilized f0 (or None)."""
        # Range clamp: reject silence and anything outside the musical band.
        if f0 is None or not (self.fmin <= f0 <= self.fmax):
            self.history.clear()
            return None

        # Octave sanity check: YIN's classic slip is reporting a value one
        # octave off for a frame or two. If the earlier frames agree on an
        # octave and this reading sits closer to twice or half that estimate,
        # pull it back into line. (This favours octave stability; a deliberate
        # sustained octave jump is picked up once the history flushes, which it
        # does on the brief silence between notes.)
        if self.history:
            running = float(np.median(self.history))
            f0 = self._snap_octave(f0, running)

        # Median filter: a lone outlier frame can't move the middle of the
        # window, so isolated spikes vanish while a real note survives.
        self.history.append(f0)
        return float(np.median(self.history))

    @staticmethod
    def _snap_octave(f0, running):
        """Return whichever of f0, f0/2, 2*f0 is closest (in log-frequency) to
        the running estimate."""
        best, best_dist = f0, abs(math.log2(f0 / running))
        for factor in (0.5, 2.0):
            dist = abs(math.log2((f0 * factor) / running))
            if dist < best_dist:
                best, best_dist = f0 * factor, dist
        return best
