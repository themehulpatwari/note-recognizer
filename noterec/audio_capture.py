"""Microphone capture — turn live mic input into overlapping frames.

This is the only module that touches the audio hardware, so it's the only one
that imports sounddevice.
"""

import queue
import sys

import numpy as np
import sounddevice as sd

from . import config


class AudioCapture:
    """Streams the microphone and yields overlapping frames of N samples."""

    def __init__(self, fs=config.FS, frame_size=config.N, hop=config.HOP, device=None):
        self.fs = fs
        self.frame_size = frame_size
        self.hop = hop
        self.device = device
        self._queue = queue.Queue()

    def _callback(self, indata, frames, time_info, status):
        if status:
            print(status, file=sys.stderr)
        # Copy: sounddevice reuses the same input buffer between callbacks.
        self._queue.put(indata[:, 0].copy())

    def frames(self):
        """Yield frames of `frame_size` samples, advanced by `hop` each step.

        The mic delivers audio in `hop`-sized blocks; we keep a rolling buffer
        and emit the most recent `frame_size` samples, then drop only `hop` of
        them. Successive frames therefore overlap by `frame_size - hop`, which
        gives a smooth, frequent stream of pitch estimates.
        """
        buffer = np.zeros(0, dtype=np.float32)
        with sd.InputStream(samplerate=self.fs, channels=1, dtype="float32",
                            blocksize=self.hop, device=self.device,
                            callback=self._callback):
            while True:
                buffer = np.concatenate((buffer, self._queue.get()))
                while buffer.size >= self.frame_size:
                    yield buffer[:self.frame_size].copy()
                    buffer = buffer[self.hop:]   # slide forward -> frames overlap


def list_devices():
    """Print the available audio devices (use an index with --device)."""
    print(sd.query_devices())
