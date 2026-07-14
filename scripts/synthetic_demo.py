"""Verify the detector against synthetic notes — no microphone required.

This is the sanity check to run *first*. It generates a handful of notes as
sums of sine harmonics at known frequencies, runs each through YIN and the note
namer, and prints detected-vs-truth. If the numbers here are right, you know
the DSP is correct before live-audio noise ever enters the picture.

    python scripts/synthetic_demo.py
"""

import os
import sys

import numpy as np

# Allow running the file directly from anywhere without installing the package.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from noterec import config                        # noqa: E402
from noterec.note_names import frequency_to_note  # noqa: E402
from noterec.yin import detect_pitch              # noqa: E402


def synth_note(f0, fs, n, harmonics=(1.0, 0.5, 0.3)):
    """A note as a fundamental plus a couple of decaying harmonics.

    Real instruments are rich in harmonics, and the fundamental often isn't
    even the loudest partial. Adding harmonics is a good stress test that YIN
    locks onto the *period* rather than the strongest single frequency.
    """
    t = np.arange(n) / fs
    signal = np.zeros(n)
    for k, amp in enumerate(harmonics, start=1):
        signal += amp * np.sin(2 * np.pi * (f0 * k) * t)
    return signal


TEST_NOTES = [
    ("A2", 110.00),
    ("D3", 146.83),
    ("A4", 440.00),
    ("C5", 523.25),
    ("E5", 659.25),
]


def main():
    fs, n = config.FS, config.N
    print(f"Sampling rate {fs} Hz, frame {n} samples\n")
    print(f"{'truth':>6}  {'f0 true':>9}  {'detected':>9}  {'named as':>18}")
    print("-" * 50)
    for label, f0_true in TEST_NOTES:
        signal = synth_note(f0_true, fs, n)
        f0 = detect_pitch(signal, fs)
        note = frequency_to_note(f0)
        detected = f"{f0:9.2f}" if f0 is not None else "        —"
        print(f"{label:>6}  {f0_true:9.2f}  {detected}  {str(note):>18}")


if __name__ == "__main__":
    main()
