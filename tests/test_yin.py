"""Tests that need no microphone: synthetic tones with known ground truth."""

import numpy as np
import pytest

from noterec import config
from noterec.note_names import frequency_to_note
from noterec.refine import PitchStabilizer
from noterec.windowing import apply_window, hann_window
from noterec.yin import detect_pitch


def synth_note(f0, fs, n, harmonics=(1.0, 0.5, 0.3)):
    t = np.arange(n) / fs
    signal = np.zeros(n)
    for k, amp in enumerate(harmonics, start=1):
        signal += amp * np.sin(2 * np.pi * (f0 * k) * t)
    return signal


@pytest.mark.parametrize("name, octave, f0", [
    ("A", 2, 110.00),
    ("D", 3, 146.83),
    ("A", 4, 440.00),
    ("C", 5, 523.25),
    ("E", 5, 659.25),
])
def test_detects_known_note(name, octave, f0):
    signal = synth_note(f0, config.FS, config.N)
    detected = detect_pitch(signal, config.FS)
    assert detected is not None
    assert abs(detected - f0) / f0 < 0.01          # within 1% of ground truth
    note = frequency_to_note(detected)
    assert (note.name, note.octave) == (name, octave)
    assert abs(note.cents) < 20


def test_fundamental_quieter_than_harmonic():
    # Second harmonic louder than the fundamental — a naive "pick the loudest
    # bin" detector would report an octave too high; YIN should not.
    signal = synth_note(220.0, config.FS, config.N, harmonics=(0.4, 1.0, 0.3))
    note = frequency_to_note(detect_pitch(signal, config.FS))
    assert (note.name, note.octave) == ("A", 3)


def test_windowed_pipeline_still_identifies_note():
    signal = synth_note(440.0, config.FS, config.N)
    windowed = apply_window(signal, hann_window(config.N))
    note = frequency_to_note(detect_pitch(windowed, config.FS))
    assert (note.name, note.octave) == ("A", 4)


def test_silence_returns_none():
    assert detect_pitch(np.zeros(config.N), config.FS) is None


def test_low_amplitude_noise_is_unvoiced():
    rng = np.random.default_rng(0)
    noise = 0.01 * rng.standard_normal(config.N)
    # White noise has no periodicity, so no dip should fall below threshold.
    assert detect_pitch(noise, config.FS) is None


def test_frequency_to_note_reference_a4():
    note = frequency_to_note(440.0)
    assert (note.name, note.octave) == ("A", 4)
    assert abs(note.cents) < 1e-6


def test_frequency_to_note_cents_offset():
    f = 440.0 * 2 ** (30 / 1200)     # A4 sharpened by exactly +30 cents
    note = frequency_to_note(f)
    assert (note.name, note.octave) == ("A", 4)
    assert abs(note.cents - 30.0) < 1e-6


def test_stabilizer_rejects_isolated_octave_spike():
    stab = PitchStabilizer(median_len=5)
    outputs = []
    for f0 in [440.0, 440.0, 880.0, 440.0, 440.0]:   # one stray octave jump
        outputs.append(stab.update(f0))
    assert abs(outputs[-1] - 440.0) < 1e-6           # spike filtered out


def test_stabilizer_clears_on_silence():
    stab = PitchStabilizer()
    stab.update(440.0)
    assert stab.update(None) is None
    assert len(stab.history) == 0
