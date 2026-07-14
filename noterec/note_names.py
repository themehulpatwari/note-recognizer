"""Map a fundamental frequency onto an equal-tempered note name and cents."""

import math
from dataclasses import dataclass

from . import config

# One octave of pitch classes, indexed so that index 0 == C, which lines up
# with the MIDI convention (MIDI note number mod 12).
NOTE_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]


@dataclass
class Note:
    name: str
    octave: int
    cents: float
    frequency: float

    def __str__(self):
        cents = round(self.cents)   # int rounding also avoids a "-0 cents" display
        return f"{self.name}{self.octave}, {cents:+d} cents"


def frequency_to_note(f0, a4=config.A4):
    """Convert a frequency in Hz to the nearest note plus its cents offset.

    Equal temperament divides every octave into 12 equal frequency ratios of
    2^(1/12), so distance in semitones is logarithmic:

        n = 12 * log2(f0 / A4)

    Rounding n gives the nearest note; the leftover fraction times 100 is how
    many cents the note is sharp (+) or flat (-). Returns None for silence.
    """
    if f0 is None or f0 <= 0.0:
        return None
    semitones = 12.0 * math.log2(f0 / a4)
    n = round(semitones)
    cents = (semitones - n) * 100.0
    midi = n + 69                        # A4 is MIDI note 69
    name = NOTE_NAMES[midi % 12]
    octave = midi // 12 - 1              # MIDI octave convention: C4 = MIDI 60
    return Note(name=name, octave=octave, cents=cents, frequency=f0)
