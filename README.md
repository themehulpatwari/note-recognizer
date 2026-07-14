# Note recognizer

A small Python program that listens through your mic and tells you which note
you're playing or singing, like `A4, +3 cents`. One note at a time (monophonic).

I've been taking voice and choir lessons at UMass for the past three semesters,
so music has been on my mind a lot lately. I wanted to build something with it
and actually understand the math behind how a note works, how a computer can
take sound from a mic and figure out the name of the note.

## The basic idea

A sound is just air pressure going up and down, and a mic measures that a bunch
of times a second (here, 22050 times). A musical note is a pattern in that wiggle
that **repeats**. How fast it repeats is the pitch. So the whole job is: figure
out how long one repetition takes, then turn that into a note name.

A couple of things I learned along the way:

- **Notes are logarithmic.** Doubling the frequency goes up exactly one octave
  (220, 440, 880 Hz are all `A`). So the frequency → note conversion is really
  just `n = 12 · log₂(f / 440)`: how many semitones away from concert A. Round it
  for the note, the leftover is how many cents sharp or flat.
- **The loudest frequency is not the note.** A real instrument or voice produces
  the fundamental *plus* harmonics (multiples of it), and often a harmonic is
  louder than the fundamental. So "find the tallest peak in the spectrum" gives
  you the wrong octave a lot. You have to detect the *repetition*, not the
  loudest frequency.

That second point is why I used **YIN** instead of something naive. YIN is good
at not getting fooled into the wrong octave.

## How it works

The code is split into small modules, one per stage:

```
mic  →  window  →  YIN  →  stabilize  →  name it  →  print
```

- **`audio_capture.py`** — mic to overlapping frames of 2048 samples.
- **`windowing.py`** — a Hann window taper on each frame (cleans up the edges).
- **`yin.py`** — the pitch detector. Four steps: difference function, cumulative
  mean normalization, pick the first dip below a threshold, then parabolic
  interpolation for a precise answer. The difference function is computed with an
  FFT (Wiener–Khinchin) so it's fast, not an `O(N²)` loop.
- **`refine.py`** — clamps to a sane frequency range, catches octave slips, and
  median-filters the last few frames so it doesn't flicker.
- **`note_names.py`** — the `log₂` from above, turned into a note + cents.
- **`main.py`** — the live loop.

All the settings (sample rate, frame size, threshold, etc.) are in one place:
`noterec/config.py`.

## Test it without a mic

I wanted to be sure the detector was right before dealing with mic noise, so
there's a script that makes fake notes at known frequencies and runs them
through:

```bash
python scripts/synthetic_demo.py
```

```
 truth    f0 true   detected            named as
--------------------------------------------------
    A2     110.00     110.00        A2, +0 cents
    A4     440.00     440.08        A4, +0 cents
    E5     659.25     659.39        E5, +0 cents
```

Same checks also run with `pytest`.

## Install and run

Needs Python 3.9+ and a mic. On Linux you may also need
`sudo apt install libportaudio2`.

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python scripts/synthetic_demo.py   # check the math (no mic)
pytest                             # run the tests
python -m noterec                  # listen for real
```

Sing or play a steady note:

```
  A4, +2 cents   ( 440.51 Hz)
```

Wrong input device? List them and pick one:

```bash
python -m noterec --list-devices
python -m noterec --device 2
```

`Ctrl+C` to stop.

## Resources

- **[3Blue1Brown — But what is the Fourier Transform?](https://www.youtube.com/watch?v=spUNpyF58BY)**
  — the best explanation of going from time to frequency.
- **[3Blue1Brown — But what is a Fourier series?](https://www.youtube.com/watch?v=r6sGWTCMz2k)**
  — from heat flow to drawing with circles; great intuition for how waves add up.
- **[The YIN paper](http://audition.ens.fr/adc/pdf/2002_JASA_YIN.pdf)**
  (de Cheveigné & Kawahara, 2002) — where the algorithm comes from.
- **[Wiener–Khinchin theorem](https://en.wikipedia.org/wiki/Wiener%E2%80%93Khinchin_theorem)**
  — why the FFT lets you do autocorrelation fast.
