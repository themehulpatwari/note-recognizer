"""All tunable parameters live here so they're easy to find and change.

Nothing in this file is clever — it's just the set of knobs the rest of the
program reads. Change a value here and the whole pipeline follows.
"""

# --- Audio capture ---------------------------------------------------------
FS = 22050        # sampling rate in Hz
N = 2048          # frame size in samples (~93 ms of audio at 22050 Hz)
HOP = 512         # samples advanced between frames (N - HOP = 75% overlap)

# --- YIN pitch detection ---------------------------------------------------
YIN_THRESHOLD = 0.1   # a dip in the normalized difference below this counts as a period

# --- Musical range / refinement -------------------------------------------
FMIN = 50.0       # lowest frequency we'll trust (~G1); below this is treated as noise
FMAX = 2000.0     # highest frequency we'll trust (~B6)
MEDIAN_FILTER_LEN = 5   # number of recent frames kept for the median smoother

# --- Note naming -----------------------------------------------------------
A4 = 440.0        # reference pitch in Hz (concert A)
