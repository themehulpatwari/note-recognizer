"""YIN pitch detection (de Cheveigne & Kawahara, 2002).

YIN estimates the fundamental period of a frame in four steps, each a function
below:

    1. difference_function        — how self-dissimilar the frame is at each lag
    2. cumulative_mean_normalized — flatten it so one threshold fits all signals
    3. absolute_threshold         — pick the first dip below the threshold
    4. parabolic_interpolation    — refine that lag to sub-sample precision

`detect_pitch` runs all four and returns f0 in Hz, or None if the frame has no
clear periodicity (silence or unvoiced sound).
"""

import numpy as np

from . import config


def difference_function(frame, tau_max):
    """Step 1 — the squared difference function d(tau), for tau in [0, tau_max).

        d(tau) = sum_j (x[j] - x[j + tau])^2
               = sum_j x[j]^2 + sum_j x[j+tau]^2 - 2 * sum_j x[j] x[j+tau]

    The cross term is exactly the autocorrelation of the frame. Evaluating it
    directly is O(N^2); instead we use the Wiener-Khinchin theorem — the
    autocorrelation is the inverse FFT of the power spectrum — which is
    O(N log N).
    """
    x = np.asarray(frame, dtype=np.float64)
    n = x.size

    # Zero-pad to a power of two >= 2N so the *circular* correlation the FFT
    # computes has room to unwrap into an ordinary *linear* (non-wrapping) one.
    fft_size = 1 << (2 * n - 1).bit_length()
    spectrum = np.fft.rfft(x, fft_size)
    power = spectrum * np.conjugate(spectrum)           # |X(f)|^2, the power spectrum
    autocorr = np.fft.irfft(power)[:tau_max]            # r(tau) = sum_j x[j] x[j+tau]

    # Running energy via a cumulative sum of x^2 so each energy term is O(1).
    energy = np.concatenate(([0.0], np.cumsum(x * x)))  # energy[m] = sum of first m squares
    taus = np.arange(tau_max)
    first = energy[n - taus]             # sum_{j=0}^{N-1-tau} x[j]^2
    second = energy[n] - energy[taus]    # sum_{j=tau}^{N-1}   x[j]^2
    return first + second - 2.0 * autocorr


def cumulative_mean_normalized(d):
    """Step 2 — the cumulative mean normalized difference function.

        d'(0) = 1,   d'(tau) = d(tau) / [ (1/tau) * sum_{k=1..tau} d(k) ]

    Dividing by the running mean removes the overall downward drift of d and
    holds d'(tau) near 1 except where the frame genuinely repeats. That's what
    lets a single fixed threshold work across signals of any loudness.
    """
    cmnd = np.ones_like(d)
    if d.size < 2:
        return cmnd
    taus = np.arange(1, d.size)
    running_sum = np.cumsum(d[1:])                  # running_sum[tau-1] = sum_{k=1..tau} d(k)
    nonzero = running_sum > 0                        # guard against pure silence (all zeros)
    cmnd[1:][nonzero] = d[1:][nonzero] * taus[nonzero] / running_sum[nonzero]
    return cmnd


def absolute_threshold(cmnd, threshold, tau_min, tau_max):
    """Step 3 — the first lag whose dip falls below the threshold, or None.

    We deliberately take the *first* (smallest-tau, highest-frequency) dip that
    drops below the threshold, not the global minimum. A true period tau also
    produces dips at 2*tau, 3*tau, ...; picking the first one is precisely what
    makes YIN resistant to the octave errors that fool naive autocorrelation.
    """
    tau = tau_min
    while tau < tau_max:
        if cmnd[tau] < threshold:
            # Walk to the bottom of this dip instead of stopping the instant we
            # cross the threshold on the way in.
            while tau + 1 < tau_max and cmnd[tau + 1] < cmnd[tau]:
                tau += 1
            return tau
        tau += 1
    return None  # nothing convincing -> silence or unvoiced


def parabolic_interpolation(cmnd, tau):
    """Step 4 — refine the integer lag to sub-sample precision.

    The true minimum almost never lands exactly on a sample. Fitting a parabola
    through the dip and its two neighbours gives the position of the parabola's
    vertex — a fractional lag, and therefore a much finer frequency estimate.
    """
    if tau <= 0 or tau >= cmnd.size - 1:
        return float(tau)
    a, b, c = cmnd[tau - 1], cmnd[tau], cmnd[tau + 1]
    denom = a + c - 2.0 * b
    if denom == 0.0:
        return float(tau)
    return tau + 0.5 * (a - c) / denom


def detect_pitch(frame, fs=config.FS, threshold=config.YIN_THRESHOLD,
                 fmin=config.FMIN, fmax=config.FMAX):
    """Estimate the fundamental frequency of one frame, in Hz, or None.

    Only lags between fs/fmax and fs/fmin are searched, so out-of-range
    rumble and hiss can't be mistaken for a note.
    """
    frame = np.asarray(frame, dtype=np.float64)
    tau_min = max(1, int(fs / fmax))
    tau_max = min(int(fs / fmin) + 1, frame.size // 2)
    if tau_max <= tau_min:
        return None

    d = difference_function(frame, tau_max)
    cmnd = cumulative_mean_normalized(d)
    tau = absolute_threshold(cmnd, threshold, tau_min, tau_max)
    if tau is None:
        return None
    tau = parabolic_interpolation(cmnd, tau)
    return fs / tau
