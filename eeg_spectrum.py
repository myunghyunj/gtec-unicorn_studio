"""Calibrated one-sided spectra for the Unicorn's real-valued EEG samples."""

import numbers

import numpy as np


def _is_int(value):
    return isinstance(value, numbers.Integral) and not isinstance(value, bool)


def _validate_rate(rate, message):
    if isinstance(rate, bool):
        raise ValueError(message)
    try:
        value = float(rate)
    except (TypeError, ValueError) as exc:
        raise ValueError(message) from exc
    if not np.isfinite(value) or value <= 0:
        raise ValueError(message)
    return value


def periodograms(frames, sample_rate):
    """One-sided periodic-Hann PSD in µV²/Hz. Gaps invalidate the whole frame."""
    frames = np.asarray(frames, dtype=float)
    if frames.ndim < 1:
        raise ValueError("Input frames must be at least 1-D")
    sample_rate = _validate_rate(
        sample_rate,
        "At least two samples and a positive finite sampling rate are required",
    )
    n = frames.shape[-1]
    if n < 2:
        raise ValueError("At least two samples and a positive finite sampling rate are required")
    window = np.hanning(n + 1)[:-1]
    valid = np.isfinite(frames).all(axis=-1, keepdims=True)
    clean = np.where(valid, frames, 0.)
    centered = clean - np.mean(clean, axis=-1, keepdims=True)
    fft = np.fft.rfft(centered * window, axis=-1)
    density = np.abs(fft) ** 2 / (sample_rate * np.dot(window, window))
    density[..., 1:(n + 1) // 2] *= 2
    return np.fft.rfftfreq(n, 1. / sample_rate), np.where(valid, density, np.nan)


def short_time_psd(samples, n, rate, *, last_sample=None, overlap=.75):
    """STFT columns centered at actual times in seconds before the newest sample.

    With a device timeline, every window starts on the same hop grid across GUI
    redraws and ring-buffer wrap. Without timestamps, align to the newest scan.
    """
    message = "STFT requires a positive finite rate, an integer window of at least two samples, and 0 ≤ overlap < 1"
    if not _is_int(n) or n < 2:
        raise ValueError(message)
    n = int(n)
    rate = _validate_rate(rate, message)
    if isinstance(overlap, bool):
        raise ValueError(message)
    try:
        overlap = float(overlap)
    except (TypeError, ValueError) as exc:
        raise ValueError(message) from exc
    if not (np.isfinite(overlap) and 0 <= overlap < 1):
        raise ValueError(message)
    if last_sample is not None:
        if not _is_int(last_sample):
            raise ValueError("last_sample must be an integer or None")
        last_sample = int(last_sample)
    samples = np.asarray(samples)
    if samples.ndim != 1:
        raise ValueError("STFT samples must be a 1-D array")
    hop = max(1, round(n * (1 - overlap)))
    size = len(samples)
    skip = (size - n) % hop if last_sample is None else (size - 1 - last_sample) % hop
    if size - skip < n:
        freq = np.fft.rfftfreq(n, 1. / rate)
        return np.empty(0), freq, np.empty((0, len(freq))), hop / rate
    frames = np.lib.stride_tricks.sliding_window_view(samples[skip:], n)[::hop]
    freq, density = periodograms(frames, rate)
    centers = (skip + np.arange(len(frames)) * hop + (n - 1) / 2 - (size - 1)) / rate
    return centers, freq, density, hop / rate
