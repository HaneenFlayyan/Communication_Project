"""Speech loading and preparation. Owner: Haneen."""

import numpy as np


def load_audio(file_path):
    """Read a WAV file. Return (signal, fs)."""
    raise NotImplementedError


def convert_to_mono(signal):
    """Return a 1-D mono signal."""
    raise NotImplementedError


def resample_signal(signal, fs_in, fs_out):
    """Resample with anti-alias filtering. Return the new signal."""
    raise NotImplementedError


def lowpass_filter(signal, cutoff, fs):
    """Low-pass filter the speech (project cutoff: 3 kHz)."""
    raise NotImplementedError


def normalize_signal(signal):
    """Scale to a peak amplitude of 1."""
    raise NotImplementedError


def calculate_power(signal):
    """Return the average (mean-square) power."""
    raise NotImplementedError


def plot_signal(signal, fs):
    """Plot the signal in the time domain."""
    raise NotImplementedError


def plot_spectrum(signal, fs):
    """Plot the magnitude spectrum."""
    raise NotImplementedError
