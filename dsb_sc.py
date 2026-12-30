"""DSB-SC modulation and coherent detection. Owner: Salma."""

import numpy as np


def dsb_sc_modulate(message, fs, fc):
    """Return message * cos(2*pi*fc*t)."""
    raise NotImplementedError


def dsb_sc_demodulate(received, fs, fc):
    """Coherent detection followed by a low-pass filter."""
    raise NotImplementedError


def plot_dsb_sc(signal, fs):
    """Plot the waveform and spectrum."""
    raise NotImplementedError
