"""Upper-sideband SSB and coherent detection. Owner: Salma."""

import numpy as np


def ssb_modulate(message, fs, fc):
    """Return m*cos(2*pi*fc*t) - m_hat*sin(2*pi*fc*t), m_hat = Hilbert transform of m."""
    raise NotImplementedError


def ssb_demodulate(received, fs, fc):
    """Coherent detection followed by a low-pass filter."""
    raise NotImplementedError


def plot_ssb(signal, fs):
    """Plot the waveform and spectrum."""
    raise NotImplementedError
