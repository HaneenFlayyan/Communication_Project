"""Upper-sideband SSB and coherent detection. Owner: Salma."""

import numpy as np
from scipy.signal import hilbert

from dsb_sc import coherent_demodulate, plot_rf


def ssb_modulate(message, fs, fc):
    """Generate the upper sideband by quadrature cancellation."""
    phase = 2 * np.pi * fc * np.arange(len(message)) / fs
    quadrature = hilbert(message).imag
    return message * np.cos(phase) - quadrature * np.sin(phase)


def ssb_demodulate(received, fs, fc):
    """Recover the baseband from USB with perfect carrier synchronization."""
    return coherent_demodulate(received, fs, fc)


def plot_ssb(signal, fs):
    """Plot the USB waveform and spectrum."""
    return plot_rf(signal, fs, "SSB-USB transmitted RF")
