"""Conventional AM (mu = 0.5 and 0.9). Owner: Haneen."""

import numpy as np


def am_modulate(message, fs, fc, mu):
    """Return [1 + mu*message] * cos(2*pi*fc*t)."""
    raise NotImplementedError


def am_demodulate(received, fs, fc):
    """Recover the message by envelope detection."""
    raise NotImplementedError


def calculate_am_efficiency(message, mu):
    """Sideband power efficiency for the actual speech:
    mu^2*P / (1 + mu^2*P), where P is the mean-square power of the zero-mean message.
    """
    raise NotImplementedError


def plot_am_signal(signal, fs):
    """Plot the AM waveform."""
    raise NotImplementedError


def plot_am_spectrum(signal, fs):
    """Plot the AM spectrum."""
    raise NotImplementedError
