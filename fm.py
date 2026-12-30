"""FM (deviation = 1.5, 6 and 15 kHz). Owner: Joud."""

import numpy as np


def fm_modulate(message, fs, fc, deviation):
    """FM with peak deviation in Hz; integrate the message to get the phase."""
    raise NotImplementedError


def fm_demodulate(received, fs, fc):
    """Recover the message from the instantaneous frequency (unwrap the phase)."""
    raise NotImplementedError


def calculate_modulation_index(deviation, fm):
    """Return deviation / fm (fm = 3 kHz in this project)."""
    raise NotImplementedError


def calculate_carson_bandwidth(deviation, bm):
    """Return 2 * (deviation + bm)."""
    raise NotImplementedError


def plot_fm(signal, fs):
    """Plot the waveform and spectrum."""
    raise NotImplementedError
