"""RF channel: band-pass filter and AWGN. Owner: Joud."""

import numpy as np


def bandpass_filter(signal, fs, fc, bandwidth):
    """Band-pass centred at fc; bandwidth is the TOTAL width in Hz (48 kHz or 12 kHz)."""
    raise NotImplementedError


def add_awgn(signal, snr_db, seed):
    """Add Gaussian noise scaled from the measured signal power.
    Use the same seed when comparing methods. Return (received, noise).
    """
    raise NotImplementedError


def calculate_input_snr(clean, noise):
    """Input SNR in dB from the clean signal and noise powers."""
    raise NotImplementedError


def plot_channel(before, after, fs):
    """Plot the signal before and after the channel."""
    raise NotImplementedError
