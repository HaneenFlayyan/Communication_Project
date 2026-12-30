"""Shared measurements used for every modulation method. Owner: all."""

import numpy as np


def normalize_power(modulated, target_power=1.0):
    """Scale a transmitted signal to a fixed mean-square power."""
    raise NotImplementedError


def align_signals(reference, recovered):
    """Time-align the recovered speech with the reference."""
    raise NotImplementedError


def calculate_gain(reference, recovered):
    """Gain from the NOISE-FREE test only; reuse it for the noisy tests."""
    raise NotImplementedError


def calculate_output_snr(reference, recovered):
    """Output SNR in dB, after alignment, DC removal and gain calibration."""
    raise NotImplementedError


def calculate_nmse(reference, recovered):
    """Normalized mean-square error."""
    raise NotImplementedError


def occupied_bandwidth(modulated, fs, fraction=0.99):
    """99% power bandwidth of the clean transmitted signal, before the channel filter."""
    raise NotImplementedError
