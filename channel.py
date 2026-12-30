"""RF channel: band-pass filter and AWGN. Owner: Joud."""

import numpy as np
from scipy.signal import butter, sosfiltfilt
import matplotlib.pyplot as plt


def bandpass_filter(signal, fs, fc, bandwidth):
    """Apply a band-pass filter centered at fc."""

    low = fc - bandwidth / 2
    high = fc + bandwidth / 2

    sos = butter(
        6, [low, high],
        btype="bandpass",
        fs=fs,
        output="sos"
    )

    return sosfiltfilt(sos, signal)


def add_awgn(signal, snr_db, seed):
    """Add additive white Gaussian noise."""

    signal_power = np.mean(signal ** 2)

    snr_linear = 10 ** (snr_db / 10)

    noise_power = signal_power / snr_linear

    rng = np.random.default_rng(seed)

    noise = rng.normal(
        0, np.sqrt(noise_power),
        size=signal.shape
    )

    received = signal + noise

    return received, noise


def calculate_input_snr(clean, noise):
    """Calculate the measured input SNR in dB."""

    signal_power = np.mean(clean ** 2)
    noise_power = np.mean(noise ** 2)

    return 10 * np.log10(signal_power / noise_power)


def plot_channel(before, after, fs):
    """Plot the signal before and after the channel."""

    t = np.arange(len(before)) / fs

    plt.figure(figsize=(12, 6))

    plt.subplot(2, 1, 1)
    plt.plot(t * 1000, before)
    plt.title("Signal Before Channel")
    plt.ylabel("Amplitude")
    plt.xlim(0, 2)
    plt.grid(True)

    plt.subplot(2, 1, 2)
    plt.plot(t * 1000, after)
    plt.title("Signal After Channel")
    plt.xlabel("Time (ms)")
    plt.ylabel("Amplitude")
    plt.xlim(0, 2)
    plt.grid(True)

    plt.tight_layout()
    plt.show()