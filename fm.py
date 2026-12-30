"""FM modulation and demodulation. Owner: Joud."""

import numpy as np
from scipy.signal import hilbert
import matplotlib.pyplot as plt
from signal_preparation import lowpass_filter


def fm_modulate(message, fs, fc, deviation):
    """Generate an FM signal."""

    message = np.asarray(message, dtype=float)

    t = np.arange(len(message)) / fs

    integral = np.cumsum(message) / fs

    phase = (
        2 * np.pi * fc * t
        + 2 * np.pi * deviation * integral
    )

    modulated = np.cos(phase)

    return modulated


def fm_demodulate(received, fs, fc, deviation=1.0):
    """Recover the message using instantaneous frequency."""

    analytic_signal = hilbert(received)

    phase = np.unwrap(np.angle(analytic_signal))

    instantaneous_frequency = (
        np.diff(phase) * fs / (2 * np.pi)
    )

    recovered = (
        instantaneous_frequency - fc
    ) / deviation

    recovered = np.concatenate(
        ([recovered[0]], recovered)
    )

    return lowpass_filter(recovered, 3000, fs)


def calculate_modulation_index(deviation, fm):
    """Calculate the FM modulation index."""

    return deviation / fm


def calculate_carson_bandwidth(deviation, bm):
    """Calculate bandwidth using Carson's rule."""

    return 2 * (deviation + bm)


def plot_fm(signal, fs):
    """Plot the FM waveform and frequency spectrum."""

    t = np.arange(len(signal)) / fs

    frequencies = np.fft.rfftfreq(len(signal), 1 / fs)

    spectrum = np.abs(np.fft.rfft(signal)) / len(signal)

    fig, axes = plt.subplots(2, 1, figsize=(12, 7))

    axes[0].plot(t * 1000, signal)
    axes[0].set_title("FM Waveform")
    axes[0].set_xlabel("Time (ms)")
    axes[0].set_ylabel("Amplitude")
    axes[0].set_xlim(0, 2)
    axes[0].grid(True)

    axes[1].plot(frequencies / 1000, spectrum)
    axes[1].set_title("FM Frequency Spectrum")
    axes[1].set_xlabel("Frequency (kHz)")
    axes[1].set_ylabel("Magnitude")
    axes[1].grid(True)

    plt.tight_layout()
    plt.show()