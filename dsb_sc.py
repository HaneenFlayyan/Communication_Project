"""DSB-SC modulation and coherent detection. Owner: Salma."""

import numpy as np
from scipy.signal import butter, sosfiltfilt

MESSAGE_BW = 3_000

RECEIVER_ORDER = 6


def dsb_sc_modulate(message, fs, fc):
    """Return message * cos(2*pi*fc*t)."""
    time = np.arange(len(message)) / fs
    carrier = np.cos(2 * np.pi * fc * time)
    return message * carrier


def coherent_demodulate(received, fs, fc, order=RECEIVER_ORDER):
    """Mix with a synchronized carrier and apply an offline low-pass filter."""
    time = np.arange(len(received)) / fs
    mixed = 2 * received * np.cos(2 * np.pi * fc * time)
    lowpass = butter(order, MESSAGE_BW, fs=fs, output="sos")
    return sosfiltfilt(lowpass, mixed)


def dsb_sc_demodulate(received, fs, fc):
    """Recover the baseband from DSB-SC with perfect carrier synchronization."""
    return coherent_demodulate(received, fs, fc)


def plot_rf(signal, fs, title):
    """Return an RF waveform and its one-sided spectrum in dB relative to peak."""
    import matplotlib.pyplot as plt

    carrier_hz = 48_000

    fig, (waveform, spectrum) = plt.subplots(2, 1, figsize=(9, 6), layout="constrained")
    fig.suptitle(title)
    count = min(len(signal), round(0.005 * fs))
    waveform.plot(np.arange(count) * 1000 / fs, signal[:count])
    waveform.set(xlabel="Time (ms)", ylabel="Amplitude")
    frequency = np.fft.rfftfreq(len(signal), 1 / fs)
    magnitude = np.abs(np.fft.rfft(signal))
    magnitude /= max(magnitude.max(), np.finfo(float).tiny)
    spectrum.plot(frequency / 1000, 20 * np.log10(np.maximum(magnitude, 1e-6)))
    spectrum.set(xlabel="Frequency (kHz)", ylabel="Relative magnitude (dB)",
                 xlim=((carrier_hz - 2 * MESSAGE_BW) / 1000, (carrier_hz + 2 * MESSAGE_BW) / 1000))
    for axis in (waveform, spectrum):
        axis.grid(alpha=0.3)
    return fig


def plot_dsb_sc(signal, fs):
    """Plot the DSB-SC waveform and spectrum."""
    return plot_rf(signal, fs, "DSB-SC transmitted RF")
