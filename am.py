"""Conventional AM (mu = 0.5 and 0.9). Owner: Haneen.

    s(t) = [1 + mu * m(t)] * cos(2*pi*fc*t)

Run this file for the noise-free test, the plots and the recovered audio:
    python am.py
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import soundfile as sf
from scipy import signal as sp

from signal_preparation import (CUTOFF, calculate_power, lowpass_filter,
                                normalize_signal, prepare_message)

ROOT = Path(__file__).parent
FC = 48_000               # carrier frequency (Hz)
AM_INDICES = [0.5, 0.9]


def am_modulate(message, fs, fc, mu):
    """Return [1 + mu*message] * cos(2*pi*fc*t). The message peak must be 1."""
    t = np.arange(len(message)) / fs
    envelope = 1 + mu * message
    return envelope * np.cos(2 * np.pi * fc * t)


def am_demodulate(received, fs, fc):
    """Recover the message by envelope detection.

    1. envelope = |received + j * Hilbert(received)|
    2. low-pass filter at 3 kHz to remove noise outside the speech band
    3. remove the DC offset that comes from the carrier (the "1" in 1 + mu*m)

    The output is mu*m(t), scaled by any gain of the link. fc is not needed: an
    envelope detector works without the carrier. It is kept so that all the
    demodulators have the same inputs.
    """
    envelope = np.abs(sp.hilbert(received))
    recovered = lowpass_filter(envelope, CUTOFF, fs)
    return recovered - np.mean(recovered)


def calculate_am_efficiency(message, mu):
    """Sideband power efficiency for the actual speech:
    mu^2*P / (1 + mu^2*P), where P is the mean-square power of the zero-mean message.
    """
    power = calculate_power(message - np.mean(message))
    return mu**2 * power / (1 + mu**2 * power)


def plot_am_signal(signal, fs, start=0.0, duration=0.01, title="AM signal", ax=None):
    """Plot a short part of the AM waveform with its envelope."""
    ax = ax or plt.subplots(figsize=(10, 3))[1]
    envelope = np.abs(sp.hilbert(signal))
    part = slice(int(start * fs), int((start + duration) * fs))
    time_ms = np.arange(part.start, part.stop) / fs * 1000
    ax.plot(time_ms, signal[part], linewidth=0.5, label="AM signal")
    ax.plot(time_ms, envelope[part], color="red", linewidth=1.5, label="Envelope")
    ax.set(title=title, xlabel="Time (ms)", ylabel="Amplitude")
    ax.grid(alpha=0.3)
    ax.legend(loc="upper right")
    return ax


def plot_am_spectrum(signal, fs, fc=FC, span=6_000, title="AM spectrum", ax=None):
    """Plot the AM power spectrum around the carrier (dB, carrier = 0)."""
    ax = ax or plt.subplots(figsize=(10, 3))[1]
    freqs, power = sp.welch(signal, fs, window="blackmanharris",
                            nperseg=int(fs * 0.04), scaling="spectrum")
    ax.plot(freqs / 1000, 10 * np.log10(power / np.max(power) + 1e-15), linewidth=1)
    for edge in (fc - CUTOFF, fc + CUTOFF):
        ax.axvline(edge / 1000, color="red", linestyle="--", linewidth=1)
    ax.set(title=title, xlabel="Frequency (kHz)", ylabel="Power (dB, carrier = 0)",
           xlim=((fc - span) / 1000, (fc + span) / 1000), ylim=(-100, 5))
    ax.grid(alpha=0.3)
    return ax


def main():
    message, fs = prepare_message()
    for folder in ("plots", "results"):
        (ROOT / folder).mkdir(exist_ok=True)
    loudest = np.argmax(np.abs(message)) / fs     # zoom in on the message peak

    fig, axes = plt.subplots(2, 2, figsize=(12, 6.5), layout="constrained")
    fig2, axes2 = plt.subplots(3, 1, figsize=(12, 7), sharex=True, layout="constrained")
    time = np.arange(len(message)) / fs
    axes2[0].plot(time, message, linewidth=0.5)
    axes2[0].set_title("Message before modulation")

    print("Noise-free AM test")
    for i, mu in enumerate(AM_INDICES):
        modulated = am_modulate(message, fs, FC, mu)
        recovered = am_demodulate(modulated, fs, FC)

        # Undo the known factor mu, then compare with the message.
        restored = recovered / mu
        nmse = calculate_power(restored - message) / calculate_power(message)
        print(f"mu = {mu}: efficiency = {100 * calculate_am_efficiency(message, mu):.2f} %   "
              f"NMSE = {nmse:.2e}   output SNR = {-10 * np.log10(nmse):.1f} dB   "
              f"minimum envelope = {np.min(1 + mu * message):.2f}")

        plot_am_signal(modulated, fs, loudest - 0.005, 0.01, f"AM waveform, mu = {mu}", axes[i, 0])
        plot_am_spectrum(modulated, fs, title=f"AM spectrum, mu = {mu}", ax=axes[i, 1])
        axes2[i + 1].plot(time, restored, linewidth=0.5, color="green")
        axes2[i + 1].set_title(f"Recovered after demodulation, mu = {mu}")

        audio = 0.9 * normalize_signal(sp.resample_poly(recovered, 1, 4))
        sf.write(ROOT / "results" / f"am_recovered_mu{mu}.wav", audio, fs // 4)

    for ax in axes2:
        ax.set(ylabel="Amplitude", ylim=(-1.1, 1.1))
        ax.grid(alpha=0.3)
    axes2[-1].set_xlabel("Time (s)")
    fig.savefig(ROOT / "plots" / "am_waveform_spectrum.png", dpi=150)
    fig2.savefig(ROOT / "plots" / "am_before_after.png", dpi=150)
    plt.close("all")


if __name__ == "__main__":
    main()
