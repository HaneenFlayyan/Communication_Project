"""Speech loading and preparation. Owner: Haneen.

Steps: load -> mono -> resample to 192 kHz -> low-pass 3 kHz -> normalize.

Run this file to prepare the recording, print the measurements and save the plots:
    python signal_preparation.py
Other modules only need:
    from signal_preparation import prepare_message
    message, fs = prepare_message()
"""

from fractions import Fraction
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import soundfile as sf
from scipy import signal as sp

ROOT = Path(__file__).parent
AUDIO_FILE = ROOT / "data" / "speech_original.wav"
FS = 192_000      # simulation sampling frequency (Hz)
CUTOFF = 3_000    # speech low-pass cutoff (Hz)


def load_audio(file_path):
    """Read a WAV file. Return (signal, fs)."""
    signal, fs = sf.read(file_path)
    return signal, fs


def convert_to_mono(signal):
    """Return a 1-D mono signal.

    We keep the stronger channel instead of averaging. The two microphones hear
    the voice at slightly different times, so averaging cancels some frequencies.
    """
    if signal.ndim == 1:
        return signal
    power = np.mean(signal**2, axis=0)
    return signal[:, np.argmax(power)]


def resample_signal(signal, fs_in, fs_out):
    """Resample to fs_out. resample_poly includes the anti-alias filter."""
    ratio = Fraction(int(fs_out), int(fs_in))     # 192000/48000 = 4/1
    return sp.resample_poly(signal, ratio.numerator, ratio.denominator)


def lowpass_filter(signal, cutoff, fs):
    """8th-order Butterworth low-pass, run forward and backward (no delay).

    Two passes double the attenuation, so the gain at the cutoff is -6 dB.
    """
    sos = sp.butter(8, cutoff, btype="low", fs=fs, output="sos")
    return sp.sosfiltfilt(sos, signal)


def normalize_signal(signal):
    """Remove the DC offset and scale to a peak amplitude of 1."""
    signal = signal - np.mean(signal)
    peak = np.max(np.abs(signal))
    if peak == 0:
        raise ValueError("The signal is silent, so it cannot be normalized.")
    return signal / peak


def calculate_power(signal):
    """Return the average (mean-square) power."""
    return np.mean(signal**2)


def measure_bandwidth(signal, fs, fraction=0.99):
    """Frequency (Hz) below which `fraction` of the speech power lies."""
    spectrum = np.abs(np.fft.rfft(signal)) ** 2
    freqs = np.fft.rfftfreq(len(signal), 1 / fs)
    cumulative = np.cumsum(spectrum) / np.sum(spectrum)
    return freqs[np.searchsorted(cumulative, fraction)]


def plot_signal(signal, fs, title="Signal", ax=None):
    """Plot the signal in the time domain."""
    ax = ax or plt.subplots(figsize=(10, 3))[1]
    ax.plot(np.arange(len(signal)) / fs, signal, linewidth=0.5)
    ax.set(title=title, xlabel="Time (s)", ylabel="Amplitude")
    ax.grid(alpha=0.3)
    return ax


def plot_spectrum(signal, fs, title="Spectrum", max_freq=8_000, ax=None):
    """Plot the power spectrum in dB, relative to its own peak."""
    ax = ax or plt.subplots(figsize=(10, 3))[1]
    freqs, psd = sp.welch(signal, fs, nperseg=int(fs * 0.04))
    ax.plot(freqs / 1000, 10 * np.log10(psd / np.max(psd) + 1e-12), linewidth=1)
    ax.set(title=title, xlabel="Frequency (kHz)", ylabel="Power (dB, peak = 0)",
           xlim=(0, max_freq / 1000), ylim=(-100, 5))
    ax.grid(alpha=0.3)
    return ax


def prepare_message(file_path=AUDIO_FILE, fs_out=FS, cutoff=CUTOFF):
    """Run every step. Return (message, fs), ready for any modulator."""
    signal, fs_in = load_audio(file_path)
    mono = convert_to_mono(signal)
    resampled = resample_signal(mono, fs_in, fs_out)
    filtered = lowpass_filter(resampled, cutoff, fs_out)
    return normalize_signal(filtered), fs_out


def main():
    signal, fs_in = load_audio(AUDIO_FILE)
    original = normalize_signal(resample_signal(convert_to_mono(signal), fs_in, FS))
    message, fs = prepare_message()

    print(f"Recording: {len(signal) / fs_in:.2f} s at {fs_in} Hz -> {fs} Hz")
    for name, x in [("Original", original), ("Band-limited", message)]:
        print(f"{name:13s} peak = {np.max(np.abs(x)):.3f}   "
              f"power = {calculate_power(x):.5f}   "
              f"99% bandwidth = {measure_bandwidth(x, fs):.0f} Hz")

    fig, axes = plt.subplots(2, 2, figsize=(12, 6), layout="constrained")
    plot_signal(original, fs, "Original speech", axes[0, 0])
    plot_signal(message, fs, "Band-limited speech (3 kHz)", axes[1, 0])
    plot_spectrum(original, fs, "Original spectrum", ax=axes[0, 1])
    plot_spectrum(message, fs, "Band-limited spectrum", ax=axes[1, 1])
    for ax in axes[:, 1]:
        ax.axvline(CUTOFF / 1000, color="red", linestyle="--", linewidth=1)
    (ROOT / "plots").mkdir(exist_ok=True)
    fig.savefig(ROOT / "plots" / "speech_preparation.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
