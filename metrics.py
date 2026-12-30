"""Shared measurements used for every modulation method. Owner: all.

How to use it for one method:
    1. modulated = normalize_power(modulated)            before the channel
    2. gain = calculate_gain(message, clean_recovered)   noise-free test, once
    3. ref, rec = prepare_for_comparison(message, noisy_recovered, gain)
    4. calculate_output_snr(ref, rec), calculate_nmse(ref, rec)

Run this file to check the measurements on cases with known answers:
    python metrics.py
"""

import numpy as np
from scipy import signal as sp

from signal_preparation import calculate_power

EDGE = 9_600      # samples left out at each end (50 ms at 192 kHz)


def normalize_power(modulated, target_power=1.0):
    """Scale a transmitted signal to a fixed mean-square power."""
    return modulated * np.sqrt(target_power / calculate_power(modulated))


def align_signals(reference, recovered, max_lag=2_000):
    """Time-align the recovered speech with the reference.

    The delay is the shift with the largest cross-correlation, searched within
    +/- max_lag samples (2000 samples = 10.4 ms at 192 kHz).
    Return both signals, cut to the part they share.
    """
    correlation = np.abs(sp.correlate(recovered, reference, mode="full"))
    lags = sp.correlation_lags(len(recovered), len(reference), mode="full")
    allowed = np.abs(lags) <= max_lag
    delay = lags[allowed][np.argmax(correlation[allowed])]

    if delay > 0:                       # recovered is late
        recovered = recovered[delay:]
    elif delay < 0:                     # recovered is early
        reference = reference[-delay:]
    length = min(len(reference), len(recovered))
    return reference[:length], recovered[:length]


def trim_edges(signal):
    """Leave out the first and last 50 ms, where the filters have start-up errors.

    The recording is silent there, so no speech is lost from the measurement.
    """
    return signal[EDGE:-EDGE]


def calculate_gain(reference, recovered):
    """Gain that best scales the recovered speech to the reference (least squares).

    Use the NOISE-FREE test only, then reuse the same gain in the noisy tests.
    """
    reference, recovered = align_signals(reference, recovered)
    reference, recovered = trim_edges(reference), trim_edges(recovered)
    reference = reference - np.mean(reference)
    recovered = recovered - np.mean(recovered)
    return np.sum(reference * recovered) / np.sum(recovered**2)


def prepare_for_comparison(reference, recovered, gain):
    """Align, trim the edges, remove the DC offset and apply the noise-free gain."""
    reference, recovered = align_signals(reference, recovered)
    reference, recovered = trim_edges(reference), trim_edges(recovered)
    reference = reference - np.mean(reference)
    recovered = recovered - np.mean(recovered)
    return reference, gain * recovered


def calculate_nmse(reference, recovered):
    """Error power / speech power. Lower is better.

    Call prepare_for_comparison first. The error includes noise AND distortion.
    """
    return calculate_power(recovered - reference) / calculate_power(reference)


def calculate_output_snr(reference, recovered):
    """Speech power / error power in dB. Higher is better.

    Call prepare_for_comparison first. This equals -10*log10(NMSE).
    """
    error_power = calculate_power(recovered - reference)
    return 10 * np.log10(calculate_power(reference) / error_power)


def occupied_bandwidth(modulated, fs, fraction=0.99):
    """Bandwidth (Hz) holding `fraction` of the power, with equal tails on both sides.

    Use the clean transmitted signal, before the channel filter.
    """
    spectrum = np.abs(np.fft.rfft(modulated)) ** 2      # positive frequencies
    freqs = np.fft.rfftfreq(len(modulated), 1 / fs)
    cumulative = np.cumsum(spectrum) / np.sum(spectrum)
    tail = (1 - fraction) / 2                           # 0.5% on each side
    low = freqs[np.searchsorted(cumulative, tail)]
    high = freqs[np.searchsorted(cumulative, 1 - tail)]
    return high - low


def main():
    from am import AM_INDICES, FC, am_demodulate, am_modulate
    from signal_preparation import prepare_message

    message, fs = prepare_message()

    print("Check 1: known delay, gain and noise")
    # Damage the speech in a known way: 300 samples late, half as loud, 20 dB noise.
    rng = np.random.default_rng(2026)
    noise = rng.standard_normal(len(message))
    noise *= np.sqrt(calculate_power(message) / 100 / calculate_power(noise))
    gain = calculate_gain(message, 0.5 * np.roll(message, 300))
    ref, rec = prepare_for_comparison(message, 0.5 * np.roll(message + noise, 300), gain)
    print(f"  gain = {gain:.3f} (expected 2)   "
          f"output SNR = {calculate_output_snr(ref, rec):.2f} dB (expected about 20)   "
          f"NMSE = {calculate_nmse(ref, rec):.4f} (expected about 0.01)")

    print("Check 2: noise-free AM")
    for mu in AM_INDICES:
        modulated = normalize_power(am_modulate(message, fs, FC, mu))
        recovered = am_demodulate(modulated, fs, FC)
        gain = calculate_gain(message, recovered)
        ref, rec = prepare_for_comparison(message, recovered, gain)
        print(f"  mu = {mu}: power = {calculate_power(modulated):.3f}   gain = {gain:.3f}   "
              f"output SNR = {calculate_output_snr(ref, rec):.1f} dB   "
              f"NMSE = {calculate_nmse(ref, rec):.2e}   "
              f"99% bandwidth = {occupied_bandwidth(modulated, fs):.0f} Hz")


if __name__ == "__main__":
    main()
