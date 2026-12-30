"""Competition challenge. Owner: all.

Maximize the recovered speech SNR at 10 dB input SNR in a 12 kHz channel
centred at 48 kHz, compared with the fixed baseline AM mu = 0.9.

Final design: DSB-SC + pre-emphasis + adaptive Wiener filter + carrier recovery.

    python optimization.py          compare the designs, save everything in competition/
    python optimization.py --tune   repeat the parameter search

Every design has transmitted power 1 and gets the same noise. The parameters were
chosen with TUNING_SEEDS; the reported results use different seeds (TEST_SEEDS).
"""

import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import soundfile as sf
from scipy import signal as sp

import channel
import metrics
from am import am_demodulate, am_modulate
from dsb_sc import dsb_sc_demodulate, dsb_sc_modulate
from fm import fm_demodulate, fm_modulate
from main import FC, FS, MESSAGE_BW, ROOT, SEED, SNR_DB, get_methods
from signal_preparation import lowpass_filter, normalize_signal, prepare_message

OUTPUT = ROOT / "competition"
INPUT_SNR_DB = 10
CHANNEL_BW = 12_000
TUNING_SEEDS = [1, 2, 3]
TEST_SEEDS = list(range(SEED, SEED + 10))

EMPHASIS_FREQ = 600       # Hz, where pre-emphasis starts to boost
SMOOTHING = 0.9           # memory of the Wiener filter from frame to frame
FRAME = 6_144             # Wiener frame length: 32 ms at 192 kHz
FM_DEVIATION = 8_000      # Hz, best FM deviation found for this channel


# --- Idea 1: pre-emphasis -------------------------------------------------

def emphasis_gain(length, corner):
    """Gain sqrt(1 + (f/corner)^2): about 1 at low, larger at high frequencies."""
    freqs = np.fft.rfftfreq(length, 1 / FS)
    freqs = np.minimum(freqs, 3_500)          # no extra boost above the speech band
    return np.sqrt(1 + (freqs / corner) ** 2)


def pre_emphasis(message, corner=EMPHASIS_FREQ):
    """Transmitter: boost the weak high frequencies of the speech."""
    spectrum = np.fft.rfft(message) * emphasis_gain(len(message), corner)
    return np.fft.irfft(spectrum, len(message))


def de_emphasis(recovered, corner=EMPHASIS_FREQ):
    """Receiver: undo pre-emphasis. The channel noise is reduced with it."""
    spectrum = np.fft.rfft(recovered) / emphasis_gain(len(recovered), corner)
    return np.fft.irfft(spectrum, len(recovered))


# --- Idea 2: adaptive Wiener filter ---------------------------------------

def quadrature_output(received):
    """Coherent receiver with a 90-degree shifted carrier.

    DSB-SC speech cancels here and only noise is left, so the receiver can
    measure the noise level by itself, without knowing the message.
    """
    t = np.arange(len(received)) / FS
    mixed = -2 * received * np.sin(2 * np.pi * FC * t)
    return lowpass_filter(mixed, MESSAGE_BW, FS)


def short_time_spectrum(signal):
    """Spectrum of short overlapping frames: (frequencies, frames)."""
    return sp.stft(signal, FS, nperseg=FRAME, noverlap=3 * FRAME // 4)[2]


def wiener_filter(noisy, noise_power, smoothing=SMOOTHING):
    """Reduce every frequency of every frame according to its own SNR.

    gain = SNR / (1 + SNR): about 1 where speech is strong, about 0 where there
    is only noise. The SNR estimate mixes the previous frame with the current
    one ("decision-directed" method, Ephraim and Malah, 1984).
    """
    spectrum = short_time_spectrum(noisy)
    noise_power = noise_power + 1e-20                    # avoid division by zero
    speech_power = np.zeros(len(noise_power))
    for frame in range(spectrum.shape[1]):
        power = np.abs(spectrum[:, frame]) ** 2
        current = np.maximum(power / noise_power - 1, 0)
        snr = smoothing * speech_power / noise_power + (1 - smoothing) * current
        gain = snr / (1 + snr)
        speech_power = gain**2 * power
        spectrum[:, frame] *= gain
    cleaned = sp.istft(spectrum, FS, nperseg=FRAME, noverlap=3 * FRAME // 4)[1]
    return cleaned[:len(noisy)]


def dsb_wiener_receiver(received, smoothing=SMOOTHING, recovery=False):
    """DSB-SC coherent detection, optional carrier recovery, then the Wiener filter."""
    baseband = dsb_sc_demodulate(received, FS, FC) + 1j * quadrature_output(received)
    if recovery:
        baseband = recover_carrier(baseband)
    noise = short_time_spectrum(baseband.imag)
    noise_power = np.mean(np.abs(noise[:, 8:-8]) ** 2, axis=1)   # skip the edges
    return wiener_filter(baseband.real, noise_power, smoothing)


# --- Idea 3: carrier recovery ---------------------------------------------

def estimate_carrier_error(baseband):
    """Return (frequency error in Hz, phase error in radians).

    With a carrier error the receiver gets m(t) * exp(j*error(t)). Squaring gives
    m(t)^2 * exp(j*2*error(t)). m^2 is never negative, so it cannot cancel, and it
    leaves a spectral line at twice the frequency error, with twice the phase.
    """
    # Average blocks of 5 ms: the line is at a very low frequency.
    block = FS // 200
    squared = metrics.trim_edges(baseband) ** 2
    squared = squared[:len(squared) // block * block].reshape(-1, block).mean(axis=1)

    points = 2**18                                        # fine frequency grid
    spectrum = np.fft.fft(squared, points)
    peak = np.argmax(np.abs(spectrum))
    line_freq = np.fft.fftfreq(points, block / FS)[peak]
    # The first block is centred at this time, not at t = 0.
    start = (metrics.EDGE + (block - 1) / 2) / FS
    line_phase = np.angle(spectrum[peak]) - 2 * np.pi * line_freq * start
    return line_freq / 2, line_phase / 2


def recover_carrier(baseband):
    """Rotate the signal back, so speech is in the real part and noise in the imaginary.

    The sign stays unknown (0 or 180 degrees): the speech may be inverted, which
    cannot be heard.
    """
    frequency, phase = estimate_carrier_error(baseband)
    t = np.arange(len(baseband)) / FS
    return baseband * np.exp(-1j * (2 * np.pi * frequency * t + phase))


# --- The designs ----------------------------------------------------------

def dsb(message):
    return dsb_sc_modulate(message, FS, FC)


def fm_emphasis(message):
    return fm_modulate(normalize_signal(pre_emphasis(message)), FS, FC, FM_DEVIATION)


DESIGNS = {     # name: (transmitter, receiver)
    "AM 0.9 (baseline)": (lambda m: am_modulate(m, FS, FC, 0.9),
                          lambda r: am_demodulate(r, FS, FC)),
    "DSB-SC": (dsb, lambda r: dsb_sc_demodulate(r, FS, FC)),
    "DSB-SC + pre-emphasis": (lambda m: dsb(pre_emphasis(m)),
                              lambda r: de_emphasis(dsb_sc_demodulate(r, FS, FC))),
    "DSB-SC + Wiener": (dsb, dsb_wiener_receiver),
    "DSB-SC + both": (lambda m: dsb(pre_emphasis(m)),
                      lambda r: de_emphasis(dsb_wiener_receiver(r))),
    "DSB-SC + both + recovery (final)": (
        lambda m: dsb(pre_emphasis(m)),
        lambda r: de_emphasis(dsb_wiener_receiver(r, recovery=True))),
    "FM 8 kHz + pre-emphasis": (fm_emphasis,
                                lambda r: de_emphasis(fm_demodulate(r, FS, FC))),
}
BASELINE, PLAIN = "AM 0.9 (baseline)", "DSB-SC"
NO_RECOVERY, FINAL = "DSB-SC + both", "DSB-SC + both + recovery (final)"


# --- Measurement ----------------------------------------------------------

def test_design(message, transmitter, receiver, snr_db, seeds):
    """Return (output SNR for each seed, noise-free SNR, clean signal, last speech)."""
    signal = metrics.normalize_power(transmitter(message))
    clean = receiver(channel.bandpass_filter(signal, FS, FC, CHANNEL_BW))
    gain = metrics.calculate_gain(message, clean)             # noise-free, once
    noise_free = metrics.calculate_output_snr(
        *metrics.prepare_for_comparison(message, clean, gain))
    results = []
    for seed in seeds:
        noisy, _ = channel.add_awgn(signal, snr_db, seed)
        received = channel.bandpass_filter(noisy, FS, FC, CHANNEL_BW)
        ref, rec = metrics.prepare_for_comparison(message, receiver(received), gain)
        results.append(metrics.calculate_output_snr(ref, rec))
    return np.array(results), noise_free, signal, rec


def tune(message):
    """Parameter search with TUNING_SEEDS only."""
    print("Mean output SNR (dB) for each corner frequency and smoothing")
    for corner in (300, 600, 1_000):
        for smoothing in (0.8, 0.9, 0.95):
            snr = test_design(
                message,
                lambda m: dsb(pre_emphasis(m, corner)),
                lambda r: de_emphasis(dsb_wiener_receiver(r, smoothing), corner),
                INPUT_SNR_DB, TUNING_SEEDS)[0]
            print(f"  corner = {corner:4d} Hz   smoothing = {smoothing}:   {snr.mean():.2f}")


def test_carrier_error(message):
    """DSB-SC designs when the receiver carrier has a phase or frequency error."""
    def offset_dsb(signal, phase_deg, freq_hz):
        t = np.arange(len(signal)) / FS
        return signal * np.cos(2 * np.pi * (FC + freq_hz) * t + np.deg2rad(phase_deg))

    rows = []
    for phase, freq in [(p, 0) for p in range(0, 81, 10)] + [(30, 0.5), (30, 5), (30, -20)]:
        row = {"phase_error_deg": phase, "freq_error_hz": freq}
        for name in (PLAIN, NO_RECOVERY, FINAL):
            shape = (lambda m: m) if name == PLAIN else pre_emphasis
            row[name] = test_design(message, lambda m: offset_dsb(shape(m), phase, freq),
                                    DESIGNS[name][1], INPUT_SNR_DB, TEST_SEEDS[:3])[0].mean()
        rows.append(row)
    return pd.DataFrame(rows)


def plot_carrier_error(table):
    """Output SNR against the phase error."""
    phase_only = table[table["freq_error_hz"] == 0]
    fig, ax = plt.subplots(figsize=(8, 4.5), layout="constrained")
    for name, marker in ((PLAIN, "o"), (NO_RECOVERY, "s"), (FINAL, "D")):
        ax.plot(phase_only["phase_error_deg"], phase_only[name], marker=marker, label=name)
    ax.set(title="Effect of a carrier phase error (10 dB input SNR, 12 kHz channel)",
           xlabel="Phase error (degrees)", ylabel="Output SNR (dB)")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.savefig(OUTPUT / "carrier_recovery.png", dpi=150)
    plt.close(fig)


def compare_designs(message):
    """Test every design in the challenge conditions. Return (table, speech)."""
    rows, speech = [], {}
    for name, (transmitter, receiver) in DESIGNS.items():
        snr, noise_free, signal, _ = test_design(
            message, transmitter, receiver, INPUT_SNR_DB, TEST_SEEDS)
        speech[name] = test_design(message, transmitter, receiver, INPUT_SNR_DB, [SEED])[3]
        rows.append({"design": name, "output_snr_db": snr.mean(), "std_db": snr.std(ddof=1),
                     "worst_seed_db": snr.min(), "noise_free_snr_db": noise_free,
                     "bandwidth_99_hz": metrics.occupied_bandwidth(signal, FS)})
    table = pd.DataFrame(rows)
    table.insert(2, "gain_over_baseline_db", table["output_snr_db"] - table["output_snr_db"][0])
    return table, speech


def plot_results(message, table, speech):
    """Bars for every design, output SNR against input SNR, and waveforms."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.5), layout="constrained")
    bars = axes[0].barh(table["design"], table["output_snr_db"], color="tab:blue")
    axes[0].bar_label(bars, fmt="%.1f", padding=3)
    axes[0].invert_yaxis()
    axes[0].set(title="10 dB input SNR, 12 kHz channel", xlabel="Output SNR (dB)",
                xlim=(0, 34))
    for name, marker in ((BASELINE, "s"), (PLAIN, "o"), (FINAL, "D")):
        means = [test_design(message, *DESIGNS[name], snr_db, TEST_SEEDS[:3])[0].mean()
                 for snr_db in SNR_DB]
        axes[1].plot(SNR_DB, means, marker=marker, label=name)
    axes[1].set(title="12 kHz channel", xlabel="Input SNR (dB)",
                ylabel="Output SNR (dB)", xticks=SNR_DB)
    axes[1].grid(alpha=0.3)
    axes[1].legend()
    fig.savefig(OUTPUT / "comparison.png", dpi=150)

    fig, axes = plt.subplots(3, 1, figsize=(12, 6.5), sharex=True, sharey=True,
                             layout="constrained")
    original = metrics.trim_edges(message)
    time = (metrics.EDGE + np.arange(len(original))) / FS
    for ax, (title, signal) in zip(axes, [("Original message", original),
                                          (BASELINE, speech[BASELINE]),
                                          (FINAL, speech[FINAL])]):
        ax.plot(time, signal, linewidth=0.5)
        ax.set(title=title, ylabel="Amplitude")
        ax.grid(alpha=0.3)
    axes[-1].set_xlabel("Time (s)")
    fig.savefig(OUTPUT / "waveforms.png", dpi=150)
    plt.close("all")


def save_audio(message, speech):
    """Save the speech of every method in the challenge conditions (same noise)."""
    recordings = {"original": metrics.trim_edges(message),
                  "baseline_AM_0.9": speech[BASELINE],
                  "final_design": speech[FINAL]}
    for name, (transmitter, receiver, _) in get_methods().items():
        if name != "AM 0.9":          # already saved as the baseline
            recordings[name.replace(" ", "_")] = test_design(
                message, transmitter, receiver, INPUT_SNR_DB, [SEED])[3]
    (OUTPUT / "audio").mkdir(parents=True, exist_ok=True)
    for name, signal in recordings.items():
        audio = 0.9 * normalize_signal(sp.resample_poly(signal, 1, 4))
        sf.write(OUTPUT / "audio" / f"{name}.wav", audio, FS // 4)


def main():
    message, _ = prepare_message()
    if "--tune" in sys.argv:
        tune(message)
        return
    table, speech = compare_designs(message)
    print(f"Input SNR = {INPUT_SNR_DB} dB, channel = {CHANNEL_BW // 1000} kHz, "
          f"average of {len(TEST_SEEDS)} noise seeds")
    print(table.round(2).to_string(index=False))
    save_audio(message, speech)
    table.to_csv(OUTPUT / "results.csv", index=False)
    plot_results(message, table, speech)

    errors = test_carrier_error(message)
    print("\nOutput SNR (dB) with a carrier error at the receiver")
    print(errors.round(1).to_string(index=False))
    errors.to_csv(OUTPUT / "carrier_recovery.csv", index=False)
    plot_carrier_error(errors)
    print("\nSaved the table, plots and audio in competition/.")


if __name__ == "__main__":
    main()
