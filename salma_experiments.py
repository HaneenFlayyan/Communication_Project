"""Run the DSB-SC and USB baseline independently of the full team runner."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import butter, resample_poly, sosfiltfilt, sosfreqz
import soundfile as sf

import channel
from dsb_sc import coherent_demodulate, dsb_sc_demodulate, dsb_sc_modulate, plot_dsb_sc
from main import CHANNEL_BANDWIDTHS, FC, FS, MESSAGE_BW, SEED, SNR_DB
from signal_preparation import prepare_message
from ssb import plot_ssb, ssb_demodulate, ssb_modulate

METHODS = {
    "dsb_sc": (dsb_sc_modulate, dsb_sc_demodulate, plot_dsb_sc, 2 * MESSAGE_BW),
    "ssb": (ssb_modulate, ssb_demodulate, plot_ssb, MESSAGE_BW),
}
TARGET_POWER = 1.0
GUARD = round(0.05 * FS)


def power(signal):
    return float(np.mean(signal ** 2))


def occupied_bandwidth(tx):
    frequencies = np.fft.rfftfreq(len(tx), 1 / FS)[1:]
    cumulative = np.cumsum(np.abs(np.fft.rfft(tx)[1:]) ** 2)
    low, high = frequencies[np.searchsorted(cumulative, cumulative[-1] * np.array([.005, .995]))]
    return low, high, high - low


def rf_filter(width):
    return butter(6, [FC - width / 2, FC + width / 2], btype="bandpass", fs=FS, output="sos")


def reference_channel(tx, width, snr):
    noise = None
    if snr is not None:
        noise = np.random.default_rng(SEED).standard_normal(len(tx))
        noise *= np.sqrt(power(tx) / (power(noise) * 10 ** (snr / 10)))
    received = sosfiltfilt(rf_filter(width), tx if noise is None else tx + noise)
    return received, None if noise is None else 10 * np.log10(power(tx) / power(noise))


def team_channel(tx, width, snr):
    if snr is None:
        return channel.bandpass_filter(tx, FS, FC, width), None
    channel_input, noise = channel.add_awgn(tx, snr, SEED)
    return channel.bandpass_filter(channel_input, FS, FC, width), 10 * np.log10(power(tx) / power(noise))


def calibration(reference, clean):
    # The supplied reference channel and receiver use forward-backward filters.
    # Samples are aligned by index. An external channel must preserve that alignment.
    region = slice(GUARD, -GUARD)
    reference = reference[region]
    clean = clean[region] - clean[region].mean()
    gain = np.dot(reference, clean) / np.dot(clean, clean)
    return gain


def evaluate(reference, recovered, gain):
    region = slice(GUARD, -GUARD)
    recovered = gain * (recovered - recovered[region].mean())
    nmse = power(reference[region] - recovered[region]) / power(reference[region])
    return recovered, -10 * np.log10(nmse), nmse


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def save(fig, path):
    fig.savefig(path, dpi=150)
    plt.close(fig)


def wave(axis, signal, title, start=0):
    count = int(.01 * FS)
    section = signal[start:start + count]
    axis.plot(np.arange(len(section)) * 1000 / FS, section)
    axis.set(title=title, xlabel="Time within excerpt (ms)", ylabel="Amplitude")
    axis.grid(alpha=.25)


def write_wav(path, signal):
    sf.write(path, resample_poly(signal, 1, 12), 16_000, subtype="FLOAT")


def verify_tone(plots):
    t = np.arange(FS // 5) / FS
    tone = np.sin(2 * np.pi * 1000 * t)
    frequency = np.fft.rfftfreq(len(t), 1 / FS)
    for name, expected in (("dsb_sc", [47000, 49000]), ("ssb", [49000])):
        modulate, demodulate, plot, _ = METHODS[name]
        tx = modulate(tone, FS, FC)
        amplitude = 2 * np.abs(np.fft.rfft(tx)) / len(t)
        np.testing.assert_array_equal(frequency[amplitude > 1e-9], expected)
        recovered = demodulate(tx, FS, FC)
        np.testing.assert_allclose(recovered[GUARD:-GUARD], tone[GUARD:-GUARD], atol=1e-5)
        save(plot(tx, FS), plots / f"{name}_tone_rf.png")

        fig, axes = plt.subplots(4, 1, figsize=(9, 9), layout="constrained")
        for axis, signal, title in zip(axes, (tone, np.cos(2 * np.pi * FC * t), tx, recovered),
                                       ("Original 1 kHz tone", "48 kHz carrier", "Transmitted RF", "Recovered tone")):
            wave(axis, signal, title, GUARD)
        save(fig, plots / f"{name}_tone_waveforms.png")


def run(output, speech, use_team_channel):
    plots = output / "plots"
    results = output / "results"
    plots.mkdir(parents=True, exist_ok=True)
    results.mkdir(parents=True, exist_ok=True)
    verify_tone(plots)
    apply_channel = team_channel if use_team_channel else reference_channel
    message, _ = prepare_message(speech) if speech else prepare_message()
    message -= message.mean()
    message /= np.max(np.abs(message))
    write_wav(results / "prepared_speech.wav", message)
    # Select a 10 ms excerpt around a high-amplitude speech sample for plots.
    excerpt = min(np.argmax(np.abs(message)), len(message) - FS // 100) - FS // 200
    excerpt = max(0, excerpt)

    metrics, bandwidths, optimization = [], [], []
    for name, (modulate, demodulate, plot, theory) in METHODS.items():
        tx = modulate(message, FS, FC)
        tx *= np.sqrt(TARGET_POWER / power(tx))
        low, high, width_99 = occupied_bandwidth(tx)
        bandwidths.append(dict(method=name, theoretical_hz=theory, lower_hz=low,
                               upper_hz=high, occupied_99_hz=width_99, tx_power=power(tx)))
        save(plot(tx, FS), plots / f"{name}_speech_rf.png")
        fig, axes = plt.subplots(5, 1, figsize=(10, 11), layout="constrained")
        wave(axes[0], message, "Prepared speech", excerpt)
        samples = {}
        for width in CHANNEL_BANDWIDTHS:
            clean_rf, _ = apply_channel(tx, width, None)
            clean = demodulate(clean_rf, FS, FC)
            gain = calibration(message, clean)
            for snr in (None, *SNR_DB):
                rf, measured = apply_channel(tx, width, snr)
                recovered, output_snr, nmse = evaluate(message, demodulate(rf, FS, FC), gain)
                metrics.append(dict(method=name, channel_hz=width, target_snr_db=snr,
                                    measured_snr_db=measured, output_snr_db=output_snr,
                                    nmse=nmse, calibration_gain=gain, seed=SEED))
                if width == 48_000 and snr in (None, 0, 20):
                    label = "clean" if snr is None else f"{snr}dB"
                    write_wav(results / f"{name}_recovered_{label}.wav", recovered)
                    samples[snr] = (rf, recovered)
                if width == 12_000 and snr == 10:
                    for order in (2, 4, 6, 8):
                        tuned_clean = coherent_demodulate(clean_rf, FS, FC, order)
                        tuned_gain = calibration(message, tuned_clean)
                        tuned = coherent_demodulate(rf, FS, FC, order)
                        _, tuned_snr, tuned_nmse = evaluate(message, tuned, tuned_gain)
                        optimization.append(dict(method=name, receiver_order=order, channel_hz=width,
                                                 input_snr_db=snr, output_snr_db=tuned_snr,
                                                 nmse=tuned_nmse, seed=SEED))
        wave(axes[1], samples[None][1], "Recovered, clean wide channel", excerpt)
        wave(axes[2], samples[0][0], "Received RF at 0 dB, wide channel", excerpt)
        wave(axes[3], samples[0][1], "Recovered at 0 dB, wide channel", excerpt)
        wave(axes[4], samples[20][1], "Recovered at 20 dB, wide channel", excerpt)
        save(fig, plots / f"{name}_speech_recovery.png")

    write_csv(results / "performance.csv", metrics)
    write_csv(results / "bandwidth.csv", bandwidths)
    write_csv(results / "receiver_order.csv", optimization)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), layout="constrained")
    for name in METHODS:
        for width in CHANNEL_BANDWIDTHS:
            rows = [row for row in metrics if row["method"] == name and
                    row["channel_hz"] == width and row["target_snr_db"] is not None]
            label = f"{name.upper()} / {width // 1000} kHz"
            axes[0].plot(SNR_DB, [row["output_snr_db"] for row in rows], "o-", label=label)
            axes[1].semilogy(SNR_DB, [row["nmse"] for row in rows], "o-", label=label)
    for axis, ylabel in zip(axes, ("Output SNR (dB)", "NMSE")):
        axis.set(xlabel="Channel input SNR (dB)", ylabel=ylabel)
        axis.grid(alpha=.25)
    axes[0].legend()
    save(fig, plots / "performance.png")

    fig, axis = plt.subplots(figsize=(8, 3), layout="constrained")
    for index, row in enumerate(bandwidths):
        axis.hlines(index, row["lower_hz"] / 1000, row["upper_hz"] / 1000, lw=7)
    axis.set(xlabel="RF frequency (kHz)", yticks=range(len(bandwidths)),
             yticklabels=[row["method"].upper() for row in bandwidths], title="99% occupied RF bandwidth")
    axis.axvline(FC / 1000, color="gray", linestyle="--")
    save(fig, plots / "occupied_bandwidth.png")

    if not use_team_channel:
        fig, axis = plt.subplots(figsize=(8, 4), layout="constrained")
        for width in CHANNEL_BANDWIDTHS:
            frequency, response = sosfreqz(rf_filter(width), worN=8192, fs=FS)
            # Forward-backward filtering has magnitude |H| squared.
            axis.plot(frequency / 1000, 40 * np.log10(np.maximum(np.abs(response), 1e-3)),
                      label=f"{width // 1000} kHz")
        axis.set(xlabel="Frequency (kHz)", ylabel="Magnitude (dB)", xlim=(15, 81), ylim=(-100, 5))
        axis.legend()
        axis.grid(alpha=.25)
        save(fig, plots / "reference_channel_response.png")
    print(f"Validated both tone paths and completed {sum(r['target_snr_db'] is not None for r in metrics)} noisy cases.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--speech", type=Path, help="Use this WAV instead of the team's default")
    parser.add_argument("--output", type=Path, required=True, help="Write plots and results here")
    parser.add_argument("--team-channel", action="store_true", help="Use the team's implemented zero-delay channel")
    args = parser.parse_args()
    run(args.output, args.speech, args.team_channel)
