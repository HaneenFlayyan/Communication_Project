"""Runs the full system. Owner: Haneen (integration).

For every method: modulate -> equal power -> channel + noise -> demodulate -> measure.
Methods that are not implemented yet are skipped.

    python main.py
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import soundfile as sf
from scipy import signal as sp

import channel
import metrics
from signal_preparation import calculate_power, normalize_signal, prepare_message

FS = 192_000                         # sampling frequency (Hz)
FC = 48_000                          # carrier frequency (Hz)
MESSAGE_BW = 3_000                   # speech low-pass cutoff (Hz)
AM_INDICES = [0.5, 0.9]
FM_DEVIATIONS = [1_500, 6_000, 15_000]   # Hz
SNR_DB = [0, 5, 10, 15, 20]
CHANNEL_BANDWIDTHS = [48_000, 12_000]    # total width (Hz)
SEED = 2026
AUDIO_SNR_DB = [0, 20]               # recovered speech is saved at these levels

ROOT = Path(__file__).parent
PLOTS = ROOT / "plots"
RESULTS = ROOT / "results"


def get_methods():
    """Return {name: (modulate, demodulate, theoretical bandwidth in Hz)}.

    modulate takes the message, demodulate takes the received signal.
    """
    import am
    import dsb_sc
    import fm
    import ssb

    methods = {}
    for mu in AM_INDICES:
        methods[f"AM {mu}"] = (
            lambda message, mu=mu: am.am_modulate(message, FS, FC, mu),
            lambda received: am.am_demodulate(received, FS, FC),
            2 * MESSAGE_BW)
    methods["DSB-SC"] = (
        lambda message: dsb_sc.dsb_sc_modulate(message, FS, FC),
        lambda received: dsb_sc.dsb_sc_demodulate(received, FS, FC),
        2 * MESSAGE_BW)
    methods["SSB"] = (
        lambda message: ssb.ssb_modulate(message, FS, FC),
        lambda received: ssb.ssb_demodulate(received, FS, FC),
        MESSAGE_BW)
    for deviation in FM_DEVIATIONS:
        methods[f"FM {deviation / 1000:g} kHz"] = (
            lambda message, deviation=deviation: fm.fm_modulate(message, FS, FC, deviation),
            lambda received: fm.fm_demodulate(received, FS, FC),
            2 * (deviation + MESSAGE_BW))             # Carson's rule
    return methods


def transmit_all(message, methods):
    """Modulate with every method that is ready. All signals get power 1."""
    transmitted = {}
    for name, (modulate, demodulate, _) in methods.items():
        try:
            signal = metrics.normalize_power(modulate(message))
            demodulate(signal)
        except NotImplementedError:
            print(f"  {name}: skipped, not implemented yet")
            continue
        transmitted[name] = signal
    return transmitted


def summarize_transmitters(message, methods, transmitted):
    """Table of power, bandwidth and noise-free quality, without any channel."""
    rows = []
    for name, signal in transmitted.items():
        _, demodulate, theory = methods[name]
        recovered = demodulate(signal)
        gain = metrics.calculate_gain(message, recovered)
        ref, rec = metrics.prepare_for_comparison(message, recovered, gain)
        rows.append({
            "method": name,
            "tx_power": calculate_power(signal),
            "theory_bandwidth_hz": theory,
            "bandwidth_99_hz": metrics.occupied_bandwidth(signal, FS),
            "noise_free_snr_db": metrics.calculate_output_snr(ref, rec),
        })
    return pd.DataFrame(rows)


def run_channel_tests(message, methods, transmitted):
    """Test every method, channel width and input SNR.

    White noise is added over the whole simulated band and the input SNR is
    measured there. The channel band-pass filter comes after the noise.
    """
    rows, recordings = [], {}
    for name, signal in transmitted.items():
        demodulate = methods[name][1]
        for bandwidth in CHANNEL_BANDWIDTHS:
            # Noise-free run: gives the gain, and shows the distortion alone.
            clean = demodulate(channel.bandpass_filter(signal, FS, FC, bandwidth))
            gain = metrics.calculate_gain(message, clean)
            for snr_db in [None] + SNR_DB:
                if snr_db is None:
                    recovered, measured = clean, None
                else:
                    # Same seed and same power, so every method gets the same noise.
                    noisy, noise = channel.add_awgn(signal, snr_db, SEED)
                    received = channel.bandpass_filter(noisy, FS, FC, bandwidth)
                    recovered = demodulate(received)
                    measured = channel.calculate_input_snr(signal, noise)
                ref, rec = metrics.prepare_for_comparison(message, recovered, gain)
                rows.append({
                    "method": name,
                    "channel_hz": bandwidth,
                    "input_snr_db": "noise-free" if snr_db is None else snr_db,
                    "measured_input_snr_db": measured,
                    "output_snr_db": metrics.calculate_output_snr(ref, rec),
                    "nmse": metrics.calculate_nmse(ref, rec),
                    "gain": gain,
                })
                if bandwidth == CHANNEL_BANDWIDTHS[0] and snr_db in AUDIO_SNR_DB:
                    recordings[name, snr_db] = rec
    return pd.DataFrame(rows), recordings


def plot_output_snr(table):
    """Output SNR versus input SNR, one panel for each channel width."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharey=True, layout="constrained")
    noisy = table[table["input_snr_db"] != "noise-free"]
    for ax, bandwidth in zip(axes, CHANNEL_BANDWIDTHS):
        part = noisy[noisy["channel_hz"] == bandwidth]
        for name, marker in zip(part["method"].unique(), "osD^vPX"):
            line = part[part["method"] == name]
            ax.plot(line["input_snr_db"].astype(float), line["output_snr_db"],
                    marker=marker, label=name)
        ax.set(title=f"{bandwidth // 1000} kHz channel", xlabel="Input SNR (dB)",
               ylabel="Output SNR (dB)", xticks=SNR_DB)
        ax.grid(alpha=0.3)
        ax.legend()
    fig.savefig(PLOTS / "output_snr_vs_input_snr.png", dpi=150)
    plt.close(fig)


def plot_recovered(message, recordings):
    """Recovered speech at two noise levels, one row for each method."""
    names = list(dict.fromkeys(name for name, _ in recordings))
    fig, axes = plt.subplots(len(names) + 1, 2, figsize=(13, 2 * (len(names) + 1)),
                             sharex=True, sharey=True, squeeze=False, layout="constrained")
    time = np.arange(len(message)) / FS
    for column, snr_db in enumerate(AUDIO_SNR_DB):
        axes[0, column].plot(time, message, linewidth=0.5, color="black")
        axes[0, column].set_title("Original message")
        for row, name in enumerate(names, start=1):
            speech = recordings[name, snr_db]
            # The metrics leave out the first 50 ms, so the speech starts later.
            start = metrics.EDGE / FS
            axes[row, column].plot(start + np.arange(len(speech)) / FS, speech, linewidth=0.5)
            axes[row, column].set_title(f"{name}, input SNR = {snr_db} dB")
        axes[-1, column].set_xlabel("Time (s)")
    for ax in axes.flat:
        ax.set_ylim(-1.5, 1.5)
        ax.grid(alpha=0.3)
    fig.savefig(PLOTS / "recovered_two_noise_levels.png", dpi=120)
    plt.close(fig)


def save_audio(recordings):
    """Save the recovered speech as 48 kHz WAV files."""
    for (name, snr_db), speech in recordings.items():
        audio = 0.9 * normalize_signal(sp.resample_poly(speech, 1, 4))
        file_name = f"{name.lower().replace(' ', '_')}_{snr_db}dB.wav"
        sf.write(RESULTS / file_name, audio, FS // 4)


def main():
    PLOTS.mkdir(exist_ok=True)
    RESULTS.mkdir(exist_ok=True)
    message, _ = prepare_message(fs_out=FS, cutoff=MESSAGE_BW)
    methods = get_methods()

    print("1. Transmitters (noise-free, no channel)")
    transmitted = transmit_all(message, methods)
    summary = summarize_transmitters(message, methods, transmitted)
    summary.to_csv(RESULTS / "transmitters.csv", index=False)
    print(summary.round(2).to_string(index=False))

    print("\n2. Channel tests")
    try:
        table, recordings = run_channel_tests(message, methods, transmitted)
    except NotImplementedError:
        print("  Skipped: channel.py is not implemented yet.")
        return
    table.to_csv(RESULTS / "performance.csv", index=False)
    for bandwidth in CHANNEL_BANDWIDTHS:
        part = table[table["channel_hz"] == bandwidth]
        view = part.pivot(index="method", columns="input_snr_db", values="output_snr_db")
        view = view.loc[list(transmitted), SNR_DB + ["noise-free"]]
        print(f"\nOutput SNR (dB), {bandwidth // 1000} kHz channel, by input SNR")
        print(view.astype(float).round(1).to_string())
    plot_output_snr(table)
    plot_recovered(message, recordings)
    save_audio(recordings)
    print("\nSaved the tables and audio in results/ and the plots in plots/.")


if __name__ == "__main__":
    main()
