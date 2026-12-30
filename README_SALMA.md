# Salma: DSB-SC and SSB-USB

From the repository root, after installing the packages in `requirements.txt`:

```sh
python salma_experiments.py --output path/to/salma-results
```

The default input is the shared speech recording prepared by `signal_preparation.py`.
Use `--speech path/to/recording.wav` for a different input. The script first checks
the expected RF lines and noise-free recovery of a 1 kHz sine, then runs the
speech tests. It writes plots, three CSV tables, and 16 kHz floating-point WAVs.
The 0 dB and 20 dB WAVs and clean WAVs use the wide channel. The receiver-order
table evaluates orders 2, 4, 6, and 8 with the same 10 dB, 12 kHz-channel input.

## Implementation

DSB-SC multiplies the message by the carrier cosine. A 1 kHz message produces
lines at 47 and 49 kHz with no separate 48 kHz carrier. SSB subtracts the product
of the Hilbert transform and the carrier sine from the DSB-SC signal, canceling
the 47 kHz line. For 3 kHz messages, the theoretical widths are 6 kHz and 3 kHz.

Both receivers multiply the RF by twice the synchronous cosine, then use a
eighth-order Butterworth low-pass with a 3 kHz design cutoff. Forward-backward
filtering squares the magnitude response and introduces zero phase delay in
the interior. The receivers simulate synchronized, offline detection.

## Measurement

- Both transmitters have mean-square power 1. Occupied bandwidth uses the
  clean pre-channel positive-frequency FFT, with 0.5% of power excluded from
  each tail.
- The reference channel adds AWGN before its sixth-order Butterworth RF
  band-pass, applied forward and backward. The script measures input SNR
  before the RF filter. Both methods use the shared seed defined in `main.py`.
- Signals use index alignment in this zero-delay simulation. The first and
  last 50 ms are excluded from calibration and scoring. The prepared signal
  and every recovered signal are DC-centered. Least-squares gain is fitted
  only on the clean run and reused for all noisy runs for that receiver and
  channel width.
- NMSE is error energy divided by reference energy. Output SNR in dB is
  minus 10 times the base-10 logarithm of NMSE.
- Use `--team-channel` after the team's `channel.py` functions are implemented.
  Its adapter assumes a zero-delay channel with output length equal to input
  length. For a causal implementation, establish its alignment from the clean
  reference before using the same alignment for the noisy trials.
- The receiver-order table compares DSB-SC and SSB configurations. Comparison
  against AM index 0.9 belongs to the integrated four-method experiment.

## Results using the team channel

These artifacts use the shared recording, Salma's receiver at commit
`1ff41d0`, Joud's `channel.py` at commit `ac7ebab`, and seed 2026.
The baseline receiver order is 8 and both transmit powers are 1.
The measured channel-input SNR is reported alongside the requested value.

- [Performance table](results/salma_team_channel/performance.csv): 20 noisy and four clean cases.
- [Occupied bandwidth](results/salma_team_channel/bandwidth.csv) and
  [receiver-order sweep](results/salma_team_channel/receiver_order.csv).
- [Plots](plots/salma_team_channel) and [audio](results/salma_team_channel):
  prepared speech and recovered speech for the clean, 0 dB, and 20 dB wide-channel cases.

With a 12 kHz channel and 10 dB requested input SNR, the baseline output SNR
was 25.21 dB for DSB-SC and 22.27 dB for SSB-USB. DSB-SC with receiver order 4
gave 25.34 dB in the sweep. The AM index 0.9 comparison remains part of the
integrated team evaluation.

With the team channel available in `channel.py`, rerun from the repository root:

```sh
python salma_experiments.py --team-channel --output path/to/salma-results
```
