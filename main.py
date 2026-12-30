"""Runs the full system. Owner: Haneen (integration)."""

FS = 192_000                         # sampling frequency (Hz)
FC = 48_000                          # carrier frequency (Hz)
MESSAGE_BW = 3_000                   # speech low-pass cutoff (Hz)
AM_INDICES = [0.5, 0.9]
FM_DEVIATIONS = [1_500, 6_000, 15_000]   # Hz
SNR_DB = [0, 5, 10, 15, 20]
CHANNEL_BANDWIDTHS = [48_000, 12_000]    # total width (Hz)
SEED = 2026


def main():
    # 1. Prepare the speech        (signal_preparation)
    # 2. Modulate                  (am, dsb_sc, ssb, fm)
    # 3. Normalize transmit power  (metrics)
    # 4. Channel + noise           (channel)
    # 5. Demodulate                (am, dsb_sc, ssb, fm)
    # 6. Measure and save results  (metrics)
    print("Project structure is ready. Modules are not implemented yet.")


if __name__ == "__main__":
    main()
