# Competition challenge

**Goal:** the best recovered speech at 10 dB input SNR in a 12 kHz channel centred at 48 kHz, compared with the fixed baseline AM (mu = 0.9). Every design has the same transmitted power and gets the same noise.

**Final design:** DSB-SC + pre-emphasis + adaptive Wiener filter.

| Design | Output SNR (dB) |
|---|---|
| AM 0.9 (baseline) | 8.8 |
| DSB-SC | 25.2 |
| FM 8 kHz + pre-emphasis | 27.0 |
| DSB-SC + pre-emphasis | 27.3 |
| DSB-SC + Wiener | 28.2 |
| **DSB-SC + both (final)** | **29.6** |

Average of 10 noise seeds (2026 to 2035). The parameters were chosen with different seeds (1 to 3).

## Files

- `results.csv`: the full table
- `comparison.png`: all designs, and output SNR against input SNR
- `waveforms.png`: original, baseline and final speech
- `audio/`: every method in the challenge conditions, noise seed 2026

| Audio file | Output SNR (dB) |
|---|---|
| `original.wav` | |
| `baseline_AM_0.9.wav` | 8.8 |
| `final_design.wav` | 29.6 |
| `DSB-SC.wav` | 25.2 |
| `SSB.wav` | 22.3 |
| `FM_6_kHz.wav` | 20.8 |
| `FM_1.5_kHz.wav` | 8.9 |
| `FM_15_kHz.wav` | 7.7 |
| `AM_0.5.wav` | 3.7 |

## Run it again

From the main project folder:

```
python optimization.py
python optimization.py --tune
```

The first command recreates everything here except this file. The second repeats the parameter search.

## Known limitation

The receiver assumes a perfectly synchronized carrier. With a 10 degree phase error the final design drops to 22.8 dB, below plain DSB-SC (25.1 dB).
