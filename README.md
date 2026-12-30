# Analog Voice Broadcasting

Communication Systems project, Birzeit University. We compare AM, DSB-SC, SSB (upper sideband) and FM for sending speech over a noisy, band-limited channel.

## Run

| Command | What it does |
|---|---|
| `python main.py` | All methods, both channels, every input SNR. Saves to `results/` and `plots/` |
| `python optimization.py` | Baseline against the optimized designs. Saves to `competition/` |

The random seed is 2026 for `main.py` and 2026 to 2035 for `optimization.py`.

## Setup

Windows:

```
git clone https://github.com/HaneenFlayyan/Communication_Project.git
cd Communication_Project
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python main.py
```

On Mac, use `python3 -m venv .venv` and `source .venv/bin/activate`.

## Who does what

| File | Owner | Branch |
|---|---|---|
| `signal_preparation.py`, `am.py`, `main.py` | Haneen | `haneen-am` |
| `dsb_sc.py`, `ssb.py` | Salma | `salma-dsb-ssb` |
| `fm.py`, `channel.py` | Joud | `joud-fm-channel` |
| `metrics.py`, `optimization.py` | All | |

## Shared settings

| Setting | Value |
|---|---|
| Sampling frequency `fs` | 192 kHz |
| Carrier `fc` | 48 kHz |
| Speech low-pass | 3 kHz, peak normalized |
| AM index | 0.5, 0.9 |
| FM deviation | 1.5, 6, 15 kHz |
| Input SNR | 0, 5, 10, 15, 20 dB |
| Channel width | 48 kHz and 12 kHz, centred at 48 kHz |

## Rules

- Signals are 1-D NumPy arrays, all at the same `fs`.
- Variable names: `message`, `fs`, `fc`, `modulated`, `received`, `recovered`, `snr_db`, `bandwidth`.
- Do not change a function's name or inputs without telling the team.
- Write the modulators and demodulators ourselves; no ready-made blocks.

## Working on your part

First time only:

```
git checkout -b your-branch-name
```

Each time you finish something:

```
git add .
git commit -m "What you did"
git push -u origin your-branch-name
```

Then open a Pull Request on GitHub to merge into `main`.
