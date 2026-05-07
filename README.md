# EMGBench: Foundation Model Benchmark for EMG Signals

This repository contains the evaluation code for **EMGBench**, a benchmark for assessing time-series foundation models on electromyography (EMG) datasets.

## Evaluated Foundation Models

| Model | Source | Paper |
|-------|--------|-------|
| **MOMENT** | [GitHub](https://github.com/moment-timeseries/moment) | Goswami et al., 2024 |
| **PatchTST** | [GitHub](https://github.com/yuqinie98/PatchTST) | Nie et al., 2023 |
| **Lag-Llama** | [GitHub](https://github.com/time-series-foundation-models/lag-llama) | Rasul et al., 2023 |
| **UniTS** | [GitHub](https://github.com/mims-harvard/UniTS) | Gao et al., 2024 |

## Evaluation Protocols

Each model is evaluated under three protocols:

1. **FFT Fine-tuning** — Full fine-tuning of the pretrained encoder on the target EMG dataset.
2. **Linear Probe** — Backbone frozen; only the linear classification head is trained.
3. **5-Shot** — Linear head trained on 5 labelled samples per class (few-shot setting).

## Repository Structure

```
submission/
├── README.md
├── requirements.txt
│
├── configs/
│   └── moment_config.yaml       # MOMENT hyperparameter configuration
│
├── scripts/
│   └── run_all_evaluations.sh   # One-shot script to reproduce all results
│
├── lag_llama/
│   ├── emg2pose_lagllama_fft.py           # FFT fine-tuning
│   ├── emg2pose_lagllama_linear_probe.py  # Linear probe
│   └── emg2pose_lagllama_5shot.py         # 5-shot evaluation
│
├── moment/
│   ├── emg2pose_moment_fft.py    # FFT fine-tuning (base / small / large)
│   └── emg2pose_moment_5shot.py  # 5-shot evaluation
│
├── patchtst/
│   ├── emg2pose_patchtst_fft.py           # FFT fine-tuning
│   └── emg2pose_patchtst_linear_probe.py  # Linear probe
│
└── units/
    └── emg2qwerty_units_seq2seq.py  # Seq2seq (CTC) transcription
```

## Installation

### Step 1 — Install foundation model libraries

```bash
# MOMENT
pip install momentfm

# PatchTST (via HuggingFace Transformers)
pip install transformers huggingface-hub

# Lag-Llama
pip install "gluonts[torch]<=0.14.4"

# UniTS dependencies
pip install einops tqdm pyyaml
```

### Step 2 — Install this benchmark

```bash
pip install -r requirements.txt
```

## Data Preparation

Download the benchmark datasets and place them under `dataset/`:

```
dataset/
├── emg2pose_splits_v2/
│   ├── pool_A/          # In-distribution subjects (train/val/test splits)
│   └── pool_B/          # Out-of-distribution subjects (OOD evaluation)
└── emg2qwerty/          # EMG-to-QWERTY text dataset (for UniTS)
```

Each subject folder contains `train_emg.npy`, `train_labels.npy`, `val_*`, and `test_*` files.

## Running Evaluations

### All models at once

```bash
bash scripts/run_all_evaluations.sh
```

### Individual models

```bash
# Lag-Llama — step 1: FFT pretraining, step 2: linear probe, step 3: 5-shot
python lag_llama/emg2pose_lagllama_fft.py
python lag_llama/emg2pose_lagllama_linear_probe.py
python lag_llama/emg2pose_lagllama_5shot.py

# MOMENT
python moment/emg2pose_moment_fft.py
python moment/emg2pose_moment_5shot.py

# PatchTST
python patchtst/emg2pose_patchtst_fft.py
python patchtst/emg2pose_patchtst_linear_probe.py

# UniTS
python units/emg2qwerty_units_seq2seq.py \
  --data_dir dataset/emg2qwerty \
  --pretrained_path checkpoints/units_pretrained.pt
```

## Configuration

All scripts accept command-line arguments for paths and hyperparameters. Key global variables at the top of each script (`DATA_ROOT`, `OUTPUT_DIR`, `PRETRAINED_WEIGHTS`) can also be edited directly.

MOMENT model size can be changed by setting `MOMENT_REPO_ID` to one of:
- `"AutonLab/MOMENT-1-large"`
- `"AutonLab/MOMENT-1-base"` (default)
- `"AutonLab/MOMENT-1-small"`

## Metrics

All classification scripts report:
- **Accuracy** — micro accuracy
- **F1 (macro)** — macro-averaged F1 score
- **Precision (macro)**
- **Recall (macro)**

The UniTS seq2seq script reports **Character Error Rate (CER)**.

## License

Evaluation code in this repository is released under the MIT License.
Third-party foundation model code is subject to its respective upstream license.
