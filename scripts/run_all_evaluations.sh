#!/usr/bin/env bash
# Run all foundation model evaluations on the EMGBench benchmark.
# Edit the path variables below to match your environment.
# ============================================================

set -e

DATASET_ROOT="./dataset"
RESULTS_ROOT="./results"

echo "================================================================"
echo "EMGBench Foundation Model Evaluation Pipeline"
echo "================================================================"

# --- Lag-Llama ---
echo "[1/6] Lag-Llama FFT feature extraction..."
python lag_llama/emg2pose_lagllama_fft.py \
  --data_root "${DATASET_ROOT}/emg2pose_splits_v2" \
  --output_dir "${RESULTS_ROOT}/lag_llama/emg2pose"

echo "[2/6] Lag-Llama linear probe..."
python lag_llama/emg2pose_lagllama_linear_probe.py

echo "[3/6] Lag-Llama 5-shot evaluation..."
python lag_llama/emg2pose_lagllama_5shot.py

# --- MOMENT ---
echo "[4/6] MOMENT (base) FFT fine-tuning..."
python moment/emg2pose_moment_fft.py

echo "[5/6] MOMENT 5-shot evaluation..."
python moment/emg2pose_moment_5shot.py \
  --model_dir "${RESULTS_ROOT}/moment/emg2pose" \
  --data_root "${DATASET_ROOT}"

# --- PatchTST ---
echo "[6/7] PatchTST FFT fine-tuning..."
python patchtst/emg2pose_patchtst_fft.py

echo "[7/8] PatchTST linear probe..."
python patchtst/emg2pose_patchtst_linear_probe.py

# --- UniTS ---
echo "[8/8] UniTS EMG2QWERTY seq2seq..."
python units/emg2qwerty_units_seq2seq.py \
  --data_dir "${DATASET_ROOT}/emg2qwerty" \
  --pretrained_path "checkpoints/units_pretrained.pt" \
  --output_dir "${RESULTS_ROOT}/units/emg2qwerty"

echo "================================================================"
echo "All evaluations complete. Results in: ${RESULTS_ROOT}"
echo "================================================================"
