# NinaPro DB1 Preprocessing Script

## Overview

This script preprocesses NinaPro DB1 EMG data for machine learning tasks. It implements standard preprocessing steps including rest period filtering, non-overlapping window extraction, and instance-level normalization.

## Features

- **Rest Period Filtering**: Removes all segments where label = 0
- **Non-overlapping Windows**: Extracts 3-second windows with no overlap
- **Label Consistency Check**: Ensures 75%+ label agreement within each window using majority voting
- **Instance-level Normalization**: Per-channel Z-score normalization
- **Train/Val/Test Split**: 70%/15%/15% random split

## Requirements

```bash
pip install numpy scipy tqdm
```

## Usage

### Basic Usage

```bash
python ninapro_db1_preprocessing.py \
    --input_dir ./raw_data \
    --output_dir ./processed_data
```

### With Custom Parameters

```bash
python ninapro_db1_preprocessing.py \
    --input_dir ./raw_data \
    --output_dir ./processed_data \
    --window_duration 3.0 \
    --sampling_rate 2000 \
    --min_label_ratio 0.75
```

## Input Directory Structure

Expected input structure:
```
raw_data/
├── s1_extracted/
│   ├── E1.mat
│   ├── E2.mat
│   └── E3.mat
├── s2_extracted/
│   ├── E1.mat
│   ├── E2.mat
│   └── E3.mat
...
```

## Output Structure

Generated output structure:
```
processed_data/
├── s1/
│   ├── train_emg.npy          # (n_train, n_channels, window_size)
│   ├── train_labels.npy       # (n_train,)
│   ├── val_emg.npy            # (n_val, n_channels, window_size)
│   ├── val_labels.npy         # (n_val,)
│   ├── test_emg.npy           # (n_test, n_channels, window_size)
│   ├── test_labels.npy        # (n_test,)
│   └── stats.json             # Processing statistics
├── s2/
│   └── ...
└── processing_summary.json    # Overall summary
```

## Parameters

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `--input_dir` | str | Required | Path to directory containing subject folders |
| `--output_dir` | str | Required | Path to output directory |
| `--window_duration` | float | 3.0 | Window duration in seconds |
| `--sampling_rate` | int | 2000 | Sampling rate in Hz |
| `--min_label_ratio` | float | 0.75 | Minimum label consistency ratio (75%) |

## Processing Pipeline

1. **Load Data**: Read .mat files containing EMG and label data
2. **Filter Rest**: Remove all segments where label = 0
3. **Extract Windows**: 
   - Non-overlapping 3-second windows
   - Majority voting with 75% consistency threshold
4. **Normalize**: Instance-level (per-channel) Z-score normalization
5. **Split**: Random 70/15/15 train/val/test split
6. **Save**: Save processed arrays and statistics

## Output Files

### Data Files (.npy)
- `train_emg.npy`: Training EMG data (n_samples, n_channels, window_size)
- `train_labels.npy`: Training labels (n_samples,)
- `val_emg.npy`: Validation EMG data
- `val_labels.npy`: Validation labels
- `test_emg.npy`: Test EMG data
- `test_labels.npy`: Test labels

### Statistics (stats.json)
Contains:
- Subject name
- Total windows extracted
- Data split counts
- Shape information
- Unique labels and their counts
- Configuration used

## Example Statistics Output

```json
{
  "subject": "s1",
  "total_windows": 1234,
  "split": {
    "train": 864,
    "val": 185,
    "test": 185
  },
  "processed_shape": [1234, 10, 300],
  "n_channels": 10,
  "window_size_samples": 300,
  "unique_labels": [1, 2, 3, 4, 5],
  "label_counts": {
    "1": 247,
    "2": 246,
    "3": 248,
    "4": 247,
    "5": 246
  }
}
```

## Notes

- All paths are relative to avoid exposing personal information
- Rest periods (label=0) are completely filtered out
- Windows with <75% label consistency are discarded
- Normalization is applied per-channel on each window independently
- Random seed is not fixed, so train/val/test splits will vary between runs

## Citation

If you use this preprocessing pipeline, please cite the NinaPro database:

```
@article{atzori2014electromyography,
  title={Electromyography data for non-invasive naturally-controlled robotic hand prostheses},
  author={Atzori, Manfredo and Gijsberts, Arjan and Castellini, Claudio and Caputo, Barbara and others},
  journal={Scientific data},
  volume={1},
  number={1},
  pages={1--13},
  year={2014}
}
```
