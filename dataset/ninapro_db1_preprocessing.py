#!/usr/bin/env python3
"""
NinaPro DB1 Preprocessing Script
Correct preprocessing based on actual .mat file structure

Requirements:
1. 3.0-second strictly non-overlapping window extraction
2. 100Hz sampling rate (NinaPro DB1 native) - no downsampling needed
3. Instance-level (per-channel) Z-score normalization
4. Filter out rest periods (label=0)
5. Majority voting requires 75%+ label consistency within each window
"""

import numpy as np
from scipy.io import loadmat
from pathlib import Path
import json
from tqdm import tqdm
import argparse
import warnings
warnings.filterwarnings('ignore')


def load_exercise_data(mat_file):
    """
    Load single exercise .mat file
    
    Args:
        mat_file: Path to .mat file
    
    Returns:
        emg: (n_samples, n_channels) EMG data
        labels: (n_samples,) Label data
    """
    mat_data = loadmat(mat_file)
    
    # NinaPro DB1 data structure
    # 'emg': EMG signal data
    # 'restimulus' or 'stimulus': Label data
    
    if 'emg' in mat_data:
        emg = mat_data['emg']  # (n_samples, n_channels)
    else:
        raise KeyError(f"'emg' not found in {mat_file}")
    
    # Find label data
    if 'restimulus' in mat_data:
        labels = mat_data['restimulus'].flatten()
    elif 'stimulus' in mat_data:
        labels = mat_data['stimulus'].flatten()
    elif 'rerepetition' in mat_data:
        labels = mat_data['rerepetition'].flatten()
    else:
        raise KeyError(f"Label data not found in {mat_file}")
    
    return emg, labels


def filter_rest_periods(emg, labels):
    """
    Filter out rest periods (label=0)
    
    Args:
        emg: (n_samples, n_channels) EMG data
        labels: (n_samples,) Label sequence
    
    Returns:
        filtered_emg: List of (n_samples_i, n_channels) arrays
        filtered_labels: List of (n_samples_i,) arrays
    """
    # Find positions where label changes
    label_changes = np.where(np.diff(labels) != 0)[0] + 1
    segment_starts = np.concatenate([[0], label_changes])
    segment_ends = np.concatenate([label_changes, [len(labels)]])
    
    filtered_emg = []
    filtered_labels = []
    
    for start, end in zip(segment_starts, segment_ends):
        segment_label = labels[start]
        
        # Keep only non-rest segments (label != 0)
        if segment_label != 0:
            filtered_emg.append(emg[start:end])
            filtered_labels.append(labels[start:end])
    
    return filtered_emg, filtered_labels


def extract_windows_with_quality_check(emg_segments, label_segments, 
                                       window_size_samples, 
                                       min_label_ratio=0.75):
    """
    Extract windows from segments with label consistency check
    
    Args:
        emg_segments: List of (n_samples, n_channels) arrays
        label_segments: List of (n_samples,) arrays
        window_size_samples: Window size in samples
        min_label_ratio: Minimum label ratio (default 75%)
    
    Returns:
        windows: List of (n_channels, window_size) arrays
        window_labels: List of labels
    """
    windows = []
    window_labels = []
    
    for emg_seg, label_seg in zip(emg_segments, label_segments):
        n_samples = len(label_seg)
        
        # Use non-overlapping windows
        for start in range(0, n_samples - window_size_samples + 1, window_size_samples):
            end = start + window_size_samples
            
            # Extract window
            window_emg = emg_seg[start:end]  # (window_size, n_channels)
            window_label_seq = label_seg[start:end]
            
            # Majority voting with quality check
            unique_labels, counts = np.unique(window_label_seq, return_counts=True)
            
            # Find most frequent label
            majority_idx = np.argmax(counts)
            majority_label = unique_labels[majority_idx]
            majority_count = counts[majority_idx]
            
            # Check minimum ratio requirement
            label_ratio = majority_count / len(window_label_seq)
            
            if label_ratio >= min_label_ratio and majority_label != 0:
                # Transpose to (n_channels, window_size)
                windows.append(window_emg.T)
                window_labels.append(majority_label)
    
    return windows, window_labels


def normalize_instance(window):
    """
    Instance-level (per-channel) Z-score normalization
    
    Args:
        window: (n_channels, window_size) array
    
    Returns:
        normalized_window: (n_channels, window_size) array
    """
    normalized = np.zeros_like(window, dtype=np.float32)
    
    for ch in range(window.shape[0]):
        channel_data = window[ch, :]
        mean = np.mean(channel_data)
        std = np.std(channel_data)
        
        if std > 1e-8:
            normalized[ch, :] = (channel_data - mean) / std
        else:
            normalized[ch, :] = channel_data - mean
    
    return normalized


def process_subject(subject_dir, output_dir, config):
    """
    Process all exercises for a single subject
    
    Args:
        subject_dir: Path to subject directory (e.g., s27_extracted)
        output_dir: Path to output directory
        config: Configuration dictionary
    
    Returns:
        stats: Statistics dictionary or None if processing failed
    """
    subject_name = subject_dir.name.replace('_extracted', '')  # s27_extracted -> s27
    
    print(f"\n[Processing {subject_name}]")
    
    # Use rglob (recursive glob) to search all subdirectories
    mat_files = sorted(list(subject_dir.rglob("*.mat")))
    
    if len(mat_files) == 0:
        print(f"  ✗ No .mat files found, skipped")
        return None
    
    print(f"  Found {len(mat_files)} exercise files: {[f.name for f in mat_files]}")
    
    all_windows = []
    all_labels = []
    
    # Process each exercise
    for mat_file in mat_files:
        print(f"\n  [Processing {mat_file.name}]")
        
        try:
            # Step 1: Load data
            emg, labels = load_exercise_data(mat_file)
            print(f"    Loaded: EMG {emg.shape}, Labels {labels.shape}")
            
            # Step 2: Filter rest periods (label=0)
            emg_segments, label_segments = filter_rest_periods(emg, labels)
            total_active_samples = sum(len(seg) for seg in emg_segments)
            print(f"    Filtered rest periods: {len(emg_segments)} active segments, {total_active_samples} samples")
            
            # Step 3: Extract windows (3 seconds, non-overlapping, 75% label consistency)
            window_size_samples = int(config['window_duration'] * config['sampling_rate'])
            
            windows, window_labels = extract_windows_with_quality_check(
                emg_segments, 
                label_segments,
                window_size_samples,
                min_label_ratio=config['min_label_ratio']
            )
            
            print(f"    Extracted {len(windows)} windows (window_size={window_size_samples} samples)")
            
            all_windows.extend(windows)
            all_labels.extend(window_labels)
            
        except Exception as e:
            print(f"    ✗ Failed to process {mat_file.name}: {e}")
            continue
    
    if len(all_windows) == 0:
        print(f"  ✗ No valid windows extracted, skipped")
        return None
    
    print(f"\n  [Total windows across all exercises: {len(all_windows)}]")
    
    # Step 4: Z-score normalization
    print(f"  [Normalizing windows...]")
    normalized_windows = []
    
    for window in all_windows:
        normalized_window = normalize_instance(window)
        normalized_windows.append(normalized_window)
    
    # Convert to numpy arrays
    processed_emg = np.array(normalized_windows, dtype=np.float32)  # (n_windows, n_channels, window_size)
    processed_labels = np.array(all_labels, dtype=np.int32)
    
    print(f"  Final shape: {processed_emg.shape}")
    print(f"  Unique labels: {np.unique(processed_labels)}")
    
    # Create output directory
    output_subject_dir = output_dir / subject_name
    output_subject_dir.mkdir(parents=True, exist_ok=True)
    
    # Split into train/val/test (70%/15%/15%)
    print(f"\n  [Splitting into train/val/test...]")
    
    n_total = len(processed_emg)
    indices = np.arange(n_total)
    np.random.shuffle(indices)
    
    # Calculate split points
    train_end = int(0.70 * n_total)
    val_end = int(0.85 * n_total)
    
    train_indices = indices[:train_end]
    val_indices = indices[train_end:val_end]
    test_indices = indices[val_end:]
    
    # Split data
    train_emg = processed_emg[train_indices]
    train_labels = processed_labels[train_indices]
    
    val_emg = processed_emg[val_indices]
    val_labels = processed_labels[val_indices]
    
    test_emg = processed_emg[test_indices]
    test_labels = processed_labels[test_indices]
    
    print(f"    Train: {len(train_emg)} samples ({len(train_emg)/n_total*100:.1f}%)")
    print(f"    Val:   {len(val_emg)} samples ({len(val_emg)/n_total*100:.1f}%)")
    print(f"    Test:  {len(test_emg)} samples ({len(test_emg)/n_total*100:.1f}%)")
    
    # Save split datasets
    print(f"\n  [Saving split datasets...]")
    
    np.save(output_subject_dir / "train_emg.npy", train_emg)
    np.save(output_subject_dir / "train_labels.npy", train_labels)
    
    np.save(output_subject_dir / "val_emg.npy", val_emg)
    np.save(output_subject_dir / "val_labels.npy", val_labels)
    
    np.save(output_subject_dir / "test_emg.npy", test_emg)
    np.save(output_subject_dir / "test_labels.npy", test_labels)
    
    # Save statistics
    stats = {
        'subject': subject_name,
        'total_windows': len(all_windows),
        'split': {
            'train': len(train_emg),
            'val': len(val_emg),
            'test': len(test_emg)
        },
        'processed_shape': list(processed_emg.shape),
        'n_channels': processed_emg.shape[1],
        'window_size_samples': window_size_samples,
        'unique_labels': np.unique(processed_labels).tolist(),
        'label_counts': {int(label): int(count) for label, count in 
                        zip(*np.unique(processed_labels, return_counts=True))},
        'train_label_counts': {int(label): int(count) for label, count in 
                              zip(*np.unique(train_labels, return_counts=True))},
        'val_label_counts': {int(label): int(count) for label, count in 
                            zip(*np.unique(val_labels, return_counts=True))},
        'test_label_counts': {int(label): int(count) for label, count in 
                             zip(*np.unique(test_labels, return_counts=True))},
        'config': config
    }
    
    with open(output_subject_dir / "stats.json", 'w') as f:
        json.dump(stats, f, indent=2)
    
    print(f"  ✓ Saved to {output_subject_dir}")
    print(f"    Files: train_emg.npy, train_labels.npy")
    print(f"           val_emg.npy, val_labels.npy")
    print(f"           test_emg.npy, test_labels.npy")
    
    return stats


def main(args):
    """Main processing function"""
    
    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)
    
    print("="*80)
    print(" " * 20 + "NinaPro DB1 Preprocessing")
    print("="*80)
    
    # Configuration
    config = {
        'window_duration': args.window_duration,      # 3.0 seconds
        'sampling_rate': args.sampling_rate,          # 100 Hz (NinaPro DB1)
        'min_label_ratio': args.min_label_ratio,      # 0.75 (75% consistency)
        'filter_rest': True,                          # Filter label=0
    }
    
    print(f"\n[Configuration]")
    print(f"  Input directory: {input_dir}")
    print(f"  Output directory: {output_dir}")
    print(f"  Window duration: {config['window_duration']} seconds")
    print(f"  Sampling rate: {config['sampling_rate']} Hz")
    print(f"  Min label ratio: {config['min_label_ratio']} (75% consistency)")
    print(f"  Filter rest periods: {config['filter_rest']}")
    
    # Create output directory
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Get all subject directories
    subject_dirs = sorted([d for d in input_dir.iterdir() 
                          if d.is_dir() and 'extracted' in d.name])
    
    print(f"\n[Found {len(subject_dirs)} subjects]")
    for subject_dir in subject_dirs[:5]:
        print(f"  - {subject_dir.name}")
    if len(subject_dirs) > 5:
        print(f"  ... and {len(subject_dirs) - 5} more")
    
    # Process each subject
    all_stats = []
    
    for subject_dir in tqdm(subject_dirs, desc="Processing subjects"):
        stats = process_subject(subject_dir, output_dir, config)
        if stats:
            all_stats.append(stats)
    
    # Save overall summary
    summary = {
        'total_subjects': len(subject_dirs),
        'processed_subjects': len(all_stats),
        'config': config,
        'subjects': all_stats
    }
    
    summary_file = output_dir / "processing_summary.json"
    with open(summary_file, 'w') as f:
        json.dump(summary, f, indent=2)
    
    print(f"\n{'='*80}")
    print("SUMMARY")
    print(f"{'='*80}")
    print(f"  Total subjects: {len(subject_dirs)}")
    print(f"  Successfully processed: {len(all_stats)}")
    print(f"  Total windows: {sum(s['total_windows'] for s in all_stats)}")
    print(f"  Output directory: {output_dir}")
    print(f"  Summary saved to: {summary_file}")
    print(f"{'='*80}\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description='NinaPro DB1 Preprocessing Script'
    )
    
    parser.add_argument(
        '--input_dir', 
        type=str, 
        required=True,
        help='Input directory containing subject folders (e.g., s1_extracted, s2_extracted, ...)'
    )
    parser.add_argument(
        '--output_dir', 
        type=str, 
        required=True,
        help='Output directory for processed data'
    )
    parser.add_argument(
        '--window_duration', 
        type=float, 
        default=3.0,
        help='Window duration in seconds (default: 3.0)'
    )
    parser.add_argument(
        '--sampling_rate', 
        type=int, 
        default=2000,
        help='Sampling rate in Hz (default: 2000 for NinaPro DB1)'
    )
    parser.add_argument(
        '--min_label_ratio', 
        type=float, 
        default=0.75,
        help='Minimum label consistency ratio (default: 0.75 = 75%%)'
    )
    
    args = parser.parse_args()
    
    main(args)
