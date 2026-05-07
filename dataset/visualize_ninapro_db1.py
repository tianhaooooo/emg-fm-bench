#!/usr/bin/env python3
"""
Visualize NinaPro DB1 Processed Data Samples
View time-series data quality within 3-second windows
"""

import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import json
import argparse


def plot_sample_windows(emg_data, labels, subject_name, n_samples=5, save_dir=None):
    """
    Visualize multiple sample windows
    
    Args:
        emg_data: (n_windows, n_channels, n_timesteps) array
        labels: (n_windows,) array
        subject_name: Subject identifier string
        n_samples: Number of samples to visualize
        save_dir: Directory to save plots
    """
    n_windows, n_channels, n_timesteps = emg_data.shape
    
    # Randomly select samples from different classes
    unique_labels = np.unique(labels)
    selected_indices = []
    
    for label in unique_labels[:min(n_samples, len(unique_labels))]:
        indices = np.where(labels == label)[0]
        if len(indices) > 0:
            selected_indices.append(np.random.choice(indices))
    
    n_samples_actual = len(selected_indices)
    
    # Create figure
    fig, axes = plt.subplots(n_samples_actual, 1, figsize=(15, 3*n_samples_actual))
    if n_samples_actual == 1:
        axes = [axes]
    
    time_axis = np.arange(n_timesteps) / 1000.0  # Time axis in seconds
    
    for idx, (ax, sample_idx) in enumerate(zip(axes, selected_indices)):
        window = emg_data[sample_idx]  # (n_channels, n_timesteps)
        label = labels[sample_idx]
        
        # Plot all channels
        for ch in range(n_channels):
            ax.plot(time_axis, window[ch, :], alpha=0.7, linewidth=0.8, label=f'Ch{ch+1}')
        
        ax.set_title(f'Sample {sample_idx} - Class {label} (Subject: {subject_name})', 
                    fontsize=12, fontweight='bold')
        ax.set_xlabel('Time (s)', fontsize=10)
        ax.set_ylabel('Normalized EMG Amplitude', fontsize=10)
        ax.grid(True, alpha=0.3)
        ax.legend(loc='upper right', ncol=n_channels, fontsize=8)
        
        # Add statistics
        mean_val = np.mean(window)
        std_val = np.std(window)
        min_val = np.min(window)
        max_val = np.max(window)
        
        stats_text = f'Stats: μ={mean_val:.3f}, σ={std_val:.3f}, min={min_val:.3f}, max={max_val:.3f}'
        ax.text(0.02, 0.95, stats_text, transform=ax.transAxes, 
               fontsize=9, verticalalignment='top',
               bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    plt.tight_layout()
    
    if save_dir:
        save_dir = Path(save_dir)
        save_dir.mkdir(parents=True, exist_ok=True)
        save_path = save_dir / f'{subject_name}_samples.png'
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"  ✓ Saved to: {save_path}")
    
    plt.show()
    plt.close()


def plot_channel_statistics(emg_data, subject_name, save_dir=None):
    """
    Visualize statistical distribution for each channel
    
    Args:
        emg_data: (n_windows, n_channels, n_timesteps) array
        subject_name: Subject identifier string
        save_dir: Directory to save plots
    """
    n_windows, n_channels, n_timesteps = emg_data.shape
    
    # Calculate statistics for each channel
    channel_means = []
    channel_stds = []
    
    for ch in range(n_channels):
        channel_data = emg_data[:, ch, :].flatten()
        channel_means.append(np.mean(channel_data))
        channel_stds.append(np.std(channel_data))
    
    # Create figure
    fig, axes = plt.subplots(1, 2, figsize=(15, 5))
    
    # Plot 1: Mean and Std per channel
    x = np.arange(n_channels) + 1
    axes[0].bar(x, channel_means, alpha=0.7, label='Mean', color='blue')
    axes[0].errorbar(x, channel_means, yerr=channel_stds, fmt='none', 
                     ecolor='red', capsize=5, label='±Std')
    axes[0].set_xlabel('Channel', fontsize=12)
    axes[0].set_ylabel('Value', fontsize=12)
    axes[0].set_title(f'Per-Channel Statistics ({subject_name})', 
                     fontsize=14, fontweight='bold')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    axes[0].set_xticks(x)
    
    # Plot 2: Distribution histogram for all channels
    all_data = emg_data.flatten()
    axes[1].hist(all_data, bins=100, alpha=0.7, color='green', edgecolor='black')
    axes[1].set_xlabel('Normalized EMG Value', fontsize=12)
    axes[1].set_ylabel('Frequency', fontsize=12)
    axes[1].set_title(f'Overall Distribution ({subject_name})', 
                     fontsize=14, fontweight='bold')
    axes[1].grid(True, alpha=0.3)
    
    # Add statistics
    stats_text = f'Total samples: {n_windows}\nμ={np.mean(all_data):.3f}, σ={np.std(all_data):.3f}'
    axes[1].text(0.98, 0.98, stats_text, transform=axes[1].transAxes,
                fontsize=10, verticalalignment='top', horizontalalignment='right',
                bbox=dict(boxstyle='round', facecolor='yellow', alpha=0.5))
    
    plt.tight_layout()
    
    if save_dir:
        save_dir = Path(save_dir)
        save_dir.mkdir(parents=True, exist_ok=True)
        save_path = save_dir / f'{subject_name}_statistics.png'
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"  ✓ Saved to: {save_path}")
    
    plt.show()
    plt.close()


def plot_class_distribution(labels, subject_name, save_dir=None):
    """
    Visualize class distribution
    
    Args:
        labels: (n_windows,) array
        subject_name: Subject identifier string
        save_dir: Directory to save plots
    """
    unique_labels, counts = np.unique(labels, return_counts=True)
    
    fig, ax = plt.subplots(figsize=(12, 6))
    
    bars = ax.bar(unique_labels, counts, alpha=0.7, color='steelblue', edgecolor='black')
    ax.set_xlabel('Class Label', fontsize=12)
    ax.set_ylabel('Number of Windows', fontsize=12)
    ax.set_title(f'Class Distribution ({subject_name})', fontsize=14, fontweight='bold')
    ax.grid(True, alpha=0.3, axis='y')
    ax.set_xticks(unique_labels)
    
    # Add value labels
    for bar in bars:
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
               f'{int(height)}',
               ha='center', va='bottom', fontsize=9)
    
    # Add summary
    total_text = f'Total windows: {len(labels)}\nUnique classes: {len(unique_labels)}'
    ax.text(0.98, 0.98, total_text, transform=ax.transAxes,
           fontsize=10, verticalalignment='top', horizontalalignment='right',
           bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.5))
    
    plt.tight_layout()
    
    if save_dir:
        save_dir = Path(save_dir)
        save_dir.mkdir(parents=True, exist_ok=True)
        save_path = save_dir / f'{subject_name}_class_distribution.png'
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"  ✓ Saved to: {save_path}")
    
    plt.show()
    plt.close()


def visualize_subject(subject_dir, output_dir=None, n_samples=5):
    """
    Visualize processed data for a single subject
    
    Args:
        subject_dir: Path to subject directory
        output_dir: Output directory for plots
        n_samples: Number of sample windows to visualize
    """
    subject_name = subject_dir.name
    
    print(f"\n[Visualizing {subject_name}]")
    
    # Load data - support both split format (train/val/test) and single format
    train_emg_file = subject_dir / "train_emg.npy"
    train_labels_file = subject_dir / "train_labels.npy"
    emg_file = subject_dir / "emg.npy"
    labels_file = subject_dir / "labels.npy"
    stats_file = subject_dir / "stats.json"
    
    # Try to load split format first, then fall back to single format
    if train_emg_file.exists() and train_labels_file.exists():
        emg_data = np.load(train_emg_file)
        labels = np.load(train_labels_file)
        print(f"  Loaded train split data")
    elif emg_file.exists() and labels_file.exists():
        emg_data = np.load(emg_file)
        labels = np.load(labels_file)
        print(f"  Loaded full dataset")
    else:
        print(f"  ✗ Data files not found, skipped")
        return
    
    print(f"  Shape: {emg_data.shape}")
    print(f"  Labels: {labels.shape}")
    
    # Read statistics if available
    if stats_file.exists():
        with open(stats_file, 'r') as f:
            stats = json.load(f)
        print(f"  Config: {stats.get('config', 'N/A')}")
    
    # Create visualizations
    if output_dir:
        vis_dir = Path(output_dir) / subject_name
    else:
        vis_dir = subject_dir / "visualizations"
    
    print(f"  Generating visualizations...")
    
    # 1. Sample windows
    plot_sample_windows(emg_data, labels, subject_name, n_samples=n_samples, save_dir=vis_dir)
    
    # 2. Channel statistics
    plot_channel_statistics(emg_data, subject_name, save_dir=vis_dir)
    
    # 3. Class distribution
    plot_class_distribution(labels, subject_name, save_dir=vis_dir)
    
    print(f"  ✓ Visualizations saved to: {vis_dir}")


def main(args):
    """Main visualization function"""
    
    data_dir = Path(args.data_dir)
    
    print("="*80)
    print(" " * 20 + "NinaPro DB1 Data Visualization")
    print("="*80)
    
    print(f"\n[Configuration]")
    print(f"  Data directory: {data_dir}")
    print(f"  Output directory: {args.output_dir if args.output_dir else 'Same as data'}")
    print(f"  Samples per subject: {args.n_samples}")
    
    if not data_dir.exists():
        print(f"\n✗ Data directory not found: {data_dir}")
        return
    
    # Get all subject directories
    subject_dirs = sorted([d for d in data_dir.iterdir() if d.is_dir()])
    
    if args.subject:
        # Visualize only specified subject
        subject_dirs = [d for d in subject_dirs if d.name == args.subject]
        if not subject_dirs:
            print(f"\n✗ Subject '{args.subject}' not found")
            return
    else:
        # By default, visualize only first few subjects
        subject_dirs = subject_dirs[:args.max_subjects]
    
    print(f"\n[Visualizing {len(subject_dirs)} subjects]")
    
    for subject_dir in subject_dirs:
        visualize_subject(subject_dir, output_dir=args.output_dir, n_samples=args.n_samples)
    
    print(f"\n{'='*80}")
    print("✓ Visualization complete!")
    print(f"{'='*80}\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description='Visualize NinaPro DB1 processed data'
    )
    
    parser.add_argument(
        '--data_dir', 
        type=str, 
        required=True,
        help='Directory containing processed data'
    )
    parser.add_argument(
        '--output_dir', 
        type=str, 
        default=None,
        help='Output directory for visualizations (default: save in data_dir)'
    )
    parser.add_argument(
        '--subject', 
        type=str, 
        default=None,
        help='Specific subject to visualize (default: visualize first few)'
    )
    parser.add_argument(
        '--max_subjects', 
        type=int, 
        default=3,
        help='Maximum number of subjects to visualize (default: 3)'
    )
    parser.add_argument(
        '--n_samples', 
        type=int, 
        default=5,
        help='Number of sample windows per subject (default: 5)'
    )
    
    args = parser.parse_args()
    
    main(args)
