"""
Simplified training script for SSVEP-CNN.

Usage:
    python train.py --model atten-ccnn --strategy si --segment-length 1.0 --channels 5 6 7
    python train.py --model ccnn --strategy sd --segment-length 0.5
"""

import argparse
import json
import sys
from pathlib import Path
from datetime import datetime

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset

from config import config
from src.preprocessing import EEGPreprocessor
from src.dataset import load_all_subjects, prepare_subject_data, SSVEPDataset
from src.models.ccnn import CCNN
from src.models.atten_ccnn import AttenCCNN
from src.trainer import Trainer


def compute_itr(num_classes, accuracy, segment_length, gaze_shift=0.55):
    """Compute Information Transfer Rate (bits/min)."""
    P = max(0.001, min(0.999, accuracy))
    K = num_classes
    T = segment_length + gaze_shift
    itr = np.log2(K) + P * np.log2(P) + (1 - P) * np.log2((1 - P) / (K - 1))
    return max(0, itr * 60 / T)


def create_model(model_name, num_channels, num_features, num_classes=12):
    """Create model instance."""
    if model_name == "ccnn":
        return CCNN(
            num_channels=num_channels,
            num_features=num_features,
            num_classes=num_classes,
            num_filters=config.num_filters,
            conv2_kernel_width=config.conv2_kernel_width,
            fc_hidden_units=config.fc_hidden_units,
            dropout_rate=config.dropout_rate
        )
    elif model_name == "atten-ccnn":
        return AttenCCNN(
            num_channels=num_channels,
            num_features=num_features,
            num_classes=num_classes,
            num_filters=config.num_filters,
            conv2_kernel_width=config.conv2_kernel_width,
            fc_hidden_units=config.fc_hidden_units,
            dropout_rate=config.dropout_rate,
            se_reduction_ratio=config.se_reduction_ratio
        )
    else:
        raise ValueError(f"Unknown model: {model_name}")


def train_one_fold(model, train_loader, val_loader, device, epochs=None, patience=None, verbose=True):
    """Train model for one fold/subject. Returns trainer and history."""
    if epochs is None:
        epochs = config.num_epochs
    if patience is None:
        patience = config.patience

    trainer = Trainer(
        model=model,
        device=device,
        learning_rate=config.learning_rate,
        momentum=config.momentum,
        weight_decay=config.weight_decay,
        num_epochs=epochs,
        patience=patience
    )

    history = trainer.train(train_loader, val_loader, verbose=verbose)

    return trainer, history


def train_subject_independent(model_name, channels, segment_length, device, epochs=None, patience=None, verbose=True):
    """Leave-One-Subject-Out training."""
    print(f"\n{'='*60}")
    print(f"Subject-Independent: {model_name.upper()}")
    print(f"Segment: {segment_length}s, Channels: {channels}")
    print(f"{'='*60}\n")

    # Load all subjects
    all_data = load_all_subjects(config.data_dir, config.num_subjects)

    # Preprocess all data once
    preprocessor = EEGPreprocessor(
        sampling_rate=config.sampling_rate,
        filter_low=config.filter_low,
        filter_high=config.filter_high,
        n_fft=config.n_fft
    )

    # Prepare all segments
    all_segments = []
    all_labels = []
    subject_ids = []

    for sid, eeg in all_data.items():
        eeg_selected = eeg[:, channels, :, :]  # Select channels
        segs, labs = prepare_subject_data(
            eeg_selected,
            segment_length,
            config.sampling_rate,
            config.stimulus_onset_sample
        )
        all_segments.append(segs)
        all_labels.append(labs)
        subject_ids.append(np.full(len(labs), sid))

    all_segments = np.concatenate(all_segments)
    all_labels = np.concatenate(all_labels)
    subject_ids = np.concatenate(subject_ids)

    print("Preprocessing data...")
    features = preprocessor.process(all_segments)
    num_channels = features.shape[1]
    num_features = features.shape[2]
    print(f"Features shape: ({num_channels}, {num_features})")

    # LOSO Cross-validation
    accuracies = []

    for val_sid in range(1, config.num_subjects + 1):
        print(f"\n--- Validation Subject {val_sid} ---")

        # Split by subject: train on N-1, validate on 1
        val_mask = (subject_ids == val_sid)
        train_features = features[~val_mask].copy()
        train_labels = all_labels[~val_mask]
        val_features = features[val_mask].copy()
        val_labels = all_labels[val_mask]

        # Z-score normalization: compute stats on training set, apply to both train and val
        train_mean = train_features.mean(axis=(0, 2), keepdims=True)  # mean over samples and features, per channel
        train_std = train_features.std(axis=(0, 2), keepdims=True) + 1e-8
        train_features = (train_features - train_mean) / train_std
        val_features = (val_features - train_mean) / train_std  # use TRAINING stats

        # Create datasets
        train_ds = SSVEPDataset(train_features, train_labels)
        val_ds = SSVEPDataset(val_features, val_labels)

        # Create dataloaders
        train_loader = DataLoader(train_ds, batch_size=config.batch_size_si, shuffle=True)
        val_loader = DataLoader(val_ds, batch_size=config.batch_size_si, shuffle=False)

        # Train (early stopping on validation subject)
        model = create_model(model_name, num_channels, num_features, config.num_targets)
        model = model.to(device)

        trainer, history = train_one_fold(model, train_loader, val_loader, device, epochs=epochs, patience=patience, verbose=verbose)

        # Evaluate on validation subject
        val_results = trainer.validate(val_loader, return_predictions=True)
        val_acc = val_results['accuracy']

        print(f"Subject {val_sid}: {val_acc*100:.2f}%")
        accuracies.append(val_acc)

    # Summary
    mean_acc = np.mean(accuracies)
    std_acc = np.std(accuracies)
    itr = compute_itr(config.num_targets, mean_acc, segment_length)

    print(f"\n{'='*60}")
    print(f"LOSO CV Results:")
    print(f"Mean: {mean_acc*100:.2f}% ± {std_acc*100:.2f}%")
    print(f"ITR: {itr:.2f} bits/min")
    print(f"{'='*60}")

    return {
        'strategy': 'subject-independent',
        'model': model_name,
        'segment_length': segment_length,
        'channels': list(channels),
        'mean_accuracy': mean_acc,
        'std_accuracy': std_acc,
        'itr': itr,
        'per_subject': accuracies
    }


def train_subject_dependent(model_name, channels, segment_length, device, epochs=None, patience=None, verbose=True):
    """K-fold per-subject training."""
    print(f"\n{'='*60}")
    print(f"Subject-Dependent: {model_name.upper()}")
    print(f"Segment: {segment_length}s, Channels: {channels}, Folds: {config.num_folds}")
    print(f"{'='*60}\n")

    # Load all subjects
    all_data = load_all_subjects(config.data_dir, config.num_subjects)

    # Prepare preprocessor
    preprocessor = EEGPreprocessor(
        sampling_rate=config.sampling_rate,
        filter_low=config.filter_low,
        filter_high=config.filter_high,
        n_fft=config.n_fft
    )

    subject_means = []

    for sid, eeg in all_data.items():
        print(f"\n--- Subject {sid} ---")

        # Prepare data
        eeg_selected = eeg[:, channels, :, :]
        segs, labs = prepare_subject_data(
            eeg_selected,
            segment_length,
            config.sampling_rate,
            config.stimulus_onset_sample
        )

        # Preprocess
        features = preprocessor.process(segs)
        num_channels = features.shape[1]
        num_features = features.shape[2]

        # K-fold
        n = len(features)
        indices = np.random.permutation(n)
        fold_size = n // config.num_folds
        fold_accs = []

        for fold in range(config.num_folds):
            val_start = fold * fold_size
            val_end = (fold + 1) * fold_size if fold < config.num_folds - 1 else n
            val_idx = indices[val_start:val_end]
            train_idx = np.concatenate([indices[:val_start], indices[val_end:]])

            # Extract train and val data for this fold
            train_features_fold = features[train_idx].copy()
            train_labels_fold = labs[train_idx]
            val_features_fold = features[val_idx].copy()
            val_labels_fold = labs[val_idx]

            # Z-score normalization: compute stats on training fold, apply to both train and val
            train_mean = train_features_fold.mean(axis=(0, 2), keepdims=True)  # mean over samples and features, per channel
            train_std = train_features_fold.std(axis=(0, 2), keepdims=True) + 1e-8
            train_features_fold = (train_features_fold - train_mean) / train_std
            val_features_fold = (val_features_fold - train_mean) / train_std  # use TRAINING fold stats

            # Create datasets with normalized data
            train_ds_fold = SSVEPDataset(train_features_fold, train_labels_fold)
            val_ds_fold = SSVEPDataset(val_features_fold, val_labels_fold)

            train_loader = DataLoader(train_ds_fold, batch_size=config.batch_size_sd, shuffle=True)
            val_loader = DataLoader(val_ds_fold, batch_size=config.batch_size_sd, shuffle=False)

            # Train
            model = create_model(model_name, num_channels, num_features, config.num_targets)
            model = model.to(device)

            trainer, _ = train_one_fold(model, train_loader, val_loader, device, epochs=epochs, patience=patience, verbose=verbose)

            # Evaluate on validation fold (this is the "test" set in 10-fold CV)
            _, fold_acc = trainer.validate(val_loader)
            fold_accs.append(fold_acc)

            if verbose:
                print(f"  Fold {fold+1}/{config.num_folds}: {fold_acc*100:.2f}%")

        subj_mean = np.mean(fold_accs)
        subj_std = np.std(fold_accs)
        subject_means.append(subj_mean)
        print(f"Subject {sid}: {subj_mean*100:.2f}% ± {subj_std*100:.2f}%")

    # Grand summary
    grand_mean = np.mean(subject_means)
    grand_std = np.std(subject_means)
    itr = compute_itr(config.num_targets, grand_mean, segment_length)

    print(f"\n{'='*60}")
    print(f"SUBJECT-DEPENDENT 10-FOLD CV RESULTS:")
    print(f"Grand Mean: {grand_mean*100:.2f}% ± {grand_std*100:.2f}%")
    print(f"ITR: {itr:.2f} bits/min")
    print(f"{'='*60}")

    return {
        'strategy': 'subject-dependent',
        'model': model_name,
        'segment_length': segment_length,
        'channels': list(channels),
        'mean_accuracy': grand_mean,
        'std_accuracy': grand_std,
        'itr': itr,
        'per_subject': subject_means
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["ccnn", "atten-ccnn"], default="atten-ccnn")
    parser.add_argument("--strategy", choices=["si", "sd"], default="si")
    parser.add_argument("--segment-length", type=float, default=0.6)
    parser.add_argument("--channels", type=int, nargs="+", default=[5, 6, 7])
    parser.add_argument("--epochs", type=int, default=None,
                       help=f"Training epochs (default: {config.num_epochs_quick})")
    parser.add_argument("--patience", type=int, default=None,
                       help=f"Early stopping patience (default: {config.patience})")
    parser.add_argument("--verbose", action="store_true", default="true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    # Setup
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # Check data
    if not config.data_dir.exists():
        print(f"ERROR: Data not found at {config.data_dir}")
        print("Download from: https://github.com/mnakanishi/12JFPM_SSVEP")
        sys.exit(1)

    # Train
    channels = tuple(args.channels)

    if args.strategy == "si":
        results = train_subject_independent(args.model, channels, args.segment_length, device, args.epochs, args.patience, args.verbose)
    else:
        results = train_subject_dependent(args.model, channels, args.segment_length, device, args.epochs, args.patience, args.verbose)

    # Save results
    output_dir = Path("results")
    output_dir.mkdir(exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    ch_str = "-".join(map(str, args.channels))
    filename = f"{args.model}_{args.strategy}_{args.segment_length}s_ch{ch_str}_{timestamp}.json"

    with open(output_dir / filename, 'w') as f:
        json.dump(results, f, indent=2)

    print(f"\nResults saved to: {output_dir / filename}")


if __name__ == "__main__":
    main()
