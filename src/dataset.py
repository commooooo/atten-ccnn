"""
Dataset loading and management for SSVEP-CNN.

This module provides:
- Loading .mat files from the 12JFPM_SSVEP dataset
- Organizing data by subject/trial/target
- PyTorch Dataset classes for training
- Data splitting for cross-validation
"""

import numpy as np
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Union
from scipy.io import loadmat
import torch
from torch.utils.data import Dataset, DataLoader

import sys
sys.path.append(str(Path(__file__).parent.parent))

from src.preprocessing import EEGPreprocessor, segment_eeg


def load_subject_data(filepath: Path) -> np.ndarray:
    """
    Load single subject's EEG data from .mat file.
    
    The 12JFPM_SSVEP dataset stores data in 4D array:
    (num_targets, num_channels, num_samples, num_trials)
    
    Args:
        filepath: Path to subject's .mat file
        
    Returns:
        EEG data array of shape (num_targets, num_channels, num_samples, num_trials)
    """
    mat_data = loadmat(str(filepath))
    eeg_data = mat_data['eeg']
    return eeg_data


def load_all_subjects(
    data_dir: Path,
    num_subjects: int = 10
) -> Dict[int, np.ndarray]:
    """
    Load EEG data for all subjects.
    
    Args:
        data_dir: Directory containing s1.mat, s2.mat, ...
        num_subjects: Number of subjects to load
        
    Returns:
        Dictionary mapping subject_id (1-indexed) to EEG data array
    """
    all_data = {}
    
    for subject_id in range(1, num_subjects + 1):
        filepath = data_dir / f"s{subject_id}.mat"
        
        if not filepath.exists():
            raise FileNotFoundError(f"Subject data not found: {filepath}")
        
        all_data[subject_id] = load_subject_data(filepath)
        
    return all_data


class SSVEPDataset(Dataset):
    """
    PyTorch Dataset for SSVEP classification.
    
    Handles preprocessing and provides (features, label) pairs.
    """
    
    def __init__(
        self,
        eeg_features: np.ndarray,
        labels: np.ndarray,
    ):
        """
        Initialize dataset.
        
        Args:

        """
        self.features = eeg_features
        self.labels = labels
       
    def __len__(self) -> int:
        return len(self.labels)
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Get single sample.
        
        Returns:
            features: Tensor of shape (num_channels, num_features)
            label: Scalar tensor
        """
        features = torch.from_numpy(self.features[idx]).float()
        label = torch.tensor(self.labels[idx], dtype=torch.long)
        return features, label


def prepare_subject_data(
    subject_eeg: np.ndarray,
    segment_length_sec: float,
    sampling_rate: int = 256,
    stimulus_onset_sample: int = 39
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Prepare single subject's data: extract segments and create labels.
    
    Args:
        subject_eeg: Shape (num_targets, num_channels, num_samples, num_trials)
        segment_length_sec: Segment length in seconds
        sampling_rate: Sampling rate in Hz
        stimulus_onset_sample: Stimulus onset sample index
        
    Returns:
        eeg_segments: Shape (num_targets * num_trials, num_channels, segment_samples)
        labels: Shape (num_targets * num_trials,)
    """
    num_targets, num_channels, num_samples, num_trials = subject_eeg.shape
    segment_samples = int(segment_length_sec * sampling_rate)

    # Allocate arrays
    total_samples = num_targets * num_trials
    eeg_segments = np.zeros(
        (total_samples, num_channels, segment_samples),
        dtype=np.float32
    )
    labels = np.zeros(total_samples, dtype=np.int64)
    
    # Extract segments
    sample_idx = 0
    for target_idx in range(num_targets):
        for trial_idx in range(num_trials):
            # Get single trial: (num_channels, num_samples)
            trial_data = subject_eeg[target_idx, :, :, trial_idx]
            
            # Extract segment from stimulus onset
            segment = segment_eeg(
                trial_data,
                segment_samples,
                onset_sample=stimulus_onset_sample
            )
            
            eeg_segments[sample_idx] = segment
            labels[sample_idx] = target_idx
            sample_idx += 1
    
    return eeg_segments, labels


def create_subject_independent_split(
    all_segments: np.ndarray,
    all_labels: np.ndarray,
    subject_indices: np.ndarray,
    test_subject_id: int
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    为被试独立 (Subject-Independent) 评估创建训练集和测试集划分。

    采用留一被试 (Leave-One-Subject-Out) 策略：将一个被试的数据作为测试集，
    其余所有被试的数据作为训练集。

    Args:
        all_segments (np.ndarray): 所有被试拼接后的 EEG 信号片段，形状为 (总样本数, 通道数, 时间点数)。
        all_labels (np.ndarray): 对应所有样本的标签，形状为 (总样本数,)。
        subject_indices (np.ndarray): 对应所有样本的被试 ID (1-indexed)，形状为 (总样本数,)。
        test_subject_id (int): 指定作为测试集的被试 ID。

    Returns:
        Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
            train_segments, train_labels, test_segments, test_labels
    """
    
    # 1. 确定测试集索引
    # 找出 subject_indices 中等于指定 test_subject_id 的所有索引
    test_indices = (subject_indices == test_subject_id)
    
    # 2. 确定训练集索引
    # 训练集是除测试集以外的所有样本
    train_indices = (subject_indices != test_subject_id)
    
    # 3. 划分数据
    
    # 训练集
    train_segments = all_segments[train_indices]
    train_labels = all_labels[train_indices]
    
    # 测试集 (留出的那个被试)
    test_segments = all_segments[test_indices]
    test_labels = all_labels[test_indices]
    
    return train_segments, train_labels, test_segments, test_labels


def create_subject_dependent_folds(
    subject_eeg: np.ndarray,
    segment_length_sec: float,
    preprocessor: EEGPreprocessor,
    num_folds: int = 10,
    sampling_rate: int = 256,
    stimulus_onset_sample: int = 39,
    channel_indices: Optional[List[int]] = None,
    random_seed: int = 42
) -> List[Tuple[SSVEPDataset, SSVEPDataset]]:
    """
    Create k-fold cross-validation splits for subject-dependent evaluation.
    
    Args:
        subject_eeg: Single subject's data (num_targets, num_channels, num_samples, num_trials)
        segment_length_sec: Segment length in seconds
        preprocessor: EEGPreprocessor instance
        num_folds: Number of CV folds
        sampling_rate: Sampling rate in Hz
        stimulus_onset_sample: Stimulus onset sample index
        channel_indices: Which channels to use
        random_seed: Random seed for reproducibility
        
    Returns:
        List of (train_dataset, test_dataset) tuples, one per fold
    """
    # Prepare all segments
    segments, labels = prepare_subject_data(
        subject_eeg,
        segment_length_sec,
        sampling_rate,
        stimulus_onset_sample
    )
    
    num_samples = len(labels)
    
    # Shuffle indices
    rng = np.random.RandomState(random_seed)
    indices = rng.permutation(num_samples)
    
    # Split into folds
    fold_size = num_samples // num_folds
    folds = []
    
    for fold_idx in range(num_folds):
        # Test indices for this fold
        test_start = fold_idx * fold_size
        test_end = (fold_idx + 1) * fold_size if fold_idx < num_folds - 1 else num_samples
        test_indices = indices[test_start:test_end]
        
        # Train indices: everything except test
        train_indices = np.concatenate([
            indices[:test_start],
            indices[test_end:]
        ])
        
        # Split data
        train_segments = segments[train_indices]
        train_labels = labels[train_indices]
        test_segments = segments[test_indices]
        test_labels = labels[test_indices]
        
        # Create datasets
        train_dataset = SSVEPDataset(
            train_segments, train_labels, preprocessor,
            segment_length_sec, sampling_rate, stimulus_onset_sample,
            channel_indices
        )
        
        test_dataset = SSVEPDataset(
            test_segments, test_labels, preprocessor,
            segment_length_sec, sampling_rate, stimulus_onset_sample,
            channel_indices
        )
        
        folds.append((train_dataset, test_dataset))
    
    return folds


def get_data_loader(
    dataset: SSVEPDataset,
    batch_size: int,
    shuffle: bool = True,
    num_workers: int = 0
) -> DataLoader:
    """
    Create DataLoader from dataset.
    
    Args:
        dataset: SSVEPDataset instance
        batch_size: Batch size
        shuffle: Whether to shuffle data
        num_workers: Number of worker processes (0 for Windows compatibility)
        
    Returns:
        DataLoader instance
    """
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=True
    )


if __name__ == "__main__":
    # Test dataset loading
    print("=== Dataset Module Test ===\n")
    
    # Check if data exists
    data_dir = Path("data/")
    
    if not data_dir.exists():
        print(f"Data directory not found: {data_dir}")
        print("Please download the dataset from:")
        print("https://github.com/mnakanishi/12JFPM_SSVEP")
        print("\nCreating dummy data for testing...")
        
        # Create dummy data for testing
        num_targets = 12
        num_channels = 8
        num_samples = 1114
        num_trials = 15
        
        dummy_eeg = np.random.randn(
            num_targets, num_channels, num_samples, num_trials
        ).astype(np.float32)
        
        print(f"Dummy EEG shape: {dummy_eeg.shape}")
        
    else:
        print(f"Loading data from: {data_dir}")
        
        # Load first subject
        subject_data = load_subject_data(data_dir / "12JFPM_SSVEP/s1.mat")
        print(f"Subject 1 EEG shape: {subject_data.shape}")
        print(f"  - Targets: {subject_data.shape[0]}")
        print(f"  - Channels: {subject_data.shape[1]}")
        print(f"  - Samples: {subject_data.shape[2]}")
        print(f"  - Trials: {subject_data.shape[3]}")
        
        dummy_eeg = subject_data
    
    # Test preprocessing integration
    print("\n=== Testing Data Pipeline ===")
    
    preprocessor = EEGPreprocessor(
        sampling_rate=256,
        filter_low=6.0,
        filter_high=80.0,
        n_fft=1024,
        feature_freq_low=6.0,
        feature_freq_high=80.0,
        feature_type="complex"
    )
    
    segment_length_sec = 1.0
    
    # Prepare segments
    segments, labels = prepare_subject_data(
        dummy_eeg,
        segment_length_sec=segment_length_sec,
        sampling_rate=256,
        stimulus_onset_sample=39
    )
    
    print(f"\nSegments shape: {segments.shape}")
    print(f"Labels shape: {labels.shape}")
    print(f"Unique labels: {np.unique(labels)}")
    
    # Test dataset creation
    print("\n=== Testing SSVEPDataset ===")
    
    # Use 3 channels (O1, Oz, O2)
    channel_indices = [5, 6, 7]
    
    dataset = SSVEPDataset(
        segments, labels
    )
    
    print(f"Dataset size: {len(dataset)}")
    
    features, label = dataset[0]
    print(f"Sample features shape: {features.shape}")
    print(f"Sample label: {label.item()}")
    
    # Test DataLoader
    print("\n=== Testing DataLoader ===")
    
    loader = get_data_loader(dataset, batch_size=32, shuffle=True)
    
    for batch_features, batch_labels in loader:
        print(f"Batch features shape: {batch_features.shape}")
        print(f"Batch labels shape: {batch_labels.shape}")
        break
    
    # Test cross-validation splits
    print("\n=== Testing Subject-Dependent Folds ===")
    
    folds = create_subject_dependent_folds(
        dummy_eeg,
        segment_length_sec=segment_length_sec,
        preprocessor=preprocessor,
        num_folds=10,
        channel_indices=channel_indices
    )
    
    print(f"Number of folds: {len(folds)}")
    train_ds, test_ds = folds[0]
    print(f"Fold 0 - Train size: {len(train_ds)}, Test size: {len(test_ds)}")
    
    print("\n=== All Tests Passed ===")