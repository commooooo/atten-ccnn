"""
Evaluation metrics and visualization for SSVEP-CNN.

This module provides:
- Classification accuracy computation
- Information Transfer Rate (ITR) calculation
- Confusion matrix generation
- Results visualization and plotting
- Statistical comparison between models
"""

import numpy as np
import matplotlib.pyplot as plt
from typing import Dict, List, Tuple, Optional, Union
from pathlib import Path
from sklearn.metrics import confusion_matrix, classification_report
import json


def compute_accuracy(predictions: np.ndarray, true_labels: np.ndarray) -> float:
    """
    Compute classification accuracy.
    
    Args:
        predictions: Predicted labels
        true_labels: Ground truth labels
        
    Returns:
        Accuracy as a float between 0 and 1
    """
    return np.mean(predictions == true_labels)


def compute_itr(
    num_classes: int,
    accuracy: float,
    trial_time: float,
    gaze_shift_time: float = 0.55
) -> float:
    """
    Compute Information Transfer Rate (ITR) in bits per minute.
    
    Formula:
        ITR = 60 / T * [log2(K) + P*log2(P) + (1-P)*log2((1-P)/(K-1))]
    
    where:
        K = number of classes
        P = accuracy (probability of correct classification)
        T = trial time + gaze shift time
    
    Reference:
        Chen, X., et al. (2015). Filter bank canonical correlation analysis 
        for implementing a high-speed SSVEP-based brain-computer interface.
    
    Args:
        num_classes: Number of classification targets (K)
        accuracy: Classification accuracy (P), between 0 and 1
        trial_time: Duration of EEG segment in seconds
        gaze_shift_time: Time for gaze shifting between trials (default: 0.55s)
        
    Returns:
        ITR in bits per minute
    """
    K = num_classes
    P = accuracy
    T = trial_time + gaze_shift_time
    
    # Handle edge cases
    if P <= 0:
        return 0.0
    if P >= 1:
        P = 0.9999  # Avoid log(0)
    if K <= 1:
        return 0.0
    
    # ITR formula
    itr = np.log2(K) + P * np.log2(P) + (1 - P) * np.log2((1 - P) / (K - 1))
    itr = itr * 60 / T  # Convert to bits per minute
    
    return max(0.0, itr)  # ITR should be non-negative


def compute_confusion_matrix(
    predictions: np.ndarray,
    true_labels: np.ndarray,
    normalize: bool = False
) -> np.ndarray:
    """
    Compute confusion matrix.
    
    Args:
        predictions: Predicted labels
        true_labels: Ground truth labels
        normalize: Whether to normalize by row (true labels)
        
    Returns:
        Confusion matrix as 2D numpy array
    """
    cm = confusion_matrix(true_labels, predictions)
    
    if normalize:
        cm = cm.astype(float) / cm.sum(axis=1, keepdims=True)
    
    return cm


def get_classification_report(
    predictions: np.ndarray,
    true_labels: np.ndarray,
    target_names: Optional[List[str]] = None
) -> str:
    """
    Generate classification report with per-class metrics.
    
    Args:
        predictions: Predicted labels
        true_labels: Ground truth labels
        target_names: Optional names for each class
        
    Returns:
        Formatted classification report string
    """
    return classification_report(
        true_labels, predictions, 
        target_names=target_names,
        digits=4
    )


class ResultsAnalyzer:
    """
    Analyze and visualize experiment results.
    """
    
    def __init__(
        self,
        num_classes: int = 12,
        stimulus_frequencies: Optional[Tuple[float, ...]] = None,
        gaze_shift_time: float = 0.55
    ):
        """
        Initialize analyzer.
        
        Args:
            num_classes: Number of SSVEP targets
            stimulus_frequencies: Frequencies of each target (for labeling)
            gaze_shift_time: Gaze shift time for ITR calculation
        """
        self.num_classes = num_classes
        self.gaze_shift_time = gaze_shift_time
        
        if stimulus_frequencies is None:
            # Default 12-class frequencies from dataset
            self.stimulus_frequencies = (
                9.25, 11.25, 13.25,
                9.75, 11.75, 13.75,
                10.25, 12.25, 14.25,
                10.75, 12.75, 14.75
            )
        else:
            self.stimulus_frequencies = stimulus_frequencies
    
    def analyze_subject_independent_results(
        self,
        results: Dict[int, Dict],
        segment_length: float
    ) -> Dict:
        """
        Analyze subject-independent experiment results.
        
        Args:
            results: Dictionary from train_subject_independent()
            segment_length: Segment length in seconds
            
        Returns:
            Summary statistics dictionary
        """
        accuracies = []
        itrs = []
        all_predictions = []
        all_labels = []
        
        for subject_id, subject_results in results.items():
            acc = subject_results['test_accuracy']
            accuracies.append(acc)
            itrs.append(compute_itr(
                self.num_classes, acc, segment_length, self.gaze_shift_time
            ))
            all_predictions.extend(subject_results['predictions'])
            all_labels.extend(subject_results['true_labels'])
        
        all_predictions = np.array(all_predictions)
        all_labels = np.array(all_labels)
        
        summary = {
            'strategy': 'subject-independent',
            'segment_length': segment_length,
            'num_subjects': len(results),
            'per_subject_accuracy': {sid: results[sid]['test_accuracy'] 
                                     for sid in results},
            'mean_accuracy': np.mean(accuracies),
            'std_accuracy': np.std(accuracies),
            'min_accuracy': np.min(accuracies),
            'max_accuracy': np.max(accuracies),
            'mean_itr': np.mean(itrs),
            'std_itr': np.std(itrs),
            'overall_accuracy': compute_accuracy(all_predictions, all_labels),
            'confusion_matrix': compute_confusion_matrix(all_predictions, all_labels)
        }
        
        return summary
    
    def analyze_subject_dependent_results(
        self,
        results: Dict[int, Dict],
        segment_length: float
    ) -> Dict:
        """
        Analyze subject-dependent experiment results.
        
        Args:
            results: Dictionary from train_all_subjects_dependent()
            segment_length: Segment length in seconds
            
        Returns:
            Summary statistics dictionary
        """
        subject_means = []
        subject_stds = []
        all_fold_accs = []
        
        for subject_id, subject_results in results.items():
            subject_means.append(subject_results['mean_accuracy'])
            subject_stds.append(subject_results['std_accuracy'])
            all_fold_accs.extend(subject_results['all_accuracies'])
        
        grand_mean = np.mean(subject_means)
        itr = compute_itr(self.num_classes, grand_mean, segment_length, self.gaze_shift_time)
        
        summary = {
            'strategy': 'subject-dependent',
            'segment_length': segment_length,
            'num_subjects': len(results),
            'per_subject_mean_accuracy': {sid: results[sid]['mean_accuracy'] 
                                          for sid in results},
            'per_subject_std_accuracy': {sid: results[sid]['std_accuracy'] 
                                         for sid in results},
            'grand_mean_accuracy': grand_mean,
            'grand_std_accuracy': np.std(subject_means),
            'min_subject_mean': np.min(subject_means),
            'max_subject_mean': np.max(subject_means),
            'mean_itr': itr,
            'all_fold_accuracies': all_fold_accs
        }
        
        return summary
    
    def compare_models(
        self,
        results_dict: Dict[str, Dict],
        segment_lengths: List[float]
    ) -> Dict:
        """
        Compare multiple models across different segment lengths.
        
        Args:
            results_dict: {model_name: {segment_length: results}}
            segment_lengths: List of segment lengths evaluated
            
        Returns:
            Comparison summary
        """
        comparison = {
            'segment_lengths': segment_lengths,
            'models': {}
        }
        
        for model_name, length_results in results_dict.items():
            model_summary = {
                'accuracies': [],
                'itrs': []
            }
            
            for seg_len in segment_lengths:
                if seg_len in length_results:
                    acc = length_results[seg_len].get('mean_accuracy', 
                          length_results[seg_len].get('grand_mean_accuracy', 0))
                    itr = compute_itr(self.num_classes, acc, seg_len, self.gaze_shift_time)
                    model_summary['accuracies'].append(acc)
                    model_summary['itrs'].append(itr)
                else:
                    model_summary['accuracies'].append(None)
                    model_summary['itrs'].append(None)
            
            comparison['models'][model_name] = model_summary
        
        return comparison


class ResultsPlotter:
    """
    Visualization utilities for experiment results.
    """
    
    def __init__(self, save_dir: Optional[Path] = None):
        """
        Initialize plotter.
        
        Args:
            save_dir: Directory to save figures (None = don't save)
        """
        self.save_dir = Path(save_dir) if save_dir else None
        if self.save_dir:
            self.save_dir.mkdir(parents=True, exist_ok=True)
        
        # Set style
        plt.style.use('seaborn-v0_8-whitegrid')
    
    def plot_accuracy_comparison(
        self,
        comparison: Dict,
        title: str = "Model Comparison: Accuracy vs Data Length",
        save_name: Optional[str] = None
    ):
        """
        Plot accuracy comparison across segment lengths.
        
        Args:
            comparison: Output from ResultsAnalyzer.compare_models()
            title: Plot title
            save_name: Filename to save (without extension)
        """
        fig, ax = plt.subplots(figsize=(10, 6))
        
        segment_lengths = comparison['segment_lengths']
        
        for model_name, model_data in comparison['models'].items():
            accuracies = [a * 100 if a is not None else None 
                         for a in model_data['accuracies']]
            ax.plot(segment_lengths, accuracies, 'o-', label=model_name, linewidth=2, markersize=8)
        
        ax.set_xlabel('Data Length (s)', fontsize=12)
        ax.set_ylabel('Accuracy (%)', fontsize=12)
        ax.set_title(title, fontsize=14)
        ax.legend(loc='lower right', fontsize=10)
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_name and self.save_dir:
            plt.savefig(self.save_dir / f"{save_name}.png", dpi=150, bbox_inches='tight')
        
        plt.show()
    
    def plot_itr_comparison(
        self,
        comparison: Dict,
        title: str = "Model Comparison: ITR vs Data Length",
        save_name: Optional[str] = None
    ):
        """
        Plot ITR comparison across segment lengths.
        
        Args:
            comparison: Output from ResultsAnalyzer.compare_models()
            title: Plot title
            save_name: Filename to save
        """
        fig, ax = plt.subplots(figsize=(10, 6))
        
        segment_lengths = comparison['segment_lengths']
        
        for model_name, model_data in comparison['models'].items():
            itrs = model_data['itrs']
            ax.plot(segment_lengths, itrs, 'o-', label=model_name, linewidth=2, markersize=8)
        
        ax.set_xlabel('Data Length (s)', fontsize=12)
        ax.set_ylabel('ITR (bits/min)', fontsize=12)
        ax.set_title(title, fontsize=14)
        ax.legend(loc='upper right', fontsize=10)
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_name and self.save_dir:
            plt.savefig(self.save_dir / f"{save_name}.png", dpi=150, bbox_inches='tight')
        
        plt.show()
    
    def plot_confusion_matrix(
        self,
        cm: np.ndarray,
        class_names: Optional[List[str]] = None,
        title: str = "Confusion Matrix",
        normalize: bool = True,
        save_name: Optional[str] = None
    ):
        """
        Plot confusion matrix heatmap.
        
        Args:
            cm: Confusion matrix array
            class_names: Names for each class
            title: Plot title
            normalize: Whether to normalize the matrix
            save_name: Filename to save
        """
        if normalize:
            cm = cm.astype(float) / cm.sum(axis=1, keepdims=True)
        
        fig, ax = plt.subplots(figsize=(10, 8))
        
        im = ax.imshow(cm, interpolation='nearest', cmap='Blues')
        ax.figure.colorbar(im, ax=ax)
        
        if class_names is None:
            class_names = [str(i) for i in range(cm.shape[0])]
        
        ax.set(
            xticks=np.arange(cm.shape[1]),
            yticks=np.arange(cm.shape[0]),
            xticklabels=class_names,
            yticklabels=class_names,
            title=title,
            ylabel='True Label',
            xlabel='Predicted Label'
        )
        
        plt.setp(ax.get_xticklabels(), rotation=45, ha='right', rotation_mode='anchor')
        
        # Add text annotations
        fmt = '.2f' if normalize else 'd'
        thresh = cm.max() / 2.
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                ax.text(j, i, format(cm[i, j], fmt),
                       ha='center', va='center',
                       color='white' if cm[i, j] > thresh else 'black',
                       fontsize=8)
        
        plt.tight_layout()
        
        if save_name and self.save_dir:
            plt.savefig(self.save_dir / f"{save_name}.png", dpi=150, bbox_inches='tight')
        
        plt.show()
    
    def plot_subject_accuracy_bar(
        self,
        per_subject_accuracy: Dict[int, float],
        title: str = "Per-Subject Accuracy",
        save_name: Optional[str] = None
    ):
        """
        Plot bar chart of per-subject accuracy.
        
        Args:
            per_subject_accuracy: {subject_id: accuracy}
            title: Plot title
            save_name: Filename to save
        """
        fig, ax = plt.subplots(figsize=(10, 6))
        
        subjects = list(per_subject_accuracy.keys())
        accuracies = [per_subject_accuracy[s] * 100 for s in subjects]
        
        bars = ax.bar(range(len(subjects)), accuracies, color='steelblue', edgecolor='black')
        
        # Add mean line
        mean_acc = np.mean(accuracies)
        ax.axhline(y=mean_acc, color='red', linestyle='--', linewidth=2, label=f'Mean: {mean_acc:.1f}%')
        
        ax.set_xlabel('Subject', fontsize=12)
        ax.set_ylabel('Accuracy (%)', fontsize=12)
        ax.set_title(title, fontsize=14)
        ax.set_xticks(range(len(subjects)))
        ax.set_xticklabels([f'S{s}' for s in subjects])
        ax.legend(loc='lower right')
        
        # Add value labels on bars
        for bar, acc in zip(bars, accuracies):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
                   f'{acc:.1f}', ha='center', va='bottom', fontsize=9)
        
        plt.tight_layout()
        
        if save_name and self.save_dir:
            plt.savefig(self.save_dir / f"{save_name}.png", dpi=150, bbox_inches='tight')
        
        plt.show()
    
    def plot_training_history(
        self,
        history: Dict[str, List[float]],
        title: str = "Training History",
        save_name: Optional[str] = None
    ):
        """
        Plot training and validation curves.
        
        Args:
            history: Training history dictionary
            title: Plot title
            save_name: Filename to save
        """
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        
        epochs = range(1, len(history['train_loss']) + 1)
        
        # Loss plot
        axes[0].plot(epochs, history['train_loss'], 'b-', label='Train Loss', linewidth=2)
        if 'val_loss' in history and history['val_loss']:
            axes[0].plot(epochs, history['val_loss'], 'r-', label='Val Loss', linewidth=2)
        axes[0].set_xlabel('Epoch', fontsize=12)
        axes[0].set_ylabel('Loss', fontsize=12)
        axes[0].set_title('Loss Curve', fontsize=12)
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)
        
        # Accuracy plot
        train_acc = [a * 100 for a in history['train_acc']]
        axes[1].plot(epochs, train_acc, 'b-', label='Train Acc', linewidth=2)
        if 'val_acc' in history and history['val_acc']:
            val_acc = [a * 100 for a in history['val_acc']]
            axes[1].plot(epochs, val_acc, 'r-', label='Val Acc', linewidth=2)
        axes[1].set_xlabel('Epoch', fontsize=12)
        axes[1].set_ylabel('Accuracy (%)', fontsize=12)
        axes[1].set_title('Accuracy Curve', fontsize=12)
        axes[1].legend()
        axes[1].grid(True, alpha=0.3)
        
        fig.suptitle(title, fontsize=14)
        plt.tight_layout()
        
        if save_name and self.save_dir:
            plt.savefig(self.save_dir / f"{save_name}.png", dpi=150, bbox_inches='tight')
        
        plt.show()


def save_results(results: Dict, filepath: Path):
    """
    Save results to JSON file.
    
    Note: numpy arrays are converted to lists for JSON serialization.
    
    Args:
        results: Results dictionary
        filepath: Path to save file
    """
    def convert_to_serializable(obj):
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, np.integer):
            return int(obj)
        elif isinstance(obj, np.floating):
            return float(obj)
        elif isinstance(obj, dict):
            return {k: convert_to_serializable(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [convert_to_serializable(item) for item in obj]
        return obj
    
    serializable_results = convert_to_serializable(results)
    
    with open(filepath, 'w') as f:
        json.dump(serializable_results, f, indent=2)


def load_results(filepath: Path) -> Dict:
    """
    Load results from JSON file.
    
    Args:
        filepath: Path to results file
        
    Returns:
        Results dictionary
    """
    with open(filepath, 'r') as f:
        return json.load(f)


if __name__ == "__main__":
    print("=== Evaluator Module Test ===\n")
    
    # Test ITR calculation
    print("--- ITR Calculation Test ---")
    test_cases = [
        (12, 0.5, 1.0),   # 50% accuracy, 1s window
        (12, 0.8, 1.0),   # 80% accuracy, 1s window
        (12, 0.9, 0.5),   # 90% accuracy, 0.5s window
        (12, 0.95, 1.0),  # 95% accuracy, 1s window
    ]
    
    for num_classes, accuracy, trial_time in test_cases:
        itr = compute_itr(num_classes, accuracy, trial_time)
        print(f"K={num_classes}, P={accuracy:.0%}, T={trial_time}s → ITR={itr:.2f} bits/min")
    
    # Test confusion matrix
    print("\n--- Confusion Matrix Test ---")
    np.random.seed(42)
    true_labels = np.random.randint(0, 12, 100)
    # Simulate 80% correct predictions
    predictions = true_labels.copy()
    flip_idx = np.random.choice(100, 20, replace=False)
    predictions[flip_idx] = np.random.randint(0, 12, 20)
    
    accuracy = compute_accuracy(predictions, true_labels)
    print(f"Accuracy: {accuracy*100:.1f}%")
    
    cm = compute_confusion_matrix(predictions, true_labels)
    print(f"Confusion matrix shape: {cm.shape}")
    
    # Test ResultsAnalyzer
    print("\n--- ResultsAnalyzer Test ---")
    analyzer = ResultsAnalyzer(num_classes=12)
    
    # Simulate subject-independent results
    mock_results = {}
    for sid in range(1, 11):
        acc = 0.6 + np.random.random() * 0.3  # Random accuracy 60-90%
        mock_results[sid] = {
            'test_accuracy': acc,
            'predictions': np.random.randint(0, 12, 50),
            'true_labels': np.random.randint(0, 12, 50)
        }
    
    summary = analyzer.analyze_subject_independent_results(mock_results, segment_length=1.0)
    print(f"Mean accuracy: {summary['mean_accuracy']*100:.2f}%")
    print(f"Mean ITR: {summary['mean_itr']:.2f} bits/min")
    
    print("\n=== All Tests Passed ===")