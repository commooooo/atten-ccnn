"""
Simplified configuration for SSVEP-CNN project.
"""

from pathlib import Path


class Config:
    """Unified configuration with all hyperparameters."""

    # ========== Data ==========
    data_dir = Path("data/12JFPM_SSVEP")
    num_subjects = 10
    num_targets = 12
    num_trials = 15
    sampling_rate = 256
    stimulus_onset_sample = 39

    # ========== Preprocessing ==========
    filter_low = 6.0
    filter_high = 40.0
    filter_order = 4
    n_fft = 1024

    # ========== Model ==========
    num_filters = 32
    conv2_kernel_width = 20
    fc_hidden_units = 144
    dropout_rate = 0.25
    se_reduction_ratio = 16

    # ========== Training ==========
    learning_rate = 0.001
    momentum = 0.9
    weight_decay = 0.001

    # Epochs configuration
    num_epochs = 120           # Full training epochs
    num_epochs_quick = 20      # Quick training for experiments
    patience = 20              # Early stopping patience

    batch_size_si = 256
    batch_size_sd = 16
    num_folds = 10
    random_seed = 42

    # ========== Evaluation ==========
    gaze_shift_time = 0.55


# Default instance
config = Config()


if __name__ == "__main__":
    print("=== Config ===")
    print(f"Data dir: {config.data_dir}")
    print(f"Subjects: {config.num_subjects}, Targets: {config.num_targets}")
    print(f"Filter: {config.filter_low}-{config.filter_high} Hz")
    print(f"Model: {config.num_filters} filters, dropout={config.dropout_rate}")
    print(f"Training: lr={config.learning_rate}, epochs={config.num_epochs}")