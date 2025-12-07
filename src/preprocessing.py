"""
Signal preprocessing for SSVEP-CNN.

This module provides:
- Bandpass filtering (Butterworth)
- FFT-based feature extraction (complex spectrum)
"""

import numpy as np
from scipy import signal
from typing import Tuple


def create_bandpass_filter(
    low_freq: float,
    high_freq: float,
    sampling_rate: int,
    order: int = 4
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Create Butterworth bandpass filter coefficients.
    
    Args:
        low_freq: Lower cutoff frequency (Hz)
        high_freq: Upper cutoff frequency (Hz)
        sampling_rate: Sampling rate (Hz)
        order: Filter order
        
    Returns:
        b, a: Filter coefficients for scipy.signal.filtfilt
    """
    nyquist = sampling_rate / 2.0
    low_normalized = low_freq / nyquist
    high_normalized = high_freq / nyquist
    
    b, a = signal.butter(order, [low_normalized, high_normalized], btype='band')
    return b, a


def apply_bandpass_filter(
    eeg_data: np.ndarray,
    b: np.ndarray,
    a: np.ndarray,
    axis: int = -1
) -> np.ndarray:
    """
    Apply bandpass filter to EEG data using zero-phase filtering.
    
    Args:
        eeg_data: EEG signals, can be any shape
        b, a: Filter coefficients from create_bandpass_filter
        axis: Axis along which to filter (time axis)
        
    Returns:
        Filtered EEG data with same shape as input
    """
    return signal.filtfilt(b, a, eeg_data, axis=axis)


def extract_complex_spectrum(
    eeg_segment: np.ndarray,
    sampling_rate: int,
    n_fft: int,
    freq_low: float,
    freq_high: float
) -> np.ndarray:
    """
    Extract complex spectrum features from EEG segment.

    Args:
        eeg_segment: EEG data of shape (N, num_channels, num_samples) or (num_channels, num_samples)
        sampling_rate: Sampling rate (Hz)
        n_fft: Number of FFT points (use zero-padding if > num_samples)
        freq_low: Lower frequency bound for feature extraction (Hz)
        freq_high: Upper frequency bound for feature extraction (Hz)

    Returns:
        Complex spectrum features
        - If input is 3D: shape (N, num_channels, num_features)
        - If input is 2D: shape (num_channels, num_features)
        where num_features = 2 * num_freq_bins (real and imaginary concatenated)
    """
    # Compute FFT with zero-padding
    spectrum = np.fft.fft(eeg_segment, n=n_fft, axis=-1)

    # Find indices for frequency range of interest
    freq_bins = np.fft.fftfreq(n_fft, d=1.0/sampling_rate)
    freq_mask = (freq_bins >= freq_low) & (freq_bins <= freq_high)

    # Extract frequency components in range
    spectrum_selected = spectrum[..., freq_mask]

    # Concatenate real and imaginary parts: [Re, Im]
    real_part = np.real(spectrum_selected)
    imag_part = np.imag(spectrum_selected)
    complex_features = np.concatenate([real_part, imag_part], axis=-1)

    return complex_features


def extract_magnitude_spectrum(
    eeg_segment: np.ndarray,
    sampling_rate: int,
    n_fft: int,
    freq_low: float,
    freq_high: float
) -> np.ndarray:
    """
    Extract magnitude spectrum features from EEG segment.
    
    This is the baseline method that discards phase information.
    
    Args:
        eeg_segment: EEG data of shape (num_channels, num_samples)
        sampling_rate: Sampling rate (Hz)
        n_fft: Number of FFT points
        freq_low: Lower frequency bound (Hz)
        freq_high: Upper frequency bound (Hz)
        
    Returns:
        Magnitude spectrum features of shape (num_channels, num_freq_bins)
    """
    num_channels, num_samples = eeg_segment.shape
    
    # Compute FFT with zero-padding
    spectrum = np.fft.fft(eeg_segment, n=n_fft, axis=1)
    
    # Frequency bins
    freq_bins = np.fft.fftfreq(n_fft, d=1.0/sampling_rate)
    freq_mask = (freq_bins >= freq_low) & (freq_bins <= freq_high)
    
    # Extract magnitude in frequency range
    spectrum_selected = spectrum[:, freq_mask]
    magnitude_features = np.abs(spectrum_selected)
    
    return magnitude_features


def segment_eeg(
    eeg_trial: np.ndarray,
    segment_length_samples: int,
    onset_sample: int = 0
) -> np.ndarray:
    """
    Extract a segment from EEG trial starting from stimulus onset.
    
    Args:
        eeg_trial: Single trial EEG data of shape (num_channels, total_samples)
        segment_length_samples: Number of samples to extract
        onset_sample: Sample index of stimulus onset
        
    Returns:
        EEG segment of shape (num_channels, segment_length_samples)
    """
    return eeg_trial[:, onset_sample:onset_sample + segment_length_samples]


def compute_num_freq_bins(
    sampling_rate: int,
    n_fft: int,
    freq_low: float,
    freq_high: float
) -> int:
    """
    Compute the number of frequency bins in the specified range.
    
    Useful for determining model input dimensions.
    
    Args:
        sampling_rate: Sampling rate (Hz)
        n_fft: Number of FFT points
        freq_low: Lower frequency bound (Hz)
        freq_high: Upper frequency bound (Hz)
        
    Returns:
        Number of frequency bins in [freq_low, freq_high]
    """
    freq_bins = np.fft.fftfreq(n_fft, d=1.0/sampling_rate)
    freq_mask = (freq_bins >= freq_low) & (freq_bins <= freq_high)
    return np.sum(freq_mask)


class EEGPreprocessor:
    """
    Complete preprocessing pipeline for SSVEP EEG data.
    
    Usage:
        preprocessor = EEGPreprocessor(config.preprocessing, config.data)
        features = preprocessor.process(eeg_segment)
    """
    
    def __init__(
        self,
        sampling_rate: int = 256,
        filter_low: float = 6.0,
        filter_high: float = 80.0,
        filter_order: int = 4,
        n_fft: int = 1024
    ):
        """
        Initialize preprocessor with parameters.

        Args:
            sampling_rate: EEG sampling rate (Hz)
            filter_low: Bandpass filter lower cutoff (Hz)
            filter_high: Bandpass filter upper cutoff (Hz)
            filter_order: Butterworth filter order
            n_fft: FFT points for frequency analysis
        """
        self.sampling_rate = sampling_rate
        self.n_fft = n_fft
        self.freq_low = filter_low
        self.freq_high = filter_high

        # Create filter coefficients
        self.filter_b, self.filter_a = create_bandpass_filter(
            filter_low, filter_high, sampling_rate, filter_order
        )

        # Compute output dimensions (complex spectrum = real + imag)
        self.num_freq_bins = compute_num_freq_bins(
            sampling_rate, n_fft, filter_low, filter_high
        )
        self.num_features = self.num_freq_bins * 2
    
    def filter(self, eeg_data: np.ndarray) -> np.ndarray:
        """Apply bandpass filter to EEG data."""
        return apply_bandpass_filter(eeg_data, self.filter_b, self.filter_a)
    
    def extract_features(self, eeg_segment: np.ndarray) -> np.ndarray:
        """
        Extract frequency-domain features from EEG segment.

        Args:
            eeg_segment: Shape (N, num_channels, num_samples) or (num_channels, num_samples)

        Returns:
            Features of same batch shape with complex spectrum features
        """
        return extract_complex_spectrum(
            eeg_segment,
            self.sampling_rate,
            self.n_fft,
            self.freq_low,
            self.freq_high
        )
    
    def process(self, eeg_segment: np.ndarray) -> np.ndarray:
        """
        Complete preprocessing: filter then extract features.

        Args:
            eeg_segment: Raw EEG, shape (N, num_channels, num_samples) or (num_channels, num_samples)

        Returns:
            Features of same batch shape: (N, num_channels, num_features) or (num_channels, num_features)
        """
        filtered = self.filter(eeg_segment)
        features = self.extract_features(filtered)
        return features.astype(np.float32)
    
    def get_input_shape(self, num_channels: int) -> Tuple[int, int]:
        """
        Get the shape of preprocessor output for model input specification.
        
        Args:
            num_channels: Number of EEG channels
            
        Returns:
            (num_channels, num_features) tuple
        """
        return (num_channels, self.num_features)


if __name__ == "__main__":
    # Test preprocessing pipeline
    print("=== Preprocessing Module Test ===\n")
    
    # Simulate 1-second, 3-channel EEG at 256 Hz
    sampling_rate = 256
    duration = 1.0
    num_channels = 3
    num_samples = int(sampling_rate * duration)
    
    # Create test signal: sum of sinusoids at SSVEP frequencies
    t = np.arange(num_samples) / sampling_rate
    test_frequencies = [10.0, 12.0, 14.0]  # Hz
    
    eeg_data = np.zeros((num_channels, num_samples))
    for i, freq in enumerate(test_frequencies):
        eeg_data[i] = np.sin(2 * np.pi * freq * t)
    
    # Add some noise
    eeg_data += 0.1 * np.random.randn(num_channels, num_samples)
    
    print(f"Input EEG shape: {eeg_data.shape}")
    print(f"Sampling rate: {sampling_rate} Hz")
    print(f"Duration: {duration} s")
    
    # Test preprocessor
    preprocessor = EEGPreprocessor(
        sampling_rate=sampling_rate,
        filter_low=6.0,
        filter_high=80.0,
        n_fft=1024
    )
    
    print(f"\nFFT points: {preprocessor.n_fft}")
    print(f"Frequency resolution: {sampling_rate / preprocessor.n_fft:.4f} Hz")
    print(f"Frequency bins in range: {preprocessor.num_freq_bins}")
    print(f"Feature dimension: {preprocessor.num_features} (complex = 2 × freq_bins)")
    
    # Process
    features = preprocessor.process(eeg_data)
    print(f"\nOutput features shape: {features.shape}")
    print(f"Expected shape: {preprocessor.get_input_shape(num_channels)}")
    
    # Verify frequency peaks
    print("\n=== Frequency Peak Verification ===")
    magnitude = np.sqrt(features[:, :preprocessor.num_freq_bins]**2 + 
                        features[:, preprocessor.num_freq_bins:]**2)
    freq_axis = np.linspace(6.0, 80.0, preprocessor.num_freq_bins)
    
    for ch in range(num_channels):
        peak_idx = np.argmax(magnitude[ch])
        peak_freq = freq_axis[peak_idx]
        print(f"Channel {ch}: Peak at {peak_freq:.2f} Hz (expected: {test_frequencies[ch]} Hz)")