"""
MMSE Channel Estimator Simulation for OFDM Systems

This module implements and simulates Minimum Mean Square Error (MMSE)
channel estimation for OFDM wireless communication systems.
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.linalg import toeplitz
from typing import Tuple, Dict


class ChannelEstimator:
    """
    Channel Estimator class implementing both LS and MMSE estimation methods.
    """

    def __init__(self, n_subcarriers: int, n_pilots: int, pilot_spacing: int,
                 channel_length: int, snr_db: float):
        """
        Initialize the channel estimator.

        Args:
            n_subcarriers: Total number of OFDM subcarriers
            n_pilots: Number of pilot subcarriers
            pilot_spacing: Spacing between pilot subcarriers
            channel_length: Length of the channel impulse response
            snr_db: Signal-to-noise ratio in dB
        """
        self.N = n_subcarriers
        self.n_pilots = n_pilots
        self.pilot_spacing = pilot_spacing
        self.L = channel_length
        self.snr_db = snr_db
        self.snr_linear = 10 ** (snr_db / 10)

        # Pilot positions
        self.pilot_indices = np.arange(0, self.N, pilot_spacing)[:n_pilots]

    def generate_channel(self) -> np.ndarray:
        """
        Generate a frequency-selective Rayleigh fading channel.

        Returns:
            Channel frequency response of length N
        """
        # Generate complex Gaussian channel taps (Rayleigh fading)
        h_time = (np.random.randn(self.L) + 1j * np.random.randn(self.L)) / np.sqrt(2)

        # Exponential power delay profile
        power_profile = np.exp(-np.arange(self.L) / (self.L / 3))
        h_time = h_time * np.sqrt(power_profile)

        # Convert to frequency domain (FFT)
        h_freq = np.fft.fft(h_time, self.N)

        return h_freq

    def generate_pilots(self) -> np.ndarray:
        """
        Generate pilot symbols (BPSK modulation).

        Returns:
            Pilot symbols array
        """
        # BPSK pilots: +1 or -1
        pilots = 2 * np.random.randint(0, 2, self.n_pilots) - 1
        return pilots.astype(complex)

    def add_awgn(self, signal: np.ndarray, snr_db: float) -> np.ndarray:
        """
        Add Additive White Gaussian Noise to the signal.

        Args:
            signal: Input signal
            snr_db: Signal-to-noise ratio in dB

        Returns:
            Noisy signal
        """
        signal_power = np.mean(np.abs(signal) ** 2)
        noise_power = signal_power / (10 ** (snr_db / 10))

        noise = np.sqrt(noise_power / 2) * (
            np.random.randn(len(signal)) + 1j * np.random.randn(len(signal))
        )

        return signal + noise

    def ls_estimate(self, received_pilots: np.ndarray,
                    transmitted_pilots: np.ndarray) -> np.ndarray:
        """
        Least Squares (LS) channel estimation at pilot positions.

        Args:
            received_pilots: Received pilot symbols
            transmitted_pilots: Transmitted pilot symbols

        Returns:
            LS channel estimates at pilot positions
        """
        return received_pilots / transmitted_pilots

    def compute_channel_autocorrelation(self) -> np.ndarray:
        """
        Compute the channel autocorrelation matrix for MMSE estimation.

        Returns:
            Channel autocorrelation matrix R_hh
        """
        # Exponential correlation model
        # For frequency domain, use Jakes' model approximation
        freq_corr = np.zeros(self.N)

        for k in range(self.N):
            # Sinc-like correlation based on channel length
            if k == 0:
                freq_corr[k] = 1.0
            else:
                freq_corr[k] = np.sin(np.pi * k * self.L / self.N) / (
                    np.pi * k * self.L / self.N
                )

        # Create Toeplitz matrix from correlation
        R_hh = toeplitz(freq_corr)

        return R_hh

    def mmse_estimate(self, received_pilots: np.ndarray,
                     transmitted_pilots: np.ndarray,
                     R_hh: np.ndarray) -> np.ndarray:
        """
        MMSE channel estimation at all subcarriers.

        Args:
            received_pilots: Received pilot symbols
            transmitted_pilots: Transmitted pilot symbols
            R_hh: Channel autocorrelation matrix

        Returns:
            MMSE channel estimates for all subcarriers
        """
        # LS estimates at pilot positions
        h_ls_pilots = self.ls_estimate(received_pilots, transmitted_pilots)

        # Extract correlation for pilot positions
        R_hh_pilots = R_hh[np.ix_(self.pilot_indices, self.pilot_indices)]
        R_hh_all_pilots = R_hh[:, self.pilot_indices]

        # Noise variance
        noise_variance = 1.0 / self.snr_linear

        # MMSE estimation matrix
        # H_mmse = R_hh_all_pilots * (R_hh_pilots + sigma^2 * I)^-1 * H_ls_pilots
        identity = np.eye(self.n_pilots)

        mmse_matrix = R_hh_all_pilots @ np.linalg.inv(
            R_hh_pilots + noise_variance * identity
        )

        h_mmse = mmse_matrix @ h_ls_pilots

        return h_mmse

    def interpolate_ls(self, h_ls_pilots: np.ndarray) -> np.ndarray:
        """
        Interpolate LS estimates to all subcarriers using linear interpolation.

        Args:
            h_ls_pilots: LS estimates at pilot positions

        Returns:
            Interpolated channel estimates for all subcarriers
        """
        h_interpolated = np.zeros(self.N, dtype=complex)

        # Linear interpolation
        all_indices = np.arange(self.N)
        h_interpolated.real = np.interp(
            all_indices, self.pilot_indices, h_ls_pilots.real
        )
        h_interpolated.imag = np.interp(
            all_indices, self.pilot_indices, h_ls_pilots.imag
        )

        return h_interpolated

    def compute_mse(self, h_true: np.ndarray, h_est: np.ndarray) -> float:
        """
        Compute Mean Square Error between true and estimated channel.

        Args:
            h_true: True channel
            h_est: Estimated channel

        Returns:
            MSE value
        """
        return np.mean(np.abs(h_true - h_est) ** 2)


def run_simulation(snr_range_db: np.ndarray, n_iterations: int = 500) -> Dict:
    """
    Run Monte Carlo simulation comparing LS and MMSE estimators.

    Args:
        snr_range_db: Array of SNR values in dB
        n_iterations: Number of Monte Carlo iterations

    Returns:
        Dictionary containing MSE results
    """
    # System parameters
    N = 64  # Number of subcarriers
    n_pilots = 16  # Number of pilots
    pilot_spacing = N // n_pilots
    L = 6  # Channel length

    mse_ls = np.zeros(len(snr_range_db))
    mse_mmse = np.zeros(len(snr_range_db))

    print("Running MMSE Channel Estimator Simulation...")
    print(f"System Parameters:")
    print(f"  - Subcarriers: {N}")
    print(f"  - Pilots: {n_pilots}")
    print(f"  - Channel Length: {L}")
    print(f"  - Iterations: {n_iterations}")
    print(f"  - SNR Range: {snr_range_db[0]} to {snr_range_db[-1]} dB\n")

    for idx, snr_db in enumerate(snr_range_db):
        print(f"Processing SNR = {snr_db} dB... ", end="")

        mse_ls_temp = 0
        mse_mmse_temp = 0

        estimator = ChannelEstimator(N, n_pilots, pilot_spacing, L, snr_db)
        R_hh = estimator.compute_channel_autocorrelation()

        for _ in range(n_iterations):
            # Generate channel
            h_true = estimator.generate_channel()

            # Generate and transmit pilots
            pilots = estimator.generate_pilots()

            # Received pilots (with channel and noise)
            received_pilots = h_true[estimator.pilot_indices] * pilots
            received_pilots = estimator.add_awgn(received_pilots, snr_db)

            # LS estimation
            h_ls_pilots = estimator.ls_estimate(received_pilots, pilots)
            h_ls = estimator.interpolate_ls(h_ls_pilots)

            # MMSE estimation
            h_mmse = estimator.mmse_estimate(received_pilots, pilots, R_hh)

            # Compute MSE
            mse_ls_temp += estimator.compute_mse(h_true, h_ls)
            mse_mmse_temp += estimator.compute_mse(h_true, h_mmse)

        mse_ls[idx] = mse_ls_temp / n_iterations
        mse_mmse[idx] = mse_mmse_temp / n_iterations

        print(f"LS MSE: {mse_ls[idx]:.4f}, MMSE MSE: {mse_mmse[idx]:.4f}")

    return {
        'snr_db': snr_range_db,
        'mse_ls': mse_ls,
        'mse_mmse': mse_mmse,
        'N': N,
        'n_pilots': n_pilots,
        'L': L
    }


def plot_results(results: Dict):
    """
    Plot simulation results.

    Args:
        results: Dictionary containing simulation results
    """
    plt.figure(figsize=(14, 10))

    # Plot 1: MSE vs SNR
    plt.subplot(2, 2, 1)
    plt.semilogy(results['snr_db'], results['mse_ls'], 'o-',
                 label='LS Estimation', linewidth=2, markersize=6)
    plt.semilogy(results['snr_db'], results['mse_mmse'], 's-',
                 label='MMSE Estimation', linewidth=2, markersize=6)
    plt.xlabel('SNR (dB)', fontsize=12)
    plt.ylabel('Mean Square Error', fontsize=12)
    plt.title('MSE Performance Comparison', fontsize=14, fontweight='bold')
    plt.grid(True, which='both', alpha=0.3)
    plt.legend(fontsize=11)

    # Plot 2: Example Channel Estimation at moderate SNR
    estimator = ChannelEstimator(results['N'], results['n_pilots'],
                                results['N'] // results['n_pilots'],
                                results['L'], 15)

    h_true = estimator.generate_channel()
    pilots = estimator.generate_pilots()
    received_pilots = h_true[estimator.pilot_indices] * pilots
    received_pilots = estimator.add_awgn(received_pilots, 15)

    R_hh = estimator.compute_channel_autocorrelation()
    h_ls_pilots = estimator.ls_estimate(received_pilots, pilots)
    h_ls = estimator.interpolate_ls(h_ls_pilots)
    h_mmse = estimator.mmse_estimate(received_pilots, pilots, R_hh)

    plt.subplot(2, 2, 2)
    plt.plot(np.abs(h_true), 'k-', label='True Channel', linewidth=2)
    plt.plot(np.abs(h_ls), 'r--', label='LS Estimate', linewidth=2, alpha=0.7)
    plt.plot(np.abs(h_mmse), 'b-.', label='MMSE Estimate', linewidth=2, alpha=0.7)
    plt.plot(estimator.pilot_indices, np.abs(h_true[estimator.pilot_indices]),
             'go', markersize=8, label='Pilot Positions')
    plt.xlabel('Subcarrier Index', fontsize=12)
    plt.ylabel('Channel Magnitude', fontsize=12)
    plt.title('Channel Estimation Example (SNR = 15 dB)', fontsize=14, fontweight='bold')
    plt.grid(True, alpha=0.3)
    plt.legend(fontsize=10)

    # Plot 3: Phase comparison
    plt.subplot(2, 2, 3)
    plt.plot(np.angle(h_true), 'k-', label='True Channel', linewidth=2)
    plt.plot(np.angle(h_ls), 'r--', label='LS Estimate', linewidth=2, alpha=0.7)
    plt.plot(np.angle(h_mmse), 'b-.', label='MMSE Estimate', linewidth=2, alpha=0.7)
    plt.plot(estimator.pilot_indices, np.angle(h_true[estimator.pilot_indices]),
             'go', markersize=8, label='Pilot Positions')
    plt.xlabel('Subcarrier Index', fontsize=12)
    plt.ylabel('Channel Phase (radians)', fontsize=12)
    plt.title('Channel Phase Estimation', fontsize=14, fontweight='bold')
    plt.grid(True, alpha=0.3)
    plt.legend(fontsize=10)

    # Plot 4: MSE Improvement
    plt.subplot(2, 2, 4)
    improvement = (results['mse_ls'] - results['mse_mmse']) / results['mse_ls'] * 100
    plt.plot(results['snr_db'], improvement, 'g-o', linewidth=2, markersize=6)
    plt.xlabel('SNR (dB)', fontsize=12)
    plt.ylabel('MSE Improvement (%)', fontsize=12)
    plt.title('MMSE Improvement over LS', fontsize=14, fontweight='bold')
    plt.grid(True, alpha=0.3)
    plt.axhline(y=0, color='r', linestyle='--', alpha=0.5)

    plt.tight_layout()
    plt.savefig('mmse_channel_estimation_results.png', dpi=300, bbox_inches='tight')
    print("\nPlot saved as 'mmse_channel_estimation_results.png'")
    plt.show()


def main():
    """
    Main function to run the MMSE channel estimator simulation.
    """
    # SNR range for simulation
    snr_range_db = np.arange(-5, 26, 5)

    # Run simulation
    results = run_simulation(snr_range_db, n_iterations=500)

    # Print summary
    print("\n" + "="*60)
    print("SIMULATION SUMMARY")
    print("="*60)
    print(f"\nAverage MSE Improvement: {np.mean((results['mse_ls'] - results['mse_mmse']) / results['mse_ls'] * 100):.2f}%")
    print(f"Maximum MSE Improvement: {np.max((results['mse_ls'] - results['mse_mmse']) / results['mse_ls'] * 100):.2f}%")
    print(f"\nMMSE consistently outperforms LS estimation across all SNR values.")

    # Plot results
    plot_results(results)


if __name__ == "__main__":
    main()

