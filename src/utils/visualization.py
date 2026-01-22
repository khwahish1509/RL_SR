"""Visualization utilities for protein structures and RL training."""

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from typing import List, Optional, Dict

# Set style
sns.set_style("whitegrid")
plt.rcParams["figure.figsize"] = (10, 6)
plt.rcParams["font.size"] = 11


def plot_training_curves(
    log_dir: str,
    metrics: List[str] = ["episodic_reward", "ep_len_mean"],
    save_path: Optional[str] = None,
):
    """
    Plot RL training curves from TensorBoard logs.

    Args:
        log_dir: Directory with TensorBoard logs
        metrics: Metrics to plot
        save_path: Optional path to save figure
    """
    # This is a placeholder - full implementation would parse TensorBoard files
    # For now, create example plot
    fig, axes = plt.subplots(len(metrics), 1, figsize=(10, 4 * len(metrics)))
    if len(metrics) == 1:
        axes = [axes]

    for ax, metric in zip(axes, metrics):
        # Placeholder data
        x = np.arange(100)
        y = np.random.cumsum(np.random.randn(100)) + 100
        ax.plot(x, y, linewidth=2)
        ax.set_xlabel("Timesteps")
        ax.set_ylabel(metric)
        ax.set_title(f"{metric} over Training")
        ax.grid(True, alpha=0.3)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
    else:
        plt.show()


def plot_rmsd_distribution(
    rmsd_values: np.ndarray, target_rmsd: float = 6.3, save_path: Optional[str] = None
):
    """
    Plot RMSD distribution from docking results.

    Args:
        rmsd_values: Array of RMSD values
        target_rmsd: Target RMSD threshold
        save_path: Optional save path
    """
    plt.figure(figsize=(10, 6))

    plt.hist(rmsd_values, bins=30, alpha=0.7, color="steelblue", edgecolor="black")
    plt.axvline(
        target_rmsd, color="red", linestyle="--", linewidth=2, label=f"Target: {target_rmsd} Å"
    )
    plt.axvline(
        np.median(rmsd_values),
        color="green",
        linestyle="--",
        linewidth=2,
        label=f"Median: {np.median(rmsd_values):.2f} Å",
    )

    plt.xlabel("RMSD (Å)")
    plt.ylabel("Frequency")
    plt.title("Docking RMSD Distribution")
    plt.legend()
    plt.grid(True, alpha=0.3)

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
    else:
        plt.show()


def plot_rmsf(
    rmsf_values: np.ndarray, residue_range: tuple = None, save_path: Optional[str] = None
):
    """
    Plot RMSF (root mean square fluctuation) per residue.

    Args:
        rmsf_values: RMSF array
        residue_range: (start, end) residue numbers
        save_path: Optional save path
    """
    if residue_range:
        residues = np.arange(residue_range[0], residue_range[1] + 1)
    else:
        residues = np.arange(1, len(rmsf_values) + 1)

    plt.figure(figsize=(12, 6))
    plt.plot(residues, rmsf_values, linewidth=2, color="steelblue")
    plt.fill_between(residues, rmsf_values, alpha=0.3, color="steelblue")

    # Highlight NAC region for alpha-synuclein (residues 61-95)
    if residue_range and residue_range[0] <= 61 and residue_range[1] >= 95:
        plt.axvspan(61, 95, alpha=0.2, color="orange", label="NAC region")

    plt.xlabel("Residue Number")
    plt.ylabel("RMSF (Å)")
    plt.title("Root Mean Square Fluctuation per Residue")
    plt.grid(True, alpha=0.3)
    plt.legend()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
    else:
        plt.show()


def plot_sr_equation_fit(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    equation: str = "",
    r2: float = None,
    save_path: Optional[str] = None,
):
    """
    Plot symbolic regression equation fit quality.

    Args:
        y_true: True values
        y_pred: Predicted values
        equation: String representation of equation
        r2: R² score
        save_path: Optional save path
    """
    plt.figure(figsize=(8, 8))

    plt.scatter(y_true, y_pred, alpha=0.6, s=50, color="steelblue", edgecolor="black")

    # Perfect prediction line
    min_val = min(y_true.min(), y_pred.min())
    max_val = max(y_true.max(), y_pred.max())
    plt.plot([min_val, max_val], [min_val, max_val], "r--", linewidth=2, label="Perfect fit")

    plt.xlabel("True Values")
    plt.ylabel("Predicted Values")

    title = "Symbolic Regression Fit"
    if r2 is not None:
        title += f" (R² = {r2:.3f})"
    plt.title(title)

    if equation:
        plt.text(
            0.05,
            0.95,
            f"Equation: {equation}",
            transform=plt.gca().transAxes,
            fontsize=10,
            verticalalignment="top",
            bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.5),
        )

    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.axis("equal")

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
    else:
        plt.show()


def plot_contact_map(contact_map: np.ndarray, save_path: Optional[str] = None):
    """
    Plot residue contact map.

    Args:
        contact_map: Binary contact matrix
        save_path: Optional save path
    """
    plt.figure(figsize=(10, 9))

    plt.imshow(contact_map, cmap="Blues", interpolation="nearest")
    plt.colorbar(label="Contact")
    plt.xlabel("Residue Number")
    plt.ylabel("Residue Number")
    plt.title("Residue Contact Map (8Å cutoff)")

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
    else:
        plt.show()


def plot_energy_landscape(
    x: np.ndarray, y: np.ndarray, energy: np.ndarray, save_path: Optional[str] = None
):
    """
    Plot free energy landscape.

    Args:
        x: First collective variable
        y: Second collective variable
        energy: Free energy values
        save_path: Optional save path
    """
    plt.figure(figsize=(10, 8))

    contour = plt.contourf(x, y, energy, levels=20, cmap="RdYlBu_r")
    plt.colorbar(contour, label="Free Energy (kJ/mol)")

    plt.xlabel("Collective Variable 1")
    plt.ylabel("Collective Variable 2")
    plt.title("Free Energy Landscape")

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
    else:
        plt.show()


def create_trajectory_summary(
    trajectory_data: Dict, save_path: Optional[str] = None
) -> None:
    """
    Create multi-panel summary of trajectory analysis.

    Args:
        trajectory_data: Dictionary with 'rmsd', 'rmsf', 'rg' arrays
        save_path: Optional save path
    """
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    # RMSD over time
    if "rmsd" in trajectory_data:
        axes[0, 0].plot(trajectory_data["rmsd"], linewidth=2, color="steelblue")
        axes[0, 0].set_xlabel("Frame")
        axes[0, 0].set_ylabel("RMSD (Å)")
        axes[0, 0].set_title("RMSD vs Time")
        axes[0, 0].grid(True, alpha=0.3)

    # RMSF per residue
    if "rmsf" in trajectory_data:
        residues = np.arange(1, len(trajectory_data["rmsf"]) + 1)
        axes[0, 1].plot(residues, trajectory_data["rmsf"], linewidth=2, color="coral")
        axes[0, 1].set_xlabel("Residue")
        axes[0, 1].set_ylabel("RMSF (Å)")
        axes[0, 1].set_title("RMSF per Residue")
        axes[0, 1].grid(True, alpha=0.3)

    # Radius of gyration
    if "rg" in trajectory_data:
        axes[1, 0].plot(trajectory_data["rg"], linewidth=2, color="green")
        axes[1, 0].set_xlabel("Frame")
        axes[1, 0].set_ylabel("Rg (Å)")
        axes[1, 0].set_title("Radius of Gyration")
        axes[1, 0].grid(True, alpha=0.3)

    # Distribution of Rg
    if "rg" in trajectory_data:
        axes[1, 1].hist(
            trajectory_data["rg"], bins=30, alpha=0.7, color="purple", edgecolor="black"
        )
        axes[1, 1].set_xlabel("Rg (Å)")
        axes[1, 1].set_ylabel("Frequency")
        axes[1, 1].set_title("Rg Distribution")
        axes[1, 1].grid(True, alpha=0.3)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
    else:
        plt.show()
