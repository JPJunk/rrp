from __future__ import annotations

from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import curve_fit

import config as cfg

CSV_DIR = Path(cfg.CSV_DIR)
PLOT_DIR = Path(cfg.PLOTS_DIR)


def _save_figure(filename: str) -> None:
    """Apply tight layout, save figure at 300 DPI, and close."""
    PLOT_DIR.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    out_file = PLOT_DIR / filename
    plt.savefig(out_file, dpi=300)
    plt.close()
    print(f"Saved: {out_file}")

def plot_degree_stats() -> None:
    """Plot degree evolution (<k>, +/-1 sigma, k_max, k_min) and degree variance sigma^2 (Fig. 7 Right)."""
    df = pd.read_csv(CSV_DIR / "degree_stats.csv")

    fig, ax = plt.subplots(2, 1, figsize=(10, 8), sharex=True)

    # Panel 1: Node degrees (mean, std dev, min, and max)
    ax[0].plot(
        df["step"],
        df["avg_degree"],
        color="#1f77b4",
        linewidth=2,
        label="Average Degree ($\\langle k \\rangle$)",
    )

    if "degree_std" in df.columns:
        ax[0].fill_between(
            df["step"],
            np.maximum(0.0, df["avg_degree"] - df["degree_std"]),
            df["avg_degree"] + df["degree_std"],
            color="#1f77b4",
            alpha=0.2,
            label="Std Dev ($\\pm 1\\sigma$)",
        )

    ax[0].plot(
        df["step"],
        df["max_degree"],
        color="#d62728",
        linewidth=2,
        label="Maximum Degree ($k_{\\max}$)",
    )

    if "min_degree" in df.columns:
        ax[0].plot(
            df["step"],
            df["min_degree"],
            color="#2ca02c",
            linewidth=2,
            linestyle="--",
            label="Minimum Degree ($k_{\\min}$)",
        )

    ax[0].set_ylabel("Node Degree ($k$)")
    ax[0].set_title("Degree Evolution & Variance Dynamics")
    ax[0].legend(loc="upper left")
    ax[0].grid(True, linestyle=":", alpha=0.6)

    # Panel 2: Degree distribution variance
    if "degree_variance" in df.columns:
        ax[1].plot(
            df["step"],
            df["degree_variance"],
            color="purple",
            linewidth=2,
            label="Degree Variance ($\\sigma^2$)",
        )
    ax[1].set_ylabel("Variance ($\\sigma^2$)")
    ax[1].set_xlabel("Asynchronous Interaction Step")
    ax[1].legend(loc="upper left")
    ax[1].grid(True, linestyle=":", alpha=0.6)

    _save_figure("degree_stats.png")

def plot_relational_load() -> None:
    """Plot local relational load (<L>, +/-1 sigma, L_max, L_min) and load variance sigma^2 (Fig. 13)."""
    df = pd.read_csv(CSV_DIR / "relational_load.csv")

    fig, ax = plt.subplots(2, 1, figsize=(10, 8), sharex=True)

    # Panel 1: Relational load (mean, std dev, min, and max)
    ax[0].plot(
        df["step"],
        df["avg_load"],
        color="#1f77b4",
        linewidth=2,
        label="Average Load ($\\langle L \\rangle$)",
    )

    if "load_std" in df.columns:
        ax[0].fill_between(
            df["step"],
            df["avg_load"] - df["load_std"],
            df["avg_load"] + df["load_std"],
            color="#1f77b4",
            alpha=0.2,
            label="Std Dev ($\\pm 1\\sigma$)",
        )

    if "max_load" in df.columns:
        ax[0].plot(
            df["step"],
            df["max_load"],
            color="#d62728",
            linewidth=2,
            label="Maximum Load ($L_{\\max}$)",
        )

    if "min_load" in df.columns:
        ax[0].plot(
            df["step"],
            df["min_load"],
            color="#2ca02c",
            linewidth=2,
            linestyle="--",
            label="Minimum Load ($L_{\\min}$)",
        )

    ax[0].axhline(y=0.0, color="gray", linestyle=":", alpha=0.5)
    ax[0].set_ylabel("Relational Load ($L_i$)")
    ax[0].set_title("Relational Load Evolution & Thermodynamic Homeostasis")
    ax[0].legend(loc="upper left")
    ax[0].grid(True, linestyle=":", alpha=0.6)

    # Panel 2: Load distribution variance
    if "load_variance" in df.columns:
        ax[1].plot(
            df["step"],
            df["load_variance"],
            color="purple",
            linewidth=2,
            label="Load Variance ($\\sigma^2$)",
        )
    ax[1].set_ylabel("Variance ($\\sigma^2$)")
    ax[1].set_xlabel("Asynchronous Interaction Step")
    ax[1].legend(loc="upper left")
    ax[1].grid(True, linestyle=":", alpha=0.6)

    _save_figure("relational_load.png")

def plot_hub_scaling() -> None:
    """Plot linear and log-log finite-size fits of k_max(N) against power-law and log models (Fig. 11 Left)."""
    df = pd.read_csv(CSV_DIR / "hub_scaling.csv")

    # Filter out initial lattice relaxation (where N=64 drops from k=6 to k~3.8)
    df_growth = df[df["node_count"] > 70].copy()
    if df_growth.empty:
        df_growth = df.copy()

    grouped = (
        df_growth.groupby("node_count")["max_degree"]
        .agg(["mean", "max", "std"])
        .reset_index()
    )
    N_vals = grouped["node_count"].values.astype(float)
    k_vals = grouped["mean"].values.astype(float)

    if N_vals.size == 0:
        return

    def power_law(N: np.ndarray, c: float, alpha: float) -> np.ndarray:
        return c * np.power(N, alpha)

    def log_law(N: np.ndarray, a: float, b: float) -> np.ndarray:
        return a * np.log(N) + b

    N_smooth = np.linspace(N_vals.min(), N_vals.max(), 300)
    has_power, has_log = False, False

    try:
        popt_pow, _ = curve_fit(power_law, N_vals, k_vals, p0=[1.0, 0.5], maxfev=5000)
        k_pow_fit = power_law(N_smooth, *popt_pow)
        ss_tot = np.sum((k_vals - np.mean(k_vals)) ** 2)
        r2_pow = 1.0 - (np.sum((k_vals - power_law(N_vals, *popt_pow)) ** 2) / ss_tot) if ss_tot > 0 else 0.0
        has_power = True
    except Exception:
        pass

    try:
        popt_log, _ = curve_fit(log_law, N_vals, k_vals, p0=[10.0, -30.0], maxfev=5000)
        k_log_fit = log_law(N_smooth, *popt_log)
        ss_tot = np.sum((k_vals - np.mean(k_vals)) ** 2)
        r2_log = 1.0 - (np.sum((k_vals - log_law(N_vals, *popt_log)) ** 2) / ss_tot) if ss_tot > 0 else 0.0
        has_log = True
    except Exception:
        pass

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.5))

    # Panel 1: Linear scale k_max(N)
    ax1.scatter(N_vals, k_vals, color="black", s=14, alpha=0.6, label="Empirical $k_{\\max}(N)$")
    if has_power:
        ax1.plot(
            N_smooth,
            k_pow_fit,
            color="#d62728",
            linewidth=2,
            label=f"Scale-Free Fit: $N^{{{popt_pow[1]:.2f}}}$ ($R^2={r2_pow:.3f}$)",
        )
    if has_log:
        ax1.plot(
            N_smooth,
            k_log_fit,
            color="#1f77b4",
            linewidth=2,
            linestyle="--",
            label=f"Log Fit: $\\ln(N)$ ($R^2={r2_log:.3f}$)",
        )

    ax1.set_xlabel("System Size / Node Count ($N$)")
    ax1.set_ylabel("Maximum Node Degree ($k_{\\max}$)")
    ax1.set_title("Hub Scaling $k_{\\max}(N)$ — Linear Scale")
    ax1.legend(loc="upper left", fontsize=12)
    ax1.grid(True, linestyle=":", alpha=0.6)

    # Panel 2: Log-log scale
    ax2.scatter(N_vals, k_vals, color="black", s=14, alpha=0.6, label="Empirical Data")
    if has_power:
        ax2.plot(
            N_smooth,
            k_pow_fit,
            color="#d62728",
            linewidth=2,
            label=f"Power-Law Slope $\\alpha = {popt_pow[1]:.2f}$",
        )
    if has_log:
        ax2.plot(
            N_smooth,
            k_log_fit,
            color="#1f77b4",
            linewidth=2,
            linestyle="--",
            label="Logarithmic Curve",
        )

    ax2.set_xscale("log")
    ax2.set_yscale("log")
    ax2.set_xlabel("System Size $\\log(N)$")
    ax2.set_ylabel("Maximum Degree $\\log(k_{\\max})$")
    ax2.set_title("Hub Scaling $k_{\\max}(N)$ — Log-Log Scale")
    ax2.legend(loc="upper left", fontsize=12)
    ax2.grid(True, which="both", linestyle=":", alpha=0.5)

    _save_figure("hub_scaling.png")

def plot_hub_ratio() -> None:
    """Plot time evolution of Hub Dominance ratio k_max / <k> and max/mean degree (Fig. 8 Left)."""
    df = pd.read_csv(CSV_DIR / "hub_stats.csv")

    fig, ax = plt.subplots(2, 1, figsize=(10, 8), sharex=True)

    # Panel 1: Hub Dominance ratio
    ax[0].plot(
        df["step"],
        df["hub_ratio"],
        color="black",
        linewidth=2,
        label="Hub Dominance ($k_{\\max} / \\langle k \\rangle$)",
    )
    ax[0].set_ylabel("Ratio ($k_{\\max} / \\langle k \\rangle$)")
    ax[0].set_title("Hub Dominance & Scale-Free Degree Evolution")
    ax[0].legend(loc="upper left")
    ax[0].grid(True, linestyle=":", alpha=0.6)

    # Panel 2: Maximum and average node degree
    if "max_degree" in df.columns:
        ax[1].plot(
            df["step"],
            df["max_degree"],
            color="#d62728",
            linewidth=2,
            label="Max Degree ($k_{\\max}$)",
        )
    if "avg_degree" in df.columns:
        ax[1].plot(
            df["step"],
            df["avg_degree"],
            color="#1f77b4",
            linewidth=2,
            label="Average Degree ($\\langle k \\rangle$)",
        )
    ax[1].set_ylabel("Node Degree ($k$)")
    ax[1].set_xlabel("Asynchronous Interaction Step")
    ax[1].legend(loc="upper left")
    ax[1].grid(True, linestyle=":", alpha=0.6)

    _save_figure("hub_ratio.png")

def plot_hub_dominance_vs_N() -> None:
    """Plot normalized Hub Dominance k_max / <k> directly against system size N (Fig. 11 Right)."""
    df = pd.read_csv(CSV_DIR / "hub_scaling.csv")

    df_growth = df[df["node_count"] > 70]
    if df_growth.empty:
        df_growth = df

    grouped = df_growth.groupby("node_count")["hub_ratio"].mean().reset_index()

    plt.figure(figsize=(10, 5.5))
    plt.plot(
        grouped["node_count"],
        grouped["hub_ratio"],
        color="black",
        linewidth=2,
        marker="o",
        markersize=3,
        label="Hub Dominance ($k_{\\max} / \\langle k \\rangle$)",
    )

    plt.xlabel("System Size / Node Count ($N$)")
    plt.ylabel("Hub Dominance Ratio ($k_{\\max} / \\langle k \\rangle$)")
    plt.title("Normalized Hub Dominance vs. System Size $N$")
    plt.legend(loc="upper left")
    plt.grid(True, linestyle=":", alpha=0.6)

    _save_figure("hub_dominance_vs_N.png")

def plot_components() -> None:
    """Plot component count, giant component size, and detached pocket sub-networks (Fig. 8 Right)."""
    df = pd.read_csv(CSV_DIR / "connected_components.csv")

    fig, ax = plt.subplots(3, 1, figsize=(10, 10), sharex=True)

    # Panel 1: Total number of connected components
    ax[0].plot(
        df["step"],
        df["components"],
        color="#1f77b4",
        linewidth=2,
        label="Component Count",
    )
    ax[0].set_ylabel("Components")
    ax[0].set_title("Connected Components & Causal Pocket Universes")
    ax[0].legend(loc="upper left")
    ax[0].grid(True, linestyle=":", alpha=0.6)

    # Panel 2: Largest (giant) component and mean component size
    ax[1].plot(
        df["step"],
        df["largest_component"],
        color="#d62728",
        linewidth=2,
        label="Largest Component (Giant)",
    )
    if "mean_component_size" in df.columns:
        ax[1].plot(
            df["step"],
            df["mean_component_size"],
            color="#ff7f0e",
            linewidth=2,
            linestyle="--",
            label="Mean Component Size",
        )
    ax[1].set_ylabel("Node Count")
    ax[1].legend(loc="upper left")
    ax[1].grid(True, linestyle=":", alpha=0.6)

    # Panel 3: Smallest component (detached peripheral pocket sub-networks)
    if "smallest_component" in df.columns:
        ax[2].plot(
            df["step"],
            df["smallest_component"],
            color="#2ca02c",
            linewidth=2,
            label="Smallest Component",
        )
    ax[2].set_ylabel("Smallest Size")
    ax[2].set_xlabel("Asynchronous Interaction Step")
    ax[2].legend(loc="upper left")
    ax[2].grid(True, linestyle=":", alpha=0.6)

    _save_figure("components.png")

def plot_giant_component() -> None:
    """Plot fraction of total network units belonging to the giant component."""
    df = pd.read_csv(CSV_DIR / "giant_component_fraction.csv")

    plt.figure(figsize=(10, 6))
    plt.plot(df["step"], df["giant_fraction"], linewidth=2)
    plt.ylim(0, 1.05)
    plt.xlabel("Step")
    plt.ylabel("Largest Component Fraction")
    plt.title("Giant Component Evolution")
    plt.grid(True, linestyle=":", alpha=0.4)

    _save_figure("giant_component.png")

def plot_proper_time_dilation() -> None:
    """
    Plot emergent local update rate R(L) = [1 + max(0, L)]^-1 and effective
    proper-time dilation interval Delta_tau(L) = 1 + max(0, L) directly from
    relational_load.csv (Eq. 10).
    """
    csv_path = CSV_DIR / "relational_load.csv"
    if not csv_path.exists():
        print(f"Skipping proper-time dilation plot: '{csv_path}' not found.")
        return

    df = pd.read_csv(csv_path)

    avg_pos_load = np.maximum(0.0, df["avg_load"])
    delta_tau_mean = 1.0 + avg_pos_load
    update_rate_mean = 1.0 / delta_tau_mean

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8), sharex=True)

    # Panel 1: Effective proper-time increment Delta_tau = 1 + max(0, L)
    ax1.plot(
        df["step"],
        delta_tau_mean,
        color="purple",
        linewidth=2,
        label=r"Bulk Proper-Time Interval $\Delta\tau(\langle L \rangle) = 1 + \max(0, \langle L \rangle)$",
    )

    if "max_load" in df.columns:
        delta_tau_max = 1.0 + np.maximum(0.0, df["max_load"])
        ax1.plot(
            df["step"],
            delta_tau_max,
            color="#d62728",
            linewidth=1.5,
            linestyle="--",
            label=r"Peak Hub Proper-Time Dilation $\Delta\tau(L_{\max})$",
        )

    ax1.set_ylabel(r"Proper-Time Interval $\Delta\tau_i$")
    ax1.set_title("Emergent Proper-Time Dilation & Metrical Thermostat Throttling")
    ax1.legend(loc="upper left")
    ax1.grid(True, linestyle=":", alpha=0.6)

    # Panel 2: Local update rate R_i = 1 / Delta_tau_i
    ax2.plot(
        df["step"],
        update_rate_mean,
        color="#1f77b4",
        linewidth=2,
        label=r"Bulk Update Rate $\mathcal{R}(\langle L \rangle) = [1 + \max(0, \langle L \rangle)]^{-1}$",
    )

    if "max_load" in df.columns:
        update_rate_min = 1.0 / (1.0 + np.maximum(0.0, df["max_load"]))
        ax2.plot(
            df["step"],
            update_rate_min,
            color="#ff7f0e",
            linewidth=1.5,
            linestyle="--",
            label=r"Hub Throttled Rate $\mathcal{R}(L_{\max})$",
        )

    ax2.set_ylim(0.0, 1.05)
    ax2.set_ylabel(r"Local Update Rate $\mathcal{R}_i$")
    ax2.set_xlabel("Asynchronous Interaction Step")
    ax2.legend(loc="upper right")
    ax2.grid(True, linestyle=":", alpha=0.6)

    _save_figure("proper_time_dilation.png")

