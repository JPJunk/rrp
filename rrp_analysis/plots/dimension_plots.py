from __future__ import annotations

from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd

import config as cfg

CSV_DIR = Path(cfg.CSV_DIR)
PLOT_DIR = Path(cfg.PLOTS_DIR)

def _save_clean_plot(
    df: pd.DataFrame,
    x_col: str,
    y_col: str,
    ylabel: str,
    title: str,
    filename: str,
    ylim: tuple[float, float] | None = None,
) -> None:
    """Render a publication-style monochrome time-series figure and save at 300 DPI."""
    sub = df[[x_col, y_col]].dropna()
    if sub.empty:
        return

    PLOT_DIR.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(10, 6))
    plt.plot(sub[x_col], sub[y_col], color="black", linewidth=1.5)
    plt.xlabel("Step", fontsize=14)
    plt.ylabel(ylabel, fontsize=14)
    plt.title(title, fontsize=16)

    if ylim is not None:
        plt.ylim(ylim)

    plt.grid(True, linestyle=":", alpha=0.5)
    plt.tight_layout()
    out_file = PLOT_DIR / filename
    plt.savefig(out_file, dpi=300)
    plt.close()
    print(f"Saved: {out_file}")

def plot_multi_scale_dimensions_4panel(df: pd.DataFrame) -> None:
    """
    Render the combined 2x2 Figure 19 panel:
      - (Top-Left) Global Node Count Evolution N(t)
      - (Top-Right) Estimator 1: Instantaneous Causal Frontier (d_eff = 1.0)
      - (Bottom-Left) Estimator 2: Accumulated Strict Past (d_eff ~ 1.2-1.4)
      - (Bottom-Right) Estimator 3: Global Event Set Continuum (d_eff ~ 1.7-2.0)
    """
    PLOT_DIR.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(14, 9))

    panels = [
        (
            axes[0, 0],
            "num_nodes",
            "Node Count",
            "Global Node Count Evolution",
            None,
        ),
        (
            axes[0, 1],
            "d1",
            "Effective Dimension $d_{\\mathrm{eff}}$",
            "Estimator 1: Instantaneous Causal Frontier ($d_{\\mathrm{eff}} = 1.0$)",
            (0.9, 1.3),
        ),
        (
            axes[1, 0],
            "d2",
            "Effective Dimension $d_{\\mathrm{eff}}$",
            "Estimator 2: Accumulated Strict Past ($d_{\\mathrm{eff}} \\approx 1.2\\text{--}1.4$)",
            (1.0, 1.6),
        ),
        (
            axes[1, 1],
            "d3",
            "Effective Dimension $d_{\\mathrm{eff}}$",
            "Estimator 3: Global Event Set Continuum ($d_{\\mathrm{eff}} \\approx 1.7\\text{--}2.0$)",
            (1.55, 2.05),
        ),
    ]

    for ax, col, ylabel, title, ylim in panels:
        sub = df[["step", col]].dropna()
        ax.plot(sub["step"], sub[col], color="black", linewidth=1.2)
        ax.set_xlabel("Step", fontsize=13)
        ax.set_ylabel(ylabel, fontsize=13)
        ax.set_title(title, fontsize=14, fontweight="bold")
        if ylim is not None:
            ax.set_ylim(ylim)
        ax.grid(True, linestyle=":", alpha=0.5)

    out_file = PLOT_DIR / "multi_scale_dimensions_4panel.png"
    plt.savefig(out_file, dpi=300)
    plt.close(fig)
    print(f"Saved: {out_file}")

def generate_all_dimension_plots() -> None:
    """Generate both the combined 2x2 Figure 19 panel and all standalone dimension plots."""
    csv_path = CSV_DIR / "multi_scale_dimensions.csv"
    if not csv_path.exists():
        print(f"Skipping dimension plots: '{csv_path}' not found.")
        return

    df = pd.read_csv(csv_path)

    # 1. Combined 2x2 Figure 19 panel
    plot_multi_scale_dimensions_4panel(df)

    # 2. Standalone plots (matching your original scripts & Fig. 7 Left / Fig. 20)
    _save_clean_plot(
        df=df,
        x_col="step",
        y_col="num_nodes",
        ylabel="Node Count",
        title="Global Node Count Evolution",
        filename="rrp_node_count.png",
    )
    _save_clean_plot(
        df=df,
        x_col="step",
        y_col="d1",
        ylabel="Effective Dimension $d_{\\mathrm{eff}}$",
        title="Estimator 1: Instantaneous Causal Frontier ($d_{\\mathrm{eff}} \\approx 1.0$)",
        filename="dim_est1_frontier.png",
        ylim=(0.9, 1.3),
    )
    _save_clean_plot(
        df=df,
        x_col="step",
        y_col="d2",
        ylabel="Effective Dimension $d_{\\mathrm{eff}}$",
        title="Estimator 2: Accumulated Strict Past ($d_{\\mathrm{eff}} \\approx 1.2\\text{--}1.4$)",
        filename="dim_est2_strict_past.png",
        ylim=(1.0, 2.0),
    )
    _save_clean_plot(
        df=df,
        x_col="step",
        y_col="d3",
        ylabel="Effective Dimension $d_{\\mathrm{eff}}$",
        title="Estimator 3: Global Event Set Continuum ($d_{\\mathrm{eff}} \\approx 1.7\\text{--}2.0$)",
        filename="dim_est3_global.png",
        ylim=(1.0, 2.0),
    )
    _save_clean_plot(
        df=df,
        x_col="step",
        y_col="delta_d_hg",
        ylabel="Effective Dimension $\\Delta d$",
        title="Delta Dimension ($\\Delta d = d_3 - d_2$)",
        filename="dim_est_delta.png",
        ylim=(0.0, 1.0),
    )
    _save_clean_plot(
        df=df,
        x_col="step",
        y_col="d4",
        ylabel="Effective Dimension $d_{\\mathrm{eff}}$",
        title="Estimator 4: Recursive Ancestry Closure ($d_{\\mathrm{eff}}$)",
        filename="dim_est4_closure.png",
        ylim=(0.0, 2.0),
    )

    plot_manifold_dimensions()

def plot_manifold_dimensions() -> None:
    """
    Plot Spectral Dimension (d_s) and Hausdorff Dimension (d_H) alongside
    Myrheim-Meyer d_2 and d_3 for cross-estimator geometric validation.
    """
    man_path = CSV_DIR / "manifold_dimensions.csv"
    mm_path = CSV_DIR / "multi_scale_dimensions.csv"
    if not man_path.exists():
        return

    df_man = pd.read_csv(man_path)
    PLOT_DIR.mkdir(parents=True, exist_ok=True)

    plt.figure(figsize=(10, 6))
    plt.plot(
        df_man["step"],
        df_man["d_spectral"],
        color="#d62728",
        linewidth=2,
        label="Spectral Dimension ($d_s$, Random Walk)",
    )
    plt.plot(
        df_man["step"],
        df_man["d_hausdorff"],
        color="#1f77b4",
        linewidth=2,
        label="Hausdorff Dimension ($d_H$, Geodesic Ball)",
    )

    if mm_path.exists():
        df_mm = pd.read_csv(mm_path)
        plt.plot(
            df_mm["step"],
            df_mm["d3"],
            color="black",
            linewidth=1.5,
            linestyle="--",
            alpha=0.8,
            label="Myrheim–Meyer Continuum ($d_3$)",
        )

    plt.axhline(y=3.0, color="gray", linestyle=":", alpha=0.6, label="$d = 3$ Reference")
    plt.axhline(y=4.0, color="gray", linestyle="-.", alpha=0.6, label="$d = 4$ Reference")

    plt.xlabel("Asynchronous Interaction Step", fontsize=14)
    plt.ylabel("Effective Dimension ($d_{\\mathrm{eff}}$)", fontsize=14)
    plt.title("Cross-Estimator Manifold Dimensionality ($d_s$, $d_H$, and $d_3$)", fontsize=16)
    plt.legend(loc="upper right")
    plt.grid(True, linestyle=":", alpha=0.5)
    plt.tight_layout()
    out_file = PLOT_DIR / "manifold_dimensions_comparison.png"
    plt.savefig(out_file, dpi=300)
    plt.close()
    print(f"Saved: {out_file}")
    
