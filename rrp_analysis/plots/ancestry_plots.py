# plot_ancestry_survived, plot_ancestral_diversity, plot_ancestry_depth, plot_history_mixing,
# plot_horizon_size, plot_horizon_gradient, plot_chain_antichain, plot_chain_antichain_ratio
# plot_chain_antichain_stats, plot_memory_merger_distributions, plot_recursive_ancestry_closure

from __future__ import annotations

from pathlib import Path
import pickle
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import config as cfg

CSV_DIR = Path(cfg.CSV_DIR)
PLOT_DIR = Path(cfg.PLOTS_DIR)


def _finalize_and_save(filename: str, grid_alpha: float = 0.6) -> None:
    """Apply consistent grid formatting, save figure at 300 DPI, and close."""
    PLOT_DIR.mkdir(parents=True, exist_ok=True)
    plt.grid(True, linestyle=":", alpha=grid_alpha)
    plt.tight_layout()
    plt.savefig(PLOT_DIR / filename, dpi=300)
    plt.close()
    print(f"Saved: {PLOT_DIR /  filename}")

def plot_ancestry_survived() -> None:
    """Plot global historical survivability H_surv over asynchronous steps."""
    df = pd.read_csv(CSV_DIR / "ancestry_survived.csv")

    plt.figure(figsize=(10, 6))
    plt.plot(df["step"], df["H_global"], color="darkgreen", linewidth=2)
    plt.xlabel("Step")
    plt.ylabel("H")
    plt.title("Ancestry Survived")

    _finalize_and_save("ancestry_survived.png", grid_alpha=0.4)

def plot_ancestral_diversity() -> None:
    """Plot global pairwise ancestral diversity H_pair = 1 - Jaccard(Past_i, Past_j)."""
    df = pd.read_csv(CSV_DIR / "ancestral_diversity.csv")

    plt.figure(figsize=(10, 6))

    # Mean pairwise Jaccard distance (1 - Jaccard similarity)
    plt.plot(
        df["step"],
        df["H_pair_mean"],
        label="Mean Pairwise Diversity ($H_{\\mathrm{pair}} = 1 - J$)",
        color="#2ca02c",
        linewidth=2,
    )

    # Shaded +/- 1 standard deviation band
    if "H_pair_std" in df.columns:
        plt.fill_between(
            df["step"],
            np.maximum(0.0, df["H_pair_mean"] - df["H_pair_std"]),
            np.minimum(1.0, df["H_pair_mean"] + df["H_pair_std"]),
            color="#2ca02c",
            alpha=0.2,
            label="Std Dev ($\\pm 1\\sigma$)",
        )

    # Reference bounds for complete isolation vs. common origin
    plt.axhline(y=1.0, color="gray", linestyle="--", alpha=0.5, label="Complete Isolation ($H=1$)")
    plt.axhline(y=0.0, color="black", linestyle=":", alpha=0.5, label="Single Common Origin ($H=0$)")

    plt.ylim(-0.05, 1.05)
    plt.legend(loc="lower right")
    plt.xlabel("Asynchronous Interaction Step")
    plt.ylabel("Pairwise Ancestral Diversity ($H_{\\mathrm{pair}}$)")
    plt.title("Evolution of Distinct Causal Histories")

    _finalize_and_save("ancestral_diversity.png")

def plot_ancestry_depth() -> None:
    """Plot mean and maximum temporal reach (Delta n) of retained causal ancestry."""
    df = pd.read_csv(CSV_DIR / "ancestry_depth.csv")

    plt.figure(figsize=(10, 6))

    # Mean temporal depth across active events
    plt.plot(
        df["step"],
        df["mean_depth"],
        label="Mean Temporal Depth ($\\Delta n$)",
        color="#1f77b4",
        linewidth=2,
    )

    if "std_depth" in df.columns:
        plt.fill_between(
            df["step"],
            np.maximum(0, df["mean_depth"] - df["std_depth"]),
            df["mean_depth"] + df["std_depth"],
            color="#1f77b4",
            alpha=0.2,
            label="Std Dev ($\\pm 1\\sigma$)",
        )

    # Longest surviving causal memory anchor
    plt.plot(
        df["step"],
        df["max_depth"],
        label="Max Temporal Reach ($\\max \\Delta n$)",
        color="#ff7f0e",
        linewidth=2,
    )

    plt.legend(loc="upper left")
    plt.xlabel("Asynchronous Interaction Step")
    plt.ylabel("Temporal Depth (Local Update Ticks $\\Delta n$)")
    plt.title("Causal Ancestry Depth (Temporal Memory Horizon)")

    _finalize_and_save("ancestry_depth.png")

def plot_history_mixing() -> None:
    """Plot localized Jaccard history overlap across interacting neighbor edges."""
    df = pd.read_csv(CSV_DIR / "history_mixing.csv")

    plt.figure(figsize=(10, 6))

    plt.plot(
        df["step"],
        df["mixing_mean"],
        label="Mean Jaccard Overlap",
        color="purple",
        linewidth=2,
    )

    if "mixing_std" in df.columns:
        plt.fill_between(
            df["step"],
            np.maximum(0.0, df["mixing_mean"] - df["mixing_std"]),
            np.minimum(1.0, df["mixing_mean"] + df["mixing_std"]),
            color="purple",
            alpha=0.2,
            label="Std Dev ($\\pm 1\\sigma$)",
        )

    plt.legend(loc="upper right")
    plt.xlabel("Asynchronous Interaction Step")
    plt.ylabel("Mean Jaccard Overlap")
    plt.title("History Mixing Across Causal Boundaries")

    _finalize_and_save("history_mixing.png")

def plot_horizon_size() -> None:
    """Plot mean and maximum past causal-cone event volume |Past(i, n_i)|."""
    df = pd.read_csv(CSV_DIR / "horizon_size.csv")

    plt.figure(figsize=(10, 6))

    plt.plot(
        df["step"],
        df["mean_horizon"],
        label="Mean Horizon Volume",
        color="#1f77b4",
        linewidth=2,
    )

    if "std_horizon" in df.columns:
        plt.fill_between(
            df["step"],
            np.maximum(0.0, df["mean_horizon"] - df["std_horizon"]),
            df["mean_horizon"] + df["std_horizon"],
            color="#1f77b4",
            alpha=0.2,
            label="Std Dev ($\\pm 1\\sigma$)",
        )

    plt.plot(
        df["step"],
        df["max_horizon"],
        label="Max Horizon Volume",
        color="#ff7f0e",
        linewidth=2,
    )

    plt.legend(loc="upper left")
    plt.xlabel("Asynchronous Interaction Step")
    plt.ylabel("Accessible History (Event Count)")
    plt.title("Temporal Horizon Size (Past Light-Cone Volume)")

    _finalize_and_save("horizon_size.png")

def plot_horizon_gradient() -> None:
    """Plot mean and maximum spatial horizon gradient |Delta H_ij| across active edges."""
    df = pd.read_csv(CSV_DIR / "horizon_gradient.csv")

    plt.figure(figsize=(10, 6))

    plt.plot(
        df["step"],
        df["mean_gradient"],
        color="darkorange",
        linewidth=2,
        label="Mean Spatial Gradient ($\\langle |\\Delta H_{ij}| \\rangle$)",
    )

    if "std_gradient" in df.columns:
        plt.fill_between(
            df["step"],
            np.maximum(0.0, df["mean_gradient"] - df["std_gradient"]),
            df["mean_gradient"] + df["std_gradient"],
            color="darkorange",
            alpha=0.2,
            label="Std Dev ($\\pm 1\\sigma$)",
        )

    if "max_gradient" in df.columns:
        plt.plot(
            df["step"],
            df["max_gradient"],
            color="#d62728",
            linewidth=1.5,
            linestyle="--",
            label="Max Horizon Cliff ($\\max |\\Delta H_{ij}|$)",
        )

    plt.xlabel("Asynchronous Interaction Step")
    plt.ylabel("Horizon Gradient ($|\\Delta H_{ij}|$ Events)")
    plt.title("Spatial Causal Horizon Gradient Across Active Edges")
    plt.legend(loc="upper left")

    _finalize_and_save("horizon_gradient.png")

def plot_chain_antichain() -> None:
    """Plot global remembered past volume and global incomparable event counts."""
    df = pd.read_csv(CSV_DIR / "chain_antichain.csv")

    plt.figure(figsize=(10, 6))

    plt.plot(df["step"], df["mean_chain"], label="Mean Chain", color="#1f77b4", linewidth=2)
    if "std_chain" in df.columns:
        plt.fill_between(
            df["step"],
            np.maximum(0, df["mean_chain"] - df["std_chain"]),
            df["mean_chain"] + df["std_chain"],
            color="#1f77b4",
            alpha=0.2,
            label="Chain ($\\pm1\\sigma$)",
        )

    plt.plot(df["step"], df["max_chain"], label="Max Chain", linewidth=2, color="#ff7f0e")
    plt.plot(df["step"], df["mean_antichain"], label="Mean Antichain", linewidth=2, color="#2ca02c")

    if "std_antichain" in df.columns:
        plt.fill_between(
            df["step"],
            np.maximum(0, df["mean_antichain"] - df["std_antichain"]),
            df["mean_antichain"] + df["std_antichain"],
            color="#2ca02c",
            alpha=0.2,
            label="Antichain ($\\pm1\\sigma$)",
        )

    plt.plot(df["step"], df["max_antichain"], label="Max Antichain", linewidth=2, color="#d62728")

    plt.legend()
    plt.xlabel("Asynchronous Interaction Step")
    plt.ylabel("Event Count")
    plt.title("Chain / Antichain Statistics")

    _finalize_and_save("chain_antichain.png")

def plot_chain_antichain_ratio() -> None:
    """Plot global incomparable-to-past event ratio R_CA over time."""
    df = pd.read_csv(CSV_DIR / "chain_antichain_ratio.csv")

    plt.figure(figsize=(10, 6))

    plt.plot(
        df["step"],
        df["R_CA"],
        color="#d62728",
        linewidth=2,
        label=r"$R_{CA}=\langle A\rangle/\langle C\rangle$",
    )

    if "std_chain" in df.columns and "std_antichain" in df.columns:
        upper = (df["mean_antichain"] + df["std_antichain"]) / np.maximum(
            1e-12, df["mean_chain"] - df["std_chain"]
        )
        lower = np.maximum(0, df["mean_antichain"] - df["std_antichain"]) / np.maximum(
            1e-12, df["mean_chain"] + df["std_chain"]
        )
        plt.fill_between(df["step"], lower, upper, alpha=0.2, color="#d62728")

    plt.xlabel("Asynchronous Interaction Step")
    plt.ylabel(r"$R_{CA}$")
    plt.title("Chain / Antichain Ratio")
    plt.legend()

    _finalize_and_save("chain_antichain_ratio.png")

def plot_chain_antichain_stats() -> None:
    """Plot causal diamond chain length <C>, antichain width <A>, and aspect ratio R_CA (Fig. 14)."""
    df = pd.read_csv(CSV_DIR / "chain_antichain_stats.csv")
    df = df[df["mean_chain"] > 0].copy()

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8), sharex=True)

    # Panel 1: Bounded chain vs. antichain lengths inside causal diamonds
    ax1.plot(df["step"], df["mean_chain"], color="#1f77b4", linewidth=2, label="Mean Chain Length $\\langle C \\rangle$")
    ax1.fill_between(
        df["step"],
        np.maximum(0, df["mean_chain"] - df["std_chain"]),
        df["mean_chain"] + df["std_chain"],
        color="#1f77b4",
        alpha=0.2,
    )
    ax1.plot(df["step"], df["mean_antichain"], color="#2ca02c", linewidth=2, label="Mean Antichain Width $\\langle A \\rangle$")
    ax1.fill_between(
        df["step"],
        np.maximum(0, df["mean_antichain"] - df["std_antichain"]),
        df["mean_antichain"] + df["std_antichain"],
        color="#2ca02c",
        alpha=0.2,
    )
    ax1.set_ylabel("Diamond Event Count")
    ax1.set_title("Causal Diamond Time-Like Chains vs. Space-Like Antichains")
    ax1.legend(loc="upper left")
    ax1.grid(True, linestyle=":", alpha=0.6)

    # Panel 2: Space-to-time aspect ratio R_CA = <A> / <C>
    r_ca = df["R_CA"] if "R_CA" in df.columns else (df["mean_antichain"] / df["mean_chain"])
    ax2.plot(df["step"], r_ca, color="#d62728", linewidth=2, label="$R_{CA} = \\langle A \\rangle / \\langle C \\rangle$")
    ax2.axhline(y=1.0, color="black", linestyle="--", alpha=0.5, label="Isotropic Causal Diamond ($R_{CA}=1$)")
    ax2.set_ylabel("Aspect Ratio $R_{CA}$")
    ax2.set_xlabel("Asynchronous Interaction Step")
    ax2.set_title("Space-Like to Time-Like Aspect Ratio $R_{CA}$")
    ax2.legend(loc="upper left")
    ax2.grid(True, linestyle=":", alpha=0.6)

    plt.tight_layout()
    PLOT_DIR.mkdir(parents=True, exist_ok=True)
    out_file = PLOT_DIR / "chain_antichain_stats.png"

    plt.savefig(out_file, dpi=300)
    plt.close()
    print(f"Saved: {out_file}")

def plot_memory_merger_distributions(
    pkl_path: str | Path = cfg.FINAL_PKL_PATH,
    csv_path: str | Path = CSV_DIR / "memory_merger_stats.csv",
    out_dir: str | Path = PLOT_DIR,
) -> None:
    """Plot 3-panel distribution of remembered memory size M(e) and causal merger branches (Fig. 15)."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load late-time snapshot (e.g., step 25000) for exact histograms
    with open(pkl_path, "rb") as f:
        snap = pickle.load(f)

    past = snap["causal_past"]
    events = snap["event_set"]

    mem_sizes = [len(past.get(e, {})) for e in events]
    branch_counts = [
        len(
            {
                node_id
                for (node_id, _) in (
                    past.get(e, {}).keys() if isinstance(past.get(e, {}), dict) else past.get(e, [])
                )
            }
        )
        for e in events
    ]

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8))

    # Panel 1: Histogram of Memory Size M(e) = |Past(e)|
    axes[0].hist(
        mem_sizes,
        bins=range(0, (max(mem_sizes) if mem_sizes else 0) + 2),
        color="#1f77b4",
        edgecolor="black",
        alpha=0.85,
    )
    axes[0].set_yscale("log")
    axes[0].set_xlabel("Remembered History Size $M(e) = |\\mathrm{Past}(e)|$")
    axes[0].set_ylabel("Event Count (Log Scale)")
    axes[0].set_title(f"Memory Size Distribution (Step {snap['step']})")
    axes[0].grid(True, which="both", linestyle=":", alpha=0.5)

    # Panel 2: Histogram of Independent Causal Branches (Distinct Ancestor Nodes)
    axes[1].hist(
        branch_counts,
        bins=range(0, (max(branch_counts) if branch_counts else 0) + 2),
        color="#d62728",
        edgecolor="black",
        alpha=0.85,
    )
    axes[1].set_yscale("log")
    axes[1].set_xlabel("Independent Ancestor Nodes (Branch Count)")
    axes[1].set_ylabel("Event Count (Log Scale)")
    axes[1].set_title("Causal Merger Branch Distribution")
    axes[1].grid(True, which="both", linestyle=":", alpha=0.5)

    # Panel 3: Time Evolution of Chain Baseline vs. Rare Merger Tail (from CSV)
    if Path(csv_path).exists():
        df = pd.read_csv(csv_path)
        axes[2].plot(df["step"], df["mean_memory_size"], color="#1f77b4", linewidth=2, label="Mean $M(e)$ (Bulk Chains)")
        axes[2].plot(df["step"], df["p95_memory_size"], color="#ff7f0e", linewidth=2, linestyle="--", label="95th Percentile (Mergers)")
        axes[2].plot(df["step"], df["max_memory_size"], color="#d62728", linewidth=1.5, label="Max $M(e)$ (Horizon Cap)")
        axes[2].set_xlabel("Asynchronous Interaction Step")
        axes[2].set_ylabel("Memory Size $M(e)$")
        axes[2].set_title("Chain Baseline vs. Merger Tail")
        axes[2].legend(loc="upper left", fontsize=11)
        axes[2].grid(True, linestyle=":", alpha=0.5)

    plt.tight_layout()
    out_file = out_dir / "memory_merger_distributions.png"
    plt.savefig(out_file, dpi=300)
    plt.close()
    print(f"Saved: {out_file}")

def plot_recursive_ancestry_closure() -> None:
    """Plot remembered history <|Past|> vs. transitive closure <|Past*|> and survival ratio R(t) (Fig. 10 Right)."""
    df = pd.read_csv(CSV_DIR / "recursive_ancestry_closure.csv")
    df = df[df["mean_past"] > 0].copy()

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8), sharex=True)

    # Panel 1: Remembered History |Past| vs. Full Unforgotten Ancestry |Past*|
    ax1.plot(
        df["step"],
        df["mean_past_star"],
        color="#d62728",
        linewidth=2,
        label="Unforgotten Closure $\\langle |\\mathrm{Past}^*| \\rangle$",
    )
    ax1.plot(
        df["step"],
        df["mean_past"],
        color="#1f77b4",
        linewidth=2,
        label="Remembered History $\\langle |\\mathrm{Past}| \\rangle$",
    )
    ax1.set_yscale("log")
    ax1.set_ylabel("Mean Ancestor Count (Log Scale)")
    ax1.set_title("Remembered Causal History vs. Unforgotten Transitive Closure")
    ax1.legend(loc="upper left")
    ax1.grid(True, which="both", linestyle=":", alpha=0.6)

    # Panel 2: Memory Survival Ratio R = <|Past|> / <|Past*|>
    ax2.plot(
        df["step"],
        df["survival_ratio"],
        color="purple",
        linewidth=2,
        label="Memory Survival Ratio $R = \\langle |\\mathrm{Past}| \\rangle / \\langle |\\mathrm{Past}^*| \\rangle$",
    )
    ax2.set_ylabel("Survival Ratio $R$")
    ax2.set_xlabel("Asynchronous Interaction Step")
    ax2.set_title("Causal Memory Survival Ratio $R(t)$")
    ax2.legend(loc="upper right")
    ax2.grid(True, linestyle=":", alpha=0.6)

    plt.tight_layout()
    PLOT_DIR.mkdir(parents=True, exist_ok=True)
    out_file = PLOT_DIR / "memory_merger_distributions.png"
    plt.savefig(out_file, dpi=300)
    plt.close()
    print(f"Saved: {out_file}")    

def plot_horizon_gap(out_dir: str | Path = PLOT_DIR) -> None:
    """
    Plot temporal evolution of the Horizon Gap Delta d_HG(t) = d_3(t) - d_2(t)
    from single-run multi_scale_dimensions.csv.
    """
    csv_path = CSV_DIR / "multi_scale_dimensions.csv"
    if not csv_path.exists():
        return

    df = pd.read_csv(csv_path).dropna(subset=["step", "d2", "d3"]).copy()
    if df.empty:
        return

    df["delta_d_HG"] = df["d3"] - df["d2"]
    rolling_mean = df["delta_d_HG"].rolling(window=15, min_periods=1, center=True).mean()
    rolling_std = df["delta_d_HG"].rolling(window=15, min_periods=1, center=True).std().fillna(0.0)

    fig, ax = plt.subplots(figsize=(10, 5.5))
    ax.plot(df["step"], df["delta_d_HG"], color="gray", alpha=0.35, linewidth=1.0, label="Instantaneous $\\Delta d_{HG}(t)$")
    ax.plot(df["step"], rolling_mean, color="#9467bd", linewidth=2.2, label="Rolling Mean $\\langle \\Delta d_{HG}(t) \\rangle$")
    ax.fill_between(
        df["step"],
        rolling_mean - rolling_std,
        rolling_mean + rolling_std,
        color="#9467bd",
        alpha=0.2,
        label="Rolling Std Dev ($\\pm 1\\sigma$)",
    )
    ax.axhline(y=0.35, color="black", linestyle="--", linewidth=1.2, alpha=0.7, label="Reference ($0.35$)")
    ax.set_xlabel("Asynchronous Interaction Step ($t$)")
    ax.set_ylabel("Horizon Gap $\\Delta d_{HG} = d_3 - d_2$")
    ax.set_title("Temporal Evolution of the Horizon Gap $\\Delta d_{HG}(t)$")
    ax.legend(loc="lower right")
    ax.grid(True, linestyle=":", alpha=0.6)

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    out_file = out_path / "horizon_gap_evolution.png"
    plt.savefig(out_file, dpi=300)
    plt.close()
    print(f"Saved: {out_file}")  

def plot_horizon_correlations(out_dir: str | Path = PLOT_DIR) -> None:
    """
    Plot max(Delta n) vs. system size N and H_pair vs. d_eff (d_2, d_3)
    directly from single-run CSVs (multi_scale_dimensions.csv, ancestry_depth.csv,
    and ancestral_diversity.csv).
    """
    dim_path = CSV_DIR / "multi_scale_dimensions.csv"
    depth_path = CSV_DIR / "ancestry_depth.csv"
    div_path = CSV_DIR / "ancestral_diversity.csv"

    if not (dim_path.exists() and depth_path.exists() and div_path.exists()):
        return

    df_dim = pd.read_csv(dim_path)[["step", "num_nodes", "d2", "d3"]]
    df_depth = pd.read_csv(depth_path)[["step", "max_depth"]]
    df_div = pd.read_csv(div_path)[["step", "H_pair_mean"]]

    df = (
        df_dim.merge(df_depth, on="step", how="inner")
        .merge(df_div, on="step", how="inner")
        .dropna(subset=["num_nodes", "d2", "d3", "max_depth", "H_pair_mean"])
    )
    if df.empty:
        return

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.5))

    # Panel 1: max(Delta n) vs. N
    ax1.scatter(df["num_nodes"], df["max_depth"], color="gray", s=14, alpha=0.35, label="Sampled Steps")
    grouped_n = df.groupby("num_nodes")["max_depth"].agg(["mean", "std"]).reset_index()
    ax1.plot(grouped_n["num_nodes"], grouped_n["mean"], color="#d62728", linewidth=2, label="Mean $\\max(\\Delta n)$")
    ax1.fill_between(
        grouped_n["num_nodes"],
        np.maximum(0.0, grouped_n["mean"] - grouped_n["std"].fillna(0.0)),
        grouped_n["mean"] + grouped_n["std"].fillna(0.0),
        color="#d62728",
        alpha=0.2,
        label="$\\pm 1\\sigma$",
    )
    ax1.set_xlabel("System Size / Node Count ($N$)")
    ax1.set_ylabel("Max Temporal Reach ($\\max \\Delta n$)")
    ax1.set_title("Temporal Reach $\\max(\\Delta n)$ vs. System Size $N$")
    ax1.legend(loc="upper left")
    ax1.grid(True, linestyle=":", alpha=0.6)

    # Panel 2: H_pair vs. d_eff (Estimator 2 & Estimator 3)
    ax2.scatter(
        df["d2"],
        df["H_pair_mean"],
        color="#2ca02c",
        s=18,
        alpha=0.5,
        label="Est 2: Strict Past ($d_2$)",
    )
    ax2.scatter(
        df["d3"],
        df["H_pair_mean"],
        color="#1f77b4",
        s=18,
        alpha=0.5,
        label="Est 3: Global Continuum ($d_3$)",
    )
    ax2.set_xlabel("Effective Dimension ($d_{\\mathrm{eff}}$)")
    ax2.set_ylabel("Pairwise Ancestral Diversity ($H_{\\mathrm{pair}}$)")
    ax2.set_title("Causal Isolation $H_{\\mathrm{pair}}$ vs. Effective Dimension $d_{\\mathrm{eff}}$")
    ax2.legend(loc="lower left")
    ax2.grid(True, linestyle=":", alpha=0.6)

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    out_file = out_path / "horizon_correlations.png"
    plt.savefig(out_file, dpi=300)
    plt.close()
    print(f"Saved: {out_file}")      
