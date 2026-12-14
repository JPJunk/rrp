import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

def load_and_merge_csvs(csv_paths):
    """Loads one or more partial sweep CSVs, normalizes float keys, and assigns unique trajectory IDs."""
    if isinstance(csv_paths, (str, Path)):
        csv_paths = [csv_paths]

    dfs = []
    for file_idx, path in enumerate(csv_paths):
        df_part = pd.read_csv(path)
        # Round parameter columns to prevent floating-point split cells
        for col in ["w_new", "L_crit", "gamma_decay"]:
            if col in df_part.columns:
                df_part[col] = df_part[col].round(4)
        # Create a globally unique run identifier across merged CSV files
        df_part["unique_run_id"] = f"f{file_idx}_r" + df_part["run"].astype(str)
        dfs.append(df_part)

    df = pd.concat(dfs, ignore_index=True)
    # Deduplicate if overlapping batches were merged
    df = df.drop_duplicates(subset=["w_new", "L_crit", "gamma_decay", "unique_run_id", "step"])
    return df

def generate_summary_plots(csv_paths, out_dir):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    df = load_and_merge_csvs(csv_paths)

    max_step = df["step"].max()
    df_final = df[df["step"] == max_step]

    w_vals = sorted(df_final["w_new"].unique())
    all_gammas = sorted(df_final["gamma_decay"].unique())
    all_lcrits = sorted(df_final["L_crit"].unique())

    estimators = [
        ("d_est1", "Estimator 1: Instantaneous Frontier ($d_{\\mathrm{eff}}$)", "phase_sweep_est1.png"),
        ("d_est2", "Estimator 2: Strict Past Ensemble ($d_{\\mathrm{eff}}$)", "phase_sweep_est2.png"),
        ("d_est3", "Estimator 3: Global Continuum ($d_{\\mathrm{eff}}$)", "phase_sweep_est3.png"),
    ]

    for col, title_prefix, filename in estimators:
        fig_width = max(8.0, 4.2 * len(w_vals) + 1.2)
        fig_height = max(5.2, 0.85 * len(all_gammas) + 2.2)

        fig, axes = plt.subplots(
            1,
            len(w_vals),
            figsize=(fig_width, fig_height),
            sharey=True,
            constrained_layout=True,
        )
        if len(w_vals) == 1:
            axes = [axes]

        vmin = df_final[col].min()
        vmax = df_final[col].max()

        for idx, w in enumerate(w_vals):
            ax = axes[idx]
            sub = df_final[df_final["w_new"] == w]

            # Reindex onto the full global (gamma_decay, L_crit) grid so all panels align identically
            piv_dim = (
                sub.groupby(["gamma_decay", "L_crit"])[col]
                .mean()
                .unstack()
                .reindex(index=all_gammas, columns=all_lcrits)
            )
            piv_nodes = (
                sub.groupby(["gamma_decay", "L_crit"])["num_nodes"]
                .mean()
                .unstack()
                .reindex(index=all_gammas, columns=all_lcrits)
            )
            piv_counts = (
                sub.groupby(["gamma_decay", "L_crit"])["unique_run_id"]
                .nunique()
                .unstack()
                .reindex(index=all_gammas, columns=all_lcrits)
            )

            annot_matrix = np.full(piv_dim.shape, "", dtype=object)
            for r_i, g_val in enumerate(all_gammas):
                for c_i, l_val in enumerate(all_lcrits):
                    n_val = piv_nodes.loc[g_val, l_val]
                    r_cnt = piv_counts.loc[g_val, l_val]
                    if pd.notnull(n_val) and pd.notnull(r_cnt):
                        annot_matrix[r_i, c_i] = f"{n_val:.0f}\n(n={int(r_cnt)})"

            sns.heatmap(
                piv_dim,
                ax=ax,
                cmap="bone",
                vmin=vmin,
                vmax=vmax,
                annot=annot_matrix,
                fmt="",
                annot_kws={"size": 7.5, "weight": "bold", "color": "crimson", "clip_on": True},
                cbar=False,
                xticklabels=[f"{x:g}" for x in all_lcrits],
                yticklabels=[f"{g:.4f}" for g in all_gammas],
            )

            # Explicitly clip any stray text objects and keep y-tick labels horizontal
            for txt in ax.texts:
                txt.set_clip_on(True)

            ax.invert_yaxis()
            ax.tick_params(axis="y", rotation=0, labelsize=12)
            ax.tick_params(axis="x", rotation=0, labelsize=12)
            ax.set_title(f"$w_{{new}} = {w:.4f}$", fontsize=14, pad=8)
            ax.set_xlabel("Expansion Threshold ($L_{\\mathrm{crit}}$)", fontsize=13)
            ax.set_ylabel("Memory Decay ($\\gamma$)" if idx == 0 else "", fontsize=13)

        # Shared colorbar cleanly placed outside the subplots without squeezing axes
        norm = plt.Normalize(vmin=vmin, vmax=vmax)
        sm = plt.cm.ScalarMappable(cmap="bone", norm=norm)
        sm.set_array([])
        cbar = fig.colorbar(sm, ax=axes, location="right", shrink=0.88, pad=0.02)
        cbar.set_label("Effective Dimension ($d_{\\mathrm{eff}}$)", fontsize=13)

        fig.suptitle(
            f"{title_prefix}\nCell Text: Mean Final Node Count ($N$) and Run Count ($n$)",
            fontsize=15,
            fontweight="bold",
        )

        plt.savefig(out_dir / filename, dpi=300, bbox_inches="tight")
        plt.close(fig)
        print(f"Saved: {out_dir / filename}")
        

    # --- Compact 4-Panel Evolution Summary for the Target Benchmark Regime (Fig. 23) ---
    center_df = df[
        (np.isclose(df["w_new"], 0.1333, atol=1e-4))
        & (np.isclose(df["L_crit"], 0.0, atol=1e-5))
        & (np.isclose(df["gamma_decay"], 0.9666, atol=1e-4))
    ]

    if not center_df.empty:
        fig, axes = plt.subplots(2, 2, figsize=(13, 8.5), sharex=True)
        grouped = center_df.groupby("step")
        n_runs = center_df["unique_run_id"].nunique()

        panels = [
            (axes[0, 0], "num_nodes", "Global Node Count ($N$)", "Node Volume Evolution", "black"),
            (axes[0, 1], "d_est1", "Estimator 1 ($d_{\\mathrm{eff}}$)", "Est 1: Instantaneous Frontier", "#1f77b4"),
            (axes[1, 0], "d_est2", "Estimator 2 ($d_{\\mathrm{eff}}$)", "Est 2: Strict Past Ensemble", "#2ca02c"),
            (axes[1, 1], "d_est3", "Estimator 3 ($d_{\\mathrm{eff}}$)", "Est 3: Global Continuum", "#d62728"),
        ]

        for ax, col, ylabel, title, color in panels:
            mean_s = grouped[col].mean()
            std_s = grouped[col].std().fillna(0.0)
            ax.plot(mean_s.index, mean_s.values, color=color, linewidth=2.0, label=f"Mean ({n_runs} runs)")
            ax.fill_between(
                mean_s.index,
                mean_s - std_s,
                mean_s + std_s,
                color=color,
                alpha=0.2,
                label="$\\pm 1\\sigma$",
            )
            ax.set_ylabel(ylabel, fontsize=12)
            ax.set_title(title, fontsize=13, fontweight="bold")
            ax.tick_params(labelsize=11)
            ax.grid(True, linestyle=":", alpha=0.5)
            ax.legend(loc="best", fontsize=11)

        axes[1, 0].set_xlabel("Asynchronous Interaction Step", fontsize=12)
        axes[1, 1].set_xlabel("Asynchronous Interaction Step", fontsize=12)
        fig.suptitle(
            "Target Regime Evolution ($w_{\\mathrm{new}}=0.1333, L_{\\mathrm{crit}}=0.0, \\gamma=0.9666$)",
            fontsize=15,
            fontweight="bold",
        )
        plt.tight_layout()
        out_file = out_dir / "target_regime_evolution_4panel.png"
        plt.savefig(out_file, dpi=300)
        plt.close()
        print(f"Saved: {out_file}")

def plot_w_gamma_phase_maps(csv_paths, out_dir):
    out_dir = Path(out_dir)
    df = load_and_merge_csvs(csv_paths).dropna(subset=["d_est2", "d_est3", "H_pair"])
    if df.empty:
        return

    df["delta_d_hg"] = df["d_est3"] - df["d_est2"]
    max_step = df["step"].max()
    df_final = df[df["step"] == max_step]

    l_crit_vals = sorted(df_final["L_crit"].unique())
    panels = [
        ("d_est2", "Estimator 2: $d_2 = F(w_{\\mathrm{new}}, \\gamma)$", "viridis", "{:.2f}"),
        ("d_est3", "Estimator 3: $d_3 = F(w_{\\mathrm{new}}, \\gamma)$", "magma", "{:.2f}"),
        ("H_pair", "Causal Isolation: $H_{\\mathrm{pair}} = F(w_{\\mathrm{new}}, \\gamma)$", "cividis", "{:.3f}"),
        ("delta_d_hg", "Horizon Gap: $\\Delta d_{HG} = d_3 - d_2$", "plasma", "{:.2f}"),
    ]

    for l_val in l_crit_vals:
        sub = df_final[df_final["L_crit"] == l_val]
        if sub.empty:
            continue

        fig, axes = plt.subplots(2, 2, figsize=(13, 10.5))
        axes_flat = axes.flatten()

        piv_nodes = sub.groupby(["gamma_decay", "w_new"])["num_nodes"].mean().unstack()
        piv_counts = sub.groupby(["gamma_decay", "w_new"])["unique_run_id"].nunique().unstack()

        for ax, (col, title, cmap, fmt_str) in zip(axes_flat, panels):
            piv_val = sub.groupby(["gamma_decay", "w_new"])[col].mean().unstack()

            annot_matrix = piv_val.copy().astype(str)
            for g_idx in piv_val.index:
                for w_idx in piv_val.columns:
                    val = piv_val.loc[g_idx, w_idx]
                    n_val = piv_nodes.loc[g_idx, w_idx]
                    r_cnt = piv_counts.loc[g_idx, w_idx]
                    if pd.notnull(val) and pd.notnull(n_val):
                        annot_matrix.loc[g_idx, w_idx] = f"{fmt_str.format(val)}\n(N={n_val:.0f}, n={int(r_cnt)})"
                    else:
                        annot_matrix.loc[g_idx, w_idx] = ""

            sns.heatmap(
                piv_val,
                ax=ax,
                cmap=cmap,
                annot=annot_matrix.values,
                fmt="",
                annot_kws={"size": 8, "weight": "bold"},
                cbar=True
            )
            ax.invert_yaxis()
            ax.set_title(title, fontsize=14.5, fontweight="bold")
            ax.set_xlabel("Coupling Strength ($w_{\\mathrm{new}}$)")
            ax.set_ylabel("Memory Decay ($\\gamma$)")

        fig.suptitle(
            f"RRP Phase Landscape $F(w_{{\\mathrm{{new}}}}, \\gamma)$ at $L_{{\\mathrm{{crit}}}} = {l_val:.4f}$\n"
            f"Cell Values Show Ensemble Mean, Final Node Count (N), and Runs (n)",
            fontsize=16,
            fontweight="bold",
            y=0.98
        )
        plt.tight_layout(rect=[0, 0, 1, 0.93])
        plt.savefig(out_dir / f"phase_map_w_gamma_L{l_val:.4f}.png", dpi=300, bbox_inches="tight")
        plt.close()
        print(f"Saved: {out_dir / 'phase_map_w_gamma_L{l_val:.4f}.png'}")

def plot_horizon_gap(csv_paths, out_dir, target_only=True):
    """Plots Delta d_HG(t) using unique_run_id so merged CSVs never collide."""
    out_dir = Path(out_dir)
    df = load_and_merge_csvs(csv_paths).dropna(subset=["d_est2", "d_est3"])
    if target_only:
        df = df[(df["w_new"] == 0.1333) & (df["L_crit"] == 0.0) & (df["gamma_decay"] == 0.9666)]
    if df.empty:
        return

    df["delta_d_HG"] = df["d_est3"] - df["d_est2"]
    fig, ax = plt.subplots(figsize=(10, 5.5))

    for _, group in df.groupby(["w_new", "L_crit", "gamma_decay", "unique_run_id"]):
        g_sorted = group.sort_values("step")
        ax.plot(g_sorted["step"], g_sorted["delta_d_HG"], color="gray", alpha=0.25, linewidth=1.0)

    # Compute cell-balanced ensemble mean so 10-run configs do not outweigh 3-run configs
    cell_means = df.groupby(["w_new", "L_crit", "gamma_decay", "step"])["delta_d_HG"].mean().reset_index()
    grouped = cell_means.groupby("step")["delta_d_HG"].agg(["mean", "std"]).reset_index()

    # If only 1 parameter config is plotted, use run-level std dev directly
    if len(df[["w_new", "L_crit", "gamma_decay"]].drop_duplicates()) == 1:
        grouped = df.groupby("step")["delta_d_HG"].agg(["mean", "std"]).reset_index()

    ax.plot(grouped["step"], grouped["mean"], color="#9467bd", linewidth=2.2, label="Ensemble Mean $\\langle \\Delta d_{HG}(t) \\rangle$")
    ax.fill_between(
        grouped["step"],
        grouped["mean"] - grouped["std"].fillna(0),
        grouped["mean"] + grouped["std"].fillna(0),
        color="#9467bd",
        alpha=0.2,
        label="Std Dev ($\\pm 1\\sigma$)"
    )
    ax.axhline(y=0.35, color="black", linestyle="--", linewidth=1.2, alpha=0.7, label="Reference ($0.35$)")
    ax.set_xlabel("Asynchronous Interaction Step ($t$)")
    ax.set_ylabel("Horizon Gap $\\Delta d_{HG} = d_3 - d_2$")
    ax.set_title("Temporal Evolution of the Horizon Gap $\\Delta d_{HG}(t)$")
    ax.legend(loc="lower right", fontsize=12)
    ax.grid(True, linestyle=":", alpha=0.6)
    plt.tight_layout()
    plt.savefig(out_dir / "horizon_gap_evolution.png", dpi=300)
    plt.close()
    print(f"Saved: {out_dir / 'horizon_gap_evolution.png'}")

def plot_horizon_correlations(csv_path, out_dir):
    """Plots max(delta_n) vs N and H_pair vs d_eff across all sweep runs."""
    df = pd.read_csv(csv_path).dropna(subset=["d_est2", "d_est3", "max_delta_n", "H_pair"])
    if df.empty:
        return

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.5))

    # --- PANEL 1: max(delta_n) vs N ---
    ax1.scatter(df["num_nodes"], df["max_delta_n"], color="gray", s=8, alpha=0.25, label="All Runs")
    grouped_n = df.groupby("num_nodes")["max_delta_n"].agg(["mean", "std"]).reset_index()
    ax1.plot(grouped_n["num_nodes"], grouped_n["mean"], color="#d62728", linewidth=2, label="Ensemble Mean")
    ax1.fill_between(
        grouped_n["num_nodes"],
        np.maximum(0, grouped_n["mean"] - grouped_n["std"].fillna(0)),
        grouped_n["mean"] + grouped_n["std"].fillna(0),
        color="#d62728",
        alpha=0.2,
        label="$\\pm 1\\sigma$"
    )
    ax1.set_xlabel("System Size / Node Count ($N$)")
    ax1.set_ylabel("Max Temporal Reach ($\\max \\Delta n$)")
    ax1.set_title("Temporal Reach $\\max(\\Delta n)$ vs. System Size $N$")
    ax1.legend(loc="upper left", fontsize=12)
    ax1.grid(True, linestyle=":", alpha=0.6)

    # --- PANEL 2: H_pair vs d_eff (Estimator 2 & Estimator 3) ---
    ax2.scatter(df["d_est2"], df["H_pair"], color="#2ca02c", s=10, alpha=0.35, label="Est 2: Strict Past ($d_{\\mathrm{eff}}$)")
    ax2.scatter(df["d_est3"], df["H_pair"], color="#1f77b4", s=10, alpha=0.35, label="Est 3: Global Continuum ($d_{\\mathrm{eff}}$)")
    ax2.set_xlabel("Effective Dimension ($d_{\\mathrm{eff}}$)")
    ax2.set_ylabel("Pairwise Ancestral Diversity ($H_{\\mathrm{pair}}$)")
    ax2.set_title("Causal Isolation $H_{\\mathrm{pair}}$ vs. Effective Dimension $d_{\\mathrm{eff}}$")
    ax2.legend(loc="lower left", fontsize=12)
    ax2.grid(True, linestyle=":", alpha=0.6)

    plt.tight_layout()
    plt.savefig(out_dir / "horizon_correlations.png", dpi=300)
    plt.close()
    print(f"Saved: {out_dir / 'horizon_correlations.png'}")


if __name__ == "__main__":
    # Pass either a single merged CSV or a list of partial batch CSVs:
    batch_files = [
        "./rrp_sweep_results/rrp_sweep_metrics.csv",
        # "rrp_sweep_results/batch2_metrics.csv",
    ]
    out_folder = Path("rrp_sweep_results")
    generate_summary_plots(batch_files, out_folder)
    plot_w_gamma_phase_maps(batch_files, out_folder)
    plot_horizon_gap(batch_files, out_folder, target_only=False)

    plot_horizon_correlations(batch_files[0], out_folder)