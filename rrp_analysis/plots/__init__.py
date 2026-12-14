import matplotlib.pyplot as plt

def apply_publication_style() -> None:
    """Scale Matplotlib fonts so labels remain crisp and readable at 0.32–0.48\\textwidth."""
    plt.rcParams.update({
        "font.size": 13,
        "axes.titlesize": 15,
        "axes.labelsize": 14,
        "xtick.labelsize": 12,
        "ytick.labelsize": 12,
        "legend.fontsize": 11,
        "figure.titlesize": 16,
    })


from .ancestry_plots import (
    plot_ancestry_survived,
    plot_ancestral_diversity,
    plot_history_mixing,
    plot_horizon_size,
    plot_ancestry_depth,
    plot_horizon_gradient,
    plot_chain_antichain,
    plot_chain_antichain_ratio,
    plot_chain_antichain_stats,
    plot_memory_merger_distributions,
    plot_recursive_ancestry_closure,
    plot_horizon_correlations,
    plot_horizon_gap,
)
from .symmetry_plots import (
    plot_harmonic_spectrum,
    plot_hub_harmonic_spectrum,
    plot_prime_spectrum,
)
from .topology_plots import (
    plot_degree_stats,
    plot_relational_load,
    plot_hub_ratio,
    plot_hub_scaling,
    plot_hub_dominance_vs_N,
    plot_components,
    plot_giant_component,
    plot_proper_time_dilation,
)
from .dimension_plots import generate_all_dimension_plots
from .network_maps import (
    generate_paper_network_maps,
)

def run_all_plots(
    final_pkl_path: str = "rrp_raw_steps/rrp_step_25000.pkl",
    csv_dir: str = "output/csv",
    out_dir: str = "output/plots",
) -> None:
    apply_publication_style()
    """Execute the full suite of post-processing figures."""
    # Ancestry & Causal Geometry
    plot_ancestry_survived()
    plot_ancestral_diversity()
    plot_history_mixing()
    plot_horizon_size()
    plot_ancestry_depth()
    plot_horizon_gradient()
    plot_chain_antichain()
    plot_chain_antichain_ratio()
    plot_chain_antichain_stats()
    plot_memory_merger_distributions(
        pkl_path=final_pkl_path,
        csv_path=f"{csv_dir}/memory_merger_stats.csv",
        out_dir=out_dir,
    )
    plot_recursive_ancestry_closure()
    plot_horizon_correlations()
    plot_horizon_gap()

    # Spectral Symmetry
    plot_harmonic_spectrum()
    plot_hub_harmonic_spectrum()
    plot_prime_spectrum()

    # Topology
    plot_degree_stats()
    plot_relational_load()
    plot_hub_ratio()
    plot_hub_scaling()
    plot_hub_dominance_vs_N()
    plot_components()
    plot_giant_component()
    plot_proper_time_dilation()

    generate_all_dimension_plots()

    generate_paper_network_maps(final_pkl_path=final_pkl_path, out_dir=out_dir, theme="paper")

