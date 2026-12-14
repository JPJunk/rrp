from __future__ import annotations

import json
from pathlib import Path
import pickle
from typing import Literal

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd

import config as cfg

PLOT_DIR = Path(cfg.PLOTS_DIR)
ThemeType = Literal["paper", "video"]
SizeMetric = Literal["degree", "load", "horizon", "depth"]

# Locked colorbar bounds for jitter-free multi-frame video rendering
LOCKED_FLUX_VMAX = 12.0
LOCKED_EDGE_VMAX = 2.7

def _get_theme_palette(theme: ThemeType) -> dict[str, str]:
    """Return consistent color tokens for 'paper' (white) or 'video' (black) themes."""
    if theme == "video":
        return {
            "bg": "black",
            "fg": "white",
            "edge": "white",
            "node_border": "black",
            "spine": "gray",
            "new_node_ring": "#00ff66",     # Bright lime-green ring for newly proliferated nodes
            "active_node_ring": "#ffd700",  # Gold halo for recently updated nodes
        }
    return {
        "bg": "white",
        "fg": "#111111",
        "edge": "#444444",
        "node_border": "white",
        "spine": "#666666",
        "new_node_ring": "#00aa44",
        "active_node_ring": "#d97706",
    }

def load_snapshot(source_path: str | Path, target_step: int | None = None) -> dict:
    """
    Load a full network snapshot from:
      - A .pkl file (e.g., rrp_raw_steps/rrp_step_25000.pkl)
      - A directory of .pkl files (picks target_step or the latest step)
      - A serialized .csv snapshot archive
    """
    source = Path(source_path)

    if source.is_dir():
        pkl_files = sorted(source.glob("rrp_step_*.pkl"))
        if not pkl_files:
            raise FileNotFoundError(f"No rrp_step_*.pkl files found in {source}")
        if target_step is not None:
            candidate = source / f"rrp_step_{target_step:05d}.pkl"
            file_to_load = candidate if candidate.exists() else pkl_files[-1]
        else:
            file_to_load = pkl_files[-1]
        with open(file_to_load, "rb") as f:
            return pickle.load(f)

    if source.suffix == ".pkl":
        with open(source, "rb") as f:
            return pickle.load(f)

    if source.suffix == ".csv":
        df = pd.read_csv(source)
        if target_step is not None and target_step in df["step"].values:
            row = df[df["step"] == target_step].iloc[-1]
        else:
            row = df.iloc[-1]
        return {
            "step": int(row["step"]),
            "nodes_list": json.loads(row["nodes_list"]),
            "current_node_counters": {
                int(k): v for k, v in json.loads(row["current_node_counters"]).items()
            },
            "weights_matrix": {
                int(k): {int(nk): nv for nk, nv in v.items()}
                for k, v in json.loads(row["weights_matrix"]).items()
            },
            "node_states": {
                int(k): {int(sk): sv for sk, sv in v.items()}
                for k, v in json.loads(row["node_states"]).items()
            },
            "causal_past": {
                eval(k): v for k, v in json.loads(row["causal_past"]).items()
            }
            if "causal_past" in row
            else {},
        }

    raise ValueError(f"Unsupported snapshot source: {source}")

def compute_node_observables(
    snapshot: dict, w_min: float = cfg.MIN_WEIGHT
) -> tuple[nx.Graph, dict[int, int], dict[int, float], dict[int, int], dict[int, int]]:
    """
    Build active NetworkX graph and compute per-node:
      - degrees: k_i
      - loads: L_i = sum_j w_ij * cos(x_i - x_j) using causally visible neighbor state m
      - horizons: H_i = |Past(i, n_i)|
      - depths: max(n_i - past_n) across Past(i, n_i)
    """
    nodes = snapshot["nodes_list"]
    weights = snapshot["weights_matrix"]
    states = snapshot.get("node_states", {})
    counters = snapshot.get("current_node_counters", {})
    past = snapshot.get("causal_past", {})

    G = nx.Graph()
    G.add_nodes_from(nodes)

    for u in nodes:
        for v, w in weights.get(u, {}).items():
            if w > w_min and u < v:
                G.add_edge(u, v, weight=w)

    degrees = {i: G.degree(i) for i in nodes}
    loads: dict[int, float] = {}
    horizons: dict[int, int] = {}
    depths: dict[int, int] = {}

    for i in nodes:
        state_hist_i = states.get(i, {})
        if isinstance(state_hist_i, dict) and state_hist_i:
            n_i = counters.get(i, max(state_hist_i.keys()))
            theta_i = state_hist_i.get(n_i, state_hist_i[max(state_hist_i.keys())])
        else:
            n_i = counters.get(i, 0)
            theta_i = float(state_hist_i) if isinstance(state_hist_i, (int, float)) else 0.0

        past_dict = past.get((i, n_i), {})
        past_events = past_dict.keys() if isinstance(past_dict, dict) else past_dict

        horizons[i] = len(past_events)

        if past_events:
            oldest_n = min(past_n for (_, past_n) in past_events)
            depths[i] = max(0, n_i - oldest_n)
        else:
            depths[i] = 0

        latest_visible_m: dict[int, int] = {}
        for node_id, m_step in past_events:
            if node_id not in latest_visible_m or m_step > latest_visible_m[node_id]:
                latest_visible_m[node_id] = m_step

        load_i = 0.0
        for j, w_ij in weights.get(i, {}).items():
            if w_ij <= w_min:
                continue
            state_hist_j = states.get(j, {})
            if isinstance(state_hist_j, dict) and state_hist_j:
                m = latest_visible_m.get(j, 0)
                theta_j = state_hist_j.get(m, state_hist_j[max(state_hist_j.keys())])
            else:
                theta_j = float(state_hist_j) if isinstance(state_hist_j, (int, float)) else 0.0

            load_i += w_ij * float(np.cos(theta_i - theta_j))

        loads[i] = load_i

    return G, degrees, loads, horizons, depths

def scale_node_sizes(
    node_list: list[int],
    values_dict: dict[int, float],
    metric: SizeMetric,
    min_px: float = 6.0,
    max_px: float = 120.0,
) -> np.ndarray:
    """
    Harmonized non-linear node area scaling across all four metrics so every map
    spans the exact same [min_px, max_px] visual dynamic range without tiny-dot
    or giant-blob distortion.
    """
    raw = np.array([max(0.0, float(values_dict.get(n, 0.0))) for n in node_list], dtype=np.float64)

    # Metric-specific baseline floor and fixed reference ceiling for cross-frame stability
    floors = {"degree": 3.0, "load": 0.5, "horizon": 6.0, "depth": 5.0}
    ceilings = {"degree": 40.0, "load": 8.5, "horizon": 36.0, "depth": 90.0}

    floor = floors[metric]
    ceil = ceilings[metric]

    clipped = np.clip(raw - floor, 0.0, max(1e-6, ceil - floor))
    norm_sqrt = np.sqrt(clipped / max(1e-6, ceil - floor))
    return min_px + (max_px - min_px) * norm_sqrt

def compute_causal_flow_digraph(
    snapshot: dict, w_min: float = cfg.MIN_WEIGHT
) -> tuple[nx.DiGraph, dict[int, float]]:
    """
    Construct a directed causal flow graph (nx.DiGraph) from active edges.
    Edge direction points from source to receiver based on net causal update
    propagation (m_{v<-u} vs m_{u<-v}) weighted by w_uv.
    """
    nodes = snapshot["nodes_list"]
    weights = snapshot["weights_matrix"]
    counters = snapshot.get("current_node_counters", {})
    past = snapshot.get("causal_past", {})
    states = snapshot.get("node_states", {})

    visible_tick: dict[int, dict[int, int]] = {i: {} for i in nodes}
    for i in nodes:
        hist_i = states.get(i, {})
        n_i = counters.get(i, max(hist_i.keys()) if isinstance(hist_i, dict) and hist_i else 0)
        past_dict = past.get((i, n_i), {})
        past_events = past_dict.keys() if isinstance(past_dict, dict) else past_dict

        for src_node, m_tick in past_events:
            if src_node != i and m_tick > visible_tick[i].get(src_node, -1):
                visible_tick[i][src_node] = m_tick

    DG = nx.DiGraph()
    DG.add_nodes_from(nodes)
    net_node_flux = {i: 0.0 for i in nodes}

    for u in nodes:
        for v, w_uv in weights.get(u, {}).items():
            if u < v and w_uv > w_min:
                u_seen_by_v = visible_tick[v].get(u, 0)
                v_seen_by_u = visible_tick[u].get(v, 0)
                flux = w_uv * (u_seen_by_v - v_seen_by_u)

                if flux > 0:
                    DG.add_edge(u, v, flow=abs(flux), weight=w_uv)
                    net_node_flux[u] += abs(flux)
                    net_node_flux[v] -= abs(flux)
                elif flux < 0:
                    DG.add_edge(v, u, flow=abs(flux), weight=w_uv)
                    net_node_flux[v] += abs(flux)
                    net_node_flux[u] -= abs(flux)
                else:
                    DG.add_edge(u, v, flow=w_uv * 0.1, weight=w_uv)

    return DG, net_node_flux

def _render_single_importance_map(
    G: nx.Graph,
    pos: dict,
    sizes: np.ndarray,
    colors: list[float],
    cmap: str,
    title: str,
    cbar_label: str,
    out_path: Path,
    theme: ThemeType = "paper",
) -> None:
    """Render an individual high-contrast topological map."""
    pal = _get_theme_palette(theme)
    fig, ax = plt.subplots(figsize=(9, 9), facecolor=pal["bg"])
    ax.set_facecolor(pal["bg"])
    fig.patch.set_facecolor(pal["bg"])

    nx.draw_networkx_edges(
        G,
        pos,
        ax=ax,
        edge_color=pal["edge"],
        alpha=0.28 if theme == "video" else 0.22,
        width=0.35,
    )

    node_list = list(G.nodes())
    order = np.argsort(sizes)
    ordered_nodes = [node_list[idx] for idx in order]
    ordered_sizes = sizes[order]
    ordered_colors = np.array(colors)[order]

    nodes_artist = nx.draw_networkx_nodes(
        G,
        pos,
        nodelist=ordered_nodes,
        node_size=ordered_sizes,
        node_color=ordered_colors,
        cmap=cmap,
        linewidths=0.35,
        edgecolors=pal["node_border"],
        ax=ax,
    )
    cbar = plt.colorbar(nodes_artist, ax=ax, fraction=0.035, pad=0.02)
    cbar.set_label(cbar_label, color=pal["fg"], fontsize=13)
    cbar.ax.yaxis.set_tick_params(color=pal["fg"], labelcolor=pal["fg"])
    cbar.outline.set_edgecolor(pal["spine"])
    ax.set_title(title, color=pal["fg"], fontsize=15, fontweight="bold", pad=10)
    ax.axis("off")
    plt.tight_layout()
    plt.savefig(out_path, dpi=300, facecolor=pal["bg"], bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {out_path}")

def plot_degree_load_fractal(
    snapshot: dict,
    out_dir: str | Path = PLOT_DIR,
    w_min: float = cfg.MIN_WEIGHT,
    seed: int = cfg.RANDOM_SEED,
    theme: ThemeType = "paper",
) -> dict:
    """
    Generate the 4 topological importance maps + combined 2x2 Figure 16 grid
    using a shared force-directed layout pos[node]. Returns pos for reuse.
    """
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    pal = _get_theme_palette(theme)
    step = snapshot["step"]
    G, degrees, loads, horizons, depths = compute_node_observables(snapshot, w_min=w_min)
    n_nodes = G.number_of_nodes()
    pos = nx.spring_layout(G, seed=seed, k=0.14, iterations=120, method="force")
    node_list = list(G.nodes())
    sizes = scale_node_sizes(node_list, degrees, metric="degree")

    deg_colors = [degrees[n] for n in node_list]
    load_colors = [np.log1p(max(0.0, loads[n])) for n in node_list]
    horizon_colors = [horizons[n] for n in node_list]
    depth_colors = [depths[n] for n in node_list]

    maps_spec = [
        (
            deg_colors,
            "viridis",
            f"1. Degree Topology Map (Step {step} | N={n_nodes})",
            "Node Degree ($k_i$)",
            f"fractal_step_{step:05d}_1_degree.png",
        ),
        (
            load_colors,
            "inferno",
            f"2. Relational Load Map (Step {step} | N={n_nodes})",
            r"Log Load $\log(1 + \max(0, L_i))$",
            f"fractal_step_{step:05d}_2_load.png",
        ),
        (
            horizon_colors,
            "plasma",
            f"3. Causal Horizon Volume Map (Step {step} | N={n_nodes})",
            r"Accessible History $|\mathrm{Past}_i|$ (Events)",
            f"fractal_step_{step:05d}_3_horizon.png",
        ),
        (
            depth_colors,
            "magma",
            f"4. Temporal Ancestry Depth Map (Step {step} | N={n_nodes})",
            r"Max Temporal Reach $\Delta n_i$ (Ticks)",
            f"fractal_step_{step:05d}_4_depth.png",
        ),
    ]

    for colors, cmap, title, cbar_label, fname in maps_spec:
        _render_single_importance_map(
            G, pos, sizes, colors, cmap, title, cbar_label, out_path / fname, theme=theme
        )

    # Combined 2x2 comparison grid (Figure 16) — moved outside the loop above
    fig, axes = plt.subplots(2, 2, figsize=(16, 15), facecolor=pal["bg"])
    fig.patch.set_facecolor(pal["bg"])
    order = np.argsort(sizes)
    ordered_nodes = [node_list[idx] for idx in order]
    ordered_sizes = sizes[order]

    for ax, (colors, cmap, title, cbar_label, _) in zip(axes.flatten(), maps_spec):
        ax.set_facecolor(pal["bg"])
        nx.draw_networkx_edges(
            G,
            pos,
            ax=ax,
            edge_color=pal["edge"],
            alpha=0.18 if theme == "video" else 0.15,
            width=0.3,
        )
        ordered_colors = np.array(colors)[order]
        artist = nx.draw_networkx_nodes(
            G,
            pos,
            nodelist=ordered_nodes,
            node_size=ordered_sizes,
            node_color=ordered_colors,
            cmap=cmap,
            linewidths=0.3,
            edgecolors=pal["node_border"],
            ax=ax,
        )
        cbar = fig.colorbar(artist, ax=ax, fraction=0.035, pad=0.02)
        cbar.set_label(cbar_label, color=pal["fg"], fontsize=12)
        cbar.ax.yaxis.set_tick_params(color=pal["fg"], labelcolor=pal["fg"])
        cbar.outline.set_edgecolor(pal["spine"])
        ax.set_title(title, color=pal["fg"], fontsize=14, fontweight="bold")
        ax.axis("off")

    fig.suptitle(
        f"Node-for-Node Topological Importance & Causal Accessibility Maps (Step {step} | N={n_nodes})",
        color=pal["fg"],
        fontsize=17,
        fontweight="bold",
        y=0.98,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    combined_path = out_path / f"fractal_step_{step:05d}_combined_4panel.png"
    plt.savefig(combined_path, dpi=300, facecolor=pal["bg"], bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {combined_path}")
    return pos

def _draw_flow_on_axis(
    ax: plt.Axes,
    DG: nx.DiGraph,
    pos: dict,
    sizes: np.ndarray,
    net_node_flux: dict[int, float],
    theme: ThemeType,
    lock_scales: bool,
    new_nodes: set[int] | None = None,
    updated_nodes: set[int] | None = None,
) -> tuple[plt.cm.ScalarMappable, plt.cm.ScalarMappable]:
    """Core renderer for directed causal flux arrows, nodes, and optional step highlights."""
    pal = _get_theme_palette(theme)
    ax.set_facecolor(pal["bg"])
    node_list = list(DG.nodes())
    sizes = np.asarray(sizes, dtype=float)

    # 1. Draw high-visibility directed causal flux arrows
    edges = list(DG.edges(data=True))
    cmap_edges = plt.cm.cool if theme == "video" else plt.cm.plasma_r
    edge_vmax = LOCKED_EDGE_VMAX

    if edges:
        flows = np.array([np.log1p(d["flow"]) for (_, _, d) in edges])
        if not lock_scales:
            edge_vmax = max(float(flows.max()), 1e-5)
        norm_flows = np.clip(flows / edge_vmax, 0.0, 1.0)
        edge_order = np.argsort(norm_flows)
        sorted_edges = [(edges[idx][0], edges[idx][1]) for idx in edge_order]
        sorted_norm = norm_flows[edge_order]

        # Boosted visibility: crisp minimum width and higher alpha
        widths = 0.45 + 1.85 * (sorted_norm ** 1.3)
        alphas = 0.22 + 0.68 * (sorted_norm ** 1.1)
        edge_rgba = [(*cmap_edges(val)[:3], float(alp)) for val, alp in zip(sorted_norm, alphas)]

        nx.draw_networkx_edges(
            DG,
            pos,
            edgelist=sorted_edges,
            ax=ax,
            edge_color=edge_rgba,
            width=widths,
            arrows=True,
            arrowstyle="-|>",
            arrowsize=8,
            connectionstyle="arc3,rad=0.07",
            node_size=14,
        )

    sm_edges = plt.cm.ScalarMappable(
        cmap=cmap_edges, norm=plt.Normalize(vmin=0.0, vmax=edge_vmax)
    )
    sm_edges.set_array([])

    # 2. Optional live-step activity halos (updated nodes & newly proliferated nodes)
    if updated_nodes and node_list:
        upd_idx = [i for i, n in enumerate(node_list) if n in updated_nodes]
        if upd_idx:
            nx.draw_networkx_nodes(
                DG,
                pos,
                nodelist=[node_list[i] for i in upd_idx],
                node_size=sizes[upd_idx] * 1.45 + 12.0,
                node_color="none",
                edgecolors=pal["active_node_ring"],
                linewidths=1.0,
                alpha=0.75,
                ax=ax,
            )

    if new_nodes and node_list:
        new_idx = [i for i, n in enumerate(node_list) if n in new_nodes]
        if new_idx:
            nx.draw_networkx_nodes(
                DG,
                pos,
                nodelist=[node_list[i] for i in new_idx],
                node_size=sizes[new_idx] * 1.9 + 24.0,
                node_color="none",
                edgecolors=pal["new_node_ring"],
                linewidths=1.8,
                alpha=0.95,
                ax=ax,
            )

    # 3. Draw main nodes sorted by size so hubs sit cleanly on top
    flux_vals = np.array([net_node_flux.get(n, 0.0) for n in node_list], dtype=float)
    if lock_scales:
        vmax_flux = LOCKED_FLUX_VMAX
    else:
        vmax_flux = np.percentile(np.abs(flux_vals), 98) if len(flux_vals) > 0 else 1.0
        vmax_flux = max(float(vmax_flux), 1e-5)

    if node_list:
        order = np.argsort(sizes)
        ordered_nodes = [node_list[idx] for idx in order]
        ordered_sizes = sizes[order]
        ordered_flux = flux_vals[order]

        nodes_artist = nx.draw_networkx_nodes(
            DG,
            pos,
            nodelist=ordered_nodes,
            node_size=ordered_sizes,
            node_color=ordered_flux,
            cmap="RdYlBu_r",
            vmin=-vmax_flux,
            vmax=vmax_flux,
            linewidths=0.4,
            edgecolors=pal["node_border"],
            ax=ax,
        )
    else:
        nodes_artist = plt.cm.ScalarMappable(
            cmap="RdYlBu_r", norm=plt.Normalize(vmin=-vmax_flux, vmax=vmax_flux)
        )
        nodes_artist.set_array([])

    ax.axis("off")
    return nodes_artist, sm_edges

def plot_information_flow_fractal(
    snapshot: dict,
    out_dir: str | Path = PLOT_DIR,
    w_min: float = cfg.MIN_WEIGHT,
    seed: int = cfg.RANDOM_SEED,
    pos: dict | None = None,
    size_metric: SizeMetric = "degree",
    theme: ThemeType = "paper",
    lock_scales: bool = False,
    prev_snapshot: dict | None = None,
    filename: str | None = None,
) -> None:
    """
    Render the Directed Causal Information Flow Map (Figure 17 or single-panel video frame).
    Pass prev_snapshot in video mode to highlight newly born and recently updated nodes.
    """
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    pal = _get_theme_palette(theme)
    step = snapshot["step"]
    _, degrees, loads, horizons, depths = compute_node_observables(snapshot, w_min=w_min)
    DG, net_node_flux = compute_causal_flow_digraph(snapshot, w_min=w_min)
    n_nodes = DG.number_of_nodes()

    if pos is None:
        pos = nx.spring_layout(
            DG.to_undirected(), seed=seed, k=0.14, iterations=120, method="force"
        )

    node_list = list(DG.nodes())
    metric_map = {"degree": degrees, "load": loads, "horizon": horizons, "depth": depths}
    if size_metric not in metric_map:
        raise ValueError(f"Unknown size_metric '{size_metric}'. Expected one of {list(metric_map.keys())}.")
    sizes = scale_node_sizes(node_list, metric_map[size_metric], metric=size_metric)

    # Detect newly proliferated and recently updated nodes since prev_snapshot
    new_nodes: set[int] | None = None
    updated_nodes: set[int] | None = None
    if prev_snapshot is not None:
        prev_nodes = set(prev_snapshot.get("nodes_list", []))
        new_nodes = set(node_list) - prev_nodes
        prev_counters = prev_snapshot.get("current_node_counters", {})
        curr_counters = snapshot.get("current_node_counters", {})
        updated_nodes = {
            n for n in node_list
            if n in prev_counters and curr_counters.get(n, 0) > prev_counters.get(n, 0)
        }

    fig, ax = plt.subplots(figsize=(10, 10), facecolor=pal["bg"])
    fig.patch.set_facecolor(pal["bg"])

    nodes_artist, sm_edges = _draw_flow_on_axis(
        ax=ax,
        DG=DG,
        pos=pos,
        sizes=sizes,
        net_node_flux=net_node_flux,
        theme=theme,
        lock_scales=lock_scales,
        new_nodes=new_nodes,
        updated_nodes=updated_nodes,
    )

    cbar_e = fig.colorbar(sm_edges, ax=ax, fraction=0.03, pad=0.02, location="right")
    cbar_e.set_label(r"Causal Edge Flux $\log(1 + |\Phi_{u \to v}|)$", color=pal["fg"], fontsize=12.5)
    cbar_e.ax.yaxis.set_tick_params(color=pal["fg"], labelcolor=pal["fg"])
    cbar_e.outline.set_edgecolor(pal["spine"])

    cbar_n = fig.colorbar(nodes_artist, ax=ax, fraction=0.03, pad=0.06, location="left")
    cbar_n.set_label(r"Node Role: Sink ($-$) $\longleftrightarrow$ Source ($+$)", color=pal["fg"], fontsize=12.5)
    cbar_n.ax.yaxis.set_tick_params(color=pal["fg"], labelcolor=pal["fg"])
    cbar_n.outline.set_edgecolor(pal["spine"])

    size_labels = {
        "degree": r"Degree $k_i$",
        "load": r"Relational Load $L_i$",
        "horizon": r"Horizon Size $|\mathrm{Past}_i|$",
        "depth": r"Ancestry Depth $\Delta n_i$",
    }
    ax.set_title(
        f"Directed Causal Information Flow Map (Step {step} | N={n_nodes})\n"
        f"Node Size: {size_labels[size_metric]} | Node Color: Net Source (+) vs. Sink (-)",
        color=pal["fg"],
        fontsize=14.5,
        fontweight="bold",
        pad=12,
    )

    out_name = filename or f"fractal_step_{step:05d}_5_info_flow_{size_metric}.png"
    out_file = out_path / out_name
    plt.tight_layout()
    plt.savefig(
        out_file,
        dpi=300 if theme == "paper" else 180,
        facecolor=pal["bg"],
        bbox_inches="tight",
    )
    plt.close(fig)
    print(f"Saved: {out_file}")

def render_2x2_info_flow_frame(
    snapshot: dict,
    out_path: str | Path,
    w_min: float = cfg.MIN_WEIGHT,
    seed: int = cfg.RANDOM_SEED,
    pos: dict | None = None,
    theme: ThemeType = "video",
    prev_snapshot: dict | None = None,
) -> None:
    """
    Render a 2x2 multi-metric causal flow frame (Degree, Load, Horizon, Depth)
    sharing ONE locked left colorbar and ONE locked right colorbar across all 4 panels.
    """
    pal = _get_theme_palette(theme)
    step = snapshot["step"]
    _, degrees, loads, horizons, depths = compute_node_observables(snapshot, w_min=w_min)
    DG, net_node_flux = compute_causal_flow_digraph(snapshot, w_min=w_min)
    n_nodes = DG.number_of_nodes()

    if pos is None:
        pos = nx.spring_layout(
            DG.to_undirected(), seed=seed, k=0.14, iterations=120, method="force"
        )

    node_list = list(DG.nodes())
    new_nodes: set[int] | None = None
    updated_nodes: set[int] | None = None
    if prev_snapshot is not None:
        prev_nodes = set(prev_snapshot.get("nodes_list", []))
        new_nodes = set(node_list) - prev_nodes
        prev_counters = prev_snapshot.get("current_node_counters", {})
        curr_counters = snapshot.get("current_node_counters", {})
        updated_nodes = {
            n for n in node_list
            if n in prev_counters and curr_counters.get(n, 0) > prev_counters.get(n, 0)
        }

    panels: list[tuple[SizeMetric, dict, str]] = [
        ("degree", degrees, r"A. Node Size: Degree ($k_i$)"),
        ("load", loads, r"B. Node Size: Relational Load ($L_i$)"),
        ("horizon", horizons, r"C. Node Size: Horizon Volume ($|\mathrm{Past}_i|$)"),
        ("depth", depths, r"D. Node Size: Ancestry Depth ($\Delta n_i$)"),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(15, 13.5), facecolor=pal["bg"])
    fig.patch.set_facecolor(pal["bg"])

    nodes_artist = None
    sm_edges = None
    for ax, (metric, data_dict, subtitle) in zip(axes.flatten(), panels):
        sizes = scale_node_sizes(node_list, data_dict, metric=metric, min_px=4.0, max_px=190.0)
        nodes_artist, sm_edges = _draw_flow_on_axis(
            ax=ax,
            DG=DG,
            pos=pos,
            sizes=sizes,
            net_node_flux=net_node_flux,
            theme=theme,
            lock_scales=True,
            new_nodes=new_nodes,
            updated_nodes=updated_nodes,
        )
        ax.set_title(subtitle, color=pal["fg"], fontsize=14, fontweight="bold", pad=6)

    # Single shared left colorbar (Node Role: Sink <-> Source)
    cbar_ax_left = fig.add_axes([0.04, 0.18, 0.018, 0.64])
    cbar_n = fig.colorbar(nodes_artist, cax=cbar_ax_left)
    cbar_n.set_label(r"Node Role: Sink ($-$) $\longleftrightarrow$ Source ($+$)", color=pal["fg"], fontsize=13)
    cbar_n.ax.yaxis.set_ticks_position("left")
    cbar_n.ax.yaxis.set_label_position("left")
    cbar_n.ax.yaxis.set_tick_params(color=pal["fg"], labelcolor=pal["fg"])
    cbar_n.outline.set_edgecolor(pal["spine"])

    # Single shared right colorbar (Causal Edge Flux)
    cbar_ax_right = fig.add_axes([0.94, 0.18, 0.018, 0.64])
    cbar_e = fig.colorbar(sm_edges, cax=cbar_ax_right)
    cbar_e.set_label(r"Causal Edge Flux $\log(1 + |\Phi_{u \to v}|)$", color=pal["fg"], fontsize=13)
    cbar_e.ax.yaxis.set_tick_params(color=pal["fg"], labelcolor=pal["fg"])
    cbar_e.outline.set_edgecolor(pal["spine"])

    fig.suptitle(
        f"Emergent Causal Information Flow Across Structural & Temporal Metrics (Step {step} | N={n_nodes})",
        color=pal["fg"],
        fontsize=16.5,
        fontweight="bold",
        y=0.96,
    )
    plt.subplots_adjust(left=0.09, right=0.91, top=0.90, bottom=0.04, wspace=0.06, hspace=0.10)

    out_file = Path(out_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_file, dpi=180, facecolor=pal["bg"])
    plt.close(fig)
    print(f"Saved: {out_file}")

def generate_paper_network_maps(
    final_pkl_path: str | Path = cfg.FINAL_PKL_PATH,
    out_dir: str | Path = PLOT_DIR,
    theme: ThemeType = "paper",
) -> None:
    """Entry point called by run_all_plots() to render Figures 16 & 17 on white background."""
    pkl_path = Path(final_pkl_path)
    if not pkl_path.exists():
        print(f"Skipping network maps: '{pkl_path}' not found.")
        return
    snap = load_snapshot(pkl_path)
    shared_pos = plot_degree_load_fractal(snap, out_dir=out_dir, theme=theme)
    plot_information_flow_fractal(
        snap,
        out_dir=out_dir,
        pos=shared_pos,
        size_metric="degree",
        theme=theme,
        lock_scales=False,
    )

def render_video_frame_sweep(
    raw_steps_dir: str | Path = cfg.RAW_STEPS_DIR,
    out_dir: str | Path = Path(cfg.OUTPUT_DIR) / "video_frames",
    start_step: int = 1000,
    end_step: int = cfg.FINAL_STEP,
    stride: int = cfg.SNAPSHOT_INTERVAL_FULL,
    w_min: float = cfg.MIN_WEIGHT,
    seed: int = cfg.RANDOM_SEED,
) -> None:
    """
    Render a sequential dark-background 2x2 causal flow frame sweep
    (frame_00000.png, frame_00001.png, ...) ready for MP4 compilation.
    Highlights newly proliferated nodes (green rings) and updated nodes (gold rings).
    """
    frames_dir = Path(out_dir)
    frames_dir.mkdir(parents=True, exist_ok=True)

    target_steps = list(range(start_step, end_step + 1, stride))
    prev_snap: dict | None = None
    rendered = 0

    print(f"Rendering {len(target_steps)} dark-background video frames to '{frames_dir}'...")

    for frame_idx, target_step in enumerate(target_steps):
        try:
            snap = load_snapshot(raw_steps_dir, target_step=target_step)
        except FileNotFoundError:
            continue

        # Only accept exact step match so missing files aren't duplicated
        if snap.get("step") != target_step:
            continue

        frame_path = frames_dir / f"frame_{frame_idx:05d}.png"
        render_2x2_info_flow_frame(
            snapshot=snap,
            out_path=frame_path,
            w_min=w_min,
            seed=seed,
            theme="video",
            prev_snapshot=prev_snap,
        )

        prev_snap = snap
        rendered += 1

        if rendered % 25 == 0 or rendered == len(target_steps):
            print(f"  Rendered {rendered}/{len(target_steps)} frames (Step {target_step})")

    print(f"Video frame sweep complete: {rendered} frames saved in '{frames_dir}'.")

import plotly.graph_objects as go

def render_interactive_3d_network(
    pkl_path: str | Path = cfg.FINAL_PKL_PATH,
    out_html: str | Path = Path(cfg.OUTPUT_DIR) / "interactive_3d_network.html",
    w_min: float = cfg.MIN_WEIGHT,
    seed: int = cfg.RANDOM_SEED,
    theme: ThemeType = "video",
) -> None:
    """
    Generate a standalone, browser-rotatable 3D WebGL visualization of the
    Spatial Causal Wall network using Plotly (saves as an interactive .html file).
    """
    snap = load_snapshot(pkl_path)
    step = snap["step"]
    G, degrees, loads, horizons, depths = compute_node_observables(snap, w_min=w_min)
    node_list = list(G.nodes())
    n_nodes = len(node_list)

    # 3D force-directed layout
    pos_3d = nx.spring_layout(G, dim=3, seed=seed, k=0.18, iterations=120)

    xs = np.array([pos_3d[n][0] for n in node_list])
    ys = np.array([pos_3d[n][1] for n in node_list])
    zs = np.array([pos_3d[n][2] for n in node_list])

    # Build single batched line trace for fast 3D rendering of all edges
    edge_x: list[float | None] = []
    edge_y: list[float | None] = []
    edge_z: list[float | None] = []
    for u, v in G.edges():
        x0, y0, z0 = pos_3d[u]
        x1, y1, z1 = pos_3d[v]
        edge_x.extend([x0, x1, None])
        edge_y.extend([y0, y1, None])
        edge_z.extend([z0, z1, None])

    bg_color = "rgb(8, 8, 12)" if theme == "video" else "white"
    fg_color = "white" if theme == "video" else "black"
    edge_color = "rgba(180, 200, 255, 0.14)" if theme == "video" else "rgba(60, 60, 60, 0.16)"

    edge_trace = go.Scatter3d(
        x=edge_x,
        y=edge_y,
        z=edge_z,
        mode="lines",
        line=dict(color=edge_color, width=1.2),
        hoverinfo="none",
        name="Active Links",
    )

    # Node sizes scaled smoothly in 3D screen pixels (diameter)
    deg_arr = np.array([degrees[n] for n in node_list], dtype=np.float64)
    marker_sizes = 3.0 + 13.0 * np.sqrt(np.clip(deg_arr - 2.0, 0.0, None) / 40.0)

    # Rich hover tooltip per unit
    hover_text = [
        f"Unit ID: {n}<br>"
        f"Degree (k): {degrees[n]}<br>"
        f"Load (L): {loads[n]:.3f}<br>"
        f"Horizon |Past|: {horizons[n]}<br>"
        f"Max Depth (Δn): {depths[n]}"
        for n in node_list
    ]

    load_vals = [np.log1p(max(0.0, loads[n])) for n in node_list]
    horizon_vals = [horizons[n] for n in node_list]
    depth_vals = [depths[n] for n in node_list]

    node_trace = go.Scatter3d(
        x=xs,
        y=ys,
        z=zs,
        mode="markers",
        text=hover_text,
        hoverinfo="text",
        marker=dict(
            size=marker_sizes,
            color=deg_arr,
            colorscale="Viridis",
            colorbar=dict(title="Degree (k)", tickfont=dict(color=fg_color)),
            line=dict(width=0.4, color="black" if theme == "video" else "white"),
            opacity=0.92,
        ),
        name="Relational Units",
    )

    fig = go.Figure(data=[edge_trace, node_trace])

    # Interactive dropdown menu to switch color metrics live in the browser
    fig.update_layout(
        title=dict(
            text=f"Interactive 3D Relational Manifold (Step {step} | N={n_nodes})",
            font=dict(color=fg_color, size=16),
        ),
        paper_bgcolor=bg_color,
        plot_bgcolor=bg_color,
        showlegend=False,
        margin=dict(l=0, r=0, b=0, t=50),
        scene=dict(
            bgcolor=bg_color,
            xaxis=dict(visible=False),
            yaxis=dict(visible=False),
            zaxis=dict(visible=False),
        ),
        updatemenus=[
            dict(
                type="buttons",
                direction="right",
                x=0.02,
                y=0.96,
                bgcolor="rgb(30, 30, 40)" if theme == "video" else "rgb(240, 240, 240)",
                font=dict(color=fg_color),
                buttons=[
                    dict(
                        label="Degree (k)",
                        method="restyle",
                        args=[{"marker.color": [deg_arr], "marker.colorscale": "Viridis", "marker.colorbar.title": "Degree (k)"}, [1]],
                    ),
                    dict(
                        label="Log Load (L)",
                        method="restyle",
                        args=[{"marker.color": [load_vals], "marker.colorscale": "Inferno", "marker.colorbar.title": "Log Load"}, [1]],
                    ),
                    dict(
                        label="Horizon |Past|",
                        method="restyle",
                        args=[{"marker.color": [horizon_vals], "marker.colorscale": "Plasma", "marker.colorbar.title": "Horizon"}, [1]],
                    ),
                    dict(
                        label="Depth (Δn)",
                        method="restyle",
                        args=[{"marker.color": [depth_vals], "marker.colorscale": "Magma", "marker.colorbar.title": "Depth Δn"}, [1]],
                    ),
                ],
            )
        ],
    )

    out_file = Path(out_html)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    fig.write_html(str(out_file), auto_open=True)
    print(f"Saved interactive 3D manifold viewer: {out_file}")
