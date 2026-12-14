from __future__ import annotations

from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd

import config as cfg

CSV_DIR = Path(cfg.CSV_DIR)
PLOT_DIR = Path(cfg.PLOTS_DIR)


def _plot_bar_spectrum(
    csv_filename: str,
    prefix: str,
    ylabel: str,
    title: str,
    out_filename: str,
) -> None:
    """Read the final row of a multipole spectrum CSV and plot a bar chart over mode k."""
    df = pd.read_csv(CSV_DIR / csv_filename)
    latest = df.iloc[-1]

    modes: list[int] = []
    values: list[float] = []

    for col in df.columns:
        if col.startswith(prefix) and col[len(prefix) :].isdigit():
            modes.append(int(col[len(prefix) :]))
            values.append(float(latest[col]))

    # Ensure modes are sorted in ascending integer order
    sorted_pairs = sorted(zip(modes, values), key=lambda pair: pair[0])
    ks = [pair[0] for pair in sorted_pairs]
    vals = [pair[1] for pair in sorted_pairs]

    plt.figure(figsize=(10, 6))
    plt.bar(ks, vals, color="#1f77b4", edgecolor="black", alpha=0.85)
    plt.xlabel("$k$")
    plt.ylabel(ylabel)
    plt.title(title)
    plt.grid(True, linestyle=":", alpha=0.6)
    plt.tight_layout()

    PLOT_DIR.mkdir(parents=True, exist_ok=True)
    out_file = PLOT_DIR / out_filename
    plt.savefig(out_file, dpi=300)
    plt.close()
    print(f"Saved: {out_file}")

def plot_harmonic_spectrum() -> None:
    """Plot final-step global circular harmonic multipole spectrum Q_k^global (Fig. 18 Left)."""
    _plot_bar_spectrum(
        csv_filename="harmonic_spectrum.csv",
        prefix="Q",
        ylabel=r"$Q_k$",
        title="Global Harmonic Spectrum",
        out_filename="harmonic_spectrum.png",
    )

def plot_hub_harmonic_spectrum() -> None:
    """Plot final-step hub circular harmonic multipole spectrum Q_k^hub (Fig. 18 Right)."""
    _plot_bar_spectrum(
        csv_filename="hub_harmonic_spectrum.csv",
        prefix="Q",
        ylabel=r"$Q_k$",
        title="Hub Harmonic Spectrum",
        out_filename="hub_harmonic_spectrum.png",
    )

def plot_prime_spectrum() -> None:
    """Plot final-step global circular harmonic spectrum at prime modes P_k."""
    _plot_bar_spectrum(
        csv_filename="prime_spectrum.csv",
        prefix="P",
        ylabel=r"$P_k$",
        title="Global Prime Spectrum",
        out_filename="prime_spectrum.png",
    )
