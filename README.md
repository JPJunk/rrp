# Relational Reaction Principle (RRP) — Simulation & Analysis Suite

[![Paper DOI](https://shields.io)](https://doi.org)
[![Code DOI](https://zenodo.org)](https://doi.org)
[![License](https://shields.io)](https://opensource.org)

Reference implementation and post-processing pipeline accompanying the manuscript:  
**"The Relational Reaction Principle: Emergent Structure and Distributed Memory Under Finite Information Accessibility"**  
*Author: Juha Petteri Jungman*

---

## Overview

The **Relational Reaction Principle (RRP)** models an asynchronous, background-free dynamical network of relational units evolving under finite information accessibility:

* **Spatial Causal Walls (\(w_{ij} > w_{\min}\)):** Units interact exclusively across active relational links and read neighbor states only through recorded causal past ledgers.
* **Metrical Thermostat (\(\Delta\tau_i = 1 + \max(0, L_i)\)):** High local relational load dilates proper-time intervals, autonomously throttling update rates in dense, phase-aligned hubs.
* **Temporal Causal Walls (\(\exp(-\gamma \Delta\tau_i) \ge S_{\min}\)):** Historical ledger weights attenuate exponentially with dilated proper time, bounding observer memory horizons while preserving deep historical anchors in slow-clocked hubs.
* **Boundary Proliferation (\(L_i < L_{\text{crit}}\)):** Low-tension peripheral units nucleate new units into the evolving relational graph.

---

## Repository Structure

```text
rrp/
├── README.md                  # Documentation and user guide
├── requirements.txt           # Python dependencies
├── RRN_V1.py                  # Core simulation engine & parameter-sweep runner
└── rrp_analysis/              # Modular observable extraction & plotting suite
    ├── config.py              # Paths, sampling strides, and Myrheim-Meyer settings
    ├── main.py                # Single-pass CSV extraction, paper plots, and video frames
    ├── loader/                # Immutable Snapshot dataclass & streaming .pkl loaders
    ├── observables/           # Domain-grouped observable estimators
    │   ├── base.py
    │   ├── registry.py
    │   ├── topology/          # Degree, hub scaling, relational load, components
    │   ├── ancestry/          # Survivability, diversity, horizons, causal diamonds, mergers
    │   ├── dimensions/        # Multi-scale Myrheim-Meyer dimension estimators (d1..d4)
    │   └── symmetry/          # Global, hub, and prime circular harmonic spectra
    ├── plots/                 # Publication figure generators & dark-theme video renderer
    ├── storage/               # CSV writers and result schemas
    └── tools/                 # CLI utilities (MP4 compiler, .pkl inspector, sweep plots)
```

---

## Installation (Windows / Linux / macOS)

Tested on **Python 3.11** (Windows 11 Pro).

1. **Clone the repository and create a virtual environment:**
   ```powershell
   git clone https://github.com/JPJunk/rrp.git
   cd rrp
   python -m venv venv311 (py -3.11 -m venv venv311)
   .\venv311\Scripts\Activate.ps1
   ```
   *(On Linux/macOS, activate with `source venv311/bin/activate`.)*

2. **Install dependencies:**
   ```powershell
   python -m pip install --upgrade pip
   pip install -r requirements.txt
   ```

---

## User Guide

### 1. Run the Benchmark Simulation (`25,000` Steps)
Generates step-by-step relational snapshots in `rrp_raw_steps/rrp_step_00001.pkl` through `rrp_step_25000.pkl` using the benchmark parameters ($N_0 = 64$, $w_{\min} = 0.0999$, $L_{\text{crit}} = 0.0$, $w_{\text{new}} = 0.1333$, $\gamma_{\text{decay}} = 0.9666$):

```powershell
python RRN_V1.py
```

### 2. Extract Observables & Generate Paper Figures
Move into `rrp_analysis/` and run `main.py` to extract all topological, causal, spectral, and dimensional observables in a single pass over `rrp_raw_steps/`, saving CSVs to `output/csv/` and 300 DPI figures to `output/plots/`:

```powershell
cd rrp_analysis
python main.py
```

* **Regenerate plots only** (fast, skips `.pkl` extraction if CSVs already exist):
  ```powershell
  python main.py --plots-only
  ```

### 3. Render Evolution Animation (2×2 Causal Flow Video)
Render dark-background 2×2 synchronized network evolution frames (`steps 1–25000`, stride `40`) highlighting newly proliferated units (green rings) and recently updated units (gold rings):

```powershell
python main.py --video
python tools/create_mp4_from_pngs.py
```

### 4. Run the Multi-Run Phase-Space Parameter Sweep
Evaluates the $3 \times 3 \times 3 = 27$ parameter grid across 10 independent stochastic seeds per configuration (`rrp_sweep_results/rrp_sweep_metrics.csv`):

```powershell
cd ..
python RRN_V1.py --parameter_sweep
cd rrp_analysis
python tools/plot_combined_parameter_sweeps_from_csv.py
```

### 5. Interactive 3D Manifold Viewer (Browser-Rotatable WebGL)
Generate a standalone, browser-rotatable 3D visualization (`output/interactive_3d_network.html`) of the emergent Spatial Causal Wall network with live metric switching (Degree, Relational Load, Horizon Volume, and Ancestry Depth):

```powershell
cd rrp_analysis
python -c "from plots.network_maps import render_interactive_3d_network; render_interactive_3d_network('./rrp_raw_steps/rrp_step_25000.pkl')"
```



---

## Citation

If you use this software or build upon the Relational Reaction Principle framework, please cite both the archived software release and the accompanying manuscript:

## Citation

If you use this software or build upon the Relational Reaction Principle framework, please cite both the archived software release and the accompanying manuscript:

```bibtex
@software{jungman2026rrp_code,
  author    = {Jungman, Juha Petteri},
  title     = {{RRP\_Codes}: Relational Reaction Principle Simulation and Analysis Suite},
  version   = {1.0.3},
  year      = {2026},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.25190753},
  url       = {https://doi.org}
}

@misc{jungman2026rrp_zenodo,
  author    = {Jungman, Juha Petteri},
  title     = {The Relational Reaction Principle: Emergent Structure and Distributed Memory Under Finite Information Accessibility},
  year      = {2026},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.25378173},
  url       = {https://doi.org}
}

@misc{jungman2026rrp_arxiv,
  author       = {Jungman, Juha Petteri},
  title        = {The Relational Reaction Principle: Emergent Structure and Distributed Memory Under Finite Information Accessibility},
  year         = {2026},
  howpublished = {arXiv preprint}
}
```
