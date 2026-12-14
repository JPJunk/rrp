# Central list/registration of observables

import os
from typing import List, Tuple

from observables.base import BaseObservable
from storage.results_writer import CsvResultWriter

from observables.ancestry import (
    AncestrySurvived,
    AncestralDiversity,
    MeanAncestryDepth,
    HorizonSize,
    HistoryMixing,
    HorizonGradient,
    ChainAntichain,
    ChainAntichainRatio,
    ChainAntichainStats,
    MemoryMergerStats,
    RecursiveAncestryClosure,
)
from observables.symmetry import (
    HarmonicSpectrum,
    HubHarmonicSpectrum,
    PrimeSpectrum,
)
from observables.topology import (
    DegreeStatistics,
    DegreeDistribution,
    HubStatistics,
    HubScaling,
    RelationalLoad,
    ConnectedComponents,
    GiantComponentFraction,
)
from observables.dimensions import (
    MultiScaleDimensions,
    ManifoldDimensions
)

HARMONIC_MODES = list(range(2, 37))


def get_default_observables() -> List[BaseObservable]:
    """Instantiate all standard observables for an RRP analysis run."""
    return [
        AncestrySurvived(),
        AncestralDiversity(),
        MeanAncestryDepth(),
        HorizonSize(),
        HistoryMixing(samples=500),
        HorizonGradient(),
        ChainAntichain(),
        ChainAntichainRatio(),
        ChainAntichainStats(),
        MemoryMergerStats(),
        RecursiveAncestryClosure(),

        HarmonicSpectrum(modes=HARMONIC_MODES),
        HubHarmonicSpectrum(modes=HARMONIC_MODES),
        PrimeSpectrum(),

        DegreeStatistics(),
        RelationalLoad(),
        HubStatistics(),
        HubScaling(),
        DegreeDistribution(),
        ConnectedComponents(),
        GiantComponentFraction(),

        MultiScaleDimensions(),
        ManifoldDimensions(),
    ]


def build_pipeline(
    csv_dir: str,
    observables: List[BaseObservable] | None = None,
) -> List[Tuple[BaseObservable, CsvResultWriter]]:
    """Pair each observable with a CsvResultWriter targeting csv_dir."""
    obs_list = observables if observables is not None else get_default_observables()
    pipeline = []

    for obs in obs_list:
        if not obs.csv_filename:
            raise ValueError(f"{obs.__class__.__name__} is missing 'csv_filename'")
        out_path = os.path.join(csv_dir, obs.csv_filename)
        pipeline.append((obs, CsvResultWriter(out_path)))

    return pipeline

