from __future__ import annotations

import numpy as np

from loader.snapshot import Snapshot
from observables.base import BaseObservable
from storage.schema import ObservableResult


class AncestrySurvived(BaseObservable):
    """
    Global Historical Survivability fraction H_surv(t) = |Union_{e in E_t} Past(e)| / |E_t|,
    measuring the proportion of all generated events still retained in active ledgers.
    """

    name = "ancestry_survived"
    csv_filename = "ancestry_survived.csv"

    def measure(self, snapshot: Snapshot) -> ObservableResult:
        events = snapshot.event_set
        past = snapshot.causal_past

        if not events:
            return ObservableResult(
                step=snapshot.step,
                observable=self.name,
                values={
                    "events": 0,
                    "unique_ancestors": 0,
                    "H_global": 0.0,
                },
            )

        union_ancestors: set[tuple[int, int]] = set()
        for e in events:
            entry = past.get(e, {})
            if isinstance(entry, dict):
                union_ancestors.update(entry.keys())
            else:
                union_ancestors.update(entry)

        h_global = len(union_ancestors) / len(events)

        return ObservableResult(
            step=snapshot.step,
            observable=self.name,
            values={
                "events": len(events),
                "unique_ancestors": len(union_ancestors),
                "H_global": float(h_global),
            },
        )

class RecursiveAncestryClosure(BaseObservable):
    """
    Compares each event's directly remembered history |Past(e)| against its
    unforgotten recursive transitive causal closure |Past*(e)| and computes
    the local causal memory survival ratio R(t) = <|Past|> / <|Past*|>.
    """

    name = "recursive_ancestry_closure"
    csv_filename = "recursive_ancestry_closure.csv"

    def measure(self, snapshot: Snapshot) -> ObservableResult:
        events = list(snapshot.event_set)
        past = snapshot.causal_past

        if not events:
            return ObservableResult(
                step=snapshot.step,
                observable=self.name,
                values={
                    "mean_past": 0.0,
                    "mean_past_star": 0.0,
                    "max_past_star": 0,
                    "survival_ratio": 0.0,
                    "event_survival_mean": 0.0,
                },
            )

        past_sets: dict[tuple[int, int], set[tuple[int, int]]] = {
            e: set(p.keys()) if isinstance(p, dict) else set(p)
            for e, p in past.items()
        }

        # Iterative memoized transitive closure (avoids Python RecursionError on deep chains)
        closure_cache: dict[tuple[int, int], set[tuple[int, int]]] = {}
        for root in events:
            if root in closure_cache:
                continue

            stack: list[tuple[tuple[int, int], bool]] = [(root, False)]
            visiting: set[tuple[int, int]] = set()

            while stack:
                ev, expanded = stack.pop()
                if ev in closure_cache:
                    continue

                if not expanded:
                    visiting.add(ev)
                    stack.append((ev, True))
                    for anc in past_sets.get(ev, set()):
                        if anc != ev and anc not in closure_cache and anc not in visiting:
                            stack.append((anc, False))
                else:
                    direct = past_sets.get(ev, set())
                    full = set(direct)
                    for anc in direct:
                        if anc != ev and anc in closure_cache:
                            full.update(closure_cache[anc])
                    closure_cache[ev] = full
                    visiting.discard(ev)

        past_sizes: list[int] = []
        star_sizes: list[int] = []
        event_ratios: list[float] = []

        for e in events:
            p_len = len(past_sets.get(e, set()))
            s_len = len(closure_cache.get(e, set()))
            past_sizes.append(p_len)
            star_sizes.append(s_len)
            if s_len > 0:
                event_ratios.append(p_len / s_len)

        mean_p = float(np.mean(past_sizes))
        mean_ps = float(np.mean(star_sizes))
        global_ratio = float(mean_p / mean_ps) if mean_ps > 0 else 0.0
        ev_ratio_mean = float(np.mean(event_ratios)) if event_ratios else 0.0

        return ObservableResult(
            step=snapshot.step,
            observable=self.name,
            values={
                "mean_past": mean_p,
                "mean_past_star": mean_ps,
                "max_past_star": int(np.max(star_sizes)),
                "survival_ratio": global_ratio,
                "event_survival_mean": ev_ratio_mean,
            },
        )

