"""A circuit prior for tire wear, learned from other seasons and shrunk toward "no information".

The pooled model averages over circuits, but wear is a property of the track surface and layout, so a circuit
that was raced last season is a good guess for this season *before a single lap is run*. For each training
race we measure how much the pooled model must be rescaled to fit it (fuel and wear scale). A circuit's prior
is the average of its past races' scales, pulled toward 1.0 (the pooled model, unchanged) by ``strength``
pseudo-observations. A circuit never seen in training therefore gets exactly the pooled model.

``blend`` then combines the prior with the in-race calibration. Both are estimates of the same two numbers;
weighting them is the usual empirical-Bayes compromise between "what this track did before" and "what the
first 20 laps say". No scale is ever fitted on the race being scored.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from f1strategy.data import DRY_COMPOUNDS, estimate_pit_loss
from f1strategy.tire_model import DegradationModel

FULL_RACE = 10_000  # max_lap that means "use the whole race" (training races only)


def circuit_of(race: str) -> str:
    """``"2023 Silverstone"`` -> ``"Silverstone"``."""
    return race.split(" ", 1)[1]


@dataclass
class CircuitPrior:
    strength: float = 1.0
    seen: dict[str, list[tuple[float, float]]] = field(default_factory=dict)

    @classmethod
    def fit(cls, pooled: DegradationModel, train: pd.DataFrame, strength: float = 1.0) -> "CircuitPrior":
        seen: dict[str, list[tuple[float, float]]] = {}
        for race, laps in train.groupby("Race"):
            found = pooled.scales(laps, max_lap=FULL_RACE)
            if found is not None:
                seen.setdefault(circuit_of(race), []).append(found)
        return cls(strength=strength, seen=seen)

    def scales_for(self, race: str) -> tuple[float, float]:
        history = self.seen.get(circuit_of(race), [])
        n, k = len(history), self.strength
        fuel = (sum(f for f, _ in history) + k) / (n + k)
        wear = (sum(w for _, w in history) + k) / (n + k)
        return fuel, wear

    def apply(self, pooled: DegradationModel, race: str) -> DegradationModel:
        return pooled.scaled(*self.scales_for(race))

    def blend(
        self, pooled: DegradationModel, race: str, observed: tuple[float, float] | None, weight: float = 0.5
    ) -> DegradationModel:
        """Weighted mean of the prior and the in-race estimate (``weight`` on the in-race side)."""
        prior = self.scales_for(race)
        if observed is None:
            return pooled.scaled(*prior)
        return pooled.scaled(*((1 - weight) * p + weight * o for p, o in zip(prior, observed, strict=True)))


@dataclass
class TireLife:
    """How many laps a tire is practically usable, learned from the stints teams chose to run.

    Teams stop before a tire falls off a cliff, so the long end of observed stint lengths (green-flag stops only)
    is the usable life. The wear model is smooth and linear and cannot see this cliff: without a life limit it
    prefers one stop in every race. Life is the ``quantile`` of past stint lengths per compound, divided by the
    circuit's wear scale (a harsher circuit means shorter life).
    """

    base: dict[str, float]

    @classmethod
    def fit(cls, train: pd.DataFrame, quantile: float = 0.9) -> "TireLife":
        lengths: dict[str, list[int]] = {c: [] for c in DRY_COMPOUNDS}
        for _, stint in train.groupby(["Race", "Driver", "Stint"]):
            compound = stint["Compound"].dropna()
            if compound.empty or compound.iloc[0] not in DRY_COMPOUNDS or not stint["PitIn"].any():
                continue
            if (stint.loc[stint["PitIn"], "TrackStatus"] == "1").all():
                lengths[compound.iloc[0]].append(len(stint))
        return cls({c: float(np.quantile(v, quantile)) for c, v in lengths.items() if v})

    def for_race(self, wear_scale: float = 1.0) -> dict[str, int]:
        scale = float(np.clip(wear_scale, 0.6, 1.6))
        return {c: max(8, int(round(life / scale))) for c, life in self.base.items()}


@dataclass
class PitLossPrior:
    """Pit-stop time loss by circuit, shrunk toward the median of all training races.

    Pit loss (pit-lane length and speed limit) is mostly a property of the track, about 18-29 s across circuits,
    so a circuit raced in another season predicts it better than one global number.
    """

    by_circuit: dict[str, list[float]]
    overall: float
    strength: float = 1.0

    @classmethod
    def fit(cls, train: pd.DataFrame, strength: float = 1.0) -> "PitLossPrior":
        per_race = {race: estimate_pit_loss(g) for race, g in train.groupby("Race")}
        by_circuit: dict[str, list[float]] = {}
        for race, loss in per_race.items():
            if np.isfinite(loss):
                by_circuit.setdefault(circuit_of(race), []).append(loss)
        values = [v for vs in by_circuit.values() for v in vs]
        return cls(by_circuit, float(np.median(values)), strength)

    def predict(self, race: str) -> float:
        history = self.by_circuit.get(circuit_of(race), [])
        return (sum(history) + self.strength * self.overall) / (len(history) + self.strength)
