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

import pandas as pd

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
