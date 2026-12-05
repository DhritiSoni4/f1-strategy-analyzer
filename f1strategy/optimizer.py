"""One-stop pit-window optimizer built on the degradation model.

Fuel burn and driver/car base pace add the same amount to every candidate strategy over
the same laps, so they cancel when comparing pit laps. Only tire pace, wear and the pit
loss differentiate strategies; totals are therefore reported as *time lost versus a
reference-compound tire of age 0*, which is the quantity the optimizer actually minimizes.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from f1strategy.data import DRY_COMPOUNDS
from f1strategy.tire_model import DegradationModel


@dataclass(frozen=True)
class Situation:
    """Where the race stands when the strategy is evaluated."""

    compound: str  # tire currently on the car
    tire_age: int  # laps already on it (the next lap runs at tire_age + 1)
    current_lap: int  # laps completed so far (0 = pre-race)
    total_laps: int
    pit_loss: float  # seconds lost to a pit stop
    compounds_used: tuple[str, ...] = ()  # other dry compounds already used this race
    min_stint: int = 5  # shortest allowed final stint (laps)


def _stint_cost(model: DegradationModel, compound: str, first_age: int, n_laps: int) -> float:
    if n_laps <= 0:
        return 0.0
    return float(model.predict_stint(compound, n_laps, first_age).sum())


def evaluate_one_stop(
    model: DegradationModel,
    s: Situation,
    next_compound: str,
    pit_laps: range | None = None,
) -> pd.DataFrame:
    """Total remaining time lost for every candidate pit lap.

    Pitting on lap ``p`` means the car completes lap ``p`` on the old tire and runs laps
    ``p+1 .. total_laps`` on a fresh ``next_compound``. Returns columns ``PitLap``,
    ``TimeLost`` and ``DeltaToBest`` (all seconds), sorted by pit lap.
    Strategies that never use two different dry compounds are excluded (FIA rule).
    """
    if next_compound not in DRY_COMPOUNDS:
        raise ValueError(f"unknown compound {next_compound!r}")
    used = set(s.compounds_used) | {s.compound, next_compound}
    if len(used) < 2:
        return pd.DataFrame(columns=["PitLap", "TimeLost", "DeltaToBest"])

    lo = s.current_lap + 1
    hi = s.total_laps - s.min_stint
    pit_laps = pit_laps or range(lo, hi + 1)
    rows = []
    for p in pit_laps:
        if p < lo or p > hi:
            continue
        stint1 = _stint_cost(model, s.compound, s.tire_age + 1, p - s.current_lap)
        stint2 = _stint_cost(model, next_compound, 1, s.total_laps - p)
        rows.append((p, stint1 + s.pit_loss + stint2))
    df = pd.DataFrame(rows, columns=["PitLap", "TimeLost"])
    if df.empty:
        return pd.DataFrame(columns=["PitLap", "TimeLost", "DeltaToBest"])
    df["DeltaToBest"] = df["TimeLost"] - df["TimeLost"].min()
    return df


def best_one_stop(model: DegradationModel, s: Situation, candidates: tuple[str, ...] = DRY_COMPOUNDS) -> dict:
    """Best (pit lap, next compound) over all allowed next compounds."""
    best: dict | None = None
    for c in candidates:
        df = evaluate_one_stop(model, s, c)
        if df.empty:
            continue
        row = df.loc[df["TimeLost"].idxmin()]
        if best is None or row["TimeLost"] < best["time_lost"]:
            best = {"pit_lap": int(row["PitLap"]), "compound": c, "time_lost": float(row["TimeLost"])}
    if best is None:
        raise ValueError("no feasible one-stop strategy for this situation")
    return best


def pit_window(df: pd.DataFrame, tolerance: float = 0.5) -> tuple[int, int]:
    """Range of pit laps within ``tolerance`` seconds of the optimum: how flexible the call is."""
    near = df.loc[df["DeltaToBest"] <= tolerance, "PitLap"]
    return int(near.min()), int(near.max())


def compare_strategies(model: DegradationModel, s: Situation, strategies: list[tuple[str, int]]) -> pd.DataFrame:
    """Rank explicit (next_compound, pit_lap) one-stop options by predicted time lost."""
    rows = []
    for compound, lap in strategies:
        df = evaluate_one_stop(model, s, compound, range(lap, lap + 1))
        if not df.empty:
            rows.append({"NextCompound": compound, "PitLap": lap, "TimeLost": float(df["TimeLost"].iloc[0])})
    out = pd.DataFrame(rows).sort_values("TimeLost").reset_index(drop=True)
    if not out.empty:
        out["GapToBest"] = out["TimeLost"] - out["TimeLost"].iloc[0]
    return out
