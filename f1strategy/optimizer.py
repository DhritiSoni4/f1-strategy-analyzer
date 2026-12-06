"""One- and two-stop pit optimizer built on the degradation model.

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
    max_stint: dict[str, int] | None = None  # usable laps per compound (see circuit.TireLife); None = unlimited


def _limit(s: Situation, compound: str) -> float:
    """Usable laps on ``compound``; a compound with no limit on record is unconstrained."""
    return float(s.max_stint.get(compound, np.inf)) if s.max_stint else np.inf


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
        if s.tire_age + p - s.current_lap > _limit(s, s.compound) or s.total_laps - p > _limit(s, next_compound):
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


def _cumulative(model: DegradationModel, compound: str, n: int) -> np.ndarray:
    """cum[k] = time lost over the first k laps of a fresh ``compound`` tire (cum[0] = 0)."""
    return np.r_[0.0, np.cumsum(model.predict_stint(compound, n, 1))] if n > 0 else np.zeros(1)


def best_two_stop(model: DegradationModel, s: Situation, candidates: tuple[str, ...] = DRY_COMPOUNDS) -> dict | None:
    """Best (first pit lap, second pit lap, compounds) for a two-stop race, or ``None`` if none is feasible.

    Three stints: the current tire to lap ``p1``, a fresh ``c2`` to lap ``p2``, a fresh ``c3`` to the flag, with two
    pit losses. Every stint after the first must be at least ``min_stint`` laps, and at least two different dry
    compounds must be used (FIA rule). Exhaustive over (p1, p2, c2, c3), vectorised with cumulative sums.
    """
    cur, total, m = s.current_lap, s.total_laps, s.min_stint
    n = total - cur
    if n < 3 * m:
        return None
    first = np.r_[0.0, np.cumsum(model.predict_stint(s.compound, n, s.tire_age + 1))]  # first[k]: k laps on the old tire
    cum = {c: _cumulative(model, c, n) for c in candidates}
    best: dict | None = None
    p1s = np.arange(cur + 1, total - 2 * m + 1)
    for c2 in candidates:
        for c3 in candidates:
            if len(set(s.compounds_used) | {s.compound, c2, c3}) < 2:
                continue
            for p1 in p1s:
                p2s = np.arange(p1 + m, total - m + 1)
                if s.tire_age + p1 - cur > _limit(s, s.compound):
                    continue
                p2s = p2s[(p2s - p1 <= _limit(s, c2)) & (total - p2s <= _limit(s, c3))]
                if p2s.size == 0:
                    continue
                cost = first[p1 - cur] + cum[c2][p2s - p1] + cum[c3][total - p2s] + 2 * s.pit_loss
                i = int(np.argmin(cost))
                if best is None or cost[i] < best["time_lost"]:
                    best = {"pit_laps": (int(p1), int(p2s[i])), "compounds": (c2, c3), "time_lost": float(cost[i])}
    return best


def best_strategy(model: DegradationModel, s: Situation) -> dict:
    """One-stop versus two-stop under the model (and the situation's tire-life limits).

    ``stops`` is the cheaper feasible plan. If the tire-life limits make a one-stop impossible, the answer is a
    two-stop; if even that is impossible, ``stops`` is 3 (meaning "three or more would be needed").
    """
    try:
        one = best_one_stop(model, s)
    except ValueError:
        one = None
    two = best_two_stop(model, s)
    if one is None and two is None:
        return {"stops": 3, "one_stop": None, "two_stop": None, "two_stop_advantage_s": None}
    if one is None:
        stops, gap = 2, None
    elif two is None:
        stops, gap = 1, None
    else:
        stops, gap = (2 if two["time_lost"] < one["time_lost"] else 1), one["time_lost"] - two["time_lost"]
    return {"stops": stops, "one_stop": one, "two_stop": two, "two_stop_advantage_s": gap}
