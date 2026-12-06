"""Fuel-corrected tire degradation model.

Lap time is modeled as

    lap_time = base[race, driver] + fuel * lap_number + offset[c] + a[c] * age + b[c] * age^2

fit jointly by bounded least squares on clean green-flag laps. ``base`` absorbs car,
driver and track differences, ``fuel * lap_number`` is the speed-up as fuel burns off,
and the compound terms describe pace offset and wear. Bounds keep the physics sane
(degradation cannot make a tire faster as it ages; cars cannot get slower as fuel burns).
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import lsq_linear

from f1strategy.data import DRY_COMPOUNDS

REFERENCE_COMPOUND = "MEDIUM"  # offset fixed to 0 so the driver baselines are identified


@dataclass
class DegradationModel:
    fuel_per_lap: float = -0.03  # seconds per lap of race distance (negative = faster)
    # compound -> {"offset": s, "a": s/lap, "b": s/lap^2}
    compounds: dict[str, dict[str, float]] = field(
        default_factory=lambda: {
            "SOFT": {"offset": -0.6, "a": 0.08, "b": 0.0},
            "MEDIUM": {"offset": 0.0, "a": 0.05, "b": 0.0},
            "HARD": {"offset": 0.5, "a": 0.03, "b": 0.0},
        }
    )
    trained_on: list[str] = field(default_factory=list)
    n_laps: int = 0

    # ---- prediction -------------------------------------------------------------
    def delta(self, compound: str, age: float | np.ndarray) -> float | np.ndarray:
        """Pace relative to the reference compound on a brand-new tire, ignoring fuel (seconds)."""
        p = self.compounds[compound]
        age = np.asarray(age, dtype=float)
        out = p["offset"] + p["a"] * age + p["b"] * age**2
        return float(out) if out.ndim == 0 else out

    def wear(self, compound: str, age: float | np.ndarray) -> float | np.ndarray:
        """Degradation only (without the compound's base offset): seconds lost versus a tire of age 0."""
        p = self.compounds[compound]
        age = np.asarray(age, dtype=float)
        out = p["a"] * age + p["b"] * age**2
        return float(out) if out.ndim == 0 else out

    def predict_stint(self, compound: str, n_laps: int, start_age: int = 1) -> np.ndarray:
        """Per-lap delta over a stint starting at tire age ``start_age``."""
        return self.delta(compound, np.arange(start_age, start_age + n_laps))

    # ---- fitting ----------------------------------------------------------------
    @classmethod
    def fit(cls, laps: pd.DataFrame) -> "DegradationModel":
        d = laps.loc[laps["Clean"] & laps["Compound"].isin(DRY_COMPOUNDS)].copy()
        if len(d) < 200:
            raise ValueError(f"need at least 200 clean laps to fit, got {len(d)}")

        groups = (d["Race"] + "|" + d["Driver"]).astype("category")
        g = groups.cat.codes.to_numpy()
        n_groups = int(g.max()) + 1

        free = [c for c in DRY_COMPOUNDS if c != REFERENCE_COMPOUND]
        cols = ["fuel"] + [f"off_{c}" for c in free]
        for c in DRY_COMPOUNDS:
            cols += [f"a_{c}", f"b_{c}"]
        X = np.zeros((len(d), n_groups + len(cols)))
        X[np.arange(len(d)), g] = 1.0

        age = d["TyreLife"].to_numpy(float)
        lap = d["LapNumber"].to_numpy(float)
        comp = d["Compound"].to_numpy()
        j0 = n_groups
        X[:, j0] = lap
        for k, c in enumerate(free):
            X[:, j0 + 1 + k] = comp == c
        base = j0 + 1 + len(free)
        for k, c in enumerate(DRY_COMPOUNDS):
            m = comp == c
            X[:, base + 2 * k] = np.where(m, age, 0.0)
            X[:, base + 2 * k + 1] = np.where(m, age**2, 0.0)

        lb = np.full(X.shape[1], -np.inf)
        ub = np.full(X.shape[1], np.inf)
        lb[j0], ub[j0] = -0.15, 0.0  # fuel burn makes the car faster
        # Compound pace ordering: SOFT <= MEDIUM <= HARD on a new tire. Without this, track
        # evolution (hards run late, on a rubbered-in track) can make HARD look faster.
        for k, c in enumerate(free):
            lb[j0 + 1 + k], ub[j0 + 1 + k] = (-2.0, 0.0) if c == "SOFT" else (0.0, 2.0)
        for k in range(len(DRY_COMPOUNDS)):
            lb[base + 2 * k], ub[base + 2 * k] = 0.0, 1.0  # linear wear
            lb[base + 2 * k + 1], ub[base + 2 * k + 1] = 0.0, 0.05  # convex (cliff) term

        sol = lsq_linear(X, d["LapTime"].to_numpy(float), bounds=(lb, ub), lsmr_tol="auto", max_iter=2000)
        beta = sol.x
        comps = {}
        for k, c in enumerate(DRY_COMPOUNDS):
            off = 0.0 if c == REFERENCE_COMPOUND else float(beta[j0 + 1 + free.index(c)])
            comps[c] = {
                "offset": round(off, 5),
                "a": round(float(beta[base + 2 * k]), 5),
                "b": round(float(beta[base + 2 * k + 1]), 6),
            }
        return cls(
            fuel_per_lap=round(float(beta[j0]), 5),
            compounds=comps,
            trained_on=sorted(d["Race"].unique().tolist()),
            n_laps=int(len(d)),
        )

    # ---- in-race calibration ------------------------------------------------------
    def scales(self, race_laps: pd.DataFrame, max_lap: int = 20) -> tuple[float, float] | None:
        """(fuel_scale, wear_scale) that fit one race, using only laps up to ``max_lap``.

        Wear differs a lot between circuits (Bahrain is abrasive, Monaco barely wears tires),
        which a model pooled over many circuits cannot know in advance. A pit wall observes the
        first stints and corrects the model; this does the same with two scalars fitted by
        bounded least squares with per-driver baselines. Returns ``None`` when there are too few laps.
        """
        d = race_laps.loc[race_laps["Clean"] & (race_laps["LapNumber"] <= max_lap)]
        if len(d) < 40:
            return None
        g = d["Driver"].astype("category").cat.codes.to_numpy()
        n = int(g.max()) + 1
        comp = d["Compound"].to_numpy()
        age = d["TyreLife"].to_numpy(float)
        offsets = np.array([self.compounds[c]["offset"] for c in comp])
        wear = np.array([self.wear(c, a) for c, a in zip(comp, age)])
        X = np.zeros((len(d), n + 2))
        X[np.arange(len(d)), g] = 1.0
        X[:, n] = self.fuel_per_lap * d["LapNumber"].to_numpy(float)
        X[:, n + 1] = wear
        lb = np.r_[np.full(n, -np.inf), 0.0, 0.0]
        ub = np.r_[np.full(n, np.inf), 3.0, 6.0]
        sol = lsq_linear(X, d["LapTime"].to_numpy(float) - offsets, bounds=(lb, ub))
        return float(sol.x[n]), float(sol.x[n + 1])

    def scaled(self, fuel_scale: float, wear_scale: float) -> "DegradationModel":
        return DegradationModel(
            fuel_per_lap=self.fuel_per_lap * fuel_scale,
            compounds={
                c: {"offset": p["offset"], "a": p["a"] * wear_scale, "b": p["b"] * wear_scale}
                for c, p in self.compounds.items()
            },
            trained_on=self.trained_on,
            n_laps=self.n_laps,
        )

    def calibrate(self, race_laps: pd.DataFrame, max_lap: int = 20) -> "DegradationModel":
        """Rescale fuel and wear to one race using only laps up to ``max_lap``."""
        found = self.scales(race_laps, max_lap)
        return self if found is None else self.scaled(*found)

    # ---- persistence ------------------------------------------------------------
    def to_json(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.__dict__, indent=2))

    @classmethod
    def from_json(cls, path: str | Path) -> "DegradationModel":
        return cls(**json.loads(Path(path).read_text()))
