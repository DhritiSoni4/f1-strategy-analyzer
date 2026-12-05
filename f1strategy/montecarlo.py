"""Monte-Carlo robustness analysis for the pit window.

The deterministic optimizer returns one "best" lap. Real races are noisy, so this module asks:
how good is each pit lap when tire wear is uncertain and a safety car may (or may not) appear?

Each simulated race draws
  * a wear multiplier (log-normal) applied to the compound's degradation terms, and
  * with probability ``sc_prob``, a safety car on a uniformly random lap that cuts the pit loss
    to ``sc_pit_factor`` of its normal value for stops made during its ``sc_laps`` window.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from f1strategy.optimizer import Situation
from f1strategy.tire_model import DegradationModel


@dataclass(frozen=True)
class MCConfig:
    n_sims: int = 5000
    wear_sigma: float = 0.25  # log-normal sigma of the wear multiplier
    sc_prob: float = 0.45  # chance of at least one safety car during the remaining race
    sc_laps: int = 4  # laps the cheap-pit window lasts
    sc_pit_factor: float = 0.45  # fraction of normal pit loss paid under a safety car
    seed: int = 0


def simulate_pit_window(model: DegradationModel, s: Situation, next_compound: str, cfg: MCConfig = MCConfig()) -> pd.DataFrame:
    """Distribution of time lost for every pit lap. Columns: PitLap, Mean, P10, P90, WinRate.

    ``WinRate`` is the fraction of simulated races in which that pit lap was the best of all candidates.
    """
    rng = np.random.default_rng(cfg.seed)
    lo = s.current_lap + 1
    hi = s.total_laps - s.min_stint
    if hi < lo:
        raise ValueError("no feasible pit laps")
    pit_laps = np.arange(lo, hi + 1)
    n = len(pit_laps)

    # Deterministic pieces per pit lap, split into wear-free offsets and wear terms.
    offset_part = np.zeros(n)
    wear_part = np.zeros(n)
    for i, p in enumerate(pit_laps):
        n1, n2 = p - s.current_lap, s.total_laps - p
        a1 = np.arange(s.tire_age + 1, s.tire_age + 1 + n1)
        a2 = np.arange(1, n2 + 1)
        offset_part[i] = model.compounds[s.compound]["offset"] * n1 + model.compounds[next_compound]["offset"] * n2
        wear_part[i] = model.wear(s.compound, a1).sum() + model.wear(next_compound, a2).sum()

    mult = rng.lognormal(mean=-0.5 * cfg.wear_sigma**2, sigma=cfg.wear_sigma, size=cfg.n_sims)  # mean 1
    has_sc = rng.random(cfg.n_sims) < cfg.sc_prob
    sc_lap = rng.integers(lo, s.total_laps - 1, size=cfg.n_sims)

    in_window = (pit_laps[None, :] >= sc_lap[:, None]) & (pit_laps[None, :] < sc_lap[:, None] + cfg.sc_laps)
    pit_cost = np.where(has_sc[:, None] & in_window, s.pit_loss * cfg.sc_pit_factor, s.pit_loss)
    total = offset_part[None, :] + mult[:, None] * wear_part[None, :] + pit_cost

    winners = np.bincount(total.argmin(axis=1), minlength=n) / cfg.n_sims
    return pd.DataFrame(
        {
            "PitLap": pit_laps,
            "Mean": total.mean(axis=0),
            "P10": np.percentile(total, 10, axis=0),
            "P90": np.percentile(total, 90, axis=0),
            "WinRate": winners,
        }
    )


def robust_pit_lap(mc: pd.DataFrame) -> int:
    """Pit lap with the lowest expected time lost under uncertainty."""
    return int(mc.loc[mc["Mean"].idxmin(), "PitLap"])
