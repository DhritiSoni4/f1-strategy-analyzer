"""Monte-Carlo robustness analysis for the pit window.

The deterministic optimizer returns one "best" lap. Real races are noisy, so this module asks:
how good is each pit lap when tire wear is uncertain and a safety car may (or may not) appear?

Each simulated race draws
  * a wear multiplier (log-normal) applied to the compound's degradation terms, and
  * with probability ``sc_prob``, a safety car on a uniformly random lap that cuts the pit loss
    to ``sc_pit_factor`` of its normal value for stops made during its ``sc_laps`` window.

Two things make the uncertainty change the *decision*, not just the spread of outcomes:
  * **Tire cliff.** A mean-one multiplier on a linear wear term cancels out of the expected time, so wear
    uncertainty alone could never move the answer. Past the compound's usable life (``life``, the limit
    learned from history; wear multiplier m reaches it at ``life / m`` laps) every extra lap costs
    ``cliff_s`` seconds more than the one before. A pessimistic draw (m > 1) therefore punishes long
    stints, and more uncertainty pulls the best lap earlier. The cliff shape is an assumption, not a fit.
  * **Reacting to a safety car.** If one appears before the planned stop, the team may pit under it
    instead (when the model says that beats the plan), so a later planned lap carries insurance and a
    higher ``sc_prob`` pushes the best lap later.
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
    cliff_s: float = 0.15  # extra seconds per lap, growing each lap, beyond the tire's usable life
    seed: int = 0


def simulate_pit_window(
    model: DegradationModel,
    s: Situation,
    next_compound: str,
    cfg: MCConfig = MCConfig(),
    life: dict[str, float] | None = None,
) -> pd.DataFrame:
    """Distribution of time lost for every pit lap.

    Columns: ``PitLap``; ``Mean``/``P10``/``P90`` of total time lost; ``WinRate`` (fraction of simulated
    races in which that lap was the best of all candidates); and ``RegretMean``/``RegretP10``/``RegretP90``,
    the seconds lost versus the best lap *of the same simulated race*. Regret is what matters for choosing
    a lap: a wear multiplier shifts every lap equally and cancels out of it.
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

    life = life if life is not None else (s.max_stint or {})
    life1, life2 = life.get(s.compound, np.inf), life.get(next_compound, np.inf)
    age1 = s.tire_age + (pit_laps - s.current_lap)  # tire age when stint 1 ends
    age2 = (s.total_laps - pit_laps).astype(float)  # stint 2 length

    mult = rng.lognormal(mean=-0.5 * cfg.wear_sigma**2, sigma=cfg.wear_sigma, size=cfg.n_sims)  # mean 1
    has_sc = rng.random(cfg.n_sims) < cfg.sc_prob
    sc_lap = rng.integers(lo, s.total_laps - 1, size=cfg.n_sims)

    in_window = (pit_laps[None, :] >= sc_lap[:, None]) & (pit_laps[None, :] < sc_lap[:, None] + cfg.sc_laps)
    pit_cost = np.where(has_sc[:, None] & in_window, s.pit_loss * cfg.sc_pit_factor, s.pit_loss)
    total = offset_part[None, :] + mult[:, None] * wear_part[None, :] + pit_cost

    # Tire cliff: laps beyond life/m cost cliff_s * 1, 2, 3, ... extra seconds.
    for ages, limit in ((age1, life1), (age2, life2)):
        if np.isfinite(limit) and cfg.cliff_s > 0:
            excess = np.maximum(0.0, ages[None, :] * mult[:, None] - limit)
            total = total + cfg.cliff_s * excess * (excess + 1) / 2

    # Safety car before the planned stop: pit under it instead if that is cheaper than the plan.
    sc_idx = np.clip(sc_lap - lo, 0, n - 1)
    rescue = has_sc[:, None] & (sc_lap[:, None] < pit_laps[None, :]) & (sc_lap[:, None] <= hi)
    at_sc = np.take_along_axis(total, sc_idx[:, None], axis=1)
    total = np.where(rescue, np.minimum(total, at_sc), total)

    regret = total - total.min(axis=1, keepdims=True)
    winners = np.bincount(total.argmin(axis=1), minlength=n) / cfg.n_sims
    return pd.DataFrame(
        {
            "PitLap": pit_laps,
            "Mean": total.mean(axis=0),
            "P10": np.percentile(total, 10, axis=0),
            "P90": np.percentile(total, 90, axis=0),
            "WinRate": winners,
            "RegretMean": regret.mean(axis=0),
            "RegretP10": np.percentile(regret, 10, axis=0),
            "RegretP90": np.percentile(regret, 90, axis=0),
        }
    )


def robust_pit_lap(mc: pd.DataFrame) -> int:
    """Pit lap with the lowest expected time lost under uncertainty."""
    return int(mc.loc[mc["Mean"].idxmin(), "PitLap"])
