import itertools

import numpy as np
import pandas as pd
import pytest

from conftest import synthetic_race
from f1strategy.circuit import PitLossPrior, TireLife
from f1strategy.optimizer import Situation, best_one_stop, best_strategy, best_two_stop
from f1strategy.tire_model import DegradationModel

MODEL = DegradationModel()  # default parameters; no data needed


def brute_force_two_stop(model, s):
    best = None
    for c2, c3 in itertools.product(("SOFT", "MEDIUM", "HARD"), repeat=2):
        if len({s.compound, c2, c3}) < 2:
            continue
        for p1 in range(s.current_lap + 1, s.total_laps + 1):
            for p2 in range(p1 + s.min_stint, s.total_laps - s.min_stint + 1):
                if p1 - s.current_lap < 1 or s.total_laps - p2 < s.min_stint:
                    continue
                if s.max_stint and (
                    s.tire_age + p1 - s.current_lap > s.max_stint[s.compound]
                    or p2 - p1 > s.max_stint[c2]
                    or s.total_laps - p2 > s.max_stint[c3]
                ):
                    continue
                cost = (
                    model.predict_stint(s.compound, p1 - s.current_lap, s.tire_age + 1).sum()
                    + model.predict_stint(c2, p2 - p1, 1).sum()
                    + model.predict_stint(c3, s.total_laps - p2, 1).sum()
                    + 2 * s.pit_loss
                )
                if best is None or cost < best:
                    best = cost
    return best


@pytest.mark.parametrize("limits", [None, {"SOFT": 14, "MEDIUM": 18, "HARD": 24}])
def test_two_stop_matches_brute_force(limits):
    s = Situation("MEDIUM", 0, 0, 40, 22.0, max_stint=limits)
    fast = best_two_stop(MODEL, s)
    assert fast["time_lost"] == pytest.approx(brute_force_two_stop(MODEL, s), rel=1e-9)
    p1, p2 = fast["pit_laps"]
    assert p1 < p2


def test_without_limits_a_smooth_wear_curve_never_pays_for_a_second_stop():
    s = Situation("MEDIUM", 0, 0, 57, 22.0)
    assert best_strategy(MODEL, s)["stops"] == 1


def test_tire_life_limits_force_a_second_stop_in_a_long_race():
    limits = {"SOFT": 20, "MEDIUM": 26, "HARD": 30}
    s = Situation("MEDIUM", 0, 0, 71, 22.0, max_stint=limits)  # 26 + 30 < 71
    with pytest.raises(ValueError):
        best_one_stop(MODEL, s)
    plan = best_strategy(MODEL, s)
    assert plan["stops"] == 2 and plan["one_stop"] is None
    (p1, p2), (c2, c3) = plan["two_stop"]["pit_laps"], plan["two_stop"]["compounds"]
    assert p1 <= limits["MEDIUM"] and p2 - p1 <= limits[c2] and 71 - p2 <= limits[c3]


def test_race_too_long_even_for_two_stops_reports_three():
    s = Situation("MEDIUM", 0, 0, 100, 22.0, max_stint={"SOFT": 15, "MEDIUM": 20, "HARD": 25})
    assert best_strategy(MODEL, s)["stops"] == 3


def test_two_stop_respects_the_two_compound_rule():
    s = Situation("HARD", 0, 0, 50, 22.0, compounds_used=())
    plan = best_two_stop(MODEL, s, candidates=("HARD",))
    assert plan is None  # all-HARD would break the rule


def test_tire_life_comes_from_voluntary_green_stints_and_shrinks_on_harsh_tracks():
    laps = pd.concat([synthetic_race(f"2022 R{k}", seed=k) for k in range(3)], ignore_index=True)
    life = TireLife.fit(laps)
    assert set(life.base) == {"SOFT", "MEDIUM"}  # HARD stints end at the flag, so they say nothing about life
    assert 16 <= life.base["SOFT"] <= 30  # synthetic first stints are 16-29 laps
    assert life.for_race(2.0)["SOFT"] < life.for_race(1.0)["SOFT"] < life.for_race(0.7)["SOFT"]


def test_pit_loss_prior_uses_the_circuits_own_history():
    train = pd.concat(
        [
            synthetic_race("2022 Quick", seed=1, pit_loss=18.0),
            synthetic_race("2022 Slow", seed=2, pit_loss=27.0),
            synthetic_race("2022 Mid", seed=3, pit_loss=22.0),
        ],
        ignore_index=True,
    )
    prior = PitLossPrior.fit(train)
    assert prior.predict("2023 Quick") < prior.overall < prior.predict("2023 Slow")
    assert prior.predict("2023 Nowhere") == pytest.approx(prior.overall)



LIFE = {"SOFT": 20, "MEDIUM": 26, "HARD": 30}


def _robust(sigma, sc, life=LIFE):
    from f1strategy.montecarlo import MCConfig, robust_pit_lap, simulate_pit_window

    s = Situation("MEDIUM", 0, 0, 52, 22.0)
    return robust_pit_lap(simulate_pit_window(MODEL, s, "HARD", MCConfig(wear_sigma=sigma, sc_prob=sc), life=life))


def test_wear_uncertainty_moves_the_robust_lap_only_through_the_tire_cliff():
    assert _robust(0.0, 0.0) != _robust(0.6, 0.0)
    assert _robust(0.0, 0.0, life=None) == _robust(0.6, 0.0, life=None)  # linear wear: the multiplier cancels out


def test_safety_car_chance_moves_the_robust_lap():
    assert _robust(0.25, 0.0) != _robust(0.25, 1.0)
