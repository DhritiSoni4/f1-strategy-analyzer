import pytest

from f1strategy.optimizer import Situation, best_one_stop, compare_strategies, evaluate_one_stop, pit_window
from f1strategy.tire_model import DegradationModel


@pytest.fixture
def model():
    return DegradationModel(
        fuel_per_lap=-0.05,
        compounds={
            "SOFT": {"offset": -0.5, "a": 0.12, "b": 0.0},
            "MEDIUM": {"offset": 0.0, "a": 0.05, "b": 0.0},
            "HARD": {"offset": 0.4, "a": 0.02, "b": 0.0},
        },
    )


def situation(**kw):
    base = dict(compound="MEDIUM", tire_age=0, current_lap=0, total_laps=57, pit_loss=22.0)
    return Situation(**{**base, **kw})


def test_pit_laps_respect_bounds(model):
    df = evaluate_one_stop(model, situation(current_lap=10, min_stint=6), "HARD")
    assert df["PitLap"].min() == 11
    assert df["PitLap"].max() == 57 - 6


def test_same_compound_with_no_other_dry_compound_is_infeasible(model):
    assert evaluate_one_stop(model, situation(), "MEDIUM").empty


def test_same_compound_is_fine_if_another_was_already_used(model):
    assert not evaluate_one_stop(model, situation(compounds_used=("HARD",)), "MEDIUM").empty


def test_delta_to_best_is_zero_at_the_optimum(model):
    df = evaluate_one_stop(model, situation(), "HARD")
    assert df["DeltaToBest"].min() == pytest.approx(0.0)
    assert df.loc[df["DeltaToBest"].idxmin(), "TimeLost"] == df["TimeLost"].min()


def test_higher_wear_pulls_the_stop_earlier(model):
    soft_start = best_one_stop(model, situation(compound="SOFT"), ("HARD",))["pit_lap"]
    hard_start = best_one_stop(model, situation(compound="HARD"), ("MEDIUM",))["pit_lap"]
    assert soft_start < hard_start


def test_bigger_pit_loss_never_makes_the_stop_earlier(model):
    cheap = best_one_stop(model, situation(pit_loss=15), ("HARD",))["pit_lap"]
    costly = best_one_stop(model, situation(pit_loss=30), ("HARD",))["pit_lap"]
    assert costly >= cheap


def test_pit_loss_shifts_every_candidate_equally(model):
    a = evaluate_one_stop(model, situation(pit_loss=20), "HARD")
    b = evaluate_one_stop(model, situation(pit_loss=25), "HARD")
    assert (b["TimeLost"] - a["TimeLost"]).round(9).eq(5.0).all()


def test_pit_window_contains_the_optimum(model):
    df = evaluate_one_stop(model, situation(), "HARD")
    lo, hi = pit_window(df, 0.5)
    best = int(df.loc[df["TimeLost"].idxmin(), "PitLap"])
    assert lo <= best <= hi


def test_best_one_stop_beats_every_explicit_alternative(model):
    s = situation()
    best = best_one_stop(model, s)
    ranked = compare_strategies(model, s, [("SOFT", 20), ("HARD", 20), ("HARD", 35), (best["compound"], best["pit_lap"])])
    assert ranked["TimeLost"].iloc[0] == pytest.approx(best["time_lost"])


def test_unknown_compound_raises(model):
    with pytest.raises(ValueError):
        evaluate_one_stop(model, situation(), "WET")
