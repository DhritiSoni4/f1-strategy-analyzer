import pytest

from f1strategy.montecarlo import MCConfig, robust_pit_lap, simulate_pit_window
from f1strategy.optimizer import Situation, evaluate_one_stop
from f1strategy.tire_model import DegradationModel
from f1strategy.undercut import overcut_gain, undercut_gain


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


def test_undercut_is_larger_when_the_rival_tire_is_older(model):
    assert undercut_gain(model, "MEDIUM", 25, "HARD") > undercut_gain(model, "MEDIUM", 5, "HARD")


def test_undercut_is_larger_with_a_faster_fresh_tire(model):
    assert undercut_gain(model, "MEDIUM", 20, "SOFT") > undercut_gain(model, "MEDIUM", 20, "HARD")


def test_overcut_is_the_negative_of_undercut(model):
    assert overcut_gain(model, "MEDIUM", 20, "HARD", 3) == pytest.approx(-undercut_gain(model, "MEDIUM", 20, "HARD", 3))


def test_zero_wear_gives_no_undercut(model):
    flat = DegradationModel(fuel_per_lap=0.0, compounds={c: {"offset": 0.0, "a": 0.0, "b": 0.0} for c in ("SOFT", "MEDIUM", "HARD")})
    assert undercut_gain(flat, "MEDIUM", 20, "HARD") == pytest.approx(0.0)


SIT = Situation(compound="MEDIUM", tire_age=0, current_lap=0, total_laps=57, pit_loss=22.0)


def test_monte_carlo_is_reproducible_with_a_seed(model):
    a = simulate_pit_window(model, SIT, "HARD", MCConfig(n_sims=500, seed=3))
    b = simulate_pit_window(model, SIT, "HARD", MCConfig(n_sims=500, seed=3))
    assert a.equals(b)


def test_monte_carlo_win_rates_sum_to_one(model):
    mc = simulate_pit_window(model, SIT, "HARD", MCConfig(n_sims=2000))
    assert mc["WinRate"].sum() == pytest.approx(1.0)
    assert (mc["P10"] <= mc["P90"]).all()


def test_monte_carlo_without_noise_matches_the_deterministic_optimizer(model):
    mc = simulate_pit_window(model, SIT, "HARD", MCConfig(n_sims=200, wear_sigma=1e-9, sc_prob=0.0))
    det = evaluate_one_stop(model, SIT, "HARD")
    assert robust_pit_lap(mc) == int(det.loc[det["TimeLost"].idxmin(), "PitLap"])


def test_a_certain_safety_car_can_only_help_on_average(model):
    calm = simulate_pit_window(model, SIT, "HARD", MCConfig(n_sims=3000, sc_prob=0.0, seed=1))
    chaos = simulate_pit_window(model, SIT, "HARD", MCConfig(n_sims=3000, sc_prob=1.0, seed=1))
    assert chaos["Mean"].min() < calm["Mean"].min()


def test_regret_is_non_negative_and_zero_at_the_best_lap_in_each_race(model):
    mc = simulate_pit_window(model, SIT, "HARD", MCConfig(n_sims=1000))
    assert (mc["RegretMean"] >= 0).all()
    assert (mc["RegretP10"] <= mc["RegretMean"] + 1e-9).all() and (mc["RegretMean"] <= mc["RegretP90"] + 1e-9).all()
    assert robust_pit_lap(mc) == int(mc.loc[mc["RegretMean"].idxmin(), "PitLap"])
