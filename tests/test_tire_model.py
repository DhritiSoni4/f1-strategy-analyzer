import json

import pytest

from conftest import TRUE, synthetic_race
from f1strategy.tire_model import DegradationModel


def test_fit_recovers_fuel_effect(fitted):
    assert fitted.fuel_per_lap == pytest.approx(TRUE["fuel"], abs=0.01)


@pytest.mark.parametrize("compound", ["SOFT", "MEDIUM", "HARD"])
def test_fit_recovers_tire_pace_at_typical_ages(fitted, compound):
    # Compare predicted pace over a realistic age range rather than individual coefficients,
    # since linear and quadratic wear terms trade off against each other.
    for age in (5, 15, 25):
        truth = TRUE[compound]["offset"] + TRUE[compound]["a"] * age + TRUE[compound]["b"] * age**2
        assert fitted.delta(compound, age) == pytest.approx(truth, abs=0.2)


def test_compound_pace_ordering(fitted):
    assert fitted.delta("SOFT", 1) < fitted.delta("MEDIUM", 1) < fitted.delta("HARD", 1)


def test_wear_is_monotonic_and_non_negative(fitted):
    for c in ("SOFT", "MEDIUM", "HARD"):
        w = [fitted.wear(c, a) for a in range(1, 40)]
        assert all(x >= 0 for x in w)
        assert all(b >= a for a, b in zip(w, w[1:]))


def test_fit_requires_enough_data():
    with pytest.raises(ValueError):
        DegradationModel.fit(synthetic_race(n_drivers=1, total_laps=30))


def test_json_roundtrip(fitted, tmp_path):
    path = tmp_path / "m.json"
    fitted.to_json(path)
    again = DegradationModel.from_json(path)
    assert again.delta("MEDIUM", 12) == pytest.approx(fitted.delta("MEDIUM", 12))
    assert json.loads(path.read_text())["fuel_per_lap"] == fitted.fuel_per_lap


def test_calibration_recovers_a_harsher_track(fitted):
    harsh = synthetic_race("Harsh", seed=11, wear_scale=2.5)
    cal = fitted.calibrate(harsh, max_lap=25)
    assert cal.wear("MEDIUM", 20) > 1.8 * fitted.wear("MEDIUM", 20)
    assert cal.fuel_per_lap == pytest.approx(fitted.fuel_per_lap, abs=0.015)


def test_calibration_with_too_few_laps_is_a_noop(fitted):
    few = synthetic_race("Few", n_drivers=1, total_laps=30)
    assert fitted.calibrate(few, max_lap=5) is fitted
