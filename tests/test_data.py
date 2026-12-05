import pandas as pd
import pytest

from conftest import synthetic_race
from f1strategy.data import estimate_pit_loss, first_stops


def test_pit_loss_is_recovered_from_in_and_out_laps():
    # The car also changes compound at the stop, so any local reference laps mix two tire paces;
    # the estimate is accurate to about 1 s, fine for a quantity of 20-25 s.
    race = synthetic_race(pit_loss=21.0, noise=0.05, n_drivers=8)
    assert estimate_pit_loss(race) == pytest.approx(21.0, abs=1.0)


def test_pit_loss_raises_without_any_green_stops():
    race = synthetic_race()
    race["TrackStatus"] = "4"
    with pytest.raises(ValueError):
        estimate_pit_loss(race)


def test_first_stops_are_per_race_and_driver():
    laps = pd.concat([synthetic_race("A", seed=1), synthetic_race("B", seed=2)], ignore_index=True)
    stops = first_stops(laps)
    assert len(stops) == 20
    assert set(stops["Race"]) == {"A", "B"}
    assert (stops["NumStops"] == 1).all()
    assert stops["GreenStop"].all()
