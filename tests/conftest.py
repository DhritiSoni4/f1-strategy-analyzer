import numpy as np
import pandas as pd
import pytest

TRUE = {
    "fuel": -0.05,
    "SOFT": {"offset": -0.5, "a": 0.10, "b": 0.0},
    "MEDIUM": {"offset": 0.0, "a": 0.04, "b": 0.0005},
    "HARD": {"offset": 0.4, "a": 0.02, "b": 0.0002},
}


def synthetic_race(race="R1", n_drivers=10, total_laps=56, seed=0, noise=0.12, wear_scale=1.0, pit_loss=21.0):
    """Lap table for a race with known ground-truth parameters (SOFT/MEDIUM -> HARD one-stoppers)."""
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n_drivers):
        base = 90 + rng.normal(0, 0.4)
        start = ["SOFT", "MEDIUM"][i % 2]
        pit = int(rng.integers(16, 30))
        for lap in range(1, total_laps + 1):
            stint = 1 if lap <= pit else 2
            comp = start if stint == 1 else "HARD"
            age = lap if stint == 1 else lap - pit
            p = TRUE[comp]
            t = base + TRUE["fuel"] * lap + p["offset"] + wear_scale * (p["a"] * age + p["b"] * age**2) + rng.normal(0, noise)
            pit_in, pit_out = lap == pit, lap == pit + 1
            if pit_in or pit_out:
                t += pit_loss / 2
            rows.append(
                dict(Race=race, Driver=f"D{i}", Stint=stint, LapNumber=float(lap), LapTime=t, Compound=comp,
                     TyreLife=float(age), PitIn=pit_in, PitOut=pit_out, TrackStatus="1", IsAccurate=True,
                     Deleted=False, Clean=(lap > 1 and not pit_in and not pit_out))
            )
    return pd.DataFrame(rows)


@pytest.fixture(scope="session")
def laps():
    return pd.concat([synthetic_race(f"R{k}", seed=k) for k in range(4)], ignore_index=True)


@pytest.fixture(scope="session")
def fitted(laps):
    from f1strategy.tire_model import DegradationModel

    return DegradationModel.fit(laps)
