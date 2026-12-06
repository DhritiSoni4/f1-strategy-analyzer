import numpy as np
import pandas as pd
import pytest

from conftest import synthetic_race
from f1strategy import backtest
from f1strategy.circuit import CircuitPrior, circuit_of
from f1strategy.tire_model import DegradationModel


@pytest.fixture(scope="module")
def seasons():
    """Two seasons of two circuits; circuit 'Harsh' wears tires 2x as fast as 'Mild'."""
    parts = []
    for year, seed in ((2022, 0), (2023, 10)):
        parts.append(synthetic_race(f"{year} Harsh", seed=seed + 1, wear_scale=2.0))
        parts.append(synthetic_race(f"{year} Mild", seed=seed + 2, wear_scale=0.5))
        parts.append(synthetic_race(f"{year} Mid", seed=seed + 3, wear_scale=1.0))
    return pd.concat(parts, ignore_index=True)


def test_circuit_name_drops_the_year():
    assert circuit_of("2023 Abu Dhabi") == "Abu Dhabi"


def test_prior_learns_that_a_circuit_is_harsh_from_another_season(seasons):
    train = seasons[seasons["Race"].str.startswith("2022")]
    pooled = DegradationModel.fit(train)
    prior = CircuitPrior.fit(pooled, train)
    harsh, mild = prior.scales_for("2023 Harsh")[1], prior.scales_for("2023 Mild")[1]
    assert harsh > 1.2 > 0.9 > mild  # same ordering as the truth, before any 2023 lap is seen


def test_unseen_circuit_gets_the_pooled_model_unchanged(seasons):
    pooled = DegradationModel.fit(seasons[seasons["Race"].str.startswith("2022")])
    prior = CircuitPrior.fit(pooled, seasons[seasons["Race"].str.startswith("2022")])
    assert prior.scales_for("2023 Nowhere") == (1.0, 1.0)


def test_shrinkage_pulls_toward_one_as_strength_grows(seasons):
    train = seasons[seasons["Race"].str.startswith("2022")]
    pooled = DegradationModel.fit(train)
    weak = CircuitPrior.fit(pooled, train, strength=0.1).scales_for("2023 Harsh")[1]
    strong = CircuitPrior.fit(pooled, train, strength=10).scales_for("2023 Harsh")[1]
    assert abs(strong - 1) < abs(weak - 1)


def test_blend_endpoints(seasons):
    train = seasons[seasons["Race"].str.startswith("2022")]
    pooled = DegradationModel.fit(train)
    prior = CircuitPrior.fit(pooled, train)
    observed = (0.9, 3.0)
    assert prior.blend(pooled, "2023 Harsh", None).compounds == prior.apply(pooled, "2023 Harsh").compounds
    at_one = prior.blend(pooled, "2023 Harsh", observed, weight=1.0)
    assert at_one.compounds["SOFT"]["a"] == pytest.approx(pooled.scaled(*observed).compounds["SOFT"]["a"])


def test_bootstrap_interval_brackets_the_estimate_and_is_reproducible():
    rng = np.random.default_rng(0)
    df = pd.DataFrame({"Race": np.repeat([f"r{i}" for i in range(12)], 30), "x": rng.normal(1.0, 1.0, 360)})

    def stats(d):
        return {"mean": float(d["x"].mean())}

    a, b = backtest.cluster_bootstrap(df, stats, n_boot=200), backtest.cluster_bootstrap(df, stats, n_boot=200)
    assert a == b
    assert a["mean"]["lo"] <= a["mean"]["value"] <= a["mean"]["hi"]


def test_backtest_runs_end_to_end_and_circuit_info_helps_on_a_clear_case(seasons):
    res = backtest.run(seasons, n_boot=30)
    rmse = res["overall"]["tire_rmse_s"]
    assert set(rmse) == set(backtest.TIRE_KEYS) and all(np.isfinite(v) for v in rmse.values())
    # Circuits differ 4x in wear and recur across seasons, so knowing the circuit must beat ignoring it.
    assert rmse["circuit_prior"] < rmse["pooled"]
    assert set(res["cross_season"]) == {"train_other_test_2022", "train_other_test_2023"}
    lo, hi = res["intervals"]["tire"]["rmse_flat"]["lo"], res["intervals"]["tire"]["rmse_flat"]["hi"]
    assert lo <= rmse["flat"] <= hi
