"""Leave-one-race-out backtest.

Every number here comes from a race the model never saw during fitting.

1. **Tire model.** Anchored on the first 3 clean laps of a stint (what a pit wall would know),
   predict the rest of that stint's lap times. Compared with two baselines:
   ``flat`` (lap times stay at the anchor level) and ``fuel_only`` (only the fuel-burn trend).
   ``pooled`` is the model fit on the other races. ``circuit_prior`` rescales it with what the same circuit did
   in the training seasons (no laps of the target race used). ``calibrated`` rescales fuel and wear using only
   laps 1-20 of the target race, and ``blend`` averages the prior with that in-race estimate. All are scored on
   laps after lap 20, so calibration never sees the laps it is scored on.
2. **Pit call.** For drivers who ran a one-stop race with a green-flag stop, how close is the
   optimizer's one-stop recommendation (using only the starting tire, race length and pit loss
   estimated from the *other* races) to the lap they actually pitted? Baselines: pit at mid-race,
   and pit at the average fraction of race distance seen in the training races.

Uncertainty: the unit of generalisation is a *race*, so intervals come from a cluster bootstrap that resamples
whole races, not laps. A second experiment trains on one season and tests on the other.

Run:  python -m f1strategy.backtest
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from f1strategy.circuit import CircuitPrior, PitLossPrior, TireLife
from f1strategy.data import estimate_pit_loss, first_stops, load_laps
from f1strategy.optimizer import Situation, best_one_stop, best_strategy, evaluate_one_stop, pit_window
from f1strategy.tire_model import DegradationModel

ANCHOR_LAPS = 3
CALIBRATION_LAPS = 20  # in-race calibration uses laps up to here; scoring uses laps after it
MIN_STINT_CLEAN_LAPS = 8
TIRE_KEYS = ("pooled", "circuit_prior", "calibrated", "blend", "fuel_only", "flat")
PIT_KEYS = ("OptimizerCircuitPrior", "Optimizer", "MeanFractionBaseline", "MidRaceBaseline")  # CircuitPrior = prior wear + circuit pit loss + tire life
BLEND_WEIGHT = 0.5  # weight on the in-race estimate; fixed, not tuned (see README for the sweep)
N_BOOT = 2000


def _predict(model: DegradationModel, anchor: pd.DataFrame, rest: pd.DataFrame, comp: str) -> np.ndarray:
    ref = (
        anchor["LapTime"].to_numpy()
        - model.fuel_per_lap * anchor["LapNumber"].to_numpy()
        - model.delta(comp, anchor["TyreLife"].to_numpy())
    ).mean()
    return ref + model.fuel_per_lap * rest["LapNumber"].to_numpy() + model.delta(comp, rest["TyreLife"].to_numpy())


def tire_model_errors(models: dict[str, DegradationModel], test: pd.DataFrame) -> pd.DataFrame:
    """Signed per-lap errors (actual - predicted) on laps after ``CALIBRATION_LAPS`` for each predictor."""
    frames = []
    pooled = models["pooled"]
    d = test.loc[test["Clean"]]
    for _, st in d.groupby(["Driver", "Stint", "Compound"]):
        st = st.sort_values("LapNumber")
        if len(st) < MIN_STINT_CLEAN_LAPS:
            continue
        anchor, rest = st.iloc[:ANCHOR_LAPS], st.iloc[ANCHOR_LAPS:]
        rest = rest.loc[rest["LapNumber"] > CALIBRATION_LAPS]
        if rest.empty:
            continue
        comp = st["Compound"].iloc[0]
        y = rest["LapTime"].to_numpy()
        fuel_ref = (anchor["LapTime"].to_numpy() - pooled.fuel_per_lap * anchor["LapNumber"].to_numpy()).mean()
        frames.append(
            pd.DataFrame(
                {
                    **{name: y - _predict(m, anchor, rest, comp) for name, m in models.items()},
                    "fuel_only": y - (fuel_ref + pooled.fuel_per_lap * rest["LapNumber"].to_numpy()),
                    "flat": y - anchor["LapTime"].mean(),
                }
            )
        )
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=list(TIRE_KEYS))


def pit_call_errors(
    models: dict[str, DegradationModel],
    test: pd.DataFrame,
    train: pd.DataFrame,
    pit_loss: float,
    prior_pit_loss: float | None = None,
    life: dict[str, int] | None = None,
) -> pd.DataFrame:
    def one_stop_green(laps: pd.DataFrame) -> pd.DataFrame:
        s = first_stops(laps)
        return s[s["GreenStop"] & (s["NumStops"] == 1)] if not s.empty else s

    stops, train_stops = one_stop_green(test), one_stop_green(train)
    mean_fraction = float((train_stops["FirstPitLap"] / train_stops["RaceLaps"]).mean())
    rows = []
    for _, r in stops.iterrows():
        s = Situation(
            compound=r["StartCompound"],
            tire_age=int(r["StartAge"]) - 1,
            current_lap=0,
            total_laps=int(r["RaceLaps"]),
            pit_loss=pit_loss,
        )
        best = best_one_stop(models["pooled"], s)
        prior_s = Situation(
            compound=s.compound, tire_age=s.tire_age, current_lap=0, total_laps=s.total_laps,
            pit_loss=pit_loss if prior_pit_loss is None else prior_pit_loss, max_stint=life,
        )
        try:
            prior_best = best_one_stop(models["circuit_prior"], prior_s)
        except ValueError:  # the tire-life limits rule out any one-stop; fall back to the unconstrained call
            prior_best = best_one_stop(models["circuit_prior"], Situation(**{**prior_s.__dict__, "max_stint": None}))
        lo, hi = pit_window(evaluate_one_stop(models["pooled"], s, best["compound"]), tolerance=0.5)
        rows.append(
            {
                "Driver": r["Driver"],
                "StartCompound": r["StartCompound"],
                "Actual": int(r["FirstPitLap"]),
                "WindowLaps": hi - lo + 1,
                "Optimizer": best["pit_lap"],
                "OptimizerCircuitPrior": prior_best["pit_lap"],
                "MeanFractionBaseline": round(mean_fraction * r["RaceLaps"]),
                "MidRaceBaseline": round(r["RaceLaps"] / 2),
            }
        )
    return pd.DataFrame(rows, columns=["Driver", "StartCompound", "Actual", "WindowLaps", *PIT_KEYS])


def _rmse(df: pd.DataFrame) -> dict:
    return {k: round(float(np.sqrt((df[k] ** 2).mean())), 3) for k in TIRE_KEYS}


def _mae(df: pd.DataFrame) -> dict:
    return {k: round(float(df[k].abs().mean()), 3) for k in TIRE_KEYS}


def _pit_mae(df: pd.DataFrame) -> dict | None:
    if df.empty:
        return None
    return {k: round(float((df[k] - df["Actual"]).abs().mean()), 2) for k in PIT_KEYS}


def planned_stops(model: DegradationModel, total_laps: int, pit_loss: float, life: dict[str, int] | None) -> int:
    """Number of stops the optimizer would plan from the grid (best over the three starting tires)."""
    best = None
    for start in ("SOFT", "MEDIUM", "HARD"):
        plan = best_strategy(model, Situation(start, 0, 0, total_laps, pit_loss, max_stint=life))
        cost = min(p["time_lost"] for p in (plan["one_stop"], plan["two_stop"]) if p) if (plan["one_stop"] or plan["two_stop"]) else None
        if cost is None:
            return 3
        if best is None or cost < best[0]:
            best = (cost, plan["stops"])
    return best[1]


def actual_two_plus(laps: pd.DataFrame) -> bool:
    """Did most drivers stop twice or more? (Includes safety-car stops; that is what a race really looks like.)"""
    stops = first_stops(laps)
    return bool((stops["NumStops"] >= 2).mean() > 0.5) if not stops.empty else False


def fold_models(train: pd.DataFrame, race: str, test: pd.DataFrame, prior_strength: float = 1.0) -> dict[str, DegradationModel]:
    """Every tire model for one held-out race, all fitted without its post-calibration laps."""
    pooled = DegradationModel.fit(train)
    prior = CircuitPrior.fit(pooled, train, prior_strength)
    observed = pooled.scales(test, max_lap=CALIBRATION_LAPS)
    return {
        "pooled": pooled,
        "circuit_prior": prior.apply(pooled, race),
        "calibrated": pooled if observed is None else pooled.scaled(*observed),
        "blend": prior.blend(pooled, race, observed, BLEND_WEIGHT),
    }


def evaluate(laps: pd.DataFrame, test_races: list[str], train_pool: pd.DataFrame | None = None):
    """Hold out each race in ``test_races`` in turn. Training uses ``train_pool`` (default: all other races)."""
    tire_all, pit_all, per_race, stop_rows = [], [], {}, []
    for race in test_races:
        test = laps[laps["Race"] == race]
        pool = laps if train_pool is None else train_pool
        train = pool[pool["Race"] != race]
        models = fold_models(train, race, test)
        pit_loss = float(np.median([estimate_pit_loss(g) for _, g in train.groupby("Race")]))  # no leakage
        prior = CircuitPrior.fit(models["pooled"], train)
        life = TireLife.fit(train).for_race(prior.scales_for(race)[1])
        prior_pit_loss = PitLossPrior.fit(train).predict(race)
        tire = tire_model_errors(models, test)
        pit = pit_call_errors(models, test, train, pit_loss, prior_pit_loss, life)
        total = int(test["LapNumber"].max())
        train_two_plus = [actual_two_plus(g) for _, g in train.groupby("Race")]
        stop_rows.append(
            {
                "Race": race,
                "Actual2Plus": actual_two_plus(test),
                "Unconstrained": planned_stops(models["circuit_prior"], total, prior_pit_loss, None) >= 2,
                "WithTireLife": planned_stops(models["circuit_prior"], total, prior_pit_loss, life) >= 2,
                "MajorityOfTraining": bool(np.mean(train_two_plus) > 0.5),
                "PitLossPredicted": round(prior_pit_loss, 2),
                "PitLossGlobalMedian": round(pit_loss, 2),
                "PitLossObserved": round(estimate_pit_loss(test), 2),
            }
        )
        tire["Race"], pit["Race"] = race, race
        tire_all.append(tire)
        pit_all.append(pit)
        per_race[race] = {
            "tire_rmse_s": _rmse(tire),
            "pit_mae_laps": _pit_mae(pit),
            "n_scored_laps": int(len(tire)),
            "n_one_stop_drivers": int(len(pit)),
        }
    return pd.concat(tire_all), pd.concat(pit_all), per_race, pd.DataFrame(stop_rows)


def _tire_stats(df: pd.DataFrame) -> dict[str, float]:
    rmse = {k: float(np.sqrt((df[k] ** 2).mean())) for k in TIRE_KEYS}
    out = {f"rmse_{k}": v for k, v in rmse.items()}
    for k in ("pooled", "circuit_prior", "calibrated", "blend"):
        out[f"gain_{k}_vs_flat_pct"] = 100 * (1 - rmse[k] / rmse["flat"])
    return out


def _pit_stats(df: pd.DataFrame) -> dict[str, float]:
    mae = {k: float((df[k] - df["Actual"]).abs().mean()) for k in PIT_KEYS}
    out = {f"mae_{k}": v for k, v in mae.items()}
    out["optimizer_minus_midrace"] = mae["Optimizer"] - mae["MidRaceBaseline"]
    out["prior_optimizer_minus_midrace"] = mae["OptimizerCircuitPrior"] - mae["MidRaceBaseline"]
    return out


def cluster_bootstrap(df: pd.DataFrame, stats, n_boot: int = N_BOOT, seed: int = 0) -> dict[str, dict[str, float]]:
    """Point estimate and 95% interval for each statistic, resampling whole races with replacement."""
    clusters = {race: g for race, g in df.groupby("Race")}
    names, rng = list(clusters), np.random.default_rng(seed)
    draws = []
    for _ in range(n_boot):
        pick = rng.choice(len(names), size=len(names), replace=True)
        draws.append(stats(pd.concat([clusters[names[i]] for i in pick], ignore_index=True)))
    point = stats(df)
    return {
        k: {
            "value": round(point[k], 3),
            "lo": round(float(np.percentile([d[k] for d in draws], 2.5)), 3),
            "hi": round(float(np.percentile([d[k] for d in draws], 97.5)), 3),
        }
        for k in point
    }


def _stop_count_summary(df: pd.DataFrame, n_boot: int) -> dict:
    """Accuracy of "one stop vs two or more" per race, and pit-loss prediction error, with race-bootstrap intervals."""
    methods = {"always_one_stop": ~df["Actual2Plus"].eq(False) & False, "optimizer_unconstrained": df["Unconstrained"],
               "optimizer_with_tire_life": df["WithTireLife"], "majority_of_training_races": df["MajorityOfTraining"]}
    methods["always_one_stop"] = pd.Series(False, index=df.index)
    correct = {k: (v == df["Actual2Plus"]).astype(float) for k, v in methods.items()}
    rng, n = np.random.default_rng(0), len(df)
    draws = [rng.integers(0, n, n) for _ in range(n_boot)]

    def ci(values: np.ndarray) -> dict[str, float]:
        boots = [values[d].mean() for d in draws]
        return {"value": round(float(values.mean()), 3), "lo": round(float(np.percentile(boots, 2.5)), 3), "hi": round(float(np.percentile(boots, 97.5)), 3)}

    err = {"circuit_prior": (df["PitLossPredicted"] - df["PitLossObserved"]).abs(), "global_median": (df["PitLossGlobalMedian"] - df["PitLossObserved"]).abs()}
    return {
        "n_races": n,
        "share_two_plus_stops": round(float(df["Actual2Plus"].mean()), 3),
        "accuracy": {k: ci(v.to_numpy()) for k, v in correct.items()},
        "pit_loss_mae_s": {k: ci(v.to_numpy()) for k, v in err.items()},
        "per_race": df.to_dict(orient="records"),
    }


def run(laps: pd.DataFrame | None = None, out_dir: str | Path | None = None, n_boot: int = N_BOOT) -> dict:
    laps = load_laps() if laps is None else laps
    races = sorted(laps["Race"].unique())
    tire_all, pit_all, per_race, stops_all = evaluate(laps, races)
    results: dict = {"races": per_race}
    results["overall"] = {
        "tire_rmse_s": _rmse(tire_all),
        "tire_mae_s": _mae(tire_all),
        "pit_mae_laps": _pit_mae(pit_all),
        "median_half_second_pit_window_laps": float(pit_all["WindowLaps"].median()),
        "n_races": len(races),
        "n_scored_laps": int(len(tire_all)),
        "n_one_stop_drivers": int(len(pit_all)),
    }
    results["intervals"] = {
        "method": f"cluster bootstrap over races, {n_boot} resamples, 95% percentile interval",
        "tire": cluster_bootstrap(tire_all, _tire_stats, n_boot),
        "pit": cluster_bootstrap(pit_all, _pit_stats, n_boot),
    }
    results["stop_count"] = _stop_count_summary(stops_all, n_boot)
    # Train on one season, test on the other: the hardest honest test of "does it transfer".
    seasons = sorted({r.split()[0] for r in races})
    results["cross_season"] = {}
    for held in seasons:
        test_races = [r for r in races if r.startswith(held)]
        pool = laps[~laps["Race"].str.startswith(held)]
        t, p, _, _ = evaluate(laps, test_races, train_pool=pool)
        results["cross_season"][f"train_other_test_{held}"] = {
            "tire_rmse_s": _rmse(t),
            "pit_mae_laps": _pit_mae(p),
            "n_races": len(test_races),
            "n_scored_laps": int(len(t)),
            "n_one_stop_drivers": int(len(p)),
        }
    if out_dir:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        (out / "backtest.json").write_text(json.dumps(results, indent=2))
        pit_all.to_csv(out / "pit_calls.csv", index=False)
    return results


def main() -> None:
    res = run(out_dir=Path(__file__).resolve().parent.parent / "results")
    print(json.dumps({k: res[k] for k in ("overall", "cross_season")}, indent=2))
    for k, v in res["intervals"]["tire"].items():
        print(f"tire {k:32s} {v['value']:7.3f}  [{v['lo']:.3f}, {v['hi']:.3f}]")
    for k, v in res["intervals"]["pit"].items():
        print(f"pit  {k:32s} {v['value']:7.3f}  [{v['lo']:.3f}, {v['hi']:.3f}]")


if __name__ == "__main__":
    main()
