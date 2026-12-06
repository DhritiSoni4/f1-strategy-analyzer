"""Regenerate the README images in docs/img/ from the bundled data (needs `pip install kaleido`).

Run:  python -m scripts.export_figures
"""

import json
from pathlib import Path

from f1strategy import charts
from f1strategy.data import estimate_pit_loss, first_stops, load_laps
from f1strategy.fit import MODEL_PATH
from f1strategy.montecarlo import MCConfig, robust_pit_lap, simulate_pit_window
from f1strategy.optimizer import Situation, best_one_stop, evaluate_one_stop
from f1strategy.tire_model import DegradationModel

OUT = Path(__file__).resolve().parent.parent / "docs" / "img"
BG = "#0e0e12"


def save(fig, name, width=1200, height=None):
    fig.update_layout(paper_bgcolor=BG, plot_bgcolor=BG, margin=dict(l=30, r=30, t=60, b=30))
    fig.write_image(OUT / name, width=width, height=height or fig.layout.height, scale=2)
    print("wrote", name)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    laps_all = load_laps()
    model = DegradationModel.from_json(MODEL_PATH)

    race, driver = "2023 Bahrain", "VER"
    laps = laps_all[laps_all["Race"] == race]
    pit_loss = estimate_pit_loss(laps)
    d = laps[laps["Driver"] == driver].sort_values("LapNumber")
    sit = Situation(compound=d.iloc[0]["Compound"], tire_age=0, current_lap=0, total_laps=int(laps["LapNumber"].max()), pit_loss=pit_loss)
    best = best_one_stop(model, sit)
    det = evaluate_one_stop(model, sit, best["compound"])
    mc = simulate_pit_window(model, sit, best["compound"], MCConfig(n_sims=4000))
    actual = int(first_stops(laps).set_index("Driver").loc[driver, "FirstPitLap"])

    fig = charts.pit_window_figure(det, mc, best["pit_lap"], robust_pit_lap(mc), actual)
    fig.update_layout(title=dict(text=f"Pit window: {driver}, {race} (start on {sit.compound}, stop for {best['compound']})", x=0, font=dict(size=18)))
    save(fig, "pit_window.png")

    fig = charts.tyre_strategy_figure(laps, sorted(laps["Driver"].unique())[:12])
    fig.update_layout(title=dict(text=f"Tire strategies, {race}", x=0, font=dict(size=18)))
    save(fig, "tire_strategies.png")

    cal = model.calibrate(laps, max_lap=20)
    fig = charts.stint_pace_figure(cal, laps[laps["Driver"] == "VER"].sort_values("LapNumber"))
    fig.update_layout(title=dict(text=f"Model vs reality: VER, {race} (calibrated on laps 1-20 of this race)", x=0, font=dict(size=18)))
    save(fig, "model_vs_reality.png")

    bt = json.loads((OUT.parent.parent / "results" / "backtest.json").read_text())
    fig = charts.backtest_figure(bt["overall"], bt["races"])
    fig.update_layout(title=dict(text="Leave-one-race-out backtest: lap-time prediction error (lower is better)", x=0, font=dict(size=18)))
    save(fig, "backtest.png")
    fig = charts.interval_figure(bt["intervals"]["tire"], bt["intervals"]["pit"])
    fig.update_layout(title=dict(text="What the backtest supports: effect sizes with 95% intervals (resampling whole races)", x=0, font=dict(size=18)))
    save(fig, "intervals.png")


if __name__ == "__main__":
    main()
