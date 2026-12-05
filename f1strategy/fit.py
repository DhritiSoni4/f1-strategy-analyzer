"""Fit the degradation model on all bundled races and save it.

Run:  python -m f1strategy.fit
"""

from __future__ import annotations

from pathlib import Path

from f1strategy.data import RACES, estimate_pit_loss, load_races
from f1strategy.tire_model import DegradationModel

MODEL_PATH = Path(__file__).resolve().parent.parent / "model" / "degradation_2023.json"


def main() -> None:
    laps = load_races(RACES)
    model = DegradationModel.fit(laps)
    MODEL_PATH.parent.mkdir(exist_ok=True)
    model.to_json(MODEL_PATH)
    print(f"fit on {model.n_laps} clean laps from {len(model.trained_on)} races -> {MODEL_PATH}")
    print(f"fuel effect: {model.fuel_per_lap:+.3f} s/lap")
    for c, p in model.compounds.items():
        print(f"  {c:<6} offset {p['offset']:+.2f} s  wear {p['a']:.3f}*age + {p['b']:.5f}*age^2")
    for race, g in laps.groupby("Race"):
        print(f"  pit loss {race}: {estimate_pit_loss(g):.1f} s")


if __name__ == "__main__":
    main()
