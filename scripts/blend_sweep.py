"""How sensitive is the blend to its two knobs? Leave-one-race-out RMSE as the in-race weight and the prior
strength vary. The backtest fixes weight=0.5, strength=1 *before* looking at results; this shows it is not a
lucky pick. Writes results/blend_sweep.json.

Run:  python -m scripts.blend_sweep
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from f1strategy.backtest import CALIBRATION_LAPS, tire_model_errors
from f1strategy.circuit import CircuitPrior
from f1strategy.data import load_laps
from f1strategy.tire_model import DegradationModel

WEIGHTS = (0.0, 0.25, 0.5, 0.75, 1.0)
STRENGTHS = (0.25, 1.0, 4.0)


def main() -> None:
    laps = load_laps()
    errors: dict[tuple[float, float], list[pd.DataFrame]] = {(w, k): [] for w in WEIGHTS for k in STRENGTHS}
    for race in sorted(laps["Race"].unique()):
        test, train = laps[laps["Race"] == race], laps[laps["Race"] != race]
        pooled = DegradationModel.fit(train)
        observed = pooled.scales(test, max_lap=CALIBRATION_LAPS)
        for k in STRENGTHS:
            prior = CircuitPrior.fit(pooled, train, k)
            for w in WEIGHTS:
                models = {"pooled": pooled, "blend": prior.blend(pooled, race, observed, w)}
                errors[(w, k)].append(tire_model_errors(models, test)[["blend", "flat"]])
    out = {}
    for (w, k), frames in errors.items():
        df = pd.concat(frames)
        out[f"weight={w},strength={k}"] = round(float(np.sqrt((df["blend"] ** 2).mean())), 3)
    flat = round(float(np.sqrt((pd.concat(errors[(0.5, 1.0)])["flat"] ** 2).mean())), 3)
    res = {"rmse_s": out, "flat_rmse_s": flat, "note": "weight is on the in-race estimate; 0 = prior only, 1 = calibration only"}
    path = Path(__file__).resolve().parent.parent / "results" / "blend_sweep.json"
    path.write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
