# F1 Strategy Analyzer

Race-strategy modeling on real Formula 1 timing data ([FastF1](https://docs.fastf1.dev/), 2023 season):
a fuel-corrected **tire-degradation model**, a **pit-window optimizer**, **Monte-Carlo** robustness analysis
(uncertain wear, safety cars), an **undercut/overcut calculator**, and a **leave-one-race-out backtest**,
served in a Streamlit app.

The point of the project is less the app than the evaluation: every claim below is measured on a race the
model never saw during fitting, and the limits are stated next to the results.

## What it does

| Component | What it answers | Code |
|---|---|---|
| Tire model | How much slower does each compound get per lap of age, after removing fuel burn and driver/car pace? | [`tire_model.py`](f1strategy/tire_model.py) |
| In-race calibration | Wear differs a lot by circuit. Rescale the model from the laps already run, as a pit wall would. | `DegradationModel.calibrate` |
| Pit optimizer | For every possible pit lap, total remaining time with a stop (pit loss + old-tire stint + fresh-tire stint). Enforces the two-compound rule. | [`optimizer.py`](f1strategy/optimizer.py) |
| Monte-Carlo | How good is each pit lap when wear is uncertain and a safety car may cut the pit loss? | [`montecarlo.py`](f1strategy/montecarlo.py) |
| Undercut / overcut | Seconds gained by pitting `k` laps before a rival | [`undercut.py`](f1strategy/undercut.py) |
| Backtest | How wrong is all of the above on held-out races? | [`backtest.py`](f1strategy/backtest.py) |

## Method

**Data.** Lap tables from FastF1 for six 2023 dry races (Bahrain, Australia, Monaco, Silverstone, Monza,
Abu Dhabi). A lap is used for modeling only if it is a representative green-flag racing lap: accurate per FastF1,
track status green, not lap 1, not a pit in/out lap, dry compound, and within 104% of the driver's median clean lap
(this removes safety-car restarts and incidents that are still flagged green). About 5,300 clean laps remain.

**Tire model.** Lap time is

```
lap_time = base[race, driver] + fuel * lap_number + offset[compound] + a[compound] * age + b[compound] * age^2
```

fit jointly with bounded least squares (`scipy.optimize.lsq_linear`). The per-driver, per-race baseline absorbs
car, driver and track differences; bounds encode physics (fuel burn makes the car faster, tires never get faster
with age, SOFT is faster than MEDIUM is faster than HARD when new). The fit gives a fuel effect of about
-0.057 s/lap.

**Optimizer.** Fuel and base pace are identical across candidate strategies over the same laps, so they cancel.
The optimizer minimizes tire pace + wear + pit loss, where pit loss is **estimated from the data** per race
(median of in-lap + out-lap minus two local clean laps, over green-flag stops: 20-25 s in the six races).

**Monte-Carlo.** 5,000 simulated races per window: log-normal wear multiplier and a safety car with probability 0.45
that makes stops in its window cost 45% of normal. Returns mean, P10-P90 and how often each pit lap is the best.

## Results (leave-one-race-out, 2023)

Each race is held out in turn; the model is fit on the other five.

**Tire model: predicting the rest of a stint.** Given the first 3 clean laps of a stint, predict the remaining laps
(only laps after lap 20 are scored; 3,083 laps). `calibrated` rescales fuel and wear using only laps 1-20 of the
held-out race.

| Predictor | RMSE (s) | MAE (s) |
|---|---|---|
| Flat (lap times stay at anchor level) | 1.260 | 0.930 |
| Fuel trend only | 1.206 | 0.876 |
| Pooled model (fit on other 5 races) | 1.244 | 0.950 |
| **Calibrated model** | **0.918** | **0.636** |

Calibration cuts error by about 27% against the flat baseline. Per race (RMSE, calibrated vs flat): Bahrain 0.56 vs 0.78,
Australia 0.75 vs 1.84, Monaco 1.68 vs 1.97, Silverstone 0.63 vs 0.82, Monza 0.62 vs 0.61, Abu Dhabi 0.60 vs 0.56. It
wins clearly at four circuits and ties or slightly loses at the two where tires barely wear.

The **pooled** model alone does *not* beat the flat baseline. Wear varies too much between circuits for one set
of parameters to transfer, which is why in-race calibration matters. A model fit on the same race (an upper bound,
not a fair test) matches or beats flat everywhere, so the model form is fine and the circuit-to-circuit variation is what a
pooled fit can't capture.

**Pit call: one-stop drivers, green-flag stop.** 28 driver-races. Given only the start tire and race length:

| Predictor | Mean abs. error vs the lap actually pitted |
|---|---|
| Pit at the average fraction of race distance | 10.1 laps |
| Optimizer | 7.3 laps |
| Pit at mid-race | 7.2 laps |

The optimizer is **not** meaningfully better than "pit at mid-race" on this sample. The reason is visible in the
model: the median time-loss curve is flat, with a 7-lap window of pit laps within 0.5 s of the optimum, so the exact argmin is
not well determined by tire wear alone. Real stops are also decided by traffic, track position and safety cars, which
this model does not see. The Monte-Carlo module exists to make that flatness visible rather than hide it behind a single lap.

## Limitations

- Six races, one season. Parameters are not claimed to generalize to other regulations or tire compounds.
- One-stop optimizer only. The optimizer does not model traffic, DRS trains, fuel-saving or rival reactions.
- The undercut calculator uses the pace difference only, with equal pit loss for both cars; it ignores out-lap traffic.
- Monte-Carlo safety-car and wear-uncertainty parameters are assumptions, not fitted.
- Dry compounds only (wet and intermediate laps are excluded).
- The pit-loss estimate has about 1 s of method error (the car changes tire at the stop).

## Run it

```bash
pip install -r requirements.txt
streamlit run app.py              # interactive app
python -m f1strategy.fit          # refit the model -> model/degradation_2023.json
python -m f1strategy.backtest     # reproduce the results above -> results/
pytest                            # 31 tests, no network needed
```

FastF1 downloads data on first use and caches it in `cache/` (git-ignored, ~800 MB for six races).

## Layout

```
f1strategy/
  data.py         FastF1 -> tidy lap table, clean-lap rules, pit-loss estimate
  tire_model.py   fuel-corrected degradation model, fit + calibrate + JSON I/O
  optimizer.py    one-stop pit-window optimizer
  montecarlo.py   robustness under uncertain wear and safety cars
  undercut.py     undercut / overcut gain
  backtest.py     leave-one-race-out evaluation
  plots.py        figures for the app
app.py            Streamlit app
model/            fitted parameters (JSON)
results/          backtest output (JSON, CSV)
tests/            pytest, synthetic data with known ground truth
```

## Tests

The tests generate synthetic races from known parameters and check that the fit recovers them, that the optimizer
respects the rules of racing (two compounds, minimum stint length) and basic monotonicity (more wear pulls the stop
earlier), that the Monte-Carlo is reproducible and reduces to the deterministic optimizer when noise is removed, and
that the pit-loss estimator recovers a known value.
