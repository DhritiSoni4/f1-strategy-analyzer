# F1 Strategy Analyzer

[![CI](https://github.com/DhritiSoni4/f1-strategy-analyzer/actions/workflows/ci.yml/badge.svg)](https://github.com/DhritiSoni4/f1-strategy-analyzer/actions/workflows/ci.yml)
**[Live demo](https://f1-strategy-analyzer-hhtndavspvpsiub8vbakh6.streamlit.app)** · [Code](https://github.com/DhritiSoni4/f1-strategy-analyzer)

Race-strategy modeling on real Formula 1 timing data ([FastF1](https://docs.fastf1.dev/), 2022-2023 seasons):
a fuel-corrected **tire-degradation model**, a **pit-window optimizer**, **Monte-Carlo** robustness analysis
(uncertain wear, safety cars), an **undercut/overcut calculator**, and a **leave-one-race-out backtest**,
served in a Streamlit app.

The point of the project is less the app than the evaluation: every claim below is measured on a race the
model never saw during fitting, and the limits are stated next to the results.

## Demo

```bash
pip install -r requirements.txt
streamlit run app.py
```

The hosted version above runs this same app. The lap data is bundled (`data/laps.csv.gz`, under 100 KB), so the app runs offline with no FastF1 download.
To host it for free, push the repo and create an app on [Streamlit Community Cloud](https://share.streamlit.io) with
`app.py` as the entry point.

**Try this (about 2 minutes):**
1. **Strategy Lab**, Bahrain, VER, lap 0: the optimizer recommends lap 18, the team pitted on lap 14. The chart shows why that
   is not a big loss: the pit window is flat, with an expected regret of only a few seconds across laps ~17-27.
2. Pick a **Tire model**: before the race the app uses a *circuit prior* (what this track did to tires in other races). Drag the lap slider past 15 and the *blend* adds what the first laps of this race show.
3. **Race overview**: every driver's tire strategy and clean lap times.
4. **Undercut / overcut**: how much an early stop gains as the rival's tires age.
5. **Model & backtest**: fitted curves, the leave-one-race-out results with 95% intervals, and where the model does not beat the baselines.

![Pit window](docs/img/pit_window.png)
![Model vs reality](docs/img/model_vs_reality.png)
![Backtest intervals](docs/img/intervals.png)
![Backtest per race](docs/img/backtest.png)

## What it does

| Component | What it answers | Code |
|---|---|---|
| Tire model | How much slower does each compound get per lap of age, after removing fuel burn and driver/car pace? | [`tire_model.py`](f1strategy/tire_model.py) |
| In-race calibration | Wear differs a lot by circuit. Rescale the model from the laps already run, as a pit wall would. | `DegradationModel.scales` |
| Circuit prior | Wear is a property of the track, so use what the same circuit did to tires in *other* races, shrunk toward the pooled model, before any lap is run. Blend it with the in-race estimate. | [`circuit.py`](f1strategy/circuit.py) |
| Pit optimizer | For every possible pit lap, total remaining time with a stop (pit loss + old-tire stint + fresh-tire stint). Enforces the two-compound rule. | [`optimizer.py`](f1strategy/optimizer.py) |
| Monte-Carlo | How good is each pit lap when wear is uncertain and a safety car may cut the pit loss? | [`montecarlo.py`](f1strategy/montecarlo.py) |
| Undercut / overcut | Seconds gained by pitting `k` laps before a rival | [`undercut.py`](f1strategy/undercut.py) |
| Backtest | How wrong is all of the above on held-out races? | [`backtest.py`](f1strategy/backtest.py) |

## Method

**Data.** Lap tables from FastF1 for **23 dry races**: 18 from 2022 and 5 from 2023 (Bahrain, Australia, Silverstone, Monza, Abu Dhabi). `python -m f1strategy.data` walks every race of the seasons it is given, drops wet ones (more than 5% of laps on intermediates or wets: 2022 Imola, Monaco, Singapore, Japan and 2023 Monaco) and records what it kept, dropped and could not fetch in [`data/manifest.json`](data/manifest.json). FastF1 now requires a Formula 1 account for races that are not already cached, which is why 2023 has 5 races instead of ~20 and 2024 has none; see "Adding more races" below. A lap is used for modeling only if it is a representative green-flag racing lap: accurate per FastF1,
track status green, not lap 1, not a pit in/out lap, dry compound, and within 104% of the driver's median clean lap
(this removes safety-car restarts and incidents that are still flagged green). About 20,000 clean laps remain.

**Tire model.** Lap time is

```
lap_time = base[race, driver] + fuel * lap_number + offset[compound] + a[compound] * age + b[compound] * age^2
```

fit jointly with bounded least squares (`scipy.optimize.lsq_linear`). The per-driver, per-race baseline absorbs
car, driver and track differences; bounds encode physics (fuel burn makes the car faster, tires never get faster
with age, SOFT is faster than MEDIUM is faster than HARD when new). The fit gives a fuel effect of about
-0.049 s/lap.

**Optimizer.** Fuel and base pace are identical across candidate strategies over the same laps, so they cancel.
The optimizer minimizes tire pace + wear + pit loss, where pit loss is **estimated from the data** per race
(median of in-lap + out-lap minus two local clean laps, over green-flag stops: about 20-25 s across the 23 races).

**Monte-Carlo.** 4,000 simulated races per window: log-normal wear multiplier and a safety car with probability 0.45
that makes stops in its window cost 45% of normal. The headline output is *regret*: seconds lost versus the best pit lap
of the same simulated race (mean and P10-P90), plus how often each pit lap is the best. A wear multiplier shifts every
lap equally, so it cancels out of regret, which is why regret, not total time, is what's plotted.

The sliders change the *decision*, not just the spread, through two effects. A mean-one multiplier on a linear wear
curve cancels out of expected time, so wear uncertainty alone could never move the answer; the simulation therefore adds a
**tire cliff** beyond each compound's learned usable life (a wear multiplier m reaches the limit at life/m laps, and each
lap past it costs 0.15 s more than the one before; the shape is an assumption, not a fit), which pulls long stints
earlier in bad-wear draws. And if a **safety car** appears before the planned stop, the team pits under it when that is
cheaper than the plan, so a later planned stop carries insurance and a higher safety-car chance moves the robust lap.
Across the first eight races in the data, moving wear uncertainty to 0.6 or the safety-car chance to 1.0 shifts the
robust lap by 1 to 7 laps; with no tire-life limits and no cliff the simulation reduces to the deterministic optimizer.

## Results (leave-one-race-out, 23 dry races)

Each race is held out in turn; every model is fit only on the other 22. Intervals are 95% **cluster-bootstrap**
intervals that resample whole *races* (2,000 resamples), because a new race, not a new lap, is what the model has to
generalise to. Laps within a race are strongly correlated, so a lap-level interval would be far too narrow.

**Tire model: predicting the rest of a stint.** Given the first 3 clean laps of a stint, predict the remaining laps
(only laps after lap 20 are scored; 11,362 laps). `circuit prior` uses no laps of the held-out race; `calibrated` uses
laps 1-20; `blend` averages the two with fixed weight 0.5.

| Predictor | RMSE (s) | MAE (s) | Error reduction vs flat (95% interval) |
|---|---|---|---|
| Flat (lap times stay at anchor level) | 1.116 | 0.814 | - |
| Fuel trend only | 1.190 | 0.911 | worse than flat |
| Pooled model (one set of wear parameters) | 1.066 | 0.796 | 4.5% (-2.9% to 10.1%) |
| Circuit prior (this circuit in other races) | 1.005 | 0.745 | 9.9% (-0.8% to 19.5%) |
| Calibrated (first 20 laps of this race) | 0.995 | 0.732 | 10.8% (-8.0% to 26.9%) |
| **Blend (prior + in-race)** | **0.934** | **0.685** | **16.3% (2.9% to 28.0%)** |

Read this carefully. **Only the blend's interval stays above zero.** The pooled model is statistically
indistinguishable from the flat baseline, which is the headline finding: one set of wear parameters does not transfer
between circuits. Each of the two ways of fixing that (history of the circuit, or the first laps of the race) helps on
average but is noisy on its own; they fail on different races, so averaging them is more reliable than either.

*A correction to an earlier version of this README:* on the first 10 races, calibration alone looked like a 23%
improvement. On 23 races it is 11% with an interval that includes zero. The earlier figure was a small-sample estimate.

**Is the blend weight a lucky choice?** The weight (0.5) and the prior strength (1.0) were fixed before looking at
results. [`results/blend_sweep.json`](results/blend_sweep.json) sweeps them: RMSE is 0.93-0.97 s for weights 0.25-0.75
and any strength tried, 1.005 for prior only and 0.995 for calibration only. The optimum is broad, so the result does
not hinge on the choice.

**Does it transfer across seasons?** Train on one season, test on the other:

| Train -> test | Races tested | Flat | Pooled | Circuit prior | Calibrated | Blend |
|---|---|---|---|---|---|---|
| 2022 -> 2023 | 5 | 1.039 | 0.913 | 0.776 | 0.780 | **0.684** |
| 2023 -> 2022 | 18 | 1.137 | 1.085 | 1.055 | 1.031 | **0.980** |

The blend is best both ways. The 2023 side has only 5 training races, so the prior there is thin; treat the first row
as the stronger test (18 training races, 5 test circuits that all appear in the training season).

**Pit call: one-stop drivers, green-flag stop.** 93 driver-races. Given only the start tire and race length:

| Predictor | Mean abs. error vs the lap actually pitted (95% interval) |
|---|---|
| Pit at mid-race | 7.3 laps (6.0 to 8.7) |
| Optimizer, circuit-aware (prior wear + circuit pit loss + tire-life limits) | 7.2 laps (5.2 to 8.8) |
| Pit at the average fraction of race distance | 6.6 laps (5.5 to 7.9) |
| Optimizer (pooled model) | 6.2 laps (4.4 to 8.1) |

The pooled optimizer is about 1 lap closer than mid-race, but the interval on the difference is -3.1 to +1.1 laps, which
includes zero, and the circuit-aware version is no closer (-0.03 laps, interval -1.8 to +1.2). I expected the extra
circuit information to help here and it did not. **This does not show the optimizer beats a simple rule.** The reason is visible in the model: the
median time-loss curve is flat, with a 7-lap window of pit laps within 0.5 s of the optimum, so the exact argmin is
not well determined by tire wear alone. Real stops are also decided by traffic, track position and safety cars, which
this model does not see. The Monte-Carlo module exists to make that flatness visible rather than hide it behind a
single lap.

**How many stops? (23 races.)** The wear model is smooth and linear, so a fresh tire never beats a 22 s stop and the
optimizer plans a one-stop in **every** race. Teams actually stopped twice or more in 70% of them (counting
safety-car stops). The fix is a tire-life limit learned from how long teams ran each compound at *other* races (90th
percentile of green-flag stint lengths: SOFT 24, MEDIUM 29, HARD 31 laps), divided by the circuit's wear scale. With
those limits a long race can no longer be one-stopped, and the optimizer also searches two-stop plans
(`best_two_stop`, exhaustive over both pit laps and tires, tested against brute force).

| Predictor of "one stop vs two or more" | Races called correctly (95% interval) |
|---|---|
| Always one stop (what the unconstrained optimizer does) | 30% (13% to 48%) |
| Majority class of the training races ("always two or more") | 70% (52% to 87%) |
| **Optimizer with tire-life limits** | **74% (57% to 91%)** |

The limits fix an obviously wrong behaviour (30% to 74%), but **they do not beat guessing the majority class**
(74% vs 70% on 23 races is one race). Use the panel in the app as a sanity check on a plan, not as a forecast.
Six races are called wrongly; they are listed per race in `results/backtest.json`.

**Pit loss by circuit.** Pit loss ranges from 18 to 29 s across circuits. Predicting a race's pit loss from the same
circuit in another season (shrunk toward the median) has a mean error of 1.66 s vs 1.88 s for one global median
(intervals overlap; on the 10 races that have a same-circuit history it is 1.2 s vs 1.8 s). The estimate itself carries
about 1 s of method error, so this is close to the noise floor.

## Limitations

- 23 races, 18 of them from 2022, and only 5 circuits appear in both seasons. Parameters are not claimed to generalize to other regulations or tire compounds.
- Plans cover one and two stops only (a third stop is reported as "three or more"). Nothing models traffic, DRS trains, fuel-saving or rival reactions.
- The wear curve has no cliff (the fit puts the quadratic term at zero), partly because old tires in the data are survivors: teams stop before the worst wear. That is why the tire-life limit is needed, and why the optimizer's exact pit lap is not trustworthy beyond a window of several laps.
- The undercut calculator uses the pace difference only, with equal pit loss for both cars; it ignores out-lap traffic.
- Monte-Carlo safety-car, wear-uncertainty and tire-cliff parameters are assumptions, not fitted.
- Dry compounds only (wet and intermediate laps are excluded).
- The pit-loss estimate has about 1 s of method error (the car changes tire at the stop).

## Run it

```bash
pip install -r requirements-dev.txt
streamlit run app.py                    # interactive app (uses bundled data)
python -m f1strategy.data               # rebuild data/laps.csv.gz from FastF1
python -m f1strategy.fit                # refit the model -> model/degradation.json
python -m f1strategy.backtest           # reproduce the results above -> results/
python -m scripts.export_figures        # regenerate docs/img/*.png
pytest                                  # 49 tests, no network needed
```

FastF1 downloads race data on first use and caches it in `cache/` (git-ignored, ~1 GB for ten races).
The app and tests do not need it.

## Layout

```
f1strategy/
  data.py         FastF1 -> tidy lap table, clean-lap rules, pit-loss estimate
  tire_model.py   fuel-corrected degradation model, fit + calibrate + JSON I/O
  circuit.py      circuit prior (shrunk wear scales), prior/in-race blend, tire life, pit-loss prior
  optimizer.py    one- and two-stop pit optimizer with tire-life limits
  montecarlo.py   robustness under uncertain wear and safety cars
  undercut.py     undercut / overcut gain
  backtest.py     leave-one-race-out evaluation, cluster bootstrap, cross-season test
  charts.py       interactive Plotly figures
app.py            Streamlit app
data/             bundled lap table (CSV.gz) and manifest.json (kept / wet / failed races)
model/            fitted parameters (JSON)
results/          backtest.json, pit_calls.csv, blend_sweep.json
docs/img/         README images (scripts/export_figures.py)
tests/            pytest, synthetic data with known ground truth
```

## Tests

The tests generate synthetic races from known parameters and check that the fit recovers them, that the optimizer
respects the rules of racing (two compounds, minimum stint length) and basic monotonicity (more wear pulls the stop
earlier), that the Monte-Carlo is reproducible and reduces to the deterministic optimizer when noise is removed, and
that the pit-loss estimator recovers a known value.

### Adding more races (2023 and 2024)

FastF1 3.10 needs a Formula 1 account for any race that is not already cached. With your own login (never commit it):

```bash
export F1_USERNAME=you@example.com F1_PASSWORD=...
python -m f1strategy.data      # resumable: keeps the 23 races, fetches the 16 missing 2023 races
python -m f1strategy.fit && python -m f1strategy.backtest && python -m scripts.blend_sweep
```

Add 2024 by setting `SEASONS = (2022, 2023, 2024)` in `f1strategy/data.py`. Races that cannot be fetched are recorded in
`data/manifest.json`, never dropped silently, and every number in this README regenerates from `results/`.
