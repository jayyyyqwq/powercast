# PowerCast

A day-ahead electricity price backtester with ablations and forecast comparison.

In the synthetic 168-day evaluation, the random forest achieved MAE 3.52 versus 13.00 for 24-hour persistence. Removing load and wind features raised forest MAE to 12.14. The generator explicitly uses those variables to form prices.

## UK day-ahead prices

Ridge regression beat the same-hour-last-week baseline in two held-out winter weeks. Removing both load and wind forecasts increased mean absolute error in each week. Values are GBP/MWh.

| Delivery dates | Same hour last week | Ridge | Ridge without load and wind |
| --- | ---: | ---: | ---: |
| 29 Jan to 4 Feb 2024 | 14.76 | 9.71 | 12.94 |
| 27 Jan to 2 Feb 2025 | 55.04 | 21.60 | 36.72 |

Each window starts on a Monday and contains 21 days before scoring. Seven days initialize the weekly lag, leaving 14 days for fitting. The ridge model fits once per window. Each daily forecast uses the previous auction prices and the latest Elexon load and wind forecasts published by 09:45 UTC the day before delivery. Load is the mean of two half-hour forecasts. Wind uses the hourly forecast. The inputs cover winter GMT dates. Fourteen scored days are too few for the project's significance test.

Run from the repository root with internet access. The script caches each completed day under `out/uk-winter/`. The upstream price archive rolls forward over five years. [Benchmark code](benchmarks/uk_winter.py) · [Paired daily errors](docs/uk-winter-errors.csv)

```sh
uv run --locked python benchmarks/uk_winter.py
```

Supported by National Energy SO Open Data. Auction prices are supplied by Nord Pool. Contains BMRS data © Elexon Limited copyright and database right 2026. [NESO price data and licence](https://www.neso.energy/data-portal/day-ahead-power-exchange-prices-nordpool) · [Elexon Insights API](https://bmrs.elexon.co.uk/api-documentation/endpoint)

## Quickstart

Run rolling forecasts on a synthetic market and compare baselines, features, and forecast errors.

```sh
uv sync --locked
uv run --locked powercast demo
```

Run `bash run.sh` for checks followed by the demo.

[Chronological refits and forecasts](src/powercast/walkforward.py) · [Backtesting and statistical checks](tests/test_powercast.py)

## Demo output

![Walk-forward forecast rankings and feature ablation on synthetic prices](docs/images/demo.png)

## Why the method matters more than the model

Price forecasting papers love a leaderboard. A leaderboard answers "who has the
lowest error", not "can I trust that gap". Three habits fix most of it, and
`powercast` bakes all three in:

1. **Walk-forward backtesting.** Refit on the past, forecast the next day, move
   on. Never score a model on data that is older than its training set.
2. **Ablation.** Remove one feature group at a time and measure the damage, so
   you know *what* the model is leaning on.
3. **A significance test.** The Diebold-Mariano test says whether two
   forecasts' errors differ by more than chance, accounting for correlated
   errors between neighbouring days.

```mermaid
flowchart TD
    A[Hourly prices +<br/>day-ahead load and wind forecasts] --> B[Features]
    B --> B1[price lags 24h, 48h, 168h]
    B --> B2[exogenous: load, wind, residual load]
    B --> B3[calendar: hour, weekday]
    B1 --> C[Walk-forward]
    B2 --> C
    B3 --> C
    C --> D[Refit every 14 days on<br/>everything before the block]
    D --> E[Forecast each day of the block]
    E --> F[5 models: 2 persistence,<br/>ridge, random forest, boosting]
    F --> G[MAE and RMSE leaderboard]
    F --> H[Diebold-Mariano: best vs each other,<br/>on daily losses, HAC variance]
    F --> I[Ablation: drop each feature<br/>group, refit, compare]
```

## Run it

On the built-in synthetic market (420 days, last 168 days forecast):

```
rank  model                  MAE    RMSE   vs random-forest (Diebold-Mariano)
   1  random-forest         3.52    4.93   -
   2  gradient-boosting     3.56    4.94   p = 0.074  (not distinguishable)
   3  ridge                 4.89    6.60   p < 0.001  (best is better)
   4  persistence-24       13.00   17.19   p < 0.001  (best is better)
   5  persistence-168      17.27   21.93   p < 0.001  (best is better)

ablation for random-forest (MAE 3.52 with every feature group):
  without exogenous   MAE  12.14   +8.62
  without calendar    MAE   3.55   +0.03
  without price_lags  MAE   3.52   -0.01
```

The line to look at is gradient boosting at p = 0.074. It ranks second, but
the data cannot tell it apart from the winner. A bare leaderboard would have
presented that as a loss.

## Read the ablation honestly

The synthetic prices are *built* from load and wind, so removing them is
catastrophic and removing the price lags changes nothing. That is the
generator talking, not a finding about electricity markets. On real data the
same table can say something real, which is the point of having it.

## Your own market

```bash
uv run powercast run market.csv --refit-every 14
```

CSV with columns `price,load_forecast,wind_forecast`, one row per hour,
starting on a Monday at midnight, whole days only. The forecasts must be the values that
were available the day before, not the realised load and wind, or the test
leaks.

## How leakage is prevented

- Every price feature is at least 24 hours old.
- Models are trained only on rows strictly before the first hour of the block
  they forecast.
- A test rewrites everything after a chosen day and checks that no forecast for
  earlier days changes.

## Limits

- The real-data check covers two UK winter weeks. Other seasons and markets may rank models differently.
- Five model families, not eight, and no deep or probabilistic models.
- Point forecasts. No prediction intervals or pinball loss.
- The Diebold-Mariano test refuses fewer than 30 forecast days, because its
  normal approximation overstates significance on small samples. It also makes
  no adjustment for comparing the best model against several others.
- The default demo uses one synthetic test period. The UK benchmark scores two disjoint periods.

## Layout

```
src/powercast/data.py         synthetic market, CSV reader
src/powercast/features.py     lag, exogenous and calendar features
src/powercast/models.py       the five forecasters
src/powercast/walkforward.py  refit-and-forecast loop
src/powercast/stats.py        Diebold-Mariano test
src/powercast/ablation.py     leave-one-group-out
src/powercast/cli.py          demo and run
tests/                        tests including a no-future-peeking check
```

## Credit

The evaluation recipe (walk-forward backtests, feature ablation and
Diebold-Mariano tests across model families) follows a published open study of
Norwegian day-ahead prices. `powercast` is an independent implementation
written from that description, with its own data generator and code.

[MIT licence](LICENSE)
