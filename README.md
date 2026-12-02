# FRIES: Forecast Reliability Intelligence & Evaluation System

Weather forecasts rarely say how far they can be trusted. FRIES predicts how likely a forecast is to be a **bust**
(a large temperature or rainfall error) and shows it as a **confidence %** for every city and every day, from
**Day 0 (today) to Day +10**.

## How it works

- **Label:** an hour is a bust when its temperature or rainfall error is above the 90th-percentile error for its lead
  day, measured against ERA5 observations.
- **Features:** 18 inputs: the forecast itself, 24 h tendencies, anomalies against each city's climate, and each
  city's past forecast error.
- **Model:** a stacking ensemble (random forest + gradient boosting + logistic regression), checked with time-ordered
  cross-validation, learning curves and validation curves.
- **Daily confidence** = 100 minus the average predicted bust probability over the 24 hours of that day.
- **Dashboard:** clickable city map, ranked table, per-city timeline, risk factors for each day and a model
  diagnostics tab. It shows an archived run or a **live** forecast from [Open-Meteo](https://open-meteo.com).

## Quick start

```bash
pip install -r requirements.txt

python download_dataset.py     # 1. download the data
python train.py                # 2. train, evaluate, save the model, reports and curves
streamlit run app.py           # 3. open the dashboard (run from this folder)
```

## Data

No data is shipped with this repository. `download_dataset.py` fetches 730 daily forecast runs (264 hourly steps
each, the newest issued three days ago) and the matching ERA5 observations, and writes two files to `data/raw/`:

| File | Columns |
|---|---|
| `forecasts_raw.csv` | city, latitude, longitude, run_time, forecast_valid_time, lead_hours, temperature_2m, relative_humidity_2m, precipitation, wind_speed_10m, cloud_cover, pressure_msl |
| `reference_weather_raw.csv` | city, time, temperature_2m, precipitation |

The download takes about an hour. Stop it at any time and continue with `python download_dataset.py --resume`.
Other options: `--days`, `--start`, `--end`, `--overwrite`. Cities, map positions and dates are read from the files;
nothing is hard-coded.

**Horizon:** Day +10 needs runs of 264 hourly steps (lead hours 0 to 263), which the downloader provides. With 240 h
runs the model only learns Day 0 to +9: `train.py` prints a warning and the live view marks Day +10 as extrapolated.

## Outputs

| Path | Written by | Content |
|---|---|---|
| `models/bust_model.joblib` | `train.py` | trained model and reference statistics |
| `data/processed/latest_run.csv` | `train.py` | newest archived run, used by the dashboard |
| `reports/test_metrics.json` | `train.py` | held-out test metrics |
| `reports/ensemble_comparison.csv` | `train.py` | candidate model comparison |
| `reports/reliability.csv` | `train.py` | predicted vs observed bust rate by decile |
| `reports/curves.json` | `curves.py` | learning and validation curves |

`train.py` saves the model first and then runs `curves.py`, which takes the longest. If `curves.py` fails, the model
and dashboard still work: fix the error and run `python curves.py` on its own.

## Project layout

| File | Purpose |
|---|---|
| `download_dataset.py` | Downloads the raw forecast and observation data |
| `core.py` | Features, bust labels, scoring, risk factors, live Open-Meteo fetch |
| `models.py` | Model definitions |
| `train.py` | Compares models, fits and evaluates the final one, writes `models/` and `reports/` |
| `curves.py` | Learning and validation curves (run by `train.py`, or alone) |
| `app.py` | Streamlit dashboard |
| `map_component/` | Local component for the clickable map |

## Notes

- The archived view uses the newest run with every hour kept, including hours without an observation yet, so it
  always spans Day 0 to Day +10.
- For large datasets the final model is fitted on at most `MAX_FIT_ROWS` training rows (set in `train.py`).
