from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

BASE = Path(__file__).resolve().parent
RAW, PROC = BASE / "data" / "raw", BASE / "data" / "processed"
PROC.mkdir(parents=True, exist_ok=True)   # created at import
MODEL = BASE / "models" / "bust_model.joblib"

CITIES = {
    "Delhi": (28.61, 77.21), "Mumbai": (19.08, 72.88), "Kolkata": (22.57, 88.36),
    "Chennai": (13.08, 80.27), "Bengaluru": (12.97, 77.59), "Hyderabad": (17.39, 78.49),
    "Jaipur": (26.91, 75.79), "Lucknow": (26.85, 80.95), "Guwahati": (26.14, 91.74),
    "Srinagar": (34.08, 74.80), "Phagwara": (31.22, 75.77),
}   # fallback; the model bundle carries the training cities
BUST_Q, T_MIN, P_MIN = 0.90, 2.0, 1.0   # bust error quantile; minimum thresholds (deg C, mm/h)
LOW_X, MED_X = 1.5, 1.0                 # p / base_rate cut-offs for Low / Medium confidence
LIVE_DAYS = 11                          # Day 0 to Day +10; matches the 264 h downloads



FEATURES = [
    "latitude", "longitude", "lead_hours", "forecast_hour", "forecast_month",
    "forecast_temperature", "relative_humidity_2m", "forecast_precipitation",
    "wind_speed_10m", "cloud_cover", "pressure_msl",
    "pressure_tend_24h", "temp_tend_24h", "precip_24h",   # base_features(); NaN for the first 24 h
    "temp_anom", "pressure_anom",                          # ref_features()
    "hist_temp_err", "hist_prec_err",                      # ref_features()
]
GROUPS = {  # score() measures each group's contribution
    "rain": ["forecast_precipitation", "precip_24h"],
    "pressure": ["pressure_msl", "pressure_tend_24h", "pressure_anom"],
    "temp": ["forecast_temperature", "temp_tend_24h", "temp_anom"],
    "moisture": ["relative_humidity_2m", "cloud_cover"],
    "wind": ["wind_speed_10m"],
    "lead": ["lead_hours"],
    "place": ["latitude", "longitude", "forecast_month", "forecast_hour"],
    "history": ["hist_temp_err", "hist_prec_err"],
}
# Keys match GROUPS; each lambda gets the day-mean row (plus rain_day).
REASONS = {
    "rain": lambda m: f"Heavy or hard-to-time rain forecast ({m.rain_day:.0f} mm/day)",
    "pressure": lambda m: f"Pressure {'falling' if m.pressure_tend_24h < 0 else 'rising'} "
                        f"{abs(m.pressure_tend_24h):.1f} hPa/24h, {m.pressure_anom:+.1f} hPa vs normal",
    "temp": lambda m: f"Temperature {m.temp_anom:+.1f} °C vs normal, {m.temp_tend_24h:+.1f} °C in 24h",
    "moisture": lambda m: f"Very moist air (humidity {m.relative_humidity_2m:.0f}%, cloud {m.cloud_cover:.0f}%)",
    "wind": lambda m: f"Strong or changing winds ({m.wind_speed_10m:.0f} km/h)",
    "lead": lambda m: "Long lead time: model skill drops",
    "place": lambda m: "Location and season where past forecasts were weaker",
    "history": lambda m: "Large past forecast errors for this city and lead time",
}


def base_features(df):
    """Time features and forecast tendencies. Assumes hourly rows per (city, run)."""
    df = df.sort_values(["city", "run_time", "lead_hours"]).reset_index(drop=True)
    g = df.groupby(["city", "run_time"]) #partitions dataframe
    df["lead_day"] = df.lead_hours // 24 + 1 #lead hours to lead day
    df["forecast_hour"] = df.forecast_valid_time.dt.hour
    df["forecast_month"] = df.forecast_valid_time.dt.month
    df["pressure_tend_24h"] = g.pressure_msl.diff(24) #calculates pressure difference
    df["temp_tend_24h"] = g.forecast_temperature.diff(24) #temprature diff
    df["precip_24h"] = g.forecast_precipitation.transform(lambda s: s.rolling(24, min_periods=1).sum()) #calculate rolling precipitation
    return df


def fit_ref(tr):  #feature engineering
    """Thresholds, past errors and climatology, from training rows only."""
    q = lambda s: s.quantile(BUST_Q)
    thr = tr.groupby("lead_day").agg(t_thr=("temp_err", q), p_thr=("prec_err", q)) #calculate seperate thresholds for each lead day
    thr["t_thr"], thr["p_thr"] = thr.t_thr.clip(lower=T_MIN), thr.p_thr.clip(lower=P_MIN)
    return dict(
        thr=thr,
        hist=tr.groupby(["city", "lead_day"]).agg(
            hist_temp_err=("temp_err", "mean"), hist_prec_err=("prec_err", "mean")).reset_index(), #mean of the historical errors by city and lead day
        cm=tr.groupby(["city", "forecast_month"]).agg(
            t_clim=("forecast_temperature", "mean"), p_clim=("pressure_msl", "mean")).reset_index(), #mean of the forecast temprature and pressre by month
        c=tr.groupby("city").agg(
            t_clim_c=("forecast_temperature", "mean"), p_clim_c=("pressure_msl", "mean")).reset_index(), #mean of the forecast temprature and pressure for all the rows in a city
    )


def _lead_key(lead_day, ref):
    """Clip lead days to the longest trained one."""
    return lead_day.clip(upper=int(ref["thr"].index.max())) #if you give the model a input of hours greater than 264(as in the dataset) it will set it to 264


def ref_features(df, ref):
    df = df.assign(_lk=_lead_key(df.lead_day, ref))
    df = (df.merge(ref["hist"].rename(columns={"lead_day": "_lk"}), on=["city", "_lk"], how="left")  #in case of any error attach all the other errors
            .merge(ref["cm"], on=["city", "forecast_month"], how="left") #attaches the city and month mean
            .merge(ref["c"], on="city", how="left")).drop(columns="_lk") #overall city mean
    df["temp_anom"] = df.forecast_temperature - df.t_clim.fillna(df.t_clim_c)   #temprature anamoly
    df["pressure_anom"] = df.pressure_msl - df.p_clim.fillna(df.p_clim_c)  #pressure anamoly
    return df


def label(df, ref):
    """1 if the temperature OR precipitation error exceeds its per-lead-day threshold.
    Gives the class and labels the prediction as bust or no bust so you can enjoy your fries. ohhh and this also makes the problem a binary classification problem
    """
    k = _lead_key(df.lead_day, ref)
    t, p = k.map(ref["thr"].t_thr), k.map(ref["thr"].p_thr)
    return ((df.temp_err > t) | (df.prec_err > p)).astype(int)


def load():
    return joblib.load(MODEL)

def cities_from(df):
    """{city: (lat, lon)} for the cities present in the data, in order of appearance."""
    g = df.groupby("city", sort=False)[["latitude", "longitude"]].first()
    return {c: (float(r.latitude), float(r.longitude)) for c, r in g.iterrows()}


def build_dataset():
    """Load raw CSVs, merge forecasts with observations, add features and a chronological split by run.
    Returns (df with 'split' and 'bust', ref fitted on training rows)."""
    fpath = RAW / "forecasts_raw.csv"
    rpath = RAW / "reference_weather_raw.csv"
    missing = [p.name for p in (fpath, rpath) if not p.exists()]
    if missing:
        raise FileNotFoundError(f"Missing {', '.join(missing)} in {RAW}. Put your data files there "
                                "(forecasts_raw.csv and reference_weather_raw.csv, Open-Meteo-style columns).")
    fc = pd.read_csv(fpath)
    rf = pd.read_csv(rpath)
    for c in ("run_time", "forecast_valid_time"):
        fc[c] = pd.to_datetime(fc[c], utc=True)
    rf["time"] = pd.to_datetime(rf["time"], utc=True) #converting the timestamps from the predicted data to their real world time
    fc = fc.rename(columns={"temperature_2m": "forecast_temperature", "precipitation": "forecast_precipitation"}) #renaming columns
    rf = rf.rename(columns={"time": "forecast_valid_time", "temperature_2m": "actual_temperature",
                            "precipitation": "actual_precipitation"})
    df = fc.merge(rf[["city", "forecast_valid_time", "actual_temperature", "actual_precipitation"]],
                on=["city", "forecast_valid_time"], validate="many_to_one") #merging forecasts with observations
    del fc, rf
    # Keep rows with missing forecast values (imputed later): dropping them breaks the 24 h tendencies.
    # Rows without an observation have no label and are dropped.
    df = df.dropna(subset=["actual_temperature", "actual_precipitation"])  #if actual temprature or precipitation is missing remove the columns
    df["temp_err"] = (df.forecast_temperature - df.actual_temperature).abs()  
    df["prec_err"] = (df.forecast_precipitation - df.actual_precipitation).abs()  #forecast errors
    df = base_features(df)
    df = df[df.temp_err.notna() | df.prec_err.notna()]      # needs at least one measurable error othervise the row is dropped
    df = df.reset_index(drop=True)

    
    r = df.run_time.rank(method="dense"); n = r.max()
    df["split"] = np.where(r <= .70 * n, "train", np.where(r <= .85 * n, "val", "test")) # 70 train /15 validation /15 test split by run
    ref = fit_ref(df[df.split == "train"])      # training rows only
    df = ref_features(df, ref)  #more boring calculations
    df["bust"] = label(df, ref)
    return df, ref


def make_pipeline(clf):  #to handle values we can't just drop values whose first entry will always be empty
    """Impute (median) -> scale -> estimator."""
    return Pipeline([("impute", SimpleImputer(strategy="median")),  #uses median to fill
                    ("scale", StandardScaler()),  #to scale features I mean atp I am just saying the obvious
                    ("clf", clf)])


def gap_runs(df):
    """Runs to skip between train and validation blocks (264 h -> 11). Assumes one run per day."""
    return int(np.ceil((df.lead_hours.max() + 1) / 24))


def run_block_splits(runs, n_splits=4, gap_runs=10):
    """Expanding-window crossvalidation(cuz it prevents direction of time) by forecast run, with a `gap_runs` gap before each validation block."""
    uniq = np.sort(np.unique(runs))
    edges = np.linspace(0, len(uniq), n_splits + 2).astype(int)  #to thin out the duplicates
    for k in range(1, n_splits + 1):
        tr_end, va_end = edges[k], edges[k + 1]
        tr = np.isin(runs, uniq[:max(tr_end - gap_runs, 1)])
        va = np.isin(runs, uniq[tr_end:va_end])
        yield np.where(tr)[0], np.where(va)[0]


def predict(b, X):  #predicting forecast bust for each hourly row
    return b["model"].predict_proba(X[FEATURES])[:, 1]


def score(df, b):
    """helps with identifying why the model is giving the prediction it is giving"""
    out, X = df.copy(), df[FEATURES]
    out["p"] = predict(b, X)
    for g, cols in GROUPS.items():  #identifying risk factors
        Xa = X.copy()
        for c in cols:
            Xa[c] = b["medians"][c]  # replace with typical value
        out["c_" + g] = out.p - predict(b, Xa)
    return out


def level(p, base):
    """Map a bust probability to Low/Medium/High confidence relative to the typical rate `base`."""
    r = p / base
    return "Low" if r >= LOW_X else "Medium" if r >= MED_X else "High"


def _day_summary(x, b):
    """One city-day: mean bust probability, confidence, level, top risk factors (+ observed outcome if known)."""
    p = float(x.p.mean())
    contrib = {g: x["c_" + g].mean() for g in GROUPS}
    m = x.mean(numeric_only=True).fillna(0)
    m["rain_day"] = x.forecast_precipitation.sum()
    top = [g for g in sorted(contrib, key=contrib.get, reverse=True)[:3] if contrib[g] > 0.003]
    d = dict(date=str(x.forecast_valid_time.iloc[0].date()),  #creates the final daily result dictionary
             bust_prob=round(p * 100, 1), confidence=round(100 * (1 - p), 1),
            level=level(p, b["base_rate"]), reasons=[REASONS[g](m) for g in top])
    if "bust" in x and x.bust.notna().sum() >= 12:          #add bust data only if 12 rows
        d["actual"] = round(float(x.bust.mean()) * 100, 1)
    if "temp_err" in x and x.temp_err.notna().sum() >= 12: 
        d["temp_err"], d["rain_err"] = round(float(x.temp_err.mean()), 2), round(float(x.prec_err.mean()), 2)
    return d


def summarize(o, b):   #organised summaries for every city
    cities = []
    for city, c in o.groupby("city", sort=False):   #group the city data by lead day
        days = [dict(day=int(d) - 1, lead_day=int(d), **_day_summary(x, b)) for d, x in c.groupby("lead_day")]
        cities.append(dict(city=city, lat=float(c.latitude.iloc[0]), lon=float(c.longitude.iloc[0]), days=days))
    return dict(run_time=str(o.run_time.iloc[0]), base_rate=b["base_rate"], cities=cities)


def recent_frame(ref, days=12):
    """its just the copy of build_dataset but for the live part of the project
    gets the last 12 days of data
    build_dataset removes the rows with no essential readings which you can't do for the future"""
    fc = pd.read_csv(RAW / "forecasts_raw.csv")
    for c in ("run_time", "forecast_valid_time"):
        fc[c] = pd.to_datetime(fc[c], utc=True)
    fc = fc[fc.run_time >= fc.run_time.max().floor("D") - pd.Timedelta(days=days)]
    rf = pd.read_csv(RAW / "reference_weather_raw.csv")
    rf["time"] = pd.to_datetime(rf["time"], utc=True)
    fc = fc.rename(columns={"temperature_2m": "forecast_temperature", "precipitation": "forecast_precipitation"})
    rf = rf.rename(columns={"time": "forecast_valid_time", "temperature_2m": "actual_temperature",
                            "precipitation": "actual_precipitation"})
    df = fc.merge(rf[["city", "forecast_valid_time", "actual_temperature", "actual_precipitation"]],
                on=["city", "forecast_valid_time"], how="left", validate="many_to_one")
    seen = df.actual_temperature.notna() & df.actual_precipitation.notna()
    df["temp_err"] = (df.forecast_temperature - df.actual_temperature).abs().where(seen)
    df["prec_err"] = (df.forecast_precipitation - df.actual_precipitation).abs().where(seen)
    df = ref_features(base_features(df), ref)
    df["bust"] = label(df, ref).where(seen)
    return df


def save_archive(b):
    """Write data/processed/latest_run.csv, which the 'Archived run' view reads."""
    full = recent_frame(b["ref"], days=0)
    last = full[full.run_time == full.run_time.max()]
    last[FEATURES + ["city", "run_time", "forecast_valid_time", "lead_day", "bust", "temp_err", "prec_err"]].to_csv(
        PROC / "latest_run.csv", index=False)


def fetch_live(cities=None):
    """Latest Open-Meteo forecast (LIVE_DAYS days, today = Day 0) for all cities, in the raw schema."""
    run = pd.Timestamp.now(tz="UTC").floor("D")
    hourly = "temperature_2m,relative_humidity_2m,precipitation,wind_speed_10m,cloud_cover,pressure_msl"
    rows = []
    for city, (lat, lon) in (cities or CITIES).items():
        j = _get_json("https://api.open-meteo.com/v1/forecast", dict(
            latitude=lat, longitude=lon, hourly=hourly, forecast_days=LIVE_DAYS, timezone="UTC"))
        d = pd.DataFrame(j["hourly"]).rename(columns={
            "time": "forecast_valid_time", "temperature_2m": "forecast_temperature",
            "precipitation": "forecast_precipitation"})
        rows.append(d.assign(city=city, latitude=lat, longitude=lon))
    df = pd.concat(rows, ignore_index=True)
    df["forecast_valid_time"] = pd.to_datetime(df.forecast_valid_time, utc=True)
    df["run_time"] = run
    df["lead_hours"] = ((df.forecast_valid_time - run).dt.total_seconds() // 3600).astype(int)
    return df


def _get_json(url, params, tries=3, timeout=30):
    """GET with retries for rate limits / server errors. Raises RuntimeError with a readable reason."""
    import time

    import requests
    last = "unknown error"
    for i in range(tries):
        try:
            r = requests.get(url, params=params, timeout=timeout)
        except requests.RequestException as e:
            last = f"{type(e).__name__}: {str(e)[:100]}"
        else:
            if r.status_code == 200:
                return r.json()
            try:
                last = f"HTTP {r.status_code}: {r.json().get('reason', r.text[:100])}"
            except Exception:
                last = f"HTTP {r.status_code}: {r.text[:100]}"
            if r.status_code not in (429, 500, 502, 503, 504):
                break                                  # client error: no retry
        if i < tries - 1:
            time.sleep(2 ** i)                         # back-off
    raise RuntimeError(last)
