"""Download the raw forecast and observation CSVs from Open-Meteo.

264 hourly steps per run (lead hours 0-263) cover Day 0 to Day +10. Re-running resumes: complete runs are skipped.
"""

from __future__ import annotations

import argparse
import os
import time
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pandas as pd
import requests

BASE_DIR = Path(__file__).resolve().parent
RAW_DIR = BASE_DIR / "data" / "raw"
FORECAST_CSV = RAW_DIR / "forecasts_raw.csv"
REFERENCE_CSV = RAW_DIR / "reference_weather_raw.csv"

FORECAST_API = "https://single-runs-api.open-meteo.com/v1/forecast"
REFERENCE_API = "https://archive-api.open-meteo.com/v1/archive"

CITIES = [
    {"city": "Delhi", "latitude": 28.6139, "longitude": 77.2090},
    {"city": "Phagwara", "latitude": 31.22452, "longitude": 75.77387},
    {"city": "Mumbai", "latitude": 19.0760, "longitude": 72.8777},
    {"city": "Kolkata", "latitude": 22.5726, "longitude": 88.3639},
    {"city": "Chennai", "latitude": 13.0827, "longitude": 80.2707},
    {"city": "Bengaluru", "latitude": 12.9716, "longitude": 77.5946},
    {"city": "Hyderabad", "latitude": 17.3850, "longitude": 78.4867},
    {"city": "Jaipur", "latitude": 26.9124, "longitude": 75.7873},
    {"city": "Lucknow", "latitude": 26.8467, "longitude": 80.9462},
    {"city": "Guwahati", "latitude": 26.1445, "longitude": 91.7362},
    {"city": "Srinagar", "latitude": 34.0837, "longitude": 74.7973},
]

# 264 hourly steps (lead hours 0-263) = Day 0 to Day +10.
# The archive lags a few days, so the newest run defaults to three days ago.
# Keep DEFAULT_DAYS in sync with the README.
DEFAULT_DAYS = 730
END_DATE = datetime.now(timezone.utc).date() - timedelta(days=3)
START_DATE = END_DATE - timedelta(days=DEFAULT_DAYS - 1)
FORECAST_HOURS = 264
FORECAST_DAYS = (FORECAST_HOURS + 23) // 24  # 11 API forecast days = 264 hourly steps

FORECAST_VARIABLES = [
    "temperature_2m",
    "relative_humidity_2m",
    "precipitation",
    "wind_speed_10m",
    "cloud_cover",
    "pressure_msl",
]
REFERENCE_VARIABLES = ["temperature_2m", "precipitation"]

# Column names are what core.build_dataset() reads: do not rename.
FORECAST_COLUMNS = [
    "city",
    "latitude",
    "longitude",
    "run_time",
    "forecast_valid_time",
    "lead_hours",
    *FORECAST_VARIABLES,
]
REFERENCE_COLUMNS = [
    "city",
    "latitude",
    "longitude",
    "time",
    *REFERENCE_VARIABLES,
]

HOURLY_LIMIT_COOLDOWN_SECONDS = 3600
SESSION = requests.Session()
SESSION.headers.update({"User-Agent": "FRIES/1.0"})


class HourlyLimitExceeded(RuntimeError):
    """Raised when Open-Meteo says its hourly request quota has been reached."""


def get_json(url: str, params: dict[str, Any], max_attempts: int = 4) -> Any:
    """Request JSON with retries and a distinct error for the hourly quota."""
    last_error: Exception | None = None

    for attempt in range(1, max_attempts + 1):
        try:
            response = SESSION.get(url, params=params, timeout=180)
            if response.status_code >= 400:
                try:
                    detail = response.json()
                except ValueError:
                    detail = response.text[:500]
                message = f"HTTP {response.status_code}: {detail}"
                if (
                    response.status_code == 429
                    and "hourly api request limit exceeded" in str(detail).lower()
                ):
                    raise HourlyLimitExceeded(message)
                raise RuntimeError(message)

            payload = response.json()
            if isinstance(payload, dict) and payload.get("error"):
                reason = payload.get("reason", str(payload))
                if "hourly api request limit exceeded" in str(reason).lower():
                    raise HourlyLimitExceeded(str(reason))
                raise RuntimeError(reason)
            return payload

        except HourlyLimitExceeded:
            raise
        except (requests.RequestException, ValueError, RuntimeError) as exc:
            last_error = exc
            if attempt < max_attempts:
                wait_seconds = 2 * attempt
                print(f"  Attempt {attempt} failed: {exc}. Retrying in {wait_seconds}s...")
                time.sleep(wait_seconds)

    raise RuntimeError(f"Request failed after {max_attempts} attempts: {last_error}")


def response_locations(payload: Any, source: str) -> list[dict[str, Any]]:
    """Return one response object per requested city."""
    if isinstance(payload, list):
        locations = payload
    elif isinstance(payload, dict) and "hourly" in payload:
        locations = [payload]
    else:
        raise RuntimeError(f"Unexpected {source} API response format")

    if len(locations) != len(CITIES):
        raise RuntimeError(
            f"{source} returned {len(locations)} locations; expected {len(CITIES)}"
        )
    return locations


def parse_utc(value: str) -> datetime:
    parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def normalize_existing_forecast_csv() -> None:
    """Preserve downloaded rows while restoring column names used by core.py."""
    RAW_DIR.mkdir(parents=True, exist_ok=True)

    if not FORECAST_CSV.exists() or FORECAST_CSV.stat().st_size == 0:
        pd.DataFrame(columns=FORECAST_COLUMNS).to_csv(FORECAST_CSV, index=False)
        return

    current_columns = list(pd.read_csv(FORECAST_CSV, nrows=0).columns)
    aliases = {
        "run_time_utc": "run_time",
        "valid_time_utc": "forecast_valid_time",
    }
    renamed_columns = [aliases.get(name, name) for name in current_columns]
    missing = [name for name in FORECAST_COLUMNS if name not in renamed_columns]
    if missing:
        raise RuntimeError(
            "The existing forecasts_raw.csv is missing required columns: "
            + ", ".join(missing)
            + ". The original file has been left unchanged."
        )

    if renamed_columns == FORECAST_COLUMNS:
        return

    # Older downloads used *_utc column names: rename them back to the schema core.py reads.
    # Extra columns are dropped; rows and weather values are kept.
    temp_path = RAW_DIR / "forecasts_raw.csv.tmp"
    temp_path.unlink(missing_ok=True)
    try:
        first_chunk = True
        for chunk in pd.read_csv(FORECAST_CSV, chunksize=100_000):
            chunk = chunk.rename(columns=aliases)
            chunk = chunk[FORECAST_COLUMNS]
            chunk.to_csv(
                temp_path,
                index=False,
                mode="w" if first_chunk else "a",
                header=first_chunk,
            )
            first_chunk = False
        os.replace(temp_path, FORECAST_CSV)
        print("Restored forecasts_raw.csv column names to match the existing core.py.")
    finally:
        temp_path.unlink(missing_ok=True)


def prune_forecast_window() -> None:
    """Keep only forecast runs in the requested date window, in bounded memory."""
    if not FORECAST_CSV.exists() or FORECAST_CSV.stat().st_size == 0:
        return

    temp_path = RAW_DIR / "forecasts_raw.csv.tmp"
    temp_path.unlink(missing_ok=True)
    kept_rows = 0
    removed_rows = 0
    first_chunk = True
    start_text, end_text = START_DATE.isoformat(), END_DATE.isoformat()

    try:
        for chunk in pd.read_csv(FORECAST_CSV, chunksize=100_000):
            run_dates = pd.to_datetime(
                chunk["run_time"], utc=True, errors="coerce"
            ).dt.strftime("%Y-%m-%d")
            keep = run_dates.notna() & run_dates.ge(start_text) & run_dates.le(end_text)
            selected = chunk.loc[keep, FORECAST_COLUMNS]
            kept_rows += len(selected)
            removed_rows += len(chunk) - len(selected)
            selected.to_csv(
                temp_path,
                index=False,
                mode="w" if first_chunk else "a",
                header=first_chunk,
            )
            first_chunk = False

        if first_chunk:
            pd.DataFrame(columns=FORECAST_COLUMNS).to_csv(temp_path, index=False)
        os.replace(temp_path, FORECAST_CSV)
    finally:
        temp_path.unlink(missing_ok=True)

    if removed_rows:
        print(
            f"Removed {removed_rows:,} forecast row(s) outside the requested "
            f"{start_text} to {end_text} window; kept {kept_rows:,} row(s)."
        )


def existing_run_dates() -> set[str]:
    """Read saved run dates in chunks so a large CSV can resume safely."""
    completed: set[str] = set()
    for chunk in pd.read_csv(FORECAST_CSV, usecols=["run_time"], chunksize=200_000):
        times = pd.to_datetime(chunk["run_time"], utc=True, errors="coerce")
        completed.update(times.dropna().dt.strftime("%Y-%m-%d").tolist())
    return completed


def download_forecast_run(run_date: date, latitude: str, longitude: str) -> list[dict[str, Any]]:
    run_text = f"{run_date.isoformat()}T00:00"
    run_dt = datetime.strptime(run_text, "%Y-%m-%dT%H:%M").replace(tzinfo=timezone.utc)
    params = {
        "latitude": latitude,
        "longitude": longitude,
        "run": run_text,
        "models": "ecmwf_ifs",
        "hourly": ",".join(FORECAST_VARIABLES),
        "forecast_days": FORECAST_DAYS,
        "timezone": "UTC",
        "temperature_unit": "celsius",
        "wind_speed_unit": "kmh",
        "precipitation_unit": "mm",
        "timeformat": "iso8601",
    }
    payload = get_json(FORECAST_API, params)
    locations = response_locations(payload, "Forecast")
    rows: list[dict[str, Any]] = []

    for city, location in zip(CITIES, locations):
        hourly = location.get("hourly", {})
        times = hourly.get("time", [])
        for index, timestamp in enumerate(times):
            valid_time = parse_utc(timestamp)
            lead_hours = int((valid_time - run_dt).total_seconds() // 3600)
            if lead_hours < 0 or lead_hours >= FORECAST_HOURS:
                continue

            row: dict[str, Any] = {
                "city": city["city"],
                "latitude": city["latitude"],
                "longitude": city["longitude"],
                "run_time": run_dt.strftime("%Y-%m-%dT%H:%M"),
                "forecast_valid_time": valid_time.strftime("%Y-%m-%dT%H:%M"),
                "lead_hours": lead_hours,
            }
            for variable in FORECAST_VARIABLES:
                values = hourly.get(variable, [])
                row[variable] = values[index] if index < len(values) else None
            rows.append(row)

    # Never save a short run: resume would skip it for good. Every run needs all 264 steps.
    expected_rows = len(CITIES) * FORECAST_HOURS
    if len(rows) != expected_rows:
        raise RuntimeError(
            f"Expected {expected_rows} forecast rows for {run_text}, got {len(rows)}; "
            "this run was not saved."
        )
    return rows


def remove_incomplete_forecast_runs() -> set[str]:
    """Keep only complete 264-hour runs so old 240-hour rows are re-downloaded, not duplicated."""
    if not FORECAST_CSV.exists() or FORECAST_CSV.stat().st_size == 0:
        return set()

    # Only load three compact columns to inspect run completeness.
    check = pd.read_csv(FORECAST_CSV, usecols=["run_time", "city", "lead_hours"])
    check["run_date"] = pd.to_datetime(check["run_time"], utc=True, errors="coerce").dt.strftime("%Y-%m-%d")
    check["lead_hours"] = pd.to_numeric(check["lead_hours"], errors="coerce")
    check = check.dropna(subset=["run_date", "city", "lead_hours"])
    grouped = check.groupby(["run_date", "city"])["lead_hours"].agg(
        row_count="size", unique_hours="nunique", min_hour="min", max_hour="max"
    )
    good_city_run = (
        (grouped["row_count"] == FORECAST_HOURS)
        & (grouped["unique_hours"] == FORECAST_HOURS)
        & (grouped["min_hour"] == 0)
        & (grouped["max_hour"] == FORECAST_HOURS - 1)
    )
    good = good_city_run[good_city_run].reset_index()
    cities_by_date = good.groupby("run_date")["city"].agg(lambda values: set(values))
    expected_cities = {city["city"] for city in CITIES}
    complete_dates = {run_date for run_date, names in cities_by_date.items() if names == expected_cities}

    existing_dates = set(check["run_date"].unique())
    incomplete_dates = existing_dates - complete_dates
    if incomplete_dates:
        temp_path = RAW_DIR / "forecasts_raw.csv.tmp"
        temp_path.unlink(missing_ok=True)
        try:
            first_chunk = True
            for chunk in pd.read_csv(FORECAST_CSV, chunksize=100_000):
                run_dates = pd.to_datetime(chunk["run_time"], utc=True, errors="coerce").dt.strftime("%Y-%m-%d")
                chunk = chunk.loc[run_dates.isin(complete_dates), FORECAST_COLUMNS]
                if not chunk.empty:
                    chunk.to_csv(
                        temp_path,
                        index=False,
                        mode="w" if first_chunk else "a",
                        header=first_chunk,
                    )
                    first_chunk = False
            if first_chunk:
                pd.DataFrame(columns=FORECAST_COLUMNS).to_csv(temp_path, index=False)
            os.replace(temp_path, FORECAST_CSV)
        finally:
            temp_path.unlink(missing_ok=True)
        print(
            f"Removed {len(incomplete_dates)} incomplete/outdated run date(s) from the CSV; "
            "they will be downloaded again with 264 hours."
        )

    return complete_dates


def download_forecasts() -> list[tuple[str, str]]:
    latitude = ",".join(str(city["latitude"]) for city in CITIES)
    longitude = ",".join(str(city["longitude"]) for city in CITIES)
    run_count = (END_DATE - START_DATE).days + 1
    completed_run_dates = remove_incomplete_forecast_runs()
    failed_runs: list[tuple[str, str]] = []
    successful_runs = 0
    skipped_runs = 0

    print(f"Forecast runs: daily from {START_DATE} through {END_DATE} ({run_count} runs)")
    print(f"Cities: {len(CITIES)} | Forecast horizon: {FORECAST_HOURS} hourly steps (lead hours 0-263)")

    for number in range(run_count):
        run_date = START_DATE + timedelta(days=number)
        run_text = f"{run_date.isoformat()}T00:00"
        if run_date.isoformat() in completed_run_dates:
            skipped_runs += 1
            continue

        print(f"[{number + 1}/{run_count}] Forecast run {run_text} UTC")
        while True:
            try:
                rows = download_forecast_run(run_date, latitude, longitude)
                if not rows:
                    failed_runs.append((run_text, "The API returned no usable hourly rows."))
                else:
                    pd.DataFrame(rows, columns=FORECAST_COLUMNS).to_csv(
                        FORECAST_CSV, mode="a", header=False, index=False
                    )
                    completed_run_dates.add(run_date.isoformat())
                    successful_runs += 1
                break
            except HourlyLimitExceeded as exc:
                print(f"  {exc}")
                print("  Hourly quota reached. Pausing for 60 minutes, then retrying this date.")
                time.sleep(HOURLY_LIMIT_COOLDOWN_SECONDS)
            except Exception as exc:
                failed_runs.append((run_text, str(exc)))
                print(f"  ERROR: {exc}")
                break

        time.sleep(0.35)   # pacing between runs for the Open-Meteo rate limits

    print(f"Forecast runs downloaded this session: {successful_runs}")
    print(f"Forecast runs already saved and skipped: {skipped_runs}")
    if failed_runs:
        print(f"Forecast runs that failed: {len(failed_runs)}")
        for run_text, error in failed_runs:
            print(f"  {run_text}: {error}")
    return failed_runs


def download_reference_weather() -> pd.DataFrame:
    latitude = ",".join(str(city["latitude"]) for city in CITIES)
    longitude = ",".join(str(city["longitude"]) for city in CITIES)
    # A 264 h run ends at run date + 10 days. ERA5 has no future data, so the end date is capped at today;
    # later forecast hours stay unlabelled.
    latest_reference_date = datetime.now(timezone.utc).date()
    reference_end = min(
        END_DATE + timedelta(days=(FORECAST_HOURS - 1) // 24),
        latest_reference_date,
    )
    params = {
        "latitude": latitude,
        "longitude": longitude,
        "start_date": START_DATE.isoformat(),
        "end_date": reference_end.isoformat(),
        "models": "era5",
        "hourly": ",".join(REFERENCE_VARIABLES),
        "timezone": "UTC",
        "temperature_unit": "celsius",
        "precipitation_unit": "mm",
        "timeformat": "iso8601",
    }

    print("Downloading reference weather (ERA5, including precipitation)...")
    locations = response_locations(get_json(REFERENCE_API, params), "Historical weather")
    rows: list[dict[str, Any]] = []

    for city, location in zip(CITIES, locations):
        hourly = location.get("hourly", {})
        times = hourly.get("time", [])
        for index, timestamp in enumerate(times):
            valid_time = parse_utc(timestamp)
            row: dict[str, Any] = {
                "city": city["city"],
                "latitude": city["latitude"],
                "longitude": city["longitude"],
                "time": valid_time.strftime("%Y-%m-%dT%H:%M"),
            }
            for variable in REFERENCE_VARIABLES:
                values = hourly.get(variable, [])
                row[variable] = values[index] if index < len(values) else None
            rows.append(row)

    if not rows:
        raise RuntimeError("No reference-weather data returned by the API.")

    frame = pd.DataFrame(rows, columns=REFERENCE_COLUMNS)
    if frame["precipitation"].notna().sum() == 0:
        raise RuntimeError(
            "The reference API returned no precipitation values. "
            "The existing reference_weather_raw.csv has been left unchanged."
        )

    # Replace reference CSV only after both variables pass validation.
    temp_path = RAW_DIR / "reference_weather_raw.csv.tmp"
    try:
        frame.to_csv(temp_path, index=False)
        os.replace(temp_path, REFERENCE_CSV)
    finally:
        temp_path.unlink(missing_ok=True)

    return frame


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Download FRIES forecast and reference-weather CSV datasets."
    )
    parser.add_argument(
        "--days", type=int, default=None, metavar="N",
        help=f"number of daily forecast runs ending three days ago (default: {DEFAULT_DAYS})",
    )
    parser.add_argument(
        "--start", type=date.fromisoformat, default=None, metavar="YYYY-MM-DD",
        help="first forecast run date (inclusive); combine with --end if setting both endpoints",
    )
    parser.add_argument(
        "--end", type=date.fromisoformat, default=None, metavar="YYYY-MM-DD",
        help="last forecast run date (inclusive; default is three days ago)",
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--overwrite", action="store_true",
        help="redownload all forecast dates in the requested window",
    )
    mode.add_argument(
        "--resume", action="store_true",
        help="resume by skipping already-complete 264-hour forecast runs (default behavior)",
    )
    args = parser.parse_args(argv)

    if args.days is not None and args.days < 1:
        parser.error("--days must be at least 1")
    if args.start is not None and args.days is not None:
        parser.error("use either --days or --start/--end, not both")

    # Defaults (730 runs ending three days ago) must match the README.
    recent_end = datetime.now(timezone.utc).date() - timedelta(days=3)
    days = args.days if args.days is not None else DEFAULT_DAYS
    requested_end = args.end or recent_end
    requested_start = args.start or (requested_end - timedelta(days=days - 1))
    if requested_start > requested_end:
        parser.error("--start must be on or before --end")

    global START_DATE, END_DATE
    START_DATE, END_DATE = requested_start, requested_end

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    actual_days = (END_DATE - START_DATE).days + 1
    print(f"Requested date window: {START_DATE} through {END_DATE} ({actual_days} days)")
    print(f"Cities: {len(CITIES)} | Forecast horizon: {FORECAST_HOURS} hourly steps (lead hours 0-263)")

    normalize_existing_forecast_csv()
    prune_forecast_window()
    if args.overwrite:
        pd.DataFrame(columns=FORECAST_COLUMNS).to_csv(FORECAST_CSV, index=False)
        print("--overwrite specified: existing forecast runs in this window will be downloaded again.")

    failed_runs = download_forecasts()

    print(f"Saved forecast CSV: {FORECAST_CSV}")
    try:
        reference = download_reference_weather()
        print(f"Saved {len(reference):,} reference rows: {REFERENCE_CSV}")
    except Exception as exc:
        print(f"ERROR downloading reference weather: {exc}")
        print("The existing reference CSV has been kept; run the script again to retry.")
        return 1

    expected_reference_end = min(
        END_DATE + timedelta(days=(FORECAST_HOURS - 1) // 24),
        datetime.now(timezone.utc).date(),
    )
    if expected_reference_end < END_DATE + timedelta(days=(FORECAST_HOURS - 1) // 24):
        print(
            f"Note: reference weather is currently available only through {expected_reference_end}. "
            "Forecast hours beyond that date will not yet have verification labels; they can be scored "
            "after observations become available."
        )

    print("\nDone. Output files:")
    print(f"- {FORECAST_CSV}")
    print(f"- {REFERENCE_CSV}")
    if failed_runs:
        print("Some forecast runs failed; those dates can be retried by running the script again.")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("\nDownload stopped. Successful forecast runs remain saved and will be skipped next time.")
        raise SystemExit(130)
