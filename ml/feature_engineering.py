import pandas as pd
import numpy as np
import requests
import time
import ast
import random

RAW = "data/raw"
PROC = "data/processed"
LAT_MIN, LAT_MAX = 22.0, 29.5
LON_MIN, LON_MAX = 88.0, 97.5
MIN_ELEV = 100   # plains (100 m-ku keezha) training-la serkkaadhu
random.seed(42)
np.random.seed(42)


def get_json(url, params, tries=3):
    for t in range(tries):
        try:
            r = requests.get(url, params=params, timeout=30)
            r.raise_for_status()
            return r.json()
        except Exception:
            time.sleep(2 * (t + 1))
    return None


def fetch_rain(lat, lon, date):
    end = pd.to_datetime(date)
    start = end - pd.Timedelta(days=7)
    j = get_json("https://archive-api.open-meteo.com/v1/archive", {
        "latitude": lat, "longitude": lon,
        "start_date": start.strftime("%Y-%m-%d"),
        "end_date": end.strftime("%Y-%m-%d"),
        "daily": "precipitation_sum", "timezone": "auto"})
    if not j:
        return None
    return [v if v is not None else 0 for v in j["daily"]["precipitation_sum"]]


def fetch_elev(lat, lon):
    j = get_json("https://api.open-meteo.com/v1/elevation",
                 {"latitude": lat, "longitude": lon})
    return j["elevation"][0] if j else None


def fetch_slope(lat, lon, elev):
    """predict.py-la use panra same method: 4 nearby points (~1 km)"""
    d = 0.01
    pts = [(lat + d, lon), (lat - d, lon), (lat, lon + d), (lat, lon - d)]
    j = get_json("https://api.open-meteo.com/v1/elevation", {
        "latitude": ",".join(str(p[0]) for p in pts),
        "longitude": ",".join(str(p[1]) for p in pts)})
    if not j:
        return None
    diffs = [abs(e - elev) / 1100.0 for e in j["elevation"]]
    return float(np.degrees(np.arctan(np.mean(diffs))))


def add_rain_features(rain):
    r = [float(x) for x in rain]
    return {
        "rain_1d": r[-1],
        "rain_3d": sum(r[-3:]),
        "rain_7d": sum(r[-7:]),
    }


def build_positives():
    df = pd.read_csv(f"{RAW}/landslide_features_raw.csv")
    rows = []
    for _, row in df.iterrows():
        if row["elevation"] < MIN_ELEV:
            continue
        rain = ast.literal_eval(row["rainfall_series"])
        if len(rain) < 7:
            continue
        d = {"latitude": row["latitude"], "longitude": row["longitude"],
             "elevation": row["elevation"], "label": 1}
        d.update(add_rain_features(rain))
        rows.append(d)
    return pd.DataFrame(rows), df


def build_negatives(raw_df, n):
    rows = []
    dates = list(pd.to_datetime(raw_df["date"]))
    tries = 0
    while len(rows) < n and tries < n * 8:
        tries += 1
        lat = round(random.uniform(LAT_MIN, LAT_MAX), 4)
        lon = round(random.uniform(LON_MIN, LON_MAX), 4)
        elev = fetch_elev(lat, lon)
        if elev is None or elev < MIN_ELEV:
            continue                      # plains skip
        date = random.choice(dates).date()
        rain = fetch_rain(lat, lon, date)
        if rain is None or len(rain) < 7:
            continue
        d = {"latitude": lat, "longitude": lon, "elevation": elev, "label": 0}
        d.update(add_rain_features(rain))
        rows.append(d)
        time.sleep(0.4)
        if len(rows) % 20 == 0:
            print("Negatives:", len(rows))
    return pd.DataFrame(rows)


def add_slope(df):
    slopes = []
    for i, (_, row) in enumerate(df.iterrows()):
        s = fetch_slope(row["latitude"], row["longitude"], row["elevation"])
        slopes.append(s)
        time.sleep(0.3)
        if i % 50 == 0:
            print("Slope done:", i)
    df["slope"] = slopes
    return df.dropna(subset=["slope"])


if __name__ == "__main__":
    pos, raw = build_positives()
    print("Positives:", len(pos))
    neg = build_negatives(raw, len(pos))
    print("Negatives:", len(neg))

    data = pd.concat([pos, neg], ignore_index=True).dropna()
    data = add_slope(data)
    data = data.sample(frac=1, random_state=42).reset_index(drop=True)
    data.to_csv(f"{PROC}/dataset.csv", index=False)
    print("Final dataset:", data.shape)
    print(data["label"].value_counts())