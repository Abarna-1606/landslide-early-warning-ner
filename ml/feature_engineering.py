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


def add_rain_features(rain):
    # rain list: last value = event day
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
        rain = ast.literal_eval(row["rainfall_series"])
        if len(rain) < 7:
            continue
        d = {"latitude": row["latitude"], "longitude": row["longitude"],
             "elevation": row["elevation"], "label": 1}
        d.update(add_rain_features(rain))
        rows.append(d)
    return pd.DataFrame(rows), df


def build_negatives(pos_df, n):
    rows = []
    dates = pd.to_datetime(pos_df["date"])
    tries = 0
    while len(rows) < n and tries < n * 3:
        tries += 1
        lat = round(random.uniform(LAT_MIN, LAT_MAX), 4)
        lon = round(random.uniform(LON_MIN, LON_MAX), 4)
        date = random.choice(list(dates)).date()
        rain = fetch_rain(lat, lon, date)
        elev = fetch_elev(lat, lon)
        if rain is None or elev is None or len(rain) < 7:
            continue
        d = {"latitude": lat, "longitude": lon, "elevation": elev, "label": 0}
        d.update(add_rain_features(rain))
        rows.append(d)
        time.sleep(0.5)
        if len(rows) % 20 == 0:
            print("Negatives:", len(rows))
    return pd.DataFrame(rows)


def add_slope(df):
    """Simple slope: nearest 3 points-oda elevation difference / distance."""
    from sklearn.neighbors import NearestNeighbors
    coords = df[["latitude", "longitude"]].values
    nn = NearestNeighbors(n_neighbors=4).fit(coords)
    dist, idx = nn.kneighbors(coords)
    slopes = []
    for i in range(len(df)):
        diffs = []
        for k in range(1, 4):
            d_km = max(dist[i][k] * 111.0, 0.1)
            diffs.append(abs(df["elevation"].iloc[i] - df["elevation"].iloc[idx[i][k]]) / (d_km * 1000))
        slopes.append(float(np.degrees(np.arctan(np.mean(diffs)))))
    df["slope"] = slopes
    return df


if __name__ == "__main__":
    pos, raw = build_positives()
    print("Positives:", len(pos))
    neg = build_negatives(raw, len(pos))
    print("Negatives:", len(neg))
    data = pd.concat([pos, neg], ignore_index=True)
    data = data.dropna()
    data = add_slope(data)
    data = data.sample(frac=1, random_state=42).reset_index(drop=True)
    data.to_csv(f"{PROC}/dataset.csv", index=False)
    print("Final dataset:", data.shape)
    print(data["label"].value_counts())