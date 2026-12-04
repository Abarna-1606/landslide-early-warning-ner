import pandas as pd
import requests
import time
import os

RAW = "data/raw"
os.makedirs(RAW, exist_ok=True)

# NER bounding box
LAT_MIN, LAT_MAX = 22.0, 29.5
LON_MIN, LON_MAX = 88.0, 97.5


def load_ner_landslides():
    df = pd.read_csv(f"{RAW}/nasa_landslides.csv", engine="python")
    df.columns = [c.lower().strip() for c in df.columns]

    df["latitude"] = pd.to_numeric(df["latitude"], errors="coerce")
    df["longitude"] = pd.to_numeric(df["longitude"], errors="coerce")
    df = df[
        df["latitude"].between(LAT_MIN, LAT_MAX)
        & df["longitude"].between(LON_MIN, LON_MAX)
    ]

    df["date"] = pd.to_datetime(df["event_date"], errors="coerce").dt.date
    df = df.dropna(subset=["date", "latitude", "longitude"])
    df = df[["latitude", "longitude", "date"]].reset_index(drop=True)

    df.to_csv(f"{RAW}/landslides.csv", index=False)
    print("NER landslides:", len(df))
    return df


def fetch_rainfall(lat, lon, date):
    """Landslide date varaikkum 8 days rainfall (mm); last value = landslide day"""
    end = pd.to_datetime(date)
    start = end - pd.Timedelta(days=7)
    url = "https://archive-api.open-meteo.com/v1/archive"
    params = {
        "latitude": lat,
        "longitude": lon,
        "start_date": start.strftime("%Y-%m-%d"),
        "end_date": end.strftime("%Y-%m-%d"),
        "daily": "precipitation_sum",
        "timezone": "auto",
    }
    try:
        r = requests.get(url, params=params, timeout=30)
        r.raise_for_status()
        vals = r.json()["daily"]["precipitation_sum"]
        return [v if v is not None else 0 for v in vals]
    except Exception as e:
        print("Rainfall error:", e)
        return None


def fetch_elevation(lat, lon):
    url = "https://api.open-meteo.com/v1/elevation"
    try:
        r = requests.get(url, params={"latitude": lat, "longitude": lon}, timeout=30)
        r.raise_for_status()
        return r.json()["elevation"][0]
    except Exception as e:
        print("Elevation error:", e)
        return None


if __name__ == "__main__":
    df = load_ner_landslides()
    df = df.head(300)

    rows = []
    for i, row in df.iterrows():
        rain = fetch_rainfall(row["latitude"], row["longitude"], row["date"])
        elev = fetch_elevation(row["latitude"], row["longitude"])
        if rain is None or elev is None:
            continue
        rows.append({
            "latitude": row["latitude"],
            "longitude": row["longitude"],
            "date": row["date"],
            "elevation": elev,
            "rainfall_series": rain,
            "label": 1,
        })
        time.sleep(0.3)
        if i % 20 == 0:
            print("Done:", i)

    out = pd.DataFrame(rows)
    out.to_csv(f"{RAW}/landslide_features_raw.csv", index=False)
    print("Saved:", len(out))