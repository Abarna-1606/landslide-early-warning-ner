import math
import random

import numpy as np
import pandas as pd

from ml.dem import get_elevation_slope

TRAIN_ROWS = 450          # rows 0..449 train, 450+ held-out for validation
MIN_ELEV = 100            # model is trained on hilly terrain only
MIN_DIST_KM = 5           # negatives must be this far from any landslide
N_BINS = 8                # elevation bins used for matching
MAX_TRIES = 60000         # safety limit on random points tried
LAT_MIN, LAT_MAX = 22.0, 29.5
LON_MIN, LON_MAX = 88.0, 97.5

random.seed(42)
np.random.seed(42)


def haversine_km(lat1, lon1, lats, lons):
    """Distance in km from one point to arrays of points."""
    r = 6371.0
    p1, p2 = math.radians(lat1), np.radians(lats)
    dphi = p2 - p1
    dlmb = np.radians(lons - lon1)
    a = np.sin(dphi / 2) ** 2 + math.cos(p1) * np.cos(p2) * np.sin(dlmb / 2) ** 2
    return 2 * r * np.arcsin(np.sqrt(a))


def main():
    ev = pd.read_csv("data/raw/landslides.csv").dropna(
        subset=["latitude", "longitude"]).reset_index(drop=True)
    print("Total NASA events in NER:", len(ev))
    train = ev.iloc[:TRAIN_ROWS]
    all_lats = ev["latitude"].values
    all_lons = ev["longitude"].values

    rows = []
    for i, r in train.iterrows():
        elev, slope = get_elevation_slope(r["latitude"], r["longitude"])
        if elev is None or slope is None or elev < MIN_ELEV:
            continue
        rows.append({"latitude": r["latitude"], "longitude": r["longitude"],
                     "elevation": elev, "slope": slope, "label": 1})
        if (i + 1) % 100 == 0:
            print("Positives processed:", i + 1)
    pos = pd.DataFrame(rows)
    n_pos = len(pos)
    print("Positives kept:", n_pos)

    # elevation bins from positives (quantiles, so each bin has similar counts)
    edges = np.unique(np.quantile(pos["elevation"], np.linspace(0, 1, N_BINS + 1)))
    edges[0], edges[-1] = MIN_ELEV, 9000
    n_bins = len(edges) - 1
    bin_idx = np.clip(np.digitize(pos["elevation"], edges[1:-1]), 0, n_bins - 1)
    need = np.bincount(bin_idx, minlength=n_bins)
    got = np.zeros(n_bins, dtype=int)
    print("Positives per elevation bin:", need.tolist())

    neg_rows = []
    tries = 0
    while (got < need).any() and tries < MAX_TRIES:
        tries += 1
        lat = round(random.uniform(LAT_MIN, LAT_MAX), 4)
        lon = round(random.uniform(LON_MIN, LON_MAX), 4)
        elev, slope = get_elevation_slope(lat, lon)
        if elev is None or slope is None or elev < MIN_ELEV:
            continue
        b = int(np.clip(np.digitize(elev, edges[1:-1]), 0, n_bins - 1))
        if got[b] >= need[b]:
            continue
        if haversine_km(lat, lon, all_lats, all_lons).min() < MIN_DIST_KM:
            continue
        neg_rows.append({"latitude": lat, "longitude": lon,
                         "elevation": elev, "slope": slope, "label": 0})
        got[b] += 1
        if len(neg_rows) % 50 == 0:
            print("Negatives:", len(neg_rows), "| per bin:", got.tolist())
    print("Negatives kept:", len(neg_rows), "| tries:", tries)
    print("Negatives per elevation bin:", got.tolist())

    df = pd.concat([pos, pd.DataFrame(neg_rows)], ignore_index=True)
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)
    df.to_csv("data/processed/dataset.csv", index=False)
    print("Final dataset:", df.shape)
    print(df["label"].value_counts())
    print(df.groupby("label")[["elevation", "slope"]].mean().round(2))


if __name__ == "__main__":
    main()