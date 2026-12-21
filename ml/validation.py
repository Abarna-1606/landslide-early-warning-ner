import time

import numpy as np
import pandas as pd
import requests
from sklearn.metrics import roc_auc_score

from ml.predict import model, FEATURES, compute_score

N_EVENTS = 100           # number of held-out events to validate
CONTROL_SHIFT_DAYS = 45  # control date = event date minus this many days
MIN_ELEV = 100           # model was trained on hilly terrain only


def get_json(url, params, tries=3):
    for t in range(tries):
        try:
            r = requests.get(url, params=params, timeout=30)
            r.raise_for_status()
            return r.json()
        except Exception:
            time.sleep(2 * (t + 1))
    return None


def fetch_rain_30d(lat, lon, date):
    """Daily rainfall for the 30 days ending on `date` (30 values)."""
    end = pd.to_datetime(date)
    start = end - pd.Timedelta(days=29)
    j = get_json("https://archive-api.open-meteo.com/v1/archive", {
        "latitude": lat, "longitude": lon,
        "start_date": start.strftime("%Y-%m-%d"),
        "end_date": end.strftime("%Y-%m-%d"),
        "daily": "precipitation_sum", "timezone": "auto"})
    if not j:
        return None
    vals = [v if v is not None else 0 for v in j["daily"]["precipitation_sum"]]
    return vals if len(vals) >= 30 else None


def fetch_terrain(lat, lon):
    """Elevation and approximate 1 km slope (same method as predict.py)."""
    j = get_json("https://api.open-meteo.com/v1/elevation",
                 {"latitude": lat, "longitude": lon})
    if not j:
        return None, None
    elev = j["elevation"][0]
    d = 0.01
    pts = [(lat + d, lon), (lat - d, lon), (lat, lon + d), (lat, lon - d)]
    j2 = get_json("https://api.open-meteo.com/v1/elevation", {
        "latitude": ",".join(str(p[0]) for p in pts),
        "longitude": ",".join(str(p[1]) for p in pts)})
    if not j2:
        return elev, None
    diffs = [abs(e - elev) / 1100.0 for e in j2["elevation"]]
    return elev, float(np.degrees(np.arctan(np.mean(diffs))))


def susceptibility(elev, slope):
    return float(model.predict_proba(
        pd.DataFrame([{"elevation": elev, "slope": slope}])[FEATURES])[0][1])


def metrics(df, score_col, level_col):
    ev = df[df["label"] == 1]
    ct = df[df["label"] == 0]
    return {
        "hit": ev[level_col].isin(["Medium", "High"]).mean() * 100,
        "high": (ev[level_col] == "High").mean() * 100,
        "false_alarm": ct[level_col].isin(["Medium", "High"]).mean() * 100,
        "auc": roc_auc_score(df["label"], df[score_col]),
    }


if __name__ == "__main__":
    events = pd.read_csv("data/raw/landslides.csv")
    events["date"] = pd.to_datetime(events["date"], errors="coerce")
    events = events.dropna()
    # first 300 rows were used for training, so use the remaining ones
    events = events.iloc[300:].reset_index(drop=True)
    print("Held-out events available:", len(events))

    rows = []
    for _, ev in events.iterrows():
        if len(rows) >= N_EVENTS * 2:
            break
        lat, lon, date = ev["latitude"], ev["longitude"], ev["date"]
        elev, slope = fetch_terrain(lat, lon)
        if elev is None or slope is None or elev < MIN_ELEV:
            continue
        ctrl_date = date - pd.Timedelta(days=CONTROL_SHIFT_DAYS)
        rain_ev = fetch_rain_30d(lat, lon, date)
        rain_ct = fetch_rain_30d(lat, lon, ctrl_date)
        if rain_ev is None or rain_ct is None:
            continue

        prob = susceptibility(elev, slope)
        for kind, label, rain, d in (("event", 1, rain_ev, date),
                                     ("control", 0, rain_ct, ctrl_date)):
            r3, r14, r30 = sum(rain[-3:]), sum(rain[-14:]), sum(rain[-30:])
            s_old, l_old = compute_score(prob, r3, 0)
            s_new, l_new = compute_score(prob, r3, 0, r14, r30)
            rows.append({
                "type": kind, "label": label, "date": d.date(),
                "lat": lat, "lon": lon, "elevation": elev,
                "slope": round(slope, 2), "susceptibility": round(prob, 3),
                "rain_3d": round(r3, 1), "rain_14d": round(r14, 1),
                "rain_30d": round(r30, 1),
                "score_before": round(s_old, 3), "level_before": l_old,
                "score_after": round(s_new, 3), "level_after": l_new,
            })
        time.sleep(0.4)
        if (len(rows) // 2) % 10 == 0:
            print("Validated events:", len(rows) // 2)

    df = pd.DataFrame(rows)
    df.to_csv("docs/validation.csv", index=False)

    ev = df[df["label"] == 1]
    ct = df[df["label"] == 0]
    before = metrics(df, "score_before", "level_before")
    after = metrics(df, "score_after", "level_after")

    summary = (
        f"Events validated: {len(ev)}\n"
        f"Mean rain at events   (3d / 14d / 30d): "
        f"{ev['rain_3d'].mean():.1f} / {ev['rain_14d'].mean():.1f} / "
        f"{ev['rain_30d'].mean():.1f} mm\n"
        f"Mean rain at controls (3d / 14d / 30d): "
        f"{ct['rain_3d'].mean():.1f} / {ct['rain_14d'].mean():.1f} / "
        f"{ct['rain_30d'].mean():.1f} mm\n\n"
        f"{'Metric':<34}{'Before (3d rain)':>18}{'After (3d+14d+30d)':>20}\n"
        f"{'Hit rate (Medium/High at event)':<34}"
        f"{before['hit']:>17.1f}%{after['hit']:>19.1f}%\n"
        f"{'High at event':<34}"
        f"{before['high']:>17.1f}%{after['high']:>19.1f}%\n"
        f"{'False alarm (Medium/High, control)':<34}"
        f"{before['false_alarm']:>17.1f}%{after['false_alarm']:>19.1f}%\n"
        f"{'ROC-AUC (event vs control)':<34}"
        f"{before['auc']:>18.3f}{after['auc']:>20.3f}\n"
    )
    print("\n" + summary)
    with open("docs/validation_summary.txt", "w", encoding="utf-8") as f:
        f.write(summary)