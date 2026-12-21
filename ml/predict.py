import time

import joblib
import numpy as np
import pandas as pd
import requests

model = joblib.load("ml/model.pkl")
FEATURES = joblib.load("ml/features.pkl")


def _get_json(url, params, tries=3):
    for t in range(tries):
        try:
            r = requests.get(url, params=params, timeout=30)
            r.raise_for_status()
            return r.json()
        except Exception:
            time.sleep(2 * (t + 1))
    return None


def get_elevation(lat, lon):
    j = _get_json("https://api.open-meteo.com/v1/elevation",
                  {"latitude": lat, "longitude": lon})
    return j["elevation"][0] if j else 0.0


def get_slope(lat, lon, elev):
    """Approx slope: 4 nearby points (~1 km) elevation difference"""
    d = 0.01
    pts = [(lat + d, lon), (lat - d, lon), (lat, lon + d), (lat, lon - d)]
    j = _get_json("https://api.open-meteo.com/v1/elevation",
                  {"latitude": ",".join(str(p[0]) for p in pts),
                   "longitude": ",".join(str(p[1]) for p in pts)})
    if not j:
        return 0.0
    diffs = [abs(e - elev) / 1100.0 for e in j["elevation"]]
    return float(np.degrees(np.arctan(np.mean(diffs))))


def get_rainfall(lat, lon):
    """Past 30 days + today + next 2 days daily rainfall (33 values)"""
    j = _get_json("https://api.open-meteo.com/v1/forecast", {
        "latitude": lat, "longitude": lon,
        "daily": "precipitation_sum",
        "past_days": 30, "forecast_days": 3, "timezone": "auto"})
    if not j:
        return None
    return [v if v is not None else 0 for v in j["daily"]["precipitation_sum"]]


def compute_score(prob, rain_3d, forecast_3d, rain_14d=None, rain_30d=None):
    """Terrain susceptibility (model) + rainfall trigger (short and antecedent)."""
    short = max(rain_3d, forecast_3d) / 100.0
    if rain_14d is None or rain_30d is None:
        rain_factor = min(1.0, short)
    else:
        rain_factor = min(1.0, 0.6 * short
                          + 0.25 * (rain_14d / 200.0)
                          + 0.15 * (rain_30d / 400.0))
    score = 0.4 * prob + 0.6 * rain_factor
    if score >= 0.65:
        level = "High"
    elif score >= 0.50:
        level = "Medium"
    else:
        level = "Low"
    return score, level


def get_risk(lat, lon):
    vals = get_rainfall(lat, lon)
    if vals is None:
        return {"error": "Rainfall data unavailable"}
    past = vals[:31]                 # 30 past days + today
    forecast_3d = sum(vals[30:33])   # today + next 2 days

    elev = get_elevation(lat, lon)
    slope = get_slope(lat, lon, elev)

    feats = {
        "latitude": lat, "longitude": lon, "elevation": elev, "slope": slope,
        "rain_1d": past[-1], "rain_3d": sum(past[-3:]), "rain_7d": sum(past[-7:]),
    }
    prob = float(model.predict_proba(pd.DataFrame([feats])[FEATURES])[0][1])

    rain_14d = sum(past[-14:])
    rain_30d = sum(past[-30:])
    score, level = compute_score(prob, feats["rain_3d"], forecast_3d,
                                 rain_14d, rain_30d)

    return {
        "lat": lat, "lon": lon, "level": level,
        "model_probability": round(prob, 3),
        "risk_score": round(score, 3),
        "features": {k: round(float(v), 2) for k, v in feats.items()},
        "forecast_rain_3d_mm": round(forecast_3d, 1),
        "rain_14d_mm": round(rain_14d, 1),
        "rain_30d_mm": round(rain_30d, 1),
    }


if __name__ == "__main__":
    # what-if: heavy rain simulation
    feats_test = {"latitude": 26.0, "longitude": 92.0, "elevation": 1500,
                  "slope": 6, "rain_1d": 60, "rain_3d": 120, "rain_7d": 200}
    p = float(model.predict_proba(pd.DataFrame([feats_test])[FEATURES])[0][1])
    s, lvl = compute_score(p, 120, 0, 250, 400)
    print("Heavy rain test:", round(s, 3), lvl)
    print()

    for name, (la, lo) in {"Guwahati": (26.14, 91.74),
                           "Shillong": (25.57, 91.88),
                           "Gangtok": (27.33, 88.61)}.items():
        print(name, get_risk(la, lo))