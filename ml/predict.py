import joblib
import requests
import pandas as pd

model = joblib.load("ml/model.pkl")
FEATURES = joblib.load("ml/features.pkl")


def _get_json(url, params, tries=3):
    import time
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
    import numpy as np
    diffs = [abs(e - elev) / 1100.0 for e in j["elevation"]]
    return float(np.degrees(np.arctan(np.mean(diffs))))


def get_rainfall(lat, lon):
    """Past 7 days + next 3 days daily rainfall"""
    j = _get_json("https://api.open-meteo.com/v1/forecast", {
        "latitude": lat, "longitude": lon,
        "daily": "precipitation_sum",
        "past_days": 7, "forecast_days": 3, "timezone": "auto"})
    if not j:
        return None
    vals = [v if v is not None else 0 for v in j["daily"]["precipitation_sum"]]
    dates = j["daily"]["time"]
    return vals, dates


def get_risk(lat, lon):
    rain = get_rainfall(lat, lon)
    if rain is None:
        return {"error": "Rainfall data kidaikkala"}
    vals, dates = rain
    past = vals[:8]        # 7 past days + today
    future = vals[8:]      # next 2 days

    elev = get_elevation(lat, lon)
    slope = get_slope(lat, lon, elev)

    feats = {
        "latitude": lat, "longitude": lon, "elevation": elev, "slope": slope,
        "rain_1d": past[-1], "rain_3d": sum(past[-3:]), "rain_7d": sum(past[-7:]),
    }
    prob = float(model.predict_proba(pd.DataFrame([feats])[FEATURES])[0][1])

    # forecast rainfall (today + next 2 days)
    forecast_3d = sum(vals[7:10])

    # Rule-based threshold
    rule_high = feats["rain_3d"] > 100 or forecast_3d > 100
    rule_med = feats["rain_3d"] > 50 or forecast_3d > 50

    score = prob
    if rule_high:
        score = min(1.0, score + 0.25)
    elif rule_med:
        score = min(1.0, score + 0.10)

    if score >= 0.7:
        level = "High"
    elif score >= 0.4:
        level = "Medium"
    else:
        level = "Low"

    return {
        "lat": lat, "lon": lon, "level": level,
        "model_probability": round(prob, 3),
        "risk_score": round(score, 3),
        "features": {k: round(v, 2) for k, v in feats.items()},
        "forecast_rain_3d_mm": round(forecast_3d, 1),
    }


if __name__ == "__main__":
    # Test: Guwahati, Shillong, Gangtok
    for name, (la, lo) in {"Guwahati": (26.14, 91.74),
                           "Shillong": (25.57, 91.88),
                           "Gangtok": (27.33, 88.61)}.items():
        print(name, get_risk(la, lo))