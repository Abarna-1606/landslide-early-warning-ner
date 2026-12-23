from concurrent.futures import ThreadPoolExecutor

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware

from backend.db import init_db, save_alert, get_alerts
from ml.predict import get_risk
from ml.explain import explain_location

app = FastAPI(title="LandGuard NER API",
              description="AI-Based Early Warning and Landslide Risk Monitoring System")

# Allow the static JavaScript frontend (read-only GET requests) to call this API
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5500", "http://127.0.0.1:5500"],
    allow_methods=["GET"],
    allow_headers=["*"],
)

LOCATIONS = {
    "Guwahati": (26.14, 91.74),
    "Shillong": (25.57, 91.88),
    "Gangtok": (27.33, 88.61),
    "Itanagar": (27.08, 93.61),
    "Kohima": (25.67, 94.11),
    "Imphal": (24.82, 93.94),
    "Aizawl": (23.73, 92.72),
    "Agartala": (23.83, 91.28),
    "Tawang": (27.59, 91.86),
    "Dimapur": (25.91, 93.73),
}


@app.on_event("startup")
def startup():
    init_db()


@app.get("/")
def home():
    return {"project": "LandGuard NER", "status": "running",
            "endpoints": ["/predict", "/explain", "/risk-map", "/alerts", "/docs"]}


@app.get("/predict")
def predict(lat: float = Query(..., ge=20, le=30),
            lon: float = Query(..., ge=86, le=98),
            name: str = "Custom location"):
    risk = get_risk(lat, lon)
    if "error" in risk:
        raise HTTPException(status_code=503, detail=risk["error"])
    if risk["level"] in ("Medium", "High"):
        save_alert(name, lat, lon, risk["level"], risk["risk_score"],
                   risk["features"]["rain_3d"], risk["forecast_rain_3d_mm"])
    return risk


@app.get("/explain")
def explain(lat: float = Query(..., ge=20, le=30),
            lon: float = Query(..., ge=86, le=98)):
    result = explain_location(lat, lon)
    if "error" in result:
        raise HTTPException(status_code=503, detail=result["error"])
    return result


def _one(item):
    name, (la, lo) = item
    r = get_risk(la, lo)
    if "error" in r:
        return {"name": name, "lat": la, "lon": lo, "level": "Unknown",
                "risk_score": None, "model_probability": None}
    return {"name": name, "lat": la, "lon": lo, "level": r["level"],
            "risk_score": r["risk_score"],
            "model_probability": r["model_probability"],
            "forecast_rain_3d_mm": r["forecast_rain_3d_mm"]}


@app.get("/risk-map")
def risk_map():
    with ThreadPoolExecutor(max_workers=4) as ex:
        return list(ex.map(_one, LOCATIONS.items()))


@app.get("/alerts")
def alerts(limit: int = 50):
    return get_alerts(limit)