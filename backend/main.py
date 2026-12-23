import time
from concurrent.futures import ThreadPoolExecutor
from typing import Optional

from fastapi import Depends, FastAPI, Header, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from alerts.telegram_alert import send_alert
from backend.auth import check_credentials, make_token, verify_token
from backend.db import init_db, save_alert, get_alerts
from ml.explain import explain_location
from ml.predict import compute_score, get_risk

app = FastAPI(title="LandGuard NER API",
              description="AI-Based Early Warning and Landslide Risk Monitoring System")

# Allow the static JavaScript frontend to call this API
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5500", "http://127.0.0.1:5500"],
    allow_methods=["GET", "POST"],
    allow_headers=["Authorization", "Content-Type"],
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


class LoginBody(BaseModel):
    username: str
    password: str


class AlertBody(BaseModel):
    lat: float = Field(ge=20, le=30)
    lon: float = Field(ge=86, le=98)
    name: str = Field(default="Custom location", max_length=60)
    simulated_rain: Optional[float] = Field(default=None, ge=0, le=500)


def require_admin(authorization: str = Header(default="")):
    token = authorization[7:] if authorization.startswith("Bearer ") else ""
    user = verify_token(token)
    if not user:
        raise HTTPException(status_code=401, detail="Authority login required")
    return user


@app.on_event("startup")
def startup():
    init_db()


@app.get("/")
def home():
    return {"project": "LandGuard NER", "status": "running",
            "endpoints": ["/predict", "/explain", "/risk-map", "/alerts",
                          "/login", "/send-alert", "/docs"]}


@app.post("/login")
def login(body: LoginBody):
    if not check_credentials(body.username, body.password):
        time.sleep(1)  # slows down password guessing
        raise HTTPException(status_code=401, detail="Invalid username or password")
    return {"token": make_token(body.username), "user": body.username}


@app.get("/me")
def me(user: str = Depends(require_admin)):
    return {"user": user}


@app.get("/predict")
def predict(lat: float = Query(..., ge=20, le=30),
            lon: float = Query(..., ge=86, le=98)):
    risk = get_risk(lat, lon)
    if "error" in risk:
        raise HTTPException(status_code=503, detail=risk["error"])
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
def alerts(limit: int = Query(50, ge=1, le=200)):
    return get_alerts(limit)


@app.post("/send-alert")
def send_alert_endpoint(body: AlertBody, user: str = Depends(require_admin)):
    """Authority only. The risk is computed on the server, never trusted from the browser."""
    risk = get_risk(body.lat, body.lon)
    if "error" in risk:
        raise HTTPException(status_code=503, detail=risk["error"])

    if body.simulated_rain is not None:
        score, level = compute_score(risk["model_probability"], body.simulated_rain, 0)
        score = round(score, 3)
        location = f"{body.name} (simulated)"
        rain_3d, forecast, test = body.simulated_rain, 0, True
    else:
        level, score = risk["level"], risk["risk_score"]
        location = body.name
        rain_3d = risk["features"]["rain_3d"]
        forecast, test = risk["forecast_rain_3d_mm"], False

    if level not in ("Medium", "High"):
        raise HTTPException(status_code=400,
                            detail=f"Risk is {level}. Alerts are sent only for Medium/High.")

    save_alert(location, body.lat, body.lon, level, score, rain_3d, forecast)
    results = send_alert(location, level, score, forecast if not test else rain_3d,
                         test=test)
    return {"level": level, "risk_score": score,
            "telegram": {lang: {"ok": ok, "info": info}
                         for lang, (ok, info) in results.items()}}