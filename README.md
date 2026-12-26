# LandGuard NER

**Live demo:** https://landslide-warning-ner.streamlit.app

**AI-Based Early Warning and Landslide Risk Monitoring System for the North Eastern Region of India**
(Problem statement SIH26001, college project)

LandGuard NER combines a machine-learning terrain susceptibility model with a live rainfall trigger to classify landslide risk as **Low, Medium or High** for any location in North East India. It explains every result, shows it on a dashboard, and lets authorised users send alerts in English and Hindi over Telegram.

> **Status: working prototype.** It runs end to end, but the validation results below show only moderate predictive skill. It is not a certified warning system and must not be used for real evacuation decisions.

---

## Features

- Live risk for 10 NER cities and for any custom latitude/longitude (lat 20 to 30, lon 86 to 98)
- Terrain susceptibility from a gradient-boosted model on SRTM 30 m elevation and slope
- Rainfall trigger from live Open-Meteo data: 3-day rain, forecast, and 14-day / 30-day antecedent rain
- Explainable AI: SHAP reasons and a terrain vs rainfall contribution chart
- What-if simulation and a demo mode (simulated heavy rain, clearly labelled as not live data)
- Authority login: the public can view maps; only authorities can send alerts
- Telegram alerts in English and Hindi, with optional automatic alerts (6-hour de-duplication in SQLite)
- Read-only FastAPI REST API with Swagger docs
- Validation on held-out NASA landslide events

## Architecture

```
Open-Meteo (rainfall, forecast)      SRTM 30 m DEM tiles (elevation, slope)
              \                              /
               v                            v
          ml/predict.py  ->  XGBoost terrain model  ->  risk score + level
               |                                              |
        ml/explain.py (SHAP)                                  |
               |                                              |
   +-----------+--------------------+            +------------+-----------+
   |                                |            |                        |
Streamlit dashboard          FastAPI (read-only)  SQLite alerts.db   Telegram alerts
dashboard/app.py             backend/main.py      backend/db.py      alerts/telegram_alert.py
```

The Streamlit dashboard is the main user interface. It calls the Python functions in `ml/` directly. The FastAPI service exposes the same functions as a read-only REST API, so other clients (for example a mobile app) can use them later.

### Risk score

```
rainfall_factor = min(1, 0.6 * max(rain_3d, forecast_3d)/100 + 0.25 * rain_14d/200 + 0.15 * rain_30d/400)
risk_score      = 0.4 * terrain_susceptibility + 0.6 * rainfall_factor
High >= 0.65   |   Medium >= 0.50   |   Low < 0.50
```

The weights and thresholds are set by the authors, not learned from data. Because terrain contributes at most 0.4, a very flat area (such as Guwahati) stays at Medium even in extreme rain, while steep hill areas can reach High.

## The 8 modules

| # | Module | Files |
|---|---|---|
| 1 | Data acquisition (NASA catalog, Open-Meteo) | `ml/data_acquisition.py` |
| 2 | Preprocessing and feature engineering | `ml/feature_engineering.py`, `ml/dem.py`, `ml/build_dataset_dem.py` |
| 3 | Landslide susceptibility model | `ml/train_model.py`, `ml/model.pkl` |
| 4 | Early warning prediction | `ml/predict.py` |
| 5 | Explainable AI (SHAP) | `ml/explain.py` |
| 6 | Backend API and database | `backend/main.py`, `backend/db.py` |
| 7 | Dashboard | `dashboard/app.py` |
| 8 | Alerts and notifications | `alerts/telegram_alert.py`, `backend/auto_alerts.py` |

Additional: validation (`ml/validation.py`), threshold tuning experiment (`ml/tune_thresholds.py`).

## Screenshots

**Login (authority or public viewer)**
![Login](docs/screenshots/st_login.png)

**Risk map, live data**
![Risk map](docs/screenshots/st_risk_map.png)
![Risk table](docs/screenshots/st_risk_table.png)

**Demo mode, simulated 120 mm rainfall (not live data)**
![Demo map](docs/screenshots/st_risk_map_demo.png)
![Demo table](docs/screenshots/st_risk_table_demo.png)

**Location detail with explainable AI**
![Location detail](docs/screenshots/st_location_detail.png)
![Terrain vs rainfall](docs/screenshots/st_terrain_vs_rainfall.png)

**What-if simulation and alert**
![What-if](docs/screenshots/st_whatif_alert.png)
![What-if alert sent](docs/screenshots/st_whatif_alert_2.png)

**Alert history**
![Alert history](docs/screenshots/st_alert_history.png)

**Telegram alert (English and Hindi)**
![Telegram](docs/screenshots/telegram_alert.png)

**REST API (Swagger)**
![Swagger](docs/screenshots/swagger_docs.png)

**Validation summary**
![Validation](docs/screenshots/validation_table.png)

## Data

| Data | Source | Use |
|---|---|---|
| Landslide events | NASA Global Landslide Catalog (664 NER records, catalog ends 2016) | Positive samples and validation |
| Elevation and slope | SRTM 1 arc-second (30 m) tiles from the AWS terrain tiles | Terrain features |
| Rainfall (history and forecast) | Open-Meteo | Rainfall trigger and validation |

**Training set:** 744 rows (372 landslide, 372 non-landslide). Landslide points come from NASA rows 0 to 449 with elevation of at least 100 m. Non-landslide points are random NER points, at least 5 km from any catalogued landslide, **matched to the landslide elevation distribution** so that elevation alone cannot separate the classes. NASA rows 450 onwards are held out and used only for validation.

## Results

### Terrain model (elevation and slope only)

5-fold cross-validated ROC-AUC is about **0.60** (XGBoost 0.602, Random Forest 0.619). Terrain alone is a weak predictor once negatives are elevation-matched. Slope is constrained to be monotonic (steeper terrain cannot lower susceptibility). The final model is XGBoost.

### Validation on 100 held-out landslide events

For each event, the system scores the event date and a control date 45 days earlier at the same location (also in the monsoon season, which makes the task hard).

| Metric | 3-day rain only | 3d + 14d + 30d rain (current) |
|---|---|---|
| Hit rate (Medium or High at event) | 60% | 88% |
| High at event | 43% | 62% |
| False alarm (Medium or High at control) | 36% | 61% |
| ROC-AUC (event vs control) | 0.652 | 0.659 |

Adding antecedent rainfall raised the hit rate but also the false alarm rate; the gain in discrimination (AUC) is marginal. Terrain susceptibility is the same for event and control, so on its own it gives AUC 0.500 on this test by construction.

### Threshold tuning experiment

The Medium threshold was tuned on half of the held-out event pairs and tested on the other half.

| Medium threshold | Test hit rate | Test false alarm |
|---|---|---|
| 0.50 (kept) | 90% | 58% |
| 0.60 (tuned) | 70% | 48% |

The tuned threshold lowered false alarms but cut the hit rate more, so the original thresholds were kept. Test ROC-AUC was 0.65. With 50 test pairs these numbers are noisy.

## Setup

Requires Python 3.10 or newer and an internet connection.

```bash
git clone https://github.com/Abarna-1606/landslide-early-warning-ner.git
cd landslide-early-warning-ner
python -m venv venv
venv\Scripts\activate          # Windows
source venv/bin/activate       # Linux or Mac (use instead of the line above)
pip install -r requirements.txt
```

Create a `.env` file in the project root (see `.env.example`). Never commit it.

```
TELEGRAM_BOT_TOKEN=your_bot_token
TELEGRAM_CHAT_ID=your_chat_id
ADMIN_USER=admin
ADMIN_PASSWORD=choose_a_password
```

Telegram: create a bot with @BotFather, send it a message, then read your chat id from `https://api.telegram.org/bot<TOKEN>/getUpdates`. Telegram and login are optional; without them the dashboard works as a public viewer.

### Run

```bash
streamlit run dashboard/app.py              # dashboard at http://localhost:8501
uvicorn backend.main:app --reload           # API docs at http://127.0.0.1:8000/docs
```

**First run note:** SRTM DEM tiles (about 19 MB each) are downloaded on demand into `data/dem/` and cached (the folder is not in the repository). The first request for a new area can take 10 to 30 seconds.

### Reproduce training and validation

```bash
python -m ml.build_dataset_dem      # builds data/processed/dataset.csv from DEM tiles
python -m ml.train_model            # trains and saves ml/model.pkl
python -m ml.predict                # quick check on 3 cities
python -m ml.validation             # held-out validation (calls Open-Meteo, takes minutes)
python ml/tune_thresholds.py        # threshold experiment (uses docs/validation.csv)
```

## Deployment

The dashboard is deployed on Streamlit Community Cloud (HTTPS) from `dashboard/app.py`. Secrets (`TELEGRAM_BOT_TOKEN`, `TELEGRAM_CHAT_ID`, `ADMIN_USER`, `ADMIN_PASSWORD`) are set in the app settings, not in the repository. Terrain values of the 10 dashboard cities are precomputed in `data/city_terrain.csv` so the map loads without DEM downloads.

## Improvements made during development

| Version | Change |
|---|---|
| v1 | End-to-end prototype with approximate 1 km slope from Open-Meteo elevation |
| v2 | Authority login, validation on held-out events, 14-day and 30-day antecedent rainfall, automatic alerts with SQL de-duplication |
| v3 | SRTM 30 m DEM slope, larger dataset (454 to 744 rows), elevation-matched negatives, validation on a clean held-out split, threshold tuning experiment, deployment on Streamlit Community Cloud |

## Limitations

- The terrain model is weak (cross-validated AUC about 0.60). NASA events are biased toward places where people live and report them, so the data does not describe terrain risk cleanly.
- Overall validation AUC is about 0.66 and the false alarm rate is high (61% at the control dates). It is a prototype, not production ready.
- The score weights (0.4 / 0.6, 14d / 30d mix) and thresholds are expert-set and not learned. Validation controls are 45 days earlier at the same place, which is itself a rainy period.
- The NASA catalog ends in 2016, so recent events are missing.
- No soil moisture, land cover, geology or ground sensors; only satellite-derived and API data are used.
- One shared admin account, password kept in `.env` or Streamlit secrets, no hashing, and no rate limiting on login. The deployed app uses HTTPS, but a real deployment needs proper authentication.
- The dashboard has no automatic scheduler; automatic alerts run only while an authority is logged in with the dashboard open. They are off by default.
- Hindi alert text should be reviewed by native speakers and local authorities before any real use.
- Data comes from free APIs (Open-Meteo) with rate limits.
- Alert history is stored in a temporary SQLite file on the hosting server, so it resets when the app restarts.
- The free hosting tier puts the app to sleep after inactivity, so the first load can take some time.
- For a custom latitude/longitude outside the 10 cities, the first request downloads a DEM tile (about 19 MB), which takes 10 to 30 seconds.

## Future scope

- Soil moisture (SMAP), land cover and geology layers; a larger and better curated landslide inventory
- Learn the score weights and thresholds from data with proper cross-validation
- Rain gauge and soil moisture sensors (MQTT) for local ground truth
- Alerts in Assamese, Bengali, Nepali, Khasi and Mizo, plus SMS and WhatsApp
- Background scheduler for automatic alerts, hashed credentials and role-based access
- Mobile client using the REST API

## Tech stack

Python, pandas, NumPy, scikit-learn, XGBoost, SHAP, FastAPI, SQLite, Streamlit, Folium, Open-Meteo API, SRTM DEM, Telegram Bot API, Git and GitHub.

## Team

- Abarna M ([Abarna-1606](https://github.com/Abarna-1606))
- Hema ([hema5982](https://github.com/hema5982))

## License

MIT. See `LICENSE`.

## Acknowledgements

NASA Global Landslide Catalog (Kirschbaum et al.), Open-Meteo, SRTM and AWS terrain tiles.