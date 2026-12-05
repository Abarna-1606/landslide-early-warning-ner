import joblib
import shap
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

try:
    from ml.predict import get_risk
except ImportError:
    from predict import get_risk

model = joblib.load("ml/model.pkl")
FEATURES = joblib.load("ml/features.pkl")
explainer = shap.TreeExplainer(model)

NAMES = {"elevation": "Elevation", "slope": "Slope",
         "rain_1d": "1-day rainfall", "rain_3d": "3-day rainfall",
         "rain_7d": "7-day rainfall"}


def _shap_values(X):
    sv = explainer.shap_values(X)
    if isinstance(sv, list):      # RandomForest: [class0, class1]
        sv = sv[1]
    sv = np.array(sv)
    if sv.ndim == 3:
        sv = sv[:, :, 1]
    return sv


def save_summary_plot(path="docs/shap_summary.png"):
    """Global explanation: ella data-kum entha feature mukkiyam"""
    data = pd.read_csv("data/processed/dataset.csv")
    X = data[FEATURES]
    sv = _shap_values(X)
    plt.figure()
    shap.summary_plot(sv, X, show=False)
    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print("Saved:", path)


def explain_location(lat, lon):
    """Oru location-ku 'yen indha risk' nu reasons"""
    risk = get_risk(lat, lon)
    if "error" in risk:
        return risk

    feats = risk["features"]
    X = pd.DataFrame([feats])[FEATURES]
    sv = _shap_values(X)[0]

    reasons = []
    for f, v, s in zip(FEATURES, X.iloc[0].values, sv):
        direction = "increases" if s > 0 else "decreases"
        reasons.append({
            "feature": NAMES.get(f, f),
            "value": round(float(v), 2),
            "shap": round(float(s), 3),
            "text": f"{NAMES.get(f, f)} = {round(float(v), 1)} "
                    f"{direction} landslide susceptibility",
        })
    reasons.sort(key=lambda r: abs(r["shap"]), reverse=True)

    rain_now = max(feats["rain_3d"], risk["forecast_rain_3d_mm"])
    rain_part = round(0.6 * min(1.0, rain_now / 100.0), 3)
    terrain_part = round(0.4 * risk["model_probability"], 3)

    summary = (f"{risk['level']} risk: terrain contributes {terrain_part}, "
               f"rainfall trigger ({round(rain_now, 1)} mm) contributes {rain_part}.")

    return {
        "level": risk["level"],
        "risk_score": risk["risk_score"],
        "terrain_contribution": terrain_part,
        "rainfall_contribution": rain_part,
        "reasons": reasons,
        "summary": summary,
    }


if __name__ == "__main__":
    save_summary_plot()
    for name, (la, lo) in {"Gangtok": (27.33, 88.61),
                           "Guwahati": (26.14, 91.74)}.items():
        e = explain_location(la, lo)
        print("\n", name)
        print(" ", e["summary"])
        for r in e["reasons"]:
            print("  -", r["text"], f"(SHAP {r['shap']})")