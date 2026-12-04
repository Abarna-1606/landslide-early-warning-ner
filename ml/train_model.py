import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, roc_auc_score
from xgboost import XGBClassifier

FEATURES = ["latitude", "longitude", "elevation", "slope", "rain_1d", "rain_3d", "rain_7d"]

data = pd.read_csv("data/processed/dataset.csv")
X = data[FEATURES]
y = data["label"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

models = {
    "RandomForest": RandomForestClassifier(n_estimators=200, random_state=42),
    "XGBoost": XGBClassifier(n_estimators=200, max_depth=4, learning_rate=0.1,
                             eval_metric="logloss", random_state=42),
}

results = {}
for name, m in models.items():
    m.fit(X_train, y_train)
    pred = m.predict(X_test)
    prob = m.predict_proba(X_test)[:, 1]
    results[name] = {
        "model": m,
        "accuracy": accuracy_score(y_test, pred),
        "precision": precision_score(y_test, pred),
        "recall": recall_score(y_test, pred),
        "roc_auc": roc_auc_score(y_test, prob),
    }
    print(f"\n{name}")
    for k in ["accuracy", "precision", "recall", "roc_auc"]:
        print(f"  {k}: {results[name][k]:.3f}")

best = max(results, key=lambda k: results[k]["roc_auc"])
print("\nBest model:", best)
joblib.dump(results[best]["model"], "ml/model.pkl")
joblib.dump(FEATURES, "ml/features.pkl")
print("Saved: ml/model.pkl")