import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

df = pd.read_csv("docs/validation.csv")
df["date"] = pd.to_datetime(df["date"])

# Split by event location pair (event + its control share lat/lon), not by row
pairs = df[["lat", "lon"]].drop_duplicates().reset_index(drop=True)
rng = np.random.RandomState(42)
idx = rng.permutation(len(pairs))
half = len(pairs) // 2
tune_pairs = pairs.iloc[idx[:half]]
test_pairs = pairs.iloc[idx[half:]]

key = lambda d: d["lat"].round(5).astype(str) + "_" + d["lon"].round(5).astype(str)
df["key"] = key(df)
tune = df[df["key"].isin(key(tune_pairs))]
test = df[df["key"].isin(key(test_pairs))]
print("Tune rows:", len(tune), "| Test rows:", len(test))


def rates(d, threshold):
    ev = d[d["label"] == 1]
    ct = d[d["label"] == 0]
    hit = (ev["score_full"] >= threshold).mean() * 100
    fa = (ct["score_full"] >= threshold).mean() * 100
    return hit, fa


# Medium threshold: maximise Youden's J on the tune set
best_t, best_j = 0.5, -1
for t in np.arange(0.30, 0.90, 0.01):
    hit, fa = rates(tune, t)
    j = hit - fa
    if j > best_j:
        best_j, best_t = j, t

h0, f0 = rates(test, 0.50)
h1, f1 = rates(test, best_t)
print(f"\nCurrent Medium threshold 0.50 -> test hit {h0:.1f}%, false alarm {f0:.1f}%")
print(f"Tuned Medium threshold {best_t:.2f} -> test hit {h1:.1f}%, false alarm {f1:.1f}%")
print(f"Test ROC-AUC (threshold independent): {roc_auc_score(test['label'], test['score_full']):.3f}")

summary = (
    f"Threshold tuning (tuned on half of the held-out pairs, reported on the other half)\n"
    f"Medium threshold 0.50 (current): hit {h0:.1f}%, false alarm {f0:.1f}%\n"
    f"Medium threshold {best_t:.2f} (tuned): hit {h1:.1f}%, false alarm {f1:.1f}%\n"
)
with open("docs/threshold_tuning.txt", "w", encoding="utf-8") as f:
    f.write(summary)