import pandas as pd

d = pd.read_csv("data/processed/dataset.csv")
print(d.groupby("label")[["rain_1d", "rain_3d", "rain_7d", "elevation", "slope"]].mean().round(2))
print()
print("Rain_7d = 0 percentage:")
print(d.groupby("label")["rain_7d"].apply(lambda s: round((s == 0).mean() * 100, 1)))