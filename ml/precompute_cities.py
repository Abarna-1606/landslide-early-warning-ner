import pandas as pd

from ml.dem import get_elevation_slope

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

rows = []
for name, (lat, lon) in LOCATIONS.items():
    elev, slope = get_elevation_slope(lat, lon)
    if elev is None or slope is None:
        print("Skipped (no DEM data):", name)
        continue
    rows.append({"name": name, "lat": lat, "lon": lon,
                 "elevation": round(elev, 1), "slope": round(slope, 2)})

df = pd.DataFrame(rows)
df.to_csv("data/city_terrain.csv", index=False)
print(df)