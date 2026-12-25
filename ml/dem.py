import csv
import gzip
import math
import os
import threading
from functools import lru_cache

import numpy as np
import requests

DEM_DIR = "data/dem"
BASE_URL = "https://s3.amazonaws.com/elevation-tiles-prod/skadi"
TILE_SIZE = 3601            # SRTM 1 arc-second: 3601 x 3601 samples per 1 degree tile
CELL_M = 30.87              # metres per arc-second of latitude
VOID = -32768

_tile_lock = threading.Lock()
_point_cache = {}


def _load_precomputed(path="data/city_terrain.csv"):
    """Terrain values of the 10 dashboard cities, so their DEM tiles are not needed."""
    table = {}
    if os.path.exists(path):
        with open(path, newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                key = (round(float(row["lat"]), 5), round(float(row["lon"]), 5))
                table[key] = (float(row["elevation"]), float(row["slope"]))
    return table


_PRECOMPUTED = _load_precomputed()


def tile_name(lat, lon):
    la, lo = math.floor(lat), math.floor(lon)
    ns = "N" if la >= 0 else "S"
    ew = "E" if lo >= 0 else "W"
    return f"{ns}{abs(la):02d}{ew}{abs(lo):03d}", la, lo


def _download(name, path):
    url = f"{BASE_URL}/{name[:3]}/{name}.hgt.gz"
    tmp = path + ".part"
    last_error = None
    for _ in range(3):
        try:
            with requests.get(url, stream=True, timeout=60) as r:
                r.raise_for_status()
                with open(tmp, "wb") as f:
                    for chunk in r.iter_content(chunk_size=1 << 20):
                        f.write(chunk)
            os.replace(tmp, path)
            return True
        except Exception as e:
            last_error = e
    print(f"DEM tile {name} download failed: {last_error}")
    return False


@lru_cache(maxsize=4)
def _load_tile(name):
    """Returns the tile as a float array (rows run north to south), or None."""
    os.makedirs(DEM_DIR, exist_ok=True)
    path = os.path.join(DEM_DIR, f"{name}.hgt.gz")
    if not os.path.exists(path) and not _download(name, path):
        return None
    try:
        with gzip.open(path, "rb") as f:
            raw = f.read()
        arr = np.frombuffer(raw, dtype=">i2")
        if arr.size != TILE_SIZE * TILE_SIZE:
            return None
        arr = arr.reshape(TILE_SIZE, TILE_SIZE).astype(np.float32)
        arr[arr == VOID] = np.nan
        return arr
    except Exception as e:
        print(f"DEM tile {name} unreadable: {e}")
        return None


def load_tile(name):
    with _tile_lock:            # one thread loads or downloads a tile at a time
        return _load_tile(name)


def _compute(lat, lon):
    name, la, lo = tile_name(lat, lon)
    tile = load_tile(name)
    if tile is None:
        return None, None

    row = int(round((la + 1 - lat) * (TILE_SIZE - 1)))
    col = int(round((lon - lo) * (TILE_SIZE - 1)))
    rows = np.clip([row - 1, row, row + 1], 0, TILE_SIZE - 1)
    cols = np.clip([col - 1, col, col + 1], 0, TILE_SIZE - 1)
    w = tile[np.ix_(rows, cols)]           # 3 x 3 window: a b c / d e f / g h i

    if np.isnan(w).all():
        return None, None
    w = np.where(np.isnan(w), np.nanmedian(w), w)   # fill small voids

    dy = CELL_M
    dx = CELL_M * math.cos(math.radians(lat))
    a, b, c = w[0]
    d, e, f = w[1]
    g, h, i = w[2]
    dzdx = ((c + 2 * f + i) - (a + 2 * d + g)) / (8 * dx)
    dzdy = ((g + 2 * h + i) - (a + 2 * b + c)) / (8 * dy)
    slope = math.degrees(math.atan(math.hypot(dzdx, dzdy)))
    return float(e), float(slope)


def get_elevation_slope(lat, lon):
    """Elevation (m) and slope (degrees, Horn's method, ~30 m) at a point.
    Returns (None, None) if no DEM data is available."""
    key = (round(lat, 5), round(lon, 5))
    if key in _PRECOMPUTED:
        return _PRECOMPUTED[key]
    if key in _point_cache:
        return _point_cache[key]
    result = _compute(lat, lon)
    if result[0] is not None:
        _point_cache[key] = result
    return result


if __name__ == "__main__":
    for name, (la, lo) in {"Gangtok": (27.33, 88.61),
                           "Guwahati": (26.14, 91.74),
                           "Shillong": (25.57, 91.88)}.items():
        elev, slope = get_elevation_slope(la, lo)
        print(name, "elevation:", None if elev is None else round(elev, 1),
              "slope:", None if slope is None else round(slope, 2))