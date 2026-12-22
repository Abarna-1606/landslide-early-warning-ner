import sqlite3
from datetime import datetime, timedelta

DB = "alerts.db"


def init_db():
    con = sqlite3.connect(DB)
    con.execute("""
        CREATE TABLE IF NOT EXISTS alerts (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            time TEXT,
            location TEXT,
            lat REAL,
            lon REAL,
            level TEXT,
            risk_score REAL,
            rain_3d REAL,
            forecast_3d REAL
        )
    """)
    con.commit()
    con.close()


def save_alert(location, lat, lon, level, risk_score, rain_3d, forecast_3d):
    con = sqlite3.connect(DB)
    con.execute(
        "INSERT INTO alerts (time, location, lat, lon, level, risk_score, rain_3d, forecast_3d) "
        "VALUES (?,?,?,?,?,?,?,?)",
        (datetime.now().strftime("%Y-%m-%d %H:%M:%S"), location, lat, lon,
         level, risk_score, rain_3d, forecast_3d))
    con.commit()
    con.close()


def get_alerts(limit=50):
    con = sqlite3.connect(DB)
    con.row_factory = sqlite3.Row
    rows = con.execute(
        "SELECT * FROM alerts ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
    con.close()
    return [dict(r) for r in rows]


def recent_alert_levels(location, hours=6):
    """Levels of alerts saved for this location in the last `hours` hours."""
    cutoff = (datetime.now() - timedelta(hours=hours)).strftime("%Y-%m-%d %H:%M:%S")
    con = sqlite3.connect(DB)
    rows = con.execute(
        "SELECT level FROM alerts WHERE location = ? AND time >= ?",
        (location, cutoff)).fetchall()
    con.close()
    return [r[0] for r in rows]