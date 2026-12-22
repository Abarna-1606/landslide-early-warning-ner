from alerts.telegram_alert import send_alert
from backend.db import init_db, recent_alert_levels, save_alert

DEDUPE_HOURS = 6
RANK = {"Low": 0, "Medium": 1, "High": 2}


def should_send(location, level, hours=DEDUPE_HOURS):
    """Send only if no alert of the same or higher level was sent recently."""
    if level not in ("Medium", "High"):
        return False
    recent = recent_alert_levels(location, hours)
    if not recent:
        return True
    return max(RANK.get(x, 0) for x in recent) < RANK[level]


def run_auto_alerts(risks, test=False):
    """risks: list of dicts with name, lat, lon, level, risk_score, rain_3d, forecast.
    Returns a list of (name, level, telegram_results) for alerts actually sent."""
    sent = []
    for r in risks:
        if not should_send(r["name"], r["level"]):
            continue
        save_alert(r["name"], r["lat"], r["lon"], r["level"], r["risk_score"],
                   r.get("rain_3d", 0), r["forecast"])
        res = send_alert(r["name"], r["level"], r["risk_score"], r["forecast"],
                         test=test)
        sent.append((r["name"], r["level"], res))
    return sent


if __name__ == "__main__":
    # Safe test: one simulated High-risk city, sent as a [TEST] message.
    init_db()
    fake = [{"name": "Auto-alert test (simulated)", "lat": 27.33, "lon": 88.61,
             "level": "High", "risk_score": 0.9, "rain_3d": 130, "forecast": 130}]
    print("Run 1:", run_auto_alerts(fake, test=True))
    print("Run 2 (should be empty, deduped):", run_auto_alerts(fake, test=True))