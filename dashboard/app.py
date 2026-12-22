import hmac
import os
import sys
from concurrent.futures import ThreadPoolExecutor

# Add project root to path so that ml, backend and alerts packages can be imported
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)

import folium
import pandas as pd
import streamlit as st
from dotenv import load_dotenv
from streamlit_folium import st_folium

from backend.auto_alerts import DEDUPE_HOURS, run_auto_alerts
from backend.db import init_db, save_alert, get_alerts
from ml.predict import get_risk, compute_score
from ml.explain import explain_location
from alerts.telegram_alert import send_alert

load_dotenv(override=True)

st.set_page_config(page_title="LandGuard NER", page_icon="⛰️", layout="wide")
init_db()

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
COLORS = {"Low": "green", "Medium": "orange", "High": "red", "Unknown": "gray"}
EMOJI = {"Low": "🟢", "Medium": "🟡", "High": "🔴", "Unknown": "⚪"}


# ---------- authentication ----------
def get_secret(key):
    """Read a value from .env (local) or Streamlit secrets (deployed)."""
    value = os.getenv(key)
    if value:
        return value
    try:
        return st.secrets[key]
    except Exception:
        return None


def check_login(username, password):
    admin_user = get_secret("ADMIN_USER")
    admin_pass = get_secret("ADMIN_PASSWORD")
    if not admin_user or not admin_pass:
        return False
    user_ok = hmac.compare_digest(username.encode(), str(admin_user).encode())
    pass_ok = hmac.compare_digest(password.encode(), str(admin_pass).encode())
    return user_ok and pass_ok


if "is_admin" not in st.session_state:
    st.session_state.is_admin = False
if "entered" not in st.session_state:
    st.session_state.entered = False


def show_login_page():
    """Full-page login screen. Stops the script until the user continues."""
    _, mid, _ = st.columns([1, 1.2, 1])
    with mid:
        st.markdown("<h1 style='text-align:center'>⛰️ LandGuard NER</h1>",
                    unsafe_allow_html=True)
        st.markdown(
            "<p style='text-align:center'>AI-Based Early Warning and Landslide "
            "Risk Monitoring System for North Eastern India</p>",
            unsafe_allow_html=True)
        st.divider()
        st.subheader("Authority login")
        with st.form("login_form"):
            user_in = st.text_input("Username")
            pass_in = st.text_input("Password", type="password")
            submitted = st.form_submit_button("Login", use_container_width=True)
        if submitted:
            if check_login(user_in, pass_in):
                st.session_state.is_admin = True
                st.session_state.entered = True
                st.rerun()
            else:
                st.error("Invalid username or password.")
        st.markdown("<p style='text-align:center'>or</p>", unsafe_allow_html=True)
        if st.button("Continue as public viewer", use_container_width=True):
            st.session_state.is_admin = False
            st.session_state.entered = True
            st.rerun()
        st.caption("Public viewers can see risk maps and simulations. "
                   "Only authorities can send alerts.")


if not st.session_state.entered:
    show_login_page()
    st.stop()


# ---------- cached data (reduces API calls) ----------
@st.cache_data(ttl=600, show_spinner=False)
def cached_risk(lat, lon):
    return get_risk(lat, lon)


@st.cache_data(ttl=600, show_spinner=False)
def cached_explain(lat, lon):
    return explain_location(lat, lon)


@st.cache_data(ttl=600, show_spinner=False)
def all_risks(demo_rain=None):
    def one(item):
        name, (la, lo) = item
        r = cached_risk(la, lo)
        if "error" in r:
            return {"name": name, "lat": la, "lon": lo, "level": "Unknown",
                    "risk_score": None, "forecast": None, "rain_3d": None}
        if demo_rain is not None:
            score, level = compute_score(r["model_probability"], demo_rain, 0)
            return {"name": name, "lat": la, "lon": lo, "level": level,
                    "risk_score": round(score, 3), "forecast": demo_rain,
                    "rain_3d": demo_rain}
        return {"name": name, "lat": la, "lon": lo, "level": r["level"],
                "risk_score": r["risk_score"], "forecast": r["forecast_rain_3d_mm"],
                "rain_3d": r["features"]["rain_3d"]}
    with ThreadPoolExecutor(max_workers=4) as ex:
        return list(ex.map(one, LOCATIONS.items()))


is_admin = st.session_state.is_admin

# ---------- header ----------
st.title("⛰️ LandGuard NER")
st.caption("AI-Based Early Warning and Landslide Risk Monitoring System "
           "for North Eastern India")

# ---------- sidebar: location ----------
st.sidebar.header("Location")
mode = st.sidebar.radio("Select by", ["City", "Custom lat/lon"])
if mode == "City":
    city = st.sidebar.selectbox("City", list(LOCATIONS.keys()), index=2)
    lat, lon = LOCATIONS[city]
else:
    city = "Custom location"
    lat = st.sidebar.number_input("Latitude", 20.0, 30.0, 27.33, step=0.01)
    lon = st.sidebar.number_input("Longitude", 86.0, 98.0, 88.61, step=0.01)

demo = st.sidebar.checkbox("Demo mode (simulate heavy rain)")
demo_rain = (st.sidebar.slider("Simulated 3-day rainfall (mm)", 0, 300, 120, step=10)
             if demo else None)

if st.sidebar.button("🔄 Refresh live data"):
    st.cache_data.clear()
    st.rerun()

# ---------- sidebar: session ----------
st.sidebar.divider()
auto_alert = False
if is_admin:
    st.sidebar.success("Logged in as authority")
    auto_alert = st.sidebar.checkbox(
        f"Auto-send alerts (Medium/High, {DEDUPE_HOURS}-hour dedupe)",
        help="Sends Telegram alerts automatically for live Medium/High risk. "
             "Disabled in demo mode.")
    if st.sidebar.button("Logout"):
        st.session_state.is_admin = False
        st.session_state.entered = False
        st.rerun()
else:
    st.sidebar.info("Viewing as public viewer")
    if st.sidebar.button("Authority login"):
        st.session_state.entered = False
        st.rerun()

tab_map, tab_loc, tab_whatif, tab_alerts = st.tabs(
    ["🗺️ Risk Map", "📍 Location Detail", "🌧️ What-if Simulation", "🚨 Alert History"])

# ---------- Tab 1: map ----------
with tab_map:
    with st.spinner("Fetching live weather data (10 to 20 seconds)..."):
        risks = all_risks(demo_rain)
    if demo_rain is not None:
        st.warning(f"DEMO MODE: simulated {demo_rain} mm rainfall. Not live data.")

    # Automatic alerts: live data only, authority only, deduplicated in the database
    if is_admin and auto_alert:
        if demo_rain is not None:
            st.info("Auto alerts are disabled in demo mode.")
        else:
            sent = run_auto_alerts(risks)
            if sent:
                for name, level, res in sent:
                    ok = all(v[0] for v in res.values())
                    (st.success if ok else st.error)(
                        f"Auto alert sent: {name} ({level})" if ok
                        else f"Auto alert for {name} ({level}) failed: {res}")
            else:
                st.caption("Auto alerts on: no new Medium/High alerts to send.")

    counts = pd.Series([r["level"] for r in risks]).value_counts()
    c1, c2, c3 = st.columns(3)
    c1.metric("🟢 Low", int(counts.get("Low", 0)))
    c2.metric("🟡 Medium", int(counts.get("Medium", 0)))
    c3.metric("🔴 High", int(counts.get("High", 0)))

    m = folium.Map(location=[25.8, 92.0], zoom_start=7)
    for r in risks:
        score = "n/a" if r["risk_score"] is None else r["risk_score"]
        folium.CircleMarker(
            location=[r["lat"], r["lon"]], radius=14,
            color=COLORS[r["level"]], fill=True, fill_opacity=0.7,
            tooltip=f"{r['name']}: {r['level']} (score {score}, "
                    f"forecast {r['forecast']} mm)",
        ).add_to(m)
    st_folium(m, height=500, width=None, returned_objects=[])

    table = pd.DataFrame(risks)[["name", "level", "risk_score", "forecast"]]
    table.columns = ["City", "Level", "Risk score", "3-day forecast (mm)"]
    st.dataframe(table, width="stretch", hide_index=True)

# ---------- Tab 2: location detail ----------
with tab_loc:
    st.subheader(f"{city} ({lat}, {lon})")
    risk = cached_risk(lat, lon)
    if "error" in risk:
        st.error("Weather data is unavailable. Please try refreshing in a moment.")
    else:
        lvl = risk["level"]
        a, b, c = st.columns(3)
        a.metric("Risk level", f"{EMOJI[lvl]} {lvl}")
        b.metric("Risk score", risk["risk_score"])
        c.metric("Terrain susceptibility", risk["model_probability"])

        f = risk["features"]
        d, e, g, h = st.columns(4)
        d.metric("Elevation (m)", f["elevation"])
        e.metric("Slope (deg)", f["slope"])
        g.metric("Past 3-day rain (mm)", f["rain_3d"])
        h.metric("Forecast 3-day rain (mm)", risk["forecast_rain_3d_mm"])

        if lvl in ("Medium", "High"):
            if is_admin:
                if st.button("Save and send Telegram alert"):
                    save_alert(city, lat, lon, lvl, risk["risk_score"],
                               f["rain_3d"], risk["forecast_rain_3d_mm"])
                    res = send_alert(city, lvl, risk["risk_score"],
                                     risk["forecast_rain_3d_mm"])
                    st.success("Alert saved.")
                    for lang, (ok, info) in res.items():
                        (st.success if ok else st.error)(f"Telegram ({lang}): {info}")
            else:
                st.caption("🔒 Login as authority (sidebar) to send alerts.")

        st.markdown("### Why this risk? (Explainable AI)")
        ex = cached_explain(lat, lon)
        if "error" in ex:
            st.warning("Explanation is unavailable.")
        else:
            st.info(ex["summary"])
            for r in ex["reasons"]:
                st.write("• " + r["text"] + f"  (SHAP {r['shap']})")
            st.bar_chart(pd.DataFrame(
                {"Contribution": [ex["terrain_contribution"],
                                  ex["rainfall_contribution"]]},
                index=["Terrain", "Rainfall trigger"]))

        if os.path.exists("docs/shap_summary.png"):
            with st.expander("Global SHAP plot of the model"):
                st.image("docs/shap_summary.png")

# ---------- Tab 3: what-if ----------
with tab_whatif:
    st.subheader(f"What-if: how does {city} respond to heavier rainfall?")
    risk = cached_risk(lat, lon)
    if "error" in risk:
        st.error("Weather data is unavailable.")
    else:
        prob = risk["model_probability"]
        sim = st.slider("3-day rainfall (mm)", 0, 300, 50, step=5)
        score, level = compute_score(prob, sim, 0)
        x, y = st.columns(2)
        x.metric("Simulated risk level", f"{EMOJI[level]} {level}")
        y.metric("Simulated risk score", round(score, 3))

        if level == "High":
            st.error("HIGH risk: an evacuation alert should be issued.")
        elif level == "Medium":
            st.warning("MEDIUM risk: stay alert and monitor conditions.")
        else:
            st.success("LOW risk.")

        if level in ("Medium", "High"):
            if is_admin:
                if st.button("📲 Send simulated alert (Telegram test)"):
                    save_alert(f"{city} (simulated)", lat, lon, level,
                               round(score, 3), sim, 0)
                    res = send_alert(f"{city} (simulated)", level, round(score, 3),
                                     sim, test=True)
                    st.success("Simulated alert saved to Alert History.")
                    for lang, (ok, info) in res.items():
                        (st.success if ok else st.error)(f"Telegram ({lang}): {info}")
            else:
                st.caption("🔒 Login as authority (sidebar) to send alerts.")
        else:
            st.caption("Alerts are sent only for Medium/High risk.")

        curve = pd.DataFrame(
            {"Risk score": [compute_score(prob, r, 0)[0] for r in range(0, 301, 10)]},
            index=list(range(0, 301, 10)))
        curve.index.name = "3-day rainfall (mm)"
        st.line_chart(curve)
        st.caption("Risk score = 0.4 x terrain susceptibility + 0.6 x rainfall trigger. "
                   "High >= 0.65, Medium >= 0.50. (What-if uses the 3-day rainfall only.)")

# ---------- Tab 4: alerts ----------
with tab_alerts:
    st.subheader("Alert history")
    rows = get_alerts(100)
    if rows:
        st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
    else:
        st.info("No alerts yet. Alerts are saved only for Medium/High risk.")