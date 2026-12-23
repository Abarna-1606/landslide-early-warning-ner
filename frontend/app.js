const API = "http://127.0.0.1:8000";
const COLORS = { Low: "green", Medium: "orange", High: "red", Unknown: "gray" };

let cities = [];
let map;
let markerLayer;
let authToken = sessionStorage.getItem("lg_token");
let isAdmin = false;
let demoOn = false;
let demoRain = 120;
let appStarted = false;

const $ = (id) => document.getElementById(id);

function setText(id, text) {
  $(id).textContent = text;
}

function levelFor(score) {
  if (score >= 0.65) return "High";
  if (score >= 0.5) return "Medium";
  return "Low";
}

// Same formula as ml/predict.py compute_score (3-day rainfall only)
function whatIfScore(prob, rain) {
  return 0.4 * prob + 0.6 * Math.min(1, rain / 100);
}

async function getJSON(path) {
  const res = await fetch(API + path);
  if (!res.ok) throw new Error(path + " returned " + res.status);
  return res.json();
}

async function postJSON(path, body, withAuth) {
  const headers = { "Content-Type": "application/json" };
  if (withAuth && authToken) headers.Authorization = "Bearer " + authToken;
  const res = await fetch(API + path, {
    method: "POST",
    headers,
    body: JSON.stringify(body),
  });
  const data = await res.json().catch(() => ({}));
  if (!res.ok) {
    const err = new Error(typeof data.detail === "string" ? data.detail : "HTTP " + res.status);
    err.status = res.status;
    throw err;
  }
  return data;
}

// Current city, with demo-mode rainfall applied when demo mode is on
function viewOf(c) {
  if (demoOn && c.model_probability != null) {
    const s = whatIfScore(c.model_probability, demoRain);
    return { ...c, risk_score: Number(s.toFixed(3)), level: levelFor(s),
             forecast_rain_3d_mm: demoRain };
  }
  return c;
}

function selectedCity() {
  return cities[$("city-select").value];
}

// ---------- login and session ----------
function showLogin() {
  $("app").hidden = true;
  $("login-page").hidden = false;
  $("login-error").hidden = true;
}

function enterApp() {
  sessionStorage.setItem("lg_entered", "1");
  $("login-page").hidden = true;
  $("app").hidden = false;
  renderSession();
  if (!appStarted) {
    appStarted = true;
    startApp();
  } else {
    refreshViews();
  }
}

function logout() {
  authToken = null;
  isAdmin = false;
  sessionStorage.removeItem("lg_token");
  sessionStorage.removeItem("lg_entered");
  showLogin();
}

function renderSession() {
  const box = $("session-box");
  const btn = $("session-btn");
  if (isAdmin) {
    box.textContent = "Logged in as authority";
    box.className = "session admin";
    btn.textContent = "Logout";
  } else {
    box.textContent = "Viewing as public viewer";
    box.className = "session";
    btn.textContent = "Authority login";
  }
}

async function initLogin() {
  $("login-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    const err = $("login-error");
    err.hidden = true;
    try {
      const data = await postJSON("/login", {
        username: $("username").value,
        password: $("password").value,
      });
      authToken = data.token;
      sessionStorage.setItem("lg_token", authToken);
      isAdmin = true;
      $("password").value = "";
      enterApp();
    } catch (ex) {
      err.textContent = ex.message || "Login failed";
      err.hidden = false;
    }
  });

  $("public-btn").addEventListener("click", () => {
    authToken = null;
    isAdmin = false;
    sessionStorage.removeItem("lg_token");
    enterApp();
  });

  $("session-btn").addEventListener("click", logout);

  // Restore an earlier session after a page reload
  if (authToken) {
    try {
      const res = await fetch(API + "/me", { headers: { Authorization: "Bearer " + authToken } });
      if (res.ok) {
        isAdmin = true;
        enterApp();
        return;
      }
    } catch (e) { /* fall through to login page */ }
    authToken = null;
    sessionStorage.removeItem("lg_token");
  }
  if (sessionStorage.getItem("lg_entered")) {
    enterApp();
  } else {
    showLogin();
  }
}

// ---------- tabs ----------
function initTabs() {
  const buttons = document.querySelectorAll(".tab-btn");
  const panels = document.querySelectorAll(".tab-panel");
  buttons.forEach((btn) => {
    btn.addEventListener("click", () => {
      buttons.forEach((b) => b.classList.remove("active"));
      panels.forEach((p) => p.classList.remove("active"));
      btn.classList.add("active");
      $(btn.dataset.tab).classList.add("active");
      if (btn.dataset.tab === "tab-map" && map) {
        setTimeout(() => map.invalidateSize(), 50);
      }
      if (btn.dataset.tab === "tab-alerts") loadAlerts();
      if (btn.dataset.tab === "tab-whatif") updateWhatIf();
    });
  });
}

// ---------- map and table ----------
function initMap() {
  map = L.map("map").setView([25.8, 92.0], 7);
  L.tileLayer("https://tile.openstreetmap.org/{z}/{x}/{y}.png", {
    attribution: "&copy; OpenStreetMap contributors",
  }).addTo(map);
  markerLayer = L.layerGroup().addTo(map);
}

function drawRiskMap() {
  const counts = { Low: 0, Medium: 0, High: 0 };
  const tbody = document.querySelector("#risk-table tbody");
  tbody.innerHTML = "";
  markerLayer.clearLayers();

  cities.map(viewOf).forEach((c) => {
    if (counts[c.level] !== undefined) counts[c.level] += 1;
    L.circleMarker([c.lat, c.lon], {
      radius: 14,
      color: COLORS[c.level],
      fillColor: COLORS[c.level],
      fillOpacity: 0.7,
    })
      .addTo(markerLayer)
      .bindTooltip(`${c.name}: ${c.level} (score ${c.risk_score})`);

    const tr = document.createElement("tr");
    [c.name, c.level, c.risk_score ?? "n/a", c.forecast_rain_3d_mm ?? "n/a"].forEach(
      (val, i) => {
        const td = document.createElement("td");
        td.textContent = val;
        if (i === 1) td.className = "lvl-" + c.level;
        tr.appendChild(td);
      }
    );
    tbody.appendChild(tr);
  });

  setText("count-low", counts.Low);
  setText("count-medium", counts.Medium);
  setText("count-high", counts.High);

  const banner = $("demo-banner");
  banner.hidden = !demoOn;
  if (demoOn) banner.textContent = `DEMO MODE: simulated ${demoRain} mm rainfall. Not live data.`;
}

// ---------- alert sending (authority only) ----------
function alertButton(container, label, body, isSimulated) {
  container.innerHTML = "";
  if (!isAdmin) {
    const p = document.createElement("p");
    p.className = "note";
    p.textContent = "🔒 Login as authority (sidebar) to send alerts.";
    container.appendChild(p);
    return;
  }
  const btn = document.createElement("button");
  btn.className = "btn alert";
  btn.textContent = label;
  const out = document.createElement("div");
  btn.addEventListener("click", async () => {
    btn.disabled = true;
    out.innerHTML = "";
    try {
      const r = await postJSON("/send-alert", body(), true);
      const lines = [`Alert saved (${r.level}, score ${r.risk_score}).`];
      Object.entries(r.telegram).forEach(([lang, v]) =>
        lines.push(`Telegram (${lang}): ${v.ok ? "sent" : v.info}`));
      lines.forEach((t) => {
        const d = document.createElement("div");
        d.className = "ok";
        d.textContent = t;
        out.appendChild(d);
      });
    } catch (ex) {
      if (ex.status === 401) {
        logout();
        return;
      }
      const d = document.createElement("div");
      d.className = "error";
      d.textContent = ex.message;
      out.appendChild(d);
    } finally {
      btn.disabled = false;
    }
  });
  container.appendChild(btn);
  container.appendChild(out);
}

// ---------- location detail ----------
function fillCitySelect() {
  const sel = $("city-select");
  sel.innerHTML = "";
  cities.forEach((c, i) => {
    const opt = document.createElement("option");
    opt.value = i;
    opt.textContent = c.name;
    sel.appendChild(opt);
  });
  sel.value = Math.max(0, cities.findIndex((c) => c.name === "Gangtok"));
}

function metric(label, value) {
  const d = document.createElement("div");
  d.className = "metric";
  const s = document.createElement("small");
  s.textContent = label;
  const b = document.createElement("b");
  b.textContent = value;
  d.appendChild(s);
  d.appendChild(b);
  return d;
}

async function showDetail() {
  const city = selectedCity();
  if (!city) return;
  const v = viewOf(city);
  setText("detail-title", `${city.name} (${city.lat}, ${city.lon})`);

  const m = $("detail-metrics");
  m.innerHTML = "";
  m.appendChild(metric("Risk level", v.level));
  m.appendChild(metric("Risk score", v.risk_score ?? "n/a"));
  m.appendChild(metric("Terrain susceptibility", city.model_probability ?? "n/a"));
  m.appendChild(metric("Forecast 3-day rain (mm)", v.forecast_rain_3d_mm ?? "n/a"));

  const box = $("detail-alert");
  box.innerHTML = "";
  if (demoOn) {
    const p = document.createElement("p");
    p.className = "note";
    p.textContent = "Demo mode is on. Use the What-if tab to send a simulated alert.";
    box.appendChild(p);
  } else if (v.level === "Medium" || v.level === "High") {
    alertButton(box, "Save and send Telegram alert",
      () => ({ lat: city.lat, lon: city.lon, name: city.name }), false);
  }

  const detail = $("detail");
  detail.textContent = "Loading explanation...";
  try {
    const ex = await getJSON(`/explain?lat=${city.lat}&lon=${city.lon}`);
    if (selectedCity() !== city) return; // user changed city meanwhile
    detail.textContent = "";
    const summary = document.createElement("p");
    summary.textContent = ex.summary;
    detail.appendChild(summary);
    const ul = document.createElement("ul");
    ex.reasons.forEach((r) => {
      const li = document.createElement("li");
      li.textContent = `${r.text} (SHAP ${r.shap})`;
      ul.appendChild(li);
    });
    detail.appendChild(ul);
  } catch (e) {
    detail.textContent = "Explanation unavailable: " + e.message;
  }
  updateWhatIf();
}

// ---------- what-if ----------
function updateWhatIf() {
  const rain = Number($("rain-slider").value);
  setText("rain-value", rain);
  const city = selectedCity();
  const out = $("whatif");
  const box = $("whatif-alert");
  setText("whatif-city", city ? city.name : "-");
  box.innerHTML = "";
  if (!city || city.model_probability == null) {
    out.textContent = "Select a city with available data.";
    return;
  }
  const score = whatIfScore(city.model_probability, rain);
  const level = levelFor(score);
  out.textContent = `${city.name}: simulated risk ${level} (score ${score.toFixed(3)})`;
  if (level === "Medium" || level === "High") {
    alertButton(box, "📲 Send simulated alert (Telegram test)",
      () => ({ lat: city.lat, lon: city.lon, name: city.name, simulated_rain: rain }), true);
  }
}

// ---------- alert history ----------
async function loadAlerts() {
  const tbody = document.querySelector("#alert-table tbody");
  try {
    const rows = await getJSON("/alerts?limit=20");
    tbody.innerHTML = "";
    if (rows.length === 0) {
      const tr = document.createElement("tr");
      const td = document.createElement("td");
      td.colSpan = 4;
      td.textContent = "No alerts yet.";
      tr.appendChild(td);
      tbody.appendChild(tr);
      return;
    }
    rows.forEach((a) => {
      const tr = document.createElement("tr");
      [a.time, a.location, a.level, a.risk_score].forEach((val) => {
        const td = document.createElement("td");
        td.textContent = val;
        tr.appendChild(td);
      });
      tbody.appendChild(tr);
    });
  } catch (e) {
    tbody.innerHTML = "";
  }
}

// ---------- data loading ----------
function refreshViews() {
  drawRiskMap();
  showDetail();
}

async function loadData() {
  setText("status", "Loading live data (10 to 20 seconds)...");
  try {
    cities = await getJSON("/risk-map");
    setText("status", "Live data loaded.");
    fillCitySelect();
    refreshViews();
  } catch (e) {
    setText("status", "Could not reach the API. Is uvicorn running? (" + e.message + ")");
  }
}

function startApp() {
  initTabs();
  initMap();
  $("rain-slider").addEventListener("input", updateWhatIf);
  $("city-select").addEventListener("change", showDetail);
  $("refresh-btn").addEventListener("click", loadData);
  $("demo-toggle").addEventListener("change", (e) => {
    demoOn = e.target.checked;
    $("demo-box").hidden = !demoOn;
    refreshViews();
  });
  $("demo-slider").addEventListener("input", (e) => {
    demoRain = Number(e.target.value);
    setText("demo-value", demoRain);
    refreshViews();
  });
  loadData();
}

initLogin();