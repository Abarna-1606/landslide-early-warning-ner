const API = "http://127.0.0.1:8000";
const COLORS = { Low: "green", Medium: "orange", High: "red", Unknown: "gray" };

let cities = [];
let map;

function setText(id, text) {
  document.getElementById(id).textContent = text;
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

function initMap() {
  map = L.map("map").setView([25.8, 92.0], 7);
  L.tileLayer("https://tile.openstreetmap.org/{z}/{x}/{y}.png", {
    attribution: "&copy; OpenStreetMap contributors",
  }).addTo(map);
}

function drawRiskMap(data) {
  const counts = { Low: 0, Medium: 0, High: 0 };
  const tbody = document.querySelector("#risk-table tbody");
  tbody.innerHTML = "";

  data.forEach((c) => {
    if (counts[c.level] !== undefined) counts[c.level] += 1;
    L.circleMarker([c.lat, c.lon], {
      radius: 14,
      color: COLORS[c.level],
      fillColor: COLORS[c.level],
      fillOpacity: 0.7,
    })
      .addTo(map)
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
}

function fillCitySelect(data) {
  const sel = document.getElementById("city-select");
  data.forEach((c, i) => {
    const opt = document.createElement("option");
    opt.value = i;
    opt.textContent = c.name;
    sel.appendChild(opt);
  });
  sel.addEventListener("change", () => showDetail(cities[sel.value]));
}

async function showDetail(city) {
  const box = document.getElementById("detail");
  box.textContent = "Loading explanation...";
  try {
    const ex = await getJSON(`/explain?lat=${city.lat}&lon=${city.lon}`);
    box.textContent = "";
    const summary = document.createElement("p");
    summary.textContent = ex.summary;
    box.appendChild(summary);
    const ul = document.createElement("ul");
    ex.reasons.forEach((r) => {
      const li = document.createElement("li");
      li.textContent = `${r.text} (SHAP ${r.shap})`;
      ul.appendChild(li);
    });
    box.appendChild(ul);
  } catch (e) {
    box.textContent = "Explanation unavailable: " + e.message;
  }
  updateWhatIf();
}

function updateWhatIf() {
  const rain = Number(document.getElementById("rain-slider").value);
  setText("rain-value", rain);
  const sel = document.getElementById("city-select");
  const city = cities[sel.value];
  const out = document.getElementById("whatif");
  if (!city || city.model_probability == null) {
    out.textContent = "Select a city with available data.";
    return;
  }
  const score = whatIfScore(city.model_probability, rain);
  out.textContent = `${city.name}: simulated risk ${levelFor(score)} (score ${score.toFixed(3)})`;
}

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

async function main() {
  initMap();
  document.getElementById("rain-slider").addEventListener("input", updateWhatIf);
  loadAlerts();
  try {
    cities = await getJSON("/risk-map");
    setText("status", "Live data loaded.");
    drawRiskMap(cities);
    fillCitySelect(cities);
    if (cities.length) showDetail(cities[0]);
  } catch (e) {
    setText("status", "Could not reach the API. Is uvicorn running? (" + e.message + ")");
  }
}

main();