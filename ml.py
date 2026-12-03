from datetime import datetime, timedelta
from zoneinfo import ZoneInfo
import pandas as pd
import requests
from flask import Flask, jsonify, render_template_string, request
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

EXCEL_PATH = "CS132 SUSPENDIDO Dataset.xlsx"

# Metro Manila LGU coordinates matching your dataset's LGU names
LGU_COORDS = {
    "Caloocan": (14.6507, 120.9672),
    "Las Pinas": (14.4445, 120.9939),
    "Makati": (14.5547, 121.0244),
    "Malabon": (14.6625, 120.9567),
    "Mandaluyong": (14.5794, 121.0359),
    "Manila": (14.5995, 120.9842),
    "Marikina": (14.6507, 121.1029),
    "Muntinlupa": (14.4081, 121.0415),
    "Navotas": (14.6667, 120.9417),
    "Paranaque": (14.4793, 121.0198),
    "Pasay": (14.5378, 121.0014),
    "Pasig": (14.5764, 121.0851),
    "Pateros": (14.5454, 121.0687),
    "Quezon": (14.6760, 121.0437),
    "San Juan": (14.6019, 121.0355),
    "Taguig": (14.5176, 121.0509),
    "Valenzuela": (14.7006, 120.9830),
}


def _map_warning(val):
    if pd.isna(val):
        return None
    s = str(val).strip().lower()
    if "yellow" in s or "1" in s:
        return "Yellow"
    if "orange" in s or "2" in s:
        return "Orange"
    if "red" in s or "3" in s or "4" in s or "5" in s:
        return "Red"
    return None


def train_model_from_excel(excel_path: str):
    xls = pd.ExcelFile(excel_path)
    nutshell = pd.read_excel(xls, sheet_name="NUTSHELL")
    pagasa = pd.read_excel(xls, sheet_name="PAGASA")

    pagasa_clean = pagasa.dropna(subset=["case_id", "warning_level"]).copy()
    pagasa_clean["active_warning"] = pagasa_clean["warning_level"].apply(_map_warning)
    pagasa_clean = pagasa_clean.dropna(subset=["active_warning"])
    case_warning = pagasa_clean.groupby("case_id", as_index=False)["active_warning"].first()

    df = pd.merge(nutshell, case_warning, on="case_id", how="left")
    df["active_warning"] = df["active_warning"].fillna("Yellow")
    df["is_late"] = (df["offset_hrs"] > 0).astype(int)

    features = ["LGU", "active_warning", "rain_24hr_mm", "wind_speed_max", "wind_gusts_max"]
    clean_df = df.dropna(subset=features + ["is_late"]).copy()
    clean_df["LGU"] = clean_df["LGU"].astype(str).str.strip()
    clean_df["active_warning"] = clean_df["active_warning"].astype(str).str.strip().str.capitalize()

    X = clean_df[features]
    y = clean_df["is_late"]

    preprocessor = ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore"), ["LGU", "active_warning"]),
        ],
        remainder="passthrough",
    )

    clf = Pipeline(
        steps=[
            ("prep", preprocessor),
            ("model", RandomForestClassifier(n_estimators=150, random_state=42)),
        ]
    )
    clf.fit(X, y)
    return clf


def fetch_open_meteo_weather(lgu: str):
    lat, lon = LGU_COORDS[lgu]
    url = "https://api.open-meteo.com/v1/forecast"
    params = {
        "latitude": lat,
        "longitude": lon,
        "hourly": "precipitation,wind_speed_10m,wind_gusts_10m",
        "past_days": 1,
        "forecast_days": 1,
        "timezone": "Asia/Manila",
    }
    resp = requests.get(url, params=params, timeout=10)
    resp.raise_for_status()
    hourly = resp.json()["hourly"]

    tz = ZoneInfo("Asia/Manila")
    now = datetime.now(tz)
    cutoff = now - timedelta(hours=24)

    rain_24h = 0.0
    wind_max = 0.0
    gusts_max = 0.0

    for t_str, rain, wind, gusts in zip(
        hourly["time"],
        hourly["precipitation"],
        hourly["wind_speed_10m"],
        hourly["wind_gusts_10m"],
    ):
        dt = datetime.fromisoformat(t_str).replace(tzinfo=tz)
        if cutoff <= dt <= now:
            rain_24h += float(rain or 0.0)
            wind_max = max(wind_max, float(wind or 0.0))
            gusts_max = max(gusts_max, float(gusts or 0.0))

    return {
        "rain_24hr_mm": round(rain_24h, 2),
        "wind_speed_max": round(wind_max, 2),
        "wind_gusts_max": round(gusts_max, 2),
        "fetched_at_manila": now.strftime("%Y-%m-%d %H:%M:%S"),
    }


MODEL = train_model_from_excel(EXCEL_PATH)
app = Flask(__name__)

HTML_PAGE = """
<!doctype html>
<html>
<head>
  <meta charset="utf-8" />
  <title>SUSPENDIDO — Live LGU Timing Predictor</title>
  <style>
    body { font-family: Arial, sans-serif; background: #1B181C; color: #FFFFFF; max-width: 640px; margin: 48px auto; padding: 0 20px; }
    .card { background: #262228; padding: 24px; border-radius: 10px; border: 1px solid #3B353E; }
    label { display: block; margin-top: 14px; font-weight: bold; color: #FFB000; }
    select, button { width: 100%; padding: 10px; margin-top: 6px; border-radius: 6px; border: none; font-size: 15px; }
    select { background: #1B181C; color: #FFFFFF; border: 1px solid #555; }
    button { margin-top: 20px; background: #FFB000; color: #1B181C; font-weight: bold; cursor: pointer; }
    .result { margin-top: 22px; padding: 16px; border-radius: 8px; background: #1B181C; display: none; }
  </style>
</head>
<body>
  <div class="card">
    <h2>LGU Announcement Timing Predictor</h2>
    <p>Select a Metro Manila LGU to pull live weather from Open-Meteo and estimate announcement timing based on historical patterns.</p>

    <label for="lgu">LGU</label>
    <select id="lgu">
      {% for lgu in lgus %}
      <option value="{{ lgu }}">{{ lgu }}</option>
      {% endfor %}
    </select>

    <label for="warning">Active PAGASA Warning Tier</label>
    <select id="warning">
      <option value="Yellow">Yellow (Low)</option>
      <option value="Orange">Orange (Moderate)</option>
      <option value="Red">Red (Severe)</option>
    </select>

    <button id="predictBtn" onclick="runPredict()">Check Live Weather & Predict</button>

    <div id="result" class="result"></div>
  </div>

  <script>
    async function runPredict() {
      const btn = document.getElementById("predictBtn");
      const box = document.getElementById("result");
      btn.disabled = true;
      btn.innerText = "Fetching Open-Meteo & predicting...";
      box.style.display = "block";
      box.innerHTML = "Loading...";

      try {
        const res = await fetch("/predict", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            LGU: document.getElementById("lgu").value,
            active_warning: document.getElementById("warning").value
          })
        });
        const data = await res.json();
        if (!res.ok) throw new Error(data.error || "Prediction failed");

        box.innerHTML = `
          <strong>Prediction:</strong> ${data.label} (${(data.late_probability * 100).toFixed(1)}% chance of late / post-6 AM announcement)<br/>
          <strong>Fetched Weather (Last 24h @ ${data.weather.fetched_at_manila}):</strong><br/>
          • 24-Hr Rainfall: ${data.weather.rain_24hr_mm} mm<br/>
          • Max Wind Speed: ${data.weather.wind_speed_max} km/h<br/>
          • Max Wind Gusts: ${data.weather.wind_gusts_max} km/h
        `;
      } catch (err) {
        box.innerHTML = `<span style="color:#FF5252;">Error: ${err.message}</span>`;
      } finally {
        btn.disabled = false;
        btn.innerText = "Check Live Weather & Predict";
      }
    }
  </script>
</body>
</html>
"""


@app.get("/")
def index():
    return render_template_string(HTML_PAGE, lgus=sorted(LGU_COORDS.keys()))


@app.post("/predict")
def predict():
    payload = request.get_json(silent=True) or {}
    lgu = str(payload.get("LGU", "")).strip()
    warning = str(payload.get("active_warning", "Yellow")).strip().capitalize()

    if lgu not in LGU_COORDS:
        return jsonify({"error": f"Unknown LGU '{lgu}'."}), 400
    if warning not in {"Yellow", "Orange", "Red"}:
        warning = "Yellow"

    try:
        w = fetch_open_meteo_weather(lgu)
    except requests.RequestException as exc:
        return jsonify({"error": f"Open-Meteo request failed: {exc}"}), 502

    row = pd.DataFrame([{
        "LGU": lgu,
        "active_warning": warning,
        "rain_24hr_mm": w["rain_24hr_mm"],
        "wind_speed_max": w["wind_speed_max"],
        "wind_gusts_max": w["wind_gusts_max"],
    }])

    late_prob = float(MODEL.predict_proba(row)[0][1])
    is_late = int(late_prob >= 0.5)

    return jsonify({
        "LGU": lgu,
        "active_warning": warning,
        "is_late": is_late,
        "label": "Late / Reactive (After 6:00 AM)" if is_late else "Proactive (On or Before 6:00 AM)",
        "late_probability": round(late_prob, 4),
        "weather": w,
    })


if __name__ == "__main__":
  import os
  port = int(os.environ.get("PORT", 5000))
  app.run(host="0.0.0.0", port=port, debug=False)