import json
import os
from flask import Flask, jsonify, render_template, request
import joblib
import numpy as np
import pandas as pd
from train_model import FEATURE_COLUMNS, train_and_save

app = Flask(__name__)

MODEL_PATH = "model_artifacts/diabetes_knn_pipeline.joblib"
META_PATH = "model_artifacts/metadata.json"

if not os.path.exists(MODEL_PATH):
  train_and_save()

model = joblib.load(MODEL_PATH)
with open(META_PATH, "r", encoding="utf-8") as f:
  model_meta = json.load(f)


@app.route("/", methods=["GET"])
def index():
  return render_template("index.html", meta=model_meta)


@app.route("/api/predict", methods=["POST"])
def predict():
  try:
    payload = request.get_json(force=True)
    row = {}
    for col in FEATURE_COLUMNS:
      val = float(payload.get(col, 0))
      # Biyolojik olarak 0 olamayacak alanları NaN yap (Imputer dolduracak)
      if col in [
          "Glucose",
          "BloodPressure",
          "SkinThickness",
          "Insulin",
          "BMI",
      ] and val <= 0:
        row[col] = np.nan
      else:
        row[col] = val

    input_df = pd.DataFrame([row], columns=FEATURE_COLUMNS)
    prob = float(model.predict_proba(input_df)[0, 1])

    # Klinik tarama için 3 kademeli risk sınıflandırması
    if prob >= 0.65:
      level = "Yüksek Risk"
      status = "high"
      advice = (
          "Glikoz ve metabolik parametreler yüksek diyabet riskine işaret"
          " ediyor. Endokrinoloji değerlendirmesi önerilir."
      )
    elif prob >= 0.35:
      level = "Orta Risk (Sınırda)"
      status = "medium"
      advice = (
          "Prediyabet / sınırda risk aralığı. Açlık kan şekeri ve HbA1c"
          " takibi planlanmalıdır."
      )
    else:
      level = "Düşük Risk"
      status = "low"
      advice = (
          "Mevcut parametreler düşük risk aralığında. Rutin yıllık sağlık"
          " kontrolleri yeterlidir."
      )

    return jsonify({
        "success": True,
        "probability": round(prob * 100, 1),
        "prediction": int(prob >= 0.35),
        "risk_level": level,
        "status": status,
        "advice": advice,
    })

  except (ValueError, TypeError) as exc:
    return (
        jsonify({"success": False, "error": f"Geçersiz veri formatı: {exc}"}),
        400,
    )


if __name__ == "__main__":
  app.run(debug=True, host="0.0.0.0", port=5000)