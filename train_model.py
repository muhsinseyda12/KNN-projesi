import json
import os
import joblib
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, f1_score, recall_score, roc_auc_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

FEATURE_COLUMNS = [
    "Pregnancies",
    "Glucose",
    "BloodPressure",
    "SkinThickness",
    "Insulin",
    "BMI",
    "DiabetesPedigreeFunction",
    "Age",
]


def load_or_generate_data(csv_path: str = "diabetes.csv") -> pd.DataFrame:
  if os.path.exists(csv_path):
    return pd.read_csv(csv_path)

  rng = np.random.default_rng(42)
  n = 600
  pregnancies = rng.integers(0, 12, size=n)
  glucose = np.clip(rng.normal(122, 32, size=n), 60, 200)
  blood_pressure = np.clip(rng.normal(72, 12, size=n), 45, 110)
  skin_thickness = np.clip(rng.normal(28, 10, size=n), 8, 60)
  insulin = np.clip(rng.exponential(110, size=n), 15, 400)
  bmi = np.clip(rng.normal(32.0, 7.0, size=n), 18.0, 52.0)
  dpf = np.clip(rng.gamma(2.0, 0.25, size=n), 0.08, 2.2)
  age = rng.integers(21, 75, size=n)

  logits = (
      0.038 * (glucose - 120)
      + 0.058 * (bmi - 30)
      + 0.025 * (age - 35)
      + 0.65 * (dpf - 0.5)
      + 0.08 * (pregnancies - 3)
  )
  probs = 1 / (1 + np.exp(-logits))
  outcome = (rng.random(n) < probs).astype(int)

  df = pd.DataFrame({
      "Pregnancies": pregnancies,
      "Glucose": np.round(glucose, 1),
      "BloodPressure": np.round(blood_pressure, 1),
      "SkinThickness": np.round(skin_thickness, 1),
      "Insulin": np.round(insulin, 1),
      "BMI": np.round(bmi, 1),
      "DiabetesPedigreeFunction": np.round(dpf, 3),
      "Age": age,
      "Outcome": outcome,
  })

  for col in ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]:
    df.loc[rng.random(n) < 0.06, col] = 0

  return df


def train_and_save():
  os.makedirs("model_artifacts", exist_ok=True)
  df = load_or_generate_data("diabetes.csv")

  zero_cols = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]
  df[zero_cols] = df[zero_cols].replace(0, np.nan)

  X = df[FEATURE_COLUMNS]
  y = df["Outcome"]

  X_train, X_test, y_train, y_test = train_test_split(
      X, y, test_size=0.2, random_state=42, stratify=y
  )

  pipeline = Pipeline([
      ("imputer", SimpleImputer(strategy="median")),
      ("scaler", StandardScaler()),
      ("knn", KNeighborsClassifier()),
  ])

  param_grid = {
      "knn__n_neighbors": list(range(3, 22, 2)),
      "knn__weights": ["uniform", "distance"],
      "knn__metric": ["euclidean", "manhattan"],
  }

  cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
  grid = GridSearchCV(
      pipeline, param_grid, scoring="roc_auc", cv=cv, n_jobs=-1
  )
  grid.fit(X_train, y_train)

  best_model = grid.best_estimator_
  y_pred = best_model.predict(X_test)
  y_proba = best_model.predict_proba(X_test)[:, 1]

  metadata = {
      "best_params": grid.best_params_,
      "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
      "recall": round(float(recall_score(y_test, y_pred)), 4),
      "f1_score": round(float(f1_score(y_test, y_pred)), 4),
      "roc_auc": round(float(roc_auc_score(y_test, y_proba)), 4),
      "features": FEATURE_COLUMNS,
  }

  joblib.dump(best_model, "model_artifacts/diabetes_knn_pipeline.joblib")
  with open("model_artifacts/metadata.json", "w", encoding="utf-8") as f:
    json.dump(metadata, f, indent=2, ensure_ascii=False)

  print("Model başarıyla eğitildi ve kaydedildi:")
  print(json.dumps(metadata, indent=2, ensure_ascii=False))


if __name__ == "__main__":
  train_and_save()