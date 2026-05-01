import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

MODEL_PATH = Path("crop_model.pkl")
META_PATH = Path("crop_meta.json")
FEATURES = ["N", "P", "K", "temperature", "humidity", "ph", "rainfall"]


@dataclass
class CropPrediction:
    crop: str
    confidence: float
    top_3: List[Tuple[str, float]]


def crop_profiles() -> Dict[str, Dict[str, Tuple[float, float]]]:
    return {
        "rice": {"N": (70, 130), "P": (35, 80), "K": (35, 80), "temperature": (20, 35), "humidity": (70, 95), "ph": (5.0, 7.0), "rainfall": (150, 300)},
        "wheat": {"N": (55, 110), "P": (30, 70), "K": (20, 55), "temperature": (10, 25), "humidity": (45, 70), "ph": (6.0, 7.8), "rainfall": (40, 120)},
        "maize": {"N": (50, 110), "P": (30, 70), "K": (25, 70), "temperature": (18, 34), "humidity": (50, 80), "ph": (5.5, 7.5), "rainfall": (60, 180)},
        "chickpea": {"N": (20, 60), "P": (35, 75), "K": (20, 55), "temperature": (15, 30), "humidity": (30, 60), "ph": (6.0, 8.0), "rainfall": (30, 100)},
        "kidneybeans": {"N": (15, 45), "P": (35, 75), "K": (20, 55), "temperature": (15, 28), "humidity": (50, 80), "ph": (5.5, 7.0), "rainfall": (60, 140)},
        "pigeonpeas": {"N": (15, 45), "P": (20, 55), "K": (20, 55), "temperature": (20, 35), "humidity": (45, 70), "ph": (5.0, 7.5), "rainfall": (40, 120)},
        "mothbeans": {"N": (10, 35), "P": (15, 45), "K": (15, 45), "temperature": (25, 37), "humidity": (35, 60), "ph": (6.0, 8.5), "rainfall": (20, 70)},
        "mungbean": {"N": (15, 45), "P": (20, 55), "K": (20, 55), "temperature": (20, 35), "humidity": (45, 80), "ph": (6.2, 7.8), "rainfall": (45, 120)},
        "blackgram": {"N": (20, 50), "P": (20, 55), "K": (20, 55), "temperature": (20, 35), "humidity": (45, 80), "ph": (6.0, 7.8), "rainfall": (45, 130)},
        "lentil": {"N": (20, 50), "P": (35, 75), "K": (20, 55), "temperature": (12, 27), "humidity": (40, 70), "ph": (6.0, 8.0), "rainfall": (30, 100)},
        "pomegranate": {"N": (10, 45), "P": (10, 40), "K": (25, 70), "temperature": (20, 36), "humidity": (35, 60), "ph": (5.5, 7.5), "rainfall": (40, 110)},
        "banana": {"N": (70, 130), "P": (20, 55), "K": (60, 120), "temperature": (22, 35), "humidity": (70, 95), "ph": (5.5, 7.5), "rainfall": (100, 260)},
        "mango": {"N": (10, 45), "P": (10, 40), "K": (20, 70), "temperature": (24, 38), "humidity": (45, 80), "ph": (5.5, 7.8), "rainfall": (60, 180)},
        "grapes": {"N": (20, 60), "P": (20, 50), "K": (30, 80), "temperature": (15, 33), "humidity": (45, 70), "ph": (5.5, 7.2), "rainfall": (35, 120)},
        "watermelon": {"N": (30, 75), "P": (25, 65), "K": (35, 85), "temperature": (22, 36), "humidity": (55, 80), "ph": (5.5, 7.3), "rainfall": (50, 140)},
        "muskmelon": {"N": (30, 75), "P": (25, 65), "K": (30, 80), "temperature": (22, 35), "humidity": (55, 80), "ph": (6.0, 7.5), "rainfall": (45, 120)},
        "apple": {"N": (15, 45), "P": (20, 50), "K": (20, 60), "temperature": (5, 24), "humidity": (45, 75), "ph": (5.5, 7.0), "rainfall": (60, 150)},
        "orange": {"N": (20, 55), "P": (15, 45), "K": (20, 60), "temperature": (15, 33), "humidity": (45, 80), "ph": (5.5, 7.5), "rainfall": (60, 160)},
        "papaya": {"N": (35, 90), "P": (20, 55), "K": (30, 80), "temperature": (22, 36), "humidity": (60, 90), "ph": (5.5, 7.5), "rainfall": (80, 200)},
        "coconut": {"N": (20, 65), "P": (15, 45), "K": (30, 80), "temperature": (24, 35), "humidity": (70, 95), "ph": (5.2, 7.5), "rainfall": (120, 300)},
        "cotton": {"N": (70, 140), "P": (30, 75), "K": (35, 90), "temperature": (22, 38), "humidity": (45, 75), "ph": (5.5, 8.0), "rainfall": (45, 140)},
        "jute": {"N": (55, 120), "P": (30, 70), "K": (30, 70), "temperature": (22, 37), "humidity": (65, 90), "ph": (6.0, 7.8), "rainfall": (110, 250)},
        "coffee": {"N": (35, 90), "P": (20, 55), "K": (30, 80), "temperature": (18, 30), "humidity": (55, 85), "ph": (5.0, 6.8), "rainfall": (100, 220)},
    }


def _generate_synthetic_data(samples_per_crop: int = 320, random_state: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(random_state)
    rows: List[Dict[str, float | str]] = []
    for crop, profile in crop_profiles().items():
        for _ in range(samples_per_crop):
            item: Dict[str, float | str] = {}
            for feature in FEATURES:
                low, high = profile[feature]
                item[feature] = round(float(rng.uniform(low, high)), 2)
            item["label"] = crop
            rows.append(item)
    return pd.DataFrame(rows)


def _load_crop_dataset() -> pd.DataFrame:
    expected = set(FEATURES + ["label"])
    paths = [Path("Crop_recommendation.csv"), Path("data/Crop_recommendation.csv"), Path("dataset/Crop_recommendation.csv")]
    for csv_path in paths:
        if csv_path.exists():
            try:
                df = pd.read_csv(csv_path).dropna()
                if expected.issubset(set(df.columns)):
                    return df
            except Exception:
                continue
    return _generate_synthetic_data()


def train_and_save_model() -> None:
    df = _load_crop_dataset()
    X = df[FEATURES]
    y = df["label"].astype(str)
    stratify = y if y.nunique() > 1 else None
    X_train, _, y_train, _ = train_test_split(X, y, test_size=0.2, random_state=42, stratify=stratify)

    model = RandomForestClassifier(
        n_estimators=500,
        max_depth=20,
        min_samples_split=2,
        random_state=42,
        n_jobs=-1,
    )
    model.fit(X_train, y_train)
    joblib.dump({"model": model, "features": FEATURES}, MODEL_PATH)

    META_PATH.write_text(
        json.dumps({"crops": sorted(y.unique().tolist()), "source": "csv_or_synthetic"}, indent=2),
        encoding="utf-8",
    )


def load_or_train_model() -> dict:
    if not MODEL_PATH.exists():
        train_and_save_model()
    return joblib.load(MODEL_PATH)


def predict_best_crop(N: float, P: float, K: float, ph: float, temperature: float, humidity: float, rainfall: float) -> CropPrediction:
    bundle = load_or_train_model()
    model = bundle["model"]
    input_df = pd.DataFrame([[N, P, K, temperature, humidity, ph, rainfall]], columns=FEATURES)

    probs = model.predict_proba(input_df)[0]
    classes = model.classes_
    order = np.argsort(probs)[::-1]
    top_3 = [(str(classes[idx]), float(probs[idx] * 100.0)) for idx in order[:3]]
    return CropPrediction(crop=top_3[0][0], confidence=top_3[0][1], top_3=top_3)


def read_known_crops() -> List[str]:
    if META_PATH.exists():
        try:
            return json.loads(META_PATH.read_text(encoding="utf-8")).get("crops", [])
        except Exception:
            pass
    return sorted(crop_profiles().keys())


if __name__ == "__main__":
    train_and_save_model()
    print(f"Model saved to {MODEL_PATH.resolve()}")
