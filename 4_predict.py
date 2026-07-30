from pathlib import Path

import joblib
import pandas as pd


BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "random_forest.pkl"


def main() -> None:
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            "random_forest.pkl not found. Run 3_train_models.py first."
        )

    model = joblib.load(MODEL_PATH)

    new_sample = pd.DataFrame(
        [
            {
                "temperature_c": 30.5,
                "rainfall_mm": 185.0,
                "soil_ph": 6.4,
                "humidity_pct": 76.0,
                "elevation_m": 24.0,
                "soil_type": "loam",
                "region": "Mandalay",
            }
        ]
    )

    prediction = int(model.predict(new_sample)[0])
    probability = float(model.predict_proba(new_sample)[0][1])

    meaning = "suitable" if prediction == 1 else "not suitable"
    print(f"Prediction: {prediction} ({meaning})")
    print(f"Probability of suitable class: {probability:.3f}")


if __name__ == "__main__":
    main()
