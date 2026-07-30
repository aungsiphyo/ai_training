from pathlib import Path

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier


BASE_DIR = Path(__file__).resolve().parent
DATA_FILE = BASE_DIR / "combined_dataset.csv"
MODELS_DIR = BASE_DIR / "models"
OUTPUTS_DIR = BASE_DIR / "outputs"

MODELS_DIR.mkdir(parents=True, exist_ok=True)
OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

TARGET = "crop_suitable"

FEATURES = [
    "temperature_c",
    "rainfall_mm",
    "soil_ph",
    "humidity_pct",
    "elevation_m",
    "soil_type",
    "region",
]

NUMERIC_FEATURES = [
    "temperature_c",
    "rainfall_mm",
    "soil_ph",
    "humidity_pct",
    "elevation_m",
]

CATEGORICAL_FEATURES = ["soil_type", "region"]


def build_preprocessor() -> ColumnTransformer:
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipeline, NUMERIC_FEATURES),
            ("categorical", categorical_pipeline, CATEGORICAL_FEATURES),
        ]
    )


def main() -> None:
    if not DATA_FILE.exists():
        raise FileNotFoundError(
            "combined_dataset.csv not found. Run 1_clean_raw.py and "
            "2_combine_clean.py first."
        )

    df = pd.read_csv(DATA_FILE)
    X = df[FEATURES]
    y = df[TARGET]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.25,
        random_state=42,
        stratify=y,
    )

    # These settings are deliberately small and CPU-friendly.
    models = {
        "logistic_regression": LogisticRegression(
            max_iter=1000,
            random_state=42,
        ),
        "decision_tree": DecisionTreeClassifier(
            max_depth=4,
            min_samples_leaf=3,
            random_state=42,
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=60,
            max_depth=6,
            min_samples_leaf=2,
            random_state=42,
            n_jobs=1,  # one CPU worker keeps the laptop cooler
        ),
    }

    results = []

    print("=" * 68)
    print("STEP 3: TRAIN THREE SMALL MODELS")
    print("=" * 68)
    print(f"total rows={len(df)} | train={len(X_train)} | test={len(X_test)}")

    for model_name, estimator in models.items():
        pipeline = Pipeline(
            steps=[
                ("preprocessor", build_preprocessor()),
                ("model", estimator),
            ]
        )

        pipeline.fit(X_train, y_train)
        predictions = pipeline.predict(X_test)

        accuracy = accuracy_score(y_test, predictions)
        f1 = f1_score(y_test, predictions, average="weighted")
        matrix = confusion_matrix(y_test, predictions)

        model_path = MODELS_DIR / f"{model_name}.pkl"
        joblib.dump(pipeline, model_path)

        matrix_path = OUTPUTS_DIR / f"{model_name}_confusion_matrix.csv"
        pd.DataFrame(
            matrix,
            index=["actual_0", "actual_1"],
            columns=["predicted_0", "predicted_1"],
        ).to_csv(matrix_path)

        results.append(
            {
                "model": model_name,
                "accuracy": round(accuracy, 4),
                "weighted_f1": round(f1, 4),
                "model_file": str(model_path.relative_to(BASE_DIR)),
            }
        )

        print(
            f"{model_name:<22} "
            f"accuracy={accuracy:.4f} | weighted_f1={f1:.4f}"
        )

    results_df = pd.DataFrame(results).sort_values(
        "weighted_f1",
        ascending=False,
    )
    results_df.to_csv(OUTPUTS_DIR / "model_results.csv", index=False)

    best = results_df.iloc[0]
    report_text = (
        "SMALL MODEL TRAINING REPORT\n"
        "===========================\n"
        f"Dataset rows: {len(df)}\n"
        f"Train rows: {len(X_train)}\n"
        f"Test rows: {len(X_test)}\n\n"
        f"{results_df.to_string(index=False)}\n\n"
        f"Best model by weighted F1: {best['model']}\n"
    )
    (OUTPUTS_DIR / "training_report.txt").write_text(
        report_text,
        encoding="utf-8",
    )

    print("-" * 68)
    print(f"saved models : {MODELS_DIR.relative_to(BASE_DIR)}/")
    print(f"saved reports: {OUTPUTS_DIR.relative_to(BASE_DIR)}/")
    print(f"best model   : {best['model']}")


if __name__ == "__main__":
    main()
