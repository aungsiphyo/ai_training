from pathlib import Path
import re

import numpy as np
import pandas as pd


BASE_DIR = Path(__file__).resolve().parent
RAW_DIR = BASE_DIR / "data" / "raw"
CLEAN_DIR = BASE_DIR / "data" / "cleaned"
CLEAN_DIR.mkdir(parents=True, exist_ok=True)

NUMERIC_COLUMNS = [
    "temperature_c",
    "rainfall_mm",
    "soil_ph",
    "humidity_pct",
    "elevation_m",
]

VALID_RANGES = {
    "temperature_c": (10, 50),
    "rainfall_mm": (0, 1000),
    "soil_ph": (3, 10),
    "humidity_pct": (0, 100),
    "elevation_m": (0, 5000),
}

SOIL_MAP = {
    "clay": "clay",
    "loam": "loam",
    "silt": "silt",
    "sandy": "sandy",
    "sand": "sandy",
}


def normalize_column_name(name: str) -> str:
    name = str(name).strip().lower()
    name = name.replace("%", "pct")
    name = re.sub(r"[^a-z0-9]+", "_", name)
    return name.strip("_")


def clean_one_file(file_path: Path) -> pd.DataFrame:
    df = pd.read_csv(
        file_path,
        na_values=["", "NA", "N/A", "null", "None", "unknown", " "],
    )

    df.columns = [normalize_column_name(column) for column in df.columns]

    # Ensure the expected target/feature names are consistent.
    rename_map = {
        "sample_id": "sample_id",
        "region": "region",
        "temperature_c": "temperature_c",
        "rainfall_mm": "rainfall_mm",
        "soil_ph": "soil_ph",
        "humidity_pct": "humidity_pct",
        "elevation_m": "elevation_m",
        "soil_type": "soil_type",
        "crop_suitable": "crop_suitable",
    }
    df = df.rename(columns=rename_map)

    # Clean text columns.
    for column in ["sample_id", "region", "soil_type"]:
        df[column] = df[column].astype("string").str.strip().str.lower()

    df["region"] = df["region"].str.title()
    df["soil_type"] = df["soil_type"].map(SOIL_MAP)

    # Convert numeric text to actual numbers.
    for column in NUMERIC_COLUMNS + ["crop_suitable"]:
        df[column] = pd.to_numeric(df[column], errors="coerce")

    # Turn impossible values into missing values.
    for column, (minimum, maximum) in VALID_RANGES.items():
        invalid = ~df[column].between(minimum, maximum)
        df.loc[invalid, column] = np.nan

    # Target is mandatory; invalid target rows cannot train a classifier.
    df = df.dropna(subset=["crop_suitable"])
    df["crop_suitable"] = df["crop_suitable"].astype(int)
    df = df[df["crop_suitable"].isin([0, 1])]

    # Fill small feature gaps.
    for column in NUMERIC_COLUMNS:
        df[column] = df[column].fillna(df[column].median())

    if df["soil_type"].isna().any():
        mode = df["soil_type"].mode()
        fill_value = mode.iloc[0] if not mode.empty else "loam"
        df["soil_type"] = df["soil_type"].fillna(fill_value)

    # Remove duplicate records.
    df = df.drop_duplicates().reset_index(drop=True)
    df["source_file"] = file_path.name

    return df


def main() -> None:
    raw_files = sorted(RAW_DIR.glob("*_raw.csv"))
    if not raw_files:
        raise FileNotFoundError(f"No raw CSV files found in {RAW_DIR}")

    print("=" * 68)
    print("STEP 1: CLEAN RAW CSV FILES")
    print("=" * 68)

    for file_path in raw_files:
        raw_df = pd.read_csv(file_path)
        clean_df = clean_one_file(file_path)

        output_path = CLEAN_DIR / file_path.name.replace("_raw.csv", "_clean.csv")
        clean_df.to_csv(output_path, index=False)

        print(
            f"{file_path.name:<24} "
            f"raw={len(raw_df):>3} rows -> clean={len(clean_df):>3} rows"
        )
        print(f"  saved: {output_path.relative_to(BASE_DIR)}")


if __name__ == "__main__":
    main()
