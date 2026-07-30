from pathlib import Path

import pandas as pd


BASE_DIR = Path(__file__).resolve().parent
CLEAN_DIR = BASE_DIR / "data" / "cleaned"
OUTPUT_FILE = BASE_DIR / "combined_dataset.csv"


def main() -> None:
    clean_files = sorted(CLEAN_DIR.glob("*_clean.csv"))
    if not clean_files:
        raise FileNotFoundError(
            "No cleaned CSV files found. Run 1_clean_raw.py first."
        )

    frames = []
    print("=" * 68)
    print("STEP 2: COMBINE CLEAN CSV FILES")
    print("=" * 68)

    for file_path in clean_files:
        df = pd.read_csv(file_path)
        frames.append(df)
        print(f"loaded {file_path.name:<26} rows={len(df)}")

    combined = pd.concat(frames, ignore_index=True, sort=False)

    # sample_id should identify one observation.
    combined = combined.drop_duplicates(subset=["sample_id"], keep="first")
    combined = combined.sort_values(["region", "sample_id"]).reset_index(drop=True)
    combined.to_csv(OUTPUT_FILE, index=False)

    print("-" * 68)
    print(f"combined rows : {len(combined)}")
    print(f"columns       : {len(combined.columns)}")
    print(f"saved         : {OUTPUT_FILE.relative_to(BASE_DIR)}")
    print("\nTarget counts:")
    print(combined["crop_suitable"].value_counts().sort_index())


if __name__ == "__main__":
    main()
