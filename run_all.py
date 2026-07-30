from pathlib import Path
import subprocess
import sys


BASE_DIR = Path(__file__).resolve().parent
SCRIPTS = [
    "1_clean_raw.py",
    "2_combine_clean.py",
    "3_train_models.py",
    "4_predict.py",
]


def main() -> None:
    for script in SCRIPTS:
        print(f"\n>>> Running {script}\n")
        subprocess.run(
            [sys.executable, str(BASE_DIR / script)],
            check=True,
            cwd=BASE_DIR,
        )


if __name__ == "__main__":
    main()
