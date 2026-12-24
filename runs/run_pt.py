from pathlib import Path
import subprocess, sys

ROOT = Path(__file__).resolve().parents[1]
YEARS = ("2011", "2016", "2021")

def main():
    for year in YEARS:
        launch(year)

def launch(year):
    subprocess.run([sys.executable, "main.py", "--year_name", year, "--stage", "pre-train"], cwd=ROOT, check=True)


if __name__ == "__main__":
    main()
