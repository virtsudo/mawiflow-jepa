from pathlib import Path
import subprocess, sys

ROOT = Path(__file__).resolve().parents[1]
YEARS = ("2011", "2016", "2021")

def main():
    missing = [y for y in YEARS if not (ROOT / "out" / "checkpoints" / f"jepa_checkpoint_{y}.pt").is_file()]
    if missing:
        raise SystemExit(f"missing checkpoints for {missing} - run run_pt.py first")

    for year in YEARS:
        launch(year)

def launch(year):
    subprocess.run([sys.executable, "main.py", "--year_name", year, "--stage", "down-stream"], cwd=ROOT, check=True)


if __name__ == "__main__":
    main()
