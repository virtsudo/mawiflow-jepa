from pathlib import Path
import subprocess, sys

ROOT = Path(__file__).resolve().parents[1]


def main():
    subprocess.run([sys.executable, "-m", "baseline.baseline"], cwd=ROOT, check=True)


if __name__ == "__main__":
    main()
