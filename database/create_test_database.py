# support/create_test_database.py
from pathlib import Path
import csv

ROOT = Path(__file__).resolve().parents[1]
STEPS = ROOT / "database" / "test_steps"
OUT   = ROOT / "database" / "industrial_data.csv"

def read(path, label):
    with path.open(encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if s:        # ignora linhas vazias
                yield s, label

def main():
    rows = []
    rows += list(read(STEPS / "GivenSteps.txt", "Precondição"))
    rows += list(read(STEPS / "WhenSteps.txt",  "Ação"))
    rows += list(read(STEPS / "ThenSteps.txt",  "Resultado"))

    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["step", "label"])
        w.writerows(rows)
    print(f"ok: {OUT} ({len(rows)} linhas)")

if __name__ == "__main__":
    main()
