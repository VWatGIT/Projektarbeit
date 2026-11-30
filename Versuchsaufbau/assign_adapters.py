import argparse
import csv
import random
from pathlib import Path

HERE = Path(__file__).parent
DEFAULT_ADAPTERS = HERE / "Inventor" / "Aufsätze" / "5mm" / "cases_5mm.csv"


def main():
    parser = argparse.ArgumentParser(description="Weist jeder Klemme pro Case einen zufälligen Adapter zu.")
    parser.add_argument("klemmen", type=int, nargs="?", help="Anzahl Klemmen pro Case", default=9)
    parser.add_argument("cases", type=int, nargs="?", help="Anzahl Cases", default=10)
    parser.add_argument("--adapters", type=Path, default=DEFAULT_ADAPTERS, help="CSV mit Spalte AdapterID")
    parser.add_argument("--output", type=Path, help="Ausgabe-CSV (Standard: gleicher Ordner wie --adapters)")
    parser.add_argument("--seed", type=int, help="Seed für reproduzierbare Zufallswerte")
    args = parser.parse_args()

    output = args.output or args.adapters.parent / "klemmen_zuweisung.csv"
    random.seed(args.seed)

    with args.adapters.open(newline="", encoding="utf-8") as f:
        adapters = [row["AdapterID"] for row in csv.DictReader(f, skipinitialspace=True)]

    with output.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["Case"] + [f"Klemme_{i}" for i in range(1, args.klemmen + 1)])
        for case in range(1, args.cases + 1):
            writer.writerow([case] + [random.choice(adapters) for _ in range(args.klemmen)])

    print(f"{args.cases} Cases mit {args.klemmen} Klemmen geschrieben nach {output}")


if __name__ == "__main__":
    main()
