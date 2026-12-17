from pathlib import Path

from tsad.experiment import run, save
from tsad.plots import render
from tsad.report import report


def main():
    out = Path(__file__).resolve().parent / "results"
    out.mkdir(exist_ok=True)
    rows = run()
    save(rows, out / "results.csv")
    report(rows)
    render(rows, out / "figures")


if __name__ == "__main__":
    main()
