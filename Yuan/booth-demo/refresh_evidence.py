"""Refresh the exhibit's historical aggregate counts from existing reports."""
import argparse
import csv
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
BOARD = HERE.parent / "esp32s3-v2-dev100"
SOFTWARE = HERE.parents[1] / "Yeah/results/transfer/lfw_dev_100_five_model_v2/analysis/model_method_metrics.csv"
METHODS = ["PGD", "MI-FGSM", "PGD+Mask", "MI-FGSM+Mask"]
MODELS = ["mobilefacenet_esp32s3_int8", "mobilefacenet", "arcface", "facenet", "adaface", "magface"]


def read_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def extract_evidence(board_csv):
    software = read_rows(SOFTWARE)
    hardware = [row for row in read_rows(board_csv) if row["cohort"] == "six_model_common"]
    cohort = {}
    for method in METHODS:
        measured = [row for row in hardware if row["method"] == method]
        if measured:
            counts = {int(row["cohort_n"]) for row in measured}
            labels = [row["model"] for row in measured]
            if len(counts) != 1 or sorted(labels) != sorted(MODELS):
                raise ValueError(f"{method}: a hardware comparison needs six unique model rows with one shared denominator")
            rows = {row["model"]: int(row["success_n"]) for row in measured}
            expected = counts.pop()
            if expected < 1 or any(not 0 <= value <= expected for value in rows.values()):
                raise ValueError(f"{method}: invalid counts")
            cohort[method] = {"n": expected, "success": rows, "platforms": 6}
        else:
            records = [row for row in software if row["method"] == method]
            n, = {int(row["joint_n"]) for row in records}
            cohort[method] = {
                "n": n,
                "platforms": 5,
                "success": {row["model"]: int(row["joint_success"]) for row in records},
            }
    return {"cohort": cohort}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--board-summary", type=Path, default=BOARD / "data/model_comparison.csv")
    args = parser.parse_args()
    evidence = extract_evidence(args.board_summary)
    target = HERE / "evidence.json"
    target.write_text(json.dumps(evidence, indent=2) + "\n", encoding="utf-8")
    print(target)


if __name__ == "__main__":
    main()
