"""Randomize side assignment and aggregate recorded human judgments."""

import argparse
import csv
import json
import random
from collections import Counter, defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parent
METHODS = ("gap_cap", "sign_balance")
AXES = ("errors", "coverage", "extra", "redundancy")


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def write_csv(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def prepare(predictions_path, output):
    rng = random.Random(42)
    tests = json.loads((ROOT / "data/test.json").read_text(encoding="utf-8"))
    prediction_rows = read_csv(predictions_path)
    predictions = {row["id"]: row for row in prediction_rows}
    if len(predictions) != len(prediction_rows) or set(predictions) != {r["id"] for r in tests}:
        raise ValueError("Predictions must have exactly one row for every test ID")
    buckets = defaultdict(list)
    for row in tests:
        buckets[(row["category"], row["needs_detail"])].append(row)
    prompts = [sample for rows in buckets.values() for sample in rng.sample(rows, 6)]
    items = [(sample, method) for sample in prompts for method in METHODS]
    rng.shuffle(items)
    sheet, key = [], []
    for index, (sample, method) in enumerate(items, 1):
        record_id = f"R{index:03d}"
        a, b = ("raw", method) if rng.randrange(2) else (method, "raw")
        predictions_for_id = predictions[sample["id"]]
        sheet.append({
            "record_id": record_id, "question": sample["question"],
            "reference_points": " | ".join(sample["reference_points"]),
            "answer_a": predictions_for_id[a], "answer_b": predictions_for_id[b],
            **{f"{axis}_{side}": "" for side in ("a", "b") for axis in AXES},
            "note": "",
        })
        key.append({
            "record_id": record_id, "prompt_id": sample["id"], "category": sample["category"],
            "needs_detail": sample["needs_detail"], "a": a, "b": b,
        })
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "rating_sheet.csv", sheet)
    write_csv(output / "key.csv", key)


def score(ratings_path, key_path):
    ratings = read_csv(ratings_path)
    key_rows = read_csv(key_path)
    key = {r["record_id"]: r for r in key_rows}
    if len(key) != len(key_rows) or len(ratings) != len(key) or {r["record_id"] for r in ratings} != set(key):
        raise ValueError("Missing, duplicate or unmatched rating IDs")
    totals = defaultdict(Counter)
    for row in ratings:
        entry = key[row["record_id"]]
        rank = {}
        for side in ("a", "b"):
            values = [int(row[f"{axis}_{side}"]) for axis in AXES]
            if values[0] not in (0, 1) or any(not 0 <= n <= 2 for n in values[1:]):
                raise ValueError(f"Invalid rating in {row['record_id']}")
            errors, coverage, extra, redundancy = values
            rank[entry[side]] = (-errors, coverage, extra, -redundancy)
        method = entry["b"] if entry["a"] == "raw" else entry["a"]
        outcome = "wins" if rank[method] > rank["raw"] else "ties" if rank[method] == rank["raw"] else "losses"
        for group in ("all", entry["category"], f"detail_{entry['needs_detail']}"):
            totals[(method, group)][outcome] += 1
            totals[(method, group)]["coverage_at_least_baseline"] += rank[method][1] >= rank["raw"][1]
    return {
        f"{method}/{group}": {**counts, "win_rate_ties_half": (
            counts["wins"] + 0.5 * counts["ties"]
        ) / (counts["wins"] + counts["ties"] + counts["losses"])}
        for (method, group), counts in totals.items()
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="command", required=True)
    prep = commands.add_parser("prepare")
    prep.add_argument("--predictions", type=Path, required=True)
    prep.add_argument("--output", type=Path, required=True)
    agg = commands.add_parser("score")
    agg.add_argument("--ratings", type=Path, required=True)
    agg.add_argument("--key", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "prepare":
        prepare(args.predictions, args.output)
    else:
        print(json.dumps(score(args.ratings, args.key), ensure_ascii=False, indent=2))
