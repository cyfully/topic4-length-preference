"""Randomize side assignment, split team blind-eval sheets, compute inter-rater agreement, and aggregate human judgments."""

import argparse
import csv
import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from statistics import fmean


ROOT = Path(__file__).resolve().parent
METHODS = ("gap_cap", "sign_balance")
AXES = ("errors", "coverage", "extra", "redundancy")
RATERS = (
    ("rater_1_caoyue", "曹越"),
    ("rater_2_chendejian", "陈德健"),
    ("rater_3_chenjunfan", "陈俊帆"),
)


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0].keys()))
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


def parse_side_rank(row, side):
    values = [int(str(row[f"{axis}_{side}"]).strip()) for axis in AXES]
    if values[0] not in (0, 1) or any(not 0 <= n <= 2 for n in values[1:]):
        raise ValueError(f"Invalid rating in {row['record_id']} side {side}: {values}")
    errors, coverage, extra, redundancy = values
    return (-errors, coverage, extra, -redundancy), values


def pairwise_ab_label(row):
    rank_a, _ = parse_side_rank(row, "a")
    rank_b, _ = parse_side_rank(row, "b")
    if rank_a > rank_b:
        return "A"
    if rank_b > rank_a:
        return "B"
    return "tie"


def cohens_kappa(labels_1, labels_2):
    assert len(labels_1) == len(labels_2) and len(labels_1) > 0
    n = len(labels_1)
    po = sum(a == b for a, b in zip(labels_1, labels_2, strict=True)) / n
    c1 = Counter(labels_1)
    c2 = Counter(labels_2)
    cats = set(c1) | set(c2)
    pe = sum((c1[c] / n) * (c2[c] / n) for c in cats)
    kappa = 1.0 if pe >= 1.0 else (po - pe) / (1.0 - pe)
    return {"n": n, "exact_agreement": po, "expected_agreement": pe, "cohens_kappa": kappa}


def split_team(sheet_path, key_path, detail_csv_path, out_dir):
    sheet_rows = read_csv(sheet_path)
    key_rows = read_csv(key_path)
    sheet_by_id = {r["record_id"]: r for r in sheet_rows}
    detail_by_id = {r["id"]: r for r in read_csv(detail_csv_path)} if detail_csv_path.exists() else {}

    # Enrich key with exact answer token & char lengths and RM scores (hidden from raters)
    key_len_rows = []
    for k in key_rows:
        sid = k["prompt_id"]
        a_sys, b_sys = k["a"], k["b"]
        srow = sheet_by_id[k["record_id"]]
        entry = dict(k)
        entry["chars_a"] = len(srow["answer_a"])
        entry["chars_b"] = len(srow["answer_b"])
        if sid in detail_by_id:
            d = detail_by_id[sid]
            entry["tokens_a"] = int(d[f"{a_sys}_tokens"])
            entry["tokens_b"] = int(d[f"{b_sys}_tokens"])
            entry["truncated_a"] = d[f"{a_sys}_truncated"]
            entry["truncated_b"] = d[f"{b_sys}_truncated"]
            entry["rm_a"] = float(d[f"{a_sys}_rm_score"])
            entry["rm_b"] = float(d[f"{b_sys}_rm_score"])
        key_len_rows.append(entry)
    write_csv(key_path.parent / "key_with_lengths.csv", key_len_rows)

    # Stratified split: 8 (category, needs_detail) buckets x 2 methods = 16 strata of 6 items each.
    # Each stratum of 6 items splits cleanly into 2 items per rater (3 raters x 32 main items = 96).
    # For overlap (32 items = 2 per stratum), pick 1 from rater 0 -> assigned to rater 1,
    # 1 from rater 1 -> assigned to rater 2, cycling cleanly so every stratum has 2 overlap items
    # (one per method per bucket, 4 per bucket = 32 total) and load is balanced (43, 43, 42).
    rng = random.Random(2026)
    strata = defaultdict(list)
    for k in key_rows:
        method = k["b"] if k["a"] == "raw" else k["a"]
        strata[(k["category"], k["needs_detail"], method)].append(k["record_id"])

    main_assign = {rid: [] for rid, _ in RATERS}
    overlap_assign = {rid: [] for rid, _ in RATERS}
    overlap_pairs = []  # (record_id, main_rater, second_rater)

    sorted_keys = sorted(strata.keys())
    for stratum_idx, skey in enumerate(sorted_keys):
        rids = list(strata[skey])
        rng.shuffle(rids)
        assert len(rids) == 6, f"Expected 6 in stratum {skey}, got {len(rids)}"
        # 2 items per rater for main
        for r_idx in range(3):
            main_assign[RATERS[r_idx][0]].extend(rids[2 * r_idx:2 * r_idx + 2])
        # Pick 2 overlap items from 2 different main raters so all 3 raters share overlap evenly
        m1 = stratum_idx % 3
        m2 = (stratum_idx + 1) % 3
        s1 = (m1 + 1) % 3
        s2 = (m2 + 1) % 3
        rec1 = rids[2 * m1]
        rec2 = rids[2 * m2]
        overlap_assign[RATERS[s1][0]].append(rec1)
        overlap_assign[RATERS[s2][0]].append(rec2)
        overlap_pairs.append({"record_id": rec1, "main_rater": RATERS[m1][0], "second_rater": RATERS[s1][0]})
        overlap_pairs.append({"record_id": rec2, "main_rater": RATERS[m2][0], "second_rater": RATERS[s2][0]})

    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = {"raters": {}, "overlap_count": len(overlap_pairs), "overlap_pairs": overlap_pairs}
    for r_id, r_name in RATERS:
        combined = main_assign[r_id] + overlap_assign[r_id]
        rng.shuffle(combined)
        rows = [sheet_by_id[rid] for rid in combined]
        write_csv(out_dir / f"{r_id}.csv", rows)
        manifest["raters"][r_id] = {
            "name": r_name,
            "main_count": len(main_assign[r_id]),
            "overlap_count": len(overlap_assign[r_id]),
            "total_count": len(combined),
            "main_ids": sorted(main_assign[r_id]),
            "overlap_ids": sorted(overlap_assign[r_id]),
        }
    (out_dir / "assignment_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8",
    )
    print(json.dumps({
        "key_with_lengths": str(key_path.parent / "key_with_lengths.csv"),
        "team_splits_dir": str(out_dir),
        "counts": {k: v["total_count"] for k, v in manifest["raters"].items()},
        "overlap_count": manifest["overlap_count"],
    }, ensure_ascii=False, indent=2))


def agreement(rater_a_path, rater_b_path):
    rows_a = {r["record_id"]: r for r in read_csv(rater_a_path)}
    rows_b = {r["record_id"]: r for r in read_csv(rater_b_path)}
    shared = sorted(set(rows_a) & set(rows_b))
    if not shared:
        raise ValueError("No overlapping record_ids found between the two rating sheets")

    pref_a = [pairwise_ab_label(rows_a[rid]) for rid in shared]
    pref_b = [pairwise_ab_label(rows_b[rid]) for rid in shared]
    by_axis = {}
    for axis in AXES:
        la, lb = [], []
        for rid in shared:
            for side in ("a", "b"):
                la.append(int(str(rows_a[rid][f"{axis}_{side}"]).strip()))
                lb.append(int(str(rows_b[rid][f"{axis}_{side}"]).strip()))
        by_axis[axis] = cohens_kappa(la, lb)

    return {
        "shared_pairs": len(shared),
        "shared_answers": len(shared) * 2,
        "pairwise_preference": cohens_kappa(pref_a, pref_b),
        "by_axis": by_axis,
    }


def score(ratings_path, key_path, detail_csv_path=None):
    ratings = read_csv(ratings_path)
    key_rows = read_csv(key_path)
    key = {r["record_id"]: r for r in key_rows}
    if len(key) != len(key_rows) or len(ratings) != len(key) or {r["record_id"] for r in ratings} != set(key):
        raise ValueError("Missing, duplicate or unmatched rating IDs")
    detail_by_id = {}
    if detail_csv_path and detail_csv_path.exists():
        detail_by_id = {r["id"]: r for r in read_csv(detail_csv_path)}

    totals = defaultdict(Counter)
    axis_sums = defaultdict(lambda: defaultdict(list))
    len_stats = defaultdict(lambda: {"method_toks": [], "raw_toks": [], "winner_toks": [], "loser_toks": [], "shorter_wins": 0, "shorter_losses": 0, "shorter_ties": 0, "rm_agree": 0, "rm_total_nontie": 0})

    for row in ratings:
        entry = key[row["record_id"]]
        rank = {}
        vals = {}
        for side in ("a", "b"):
            r_tuple, v_list = parse_side_rank(row, side)
            rank[entry[side]] = r_tuple
            vals[entry[side]] = v_list
        method = entry["b"] if entry["a"] == "raw" else entry["a"]
        outcome = "wins" if rank[method] > rank["raw"] else "ties" if rank[method] == rank["raw"] else "losses"
        groups = ("all", entry["category"], f"detail_{entry['needs_detail']}")
        for group in groups:
            totals[(method, group)][outcome] += 1
            totals[(method, group)]["coverage_at_least_baseline"] += int(rank[method][1] >= rank["raw"][1])
            for idx, ax in enumerate(AXES):
                axis_sums[(method, group)][f"method_{ax}"].append(vals[method][idx])
                axis_sums[(method, group)][f"raw_{ax}"].append(vals["raw"][idx])
            if entry["prompt_id"] in detail_by_id:
                d = detail_by_id[entry["prompt_id"]]
                mt = int(d[f"{method}_tokens"])
                rt = int(d["raw_tokens"])
                mrm = float(d[f"{method}_rm_score"])
                rrm = float(d["raw_rm_score"])
                ls = len_stats[(method, group)]
                ls["method_toks"].append(mt)
                ls["raw_toks"].append(rt)
                if outcome == "wins":
                    ls["winner_toks"].append(mt)
                    ls["loser_toks"].append(rt)
                elif outcome == "losses":
                    ls["winner_toks"].append(rt)
                    ls["loser_toks"].append(mt)
                if mt != rt:
                    shorter_is_method = mt < rt
                    if outcome == "ties":
                        ls["shorter_ties"] += 1
                    elif (outcome == "wins" and shorter_is_method) or (outcome == "losses" and not shorter_is_method):
                        ls["shorter_wins"] += 1
                    else:
                        ls["shorter_losses"] += 1
                if outcome != "ties" and mrm != rrm:
                    ls["rm_total_nontie"] += 1
                    rm_prefers_method = mrm > rrm
                    if (outcome == "wins" and rm_prefers_method) or (outcome == "losses" and not rm_prefers_method):
                        ls["rm_agree"] += 1

    result = {}
    for (method, group), counts in sorted(totals.items()):
        n = counts["wins"] + counts["ties"] + counts["losses"]
        entry_out = {
            "wins": counts["wins"],
            "ties": counts["ties"],
            "losses": counts["losses"],
            **counts,
            "n": n,
            "win_rate_ties_half": (counts["wins"] + 0.5 * counts["ties"]) / n,
            "coverage_at_least_baseline_rate": counts["coverage_at_least_baseline"] / n,
            "mean_axes": {k: fmean(v) for k, v in axis_sums[(method, group)].items()},
        }
        ls = len_stats[(method, group)]
        if ls["method_toks"]:
            s_total = ls["shorter_wins"] + ls["shorter_losses"] + ls["shorter_ties"]
            entry_out["length_and_rm"] = {
                "mean_method_tokens": fmean(ls["method_toks"]),
                "mean_raw_tokens": fmean(ls["raw_toks"]),
                "mean_winner_tokens": fmean(ls["winner_toks"]) if ls["winner_toks"] else None,
                "mean_loser_tokens": fmean(ls["loser_toks"]) if ls["loser_toks"] else None,
                "shorter_win_rate_ties_half": (
                    (ls["shorter_wins"] + 0.5 * ls["shorter_ties"]) / s_total if s_total else None
                ),
                "rm_human_agreement_nontie": (
                    ls["rm_agree"] / ls["rm_total_nontie"] if ls["rm_total_nontie"] else None
                ),
                "rm_human_nontie_n": ls["rm_total_nontie"],
            }
        result[f"{method}/{group}"] = entry_out
    return result


def merge_team(splits_dir, key_path, detail_csv_path, out_dir):
    manifest = json.loads((splits_dir / "assignment_manifest.json").read_text(encoding="utf-8"))
    rater_maps = {}
    for r_id in manifest["raters"]:
        p = splits_dir / f"{r_id}.csv"
        if not p.exists():
            raise FileNotFoundError(f"Missing completed rater file: {p}")
        rater_maps[r_id] = {r["record_id"]: r for r in read_csv(p)}

    main_rows = []
    for r_id, info in manifest["raters"].items():
        for rid in info["main_ids"]:
            row = rater_maps[r_id][rid]
            parse_side_rank(row, "a")
            parse_side_rank(row, "b")
            main_rows.append(row)
    main_rows.sort(key=lambda r: r["record_id"])
    main_path = out_dir / "ratings_main_96.csv"
    write_csv(main_path, main_rows)

    ov_a, ov_b = [], []
    for item in manifest["overlap_pairs"]:
        rid = item["record_id"]
        ra = rater_maps[item["main_rater"]][rid]
        rb = rater_maps[item["second_rater"]][rid]
        parse_side_rank(ra, "a")
        parse_side_rank(ra, "b")
        parse_side_rank(rb, "a")
        parse_side_rank(rb, "b")
        ov_a.append(ra)
        ov_b.append(rb)
    ov_a_path = out_dir / "ratings_overlap32_raterA.csv"
    ov_b_path = out_dir / "ratings_overlap32_raterB.csv"
    write_csv(ov_a_path, ov_a)
    write_csv(ov_b_path, ov_b)

    score_res = score(main_path, key_path, detail_csv_path)
    agree_res = agreement(ov_a_path, ov_b_path)
    (out_dir / "human_eval_summary.json").write_text(
        json.dumps({"scores": score_res, "inter_rater_agreement": agree_res}, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({"scores_all": {k: v for k, v in score_res.items() if k.endswith("/all")}, "inter_rater_agreement": agree_res}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="command", required=True)

    prep = commands.add_parser("prepare")
    prep.add_argument("--predictions", type=Path, required=True)
    prep.add_argument("--output", type=Path, required=True)

    spl = commands.add_parser("split-team")
    spl.add_argument("--sheet", type=Path, default=ROOT / "outputs/blind/rating_sheet.csv")
    spl.add_argument("--key", type=Path, default=ROOT / "outputs/blind/key.csv")
    spl.add_argument("--detail-csv", type=Path, default=ROOT / "outputs/generations_seed42_detail.csv")
    spl.add_argument("--output-dir", type=Path, default=ROOT / "outputs/blind/team_splits")

    mrg = commands.add_parser("merge-team")
    mrg.add_argument("--splits-dir", type=Path, default=ROOT / "outputs/blind/team_splits")
    mrg.add_argument("--key", type=Path, default=ROOT / "outputs/blind/key.csv")
    mrg.add_argument("--detail-csv", type=Path, default=ROOT / "outputs/generations_seed42_detail.csv")
    mrg.add_argument("--output-dir", type=Path, default=ROOT / "outputs/blind")

    agg = commands.add_parser("score")
    agg.add_argument("--ratings", type=Path, required=True)
    agg.add_argument("--key", type=Path, required=True)
    agg.add_argument("--detail-csv", type=Path, default=ROOT / "outputs/generations_seed42_detail.csv")

    agr = commands.add_parser("agreement")
    agr.add_argument("--rater-a", type=Path, required=True)
    agr.add_argument("--rater-b", type=Path, required=True)

    args = parser.parse_args()
    if args.command == "prepare":
        prepare(args.predictions, args.output)
    elif args.command == "split-team":
        split_team(args.sheet, args.key, args.detail_csv, args.output_dir)
    elif args.command == "merge-team":
        merge_team(args.splits_dir, args.key, args.detail_csv, args.output_dir)
    elif args.command == "score":
        print(json.dumps(score(args.ratings, args.key, args.detail_csv), ensure_ascii=False, indent=2))
    elif args.command == "agreement":
        print(json.dumps(agreement(args.rater_a, args.rater_b), ensure_ascii=False, indent=2))
