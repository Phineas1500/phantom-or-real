#!/usr/bin/env python3
"""Item DL pooled verdict (registered: docs/causal_handle_directions.md item
DL): complete linear erasure of correctness, 128 balanced rows, greedy.
Primary arm erase_within (class-mean differences inside heights 3 and 4, every
position); 54th prediction = it is not both below baseline and below both
matched controls. The _tail arms (last prompt position and decode) are read
against their own controls.

Pools the shard jsonls by source row, computes row-cluster bootstrap CIs (10k,
seed 20260704) for every arm's dP(strong) against the in-job baseline and for
the registered paired contrasts, runs the delivery audit from the hook
telemetry, and evaluates the branch rule mechanically.
Usage: stage2_leace_erasure_pool.py [--jsonl-glob ...] [--out ...]"""
from __future__ import annotations

import argparse
import glob
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

LAYERS = ("L15", "L30", "L40", "L45", "L53")
PRIMARY, SHUFFLE, RANDWRITE = "erase_within", "erase_control_within_shuffle", "erase_control_within_randwrite"
TAILS = (("erase_within_tail", "erase_control_within_shuffle_tail"), ("erase_cellmeans_tail", "erase_control_toppc7_tail"))
CLAMPS = (PRIMARY, SHUFFLE) + tuple(c for pair in TAILS for c in pair)
CONTRASTS = ((PRIMARY, SHUFFLE), (PRIMARY, RANDWRITE)) + TAILS + (("erase_within_tail", PRIMARY), ("erase_cellmeans_tail", "erase_within_tail"))


def boot(deltas: np.ndarray, rng: np.random.Generator, n_boot: int = 10000) -> dict:
    draws = deltas[rng.integers(0, len(deltas), (n_boot, len(deltas)))].mean(axis=1)
    lo, hi = np.percentile(draws, [2.5, 97.5])
    return {"mean": float(deltas.mean()), "ci": [float(lo), float(hi)], "n_rows": int(len(deltas)),
            "sign": "neg" if hi < 0 else ("pos" if lo > 0 else "straddle")}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jsonl-glob", default="results/stage2/erasure/leace_erasure_27b_property_shard*of*.jsonl")
    parser.add_argument("--expect-rows", type=int, default=128)
    parser.add_argument("--report-glob", default="docs/leace_erasure_27b_property_shard*of*.json")
    parser.add_argument("--eraser-sha256", default="01acc1b8146ff7267bc81d0b1168d7c90c6d7322b1250cd30125f2731ef11bf4")
    parser.add_argument("--out", type=Path, default=Path("docs/leace_erasure_27b_property_pooled.json"))
    args = parser.parse_args()
    cells: dict[str, dict[int, dict]] = defaultdict(dict)
    for path in sorted(glob.glob(args.jsonl_glob)):
        for line in open(path):
            row = json.loads(line)
            cells[row["condition"]][int(row["source_row_index"])] = row
    rows = sorted(cells["baseline"])
    conditions = [c for c in cells if c != "baseline"]
    shas = {json.loads(Path(f).read_text())["oblique_config"]["eraser_npz_sha256"] for f in glob.glob(args.report_glob)}
    complete = len(rows) == args.expect_rows and all(sorted(cells[c]) == rows for c in conditions) and shas == {args.eraser_sha256}
    rng = np.random.default_rng(20260704)
    correct = {c: np.array([float(cells[c][i]["is_correct_strong"]) for i in rows]) for c in cells if sorted(cells[c]) == rows}
    orig = np.array([bool(cells["baseline"][i]["original_is_correct_strong"]) for i in rows])
    base = correct["baseline"]

    arms = {}
    for c in conditions:
        if c not in correct:
            continue
        parsed = np.array([not cells[c][i]["parse_failed"] for i in rows])
        arms[c] = {"strong_accuracy": float(correct[c].mean()), "dP": boot(correct[c] - base, rng), "parse_rate": float(parsed.mean()),
                   "strong_given_parsed": float(correct[c][parsed].mean()) if parsed.any() else None,
                   "dP_baseline_correct_rows": boot((correct[c] - base)[base == 1], rng) if (base == 1).any() else None,
                   "dP_baseline_incorrect_rows": boot((correct[c] - base)[base == 0], rng) if (base == 0).any() else None,
                   "true_to_false": int(((base == 1) & (correct[c] == 0)).sum()), "false_to_true": int(((base == 0) & (correct[c] == 1)).sum())}
    contrasts = {f"{a}_minus_{b}": boot(correct[a] - correct[b], rng) for a, b in CONTRASTS if a in correct and b in correct}

    def telemetry(c: str) -> dict:
        out = {}
        for layer in LAYERS:
            seg = defaultdict(lambda: defaultdict(list))
            for i in rows:
                for name in ("prompt", "decode"):
                    for k, v in cells[c][i]["hook_summary"][layer].get(name, {}).items():
                        seg[name][k].append(v)
            out[layer] = {name: {k: float(np.mean(v)) for k, v in vals.items()} for name, vals in seg.items()}
        return out

    tele = {c: telemetry(c) for c in conditions if c in correct}
    def ratio(c: str, layer: str) -> float:
        """Read RMS after over before: on the prompt forward, or for a tail arm
        (one prompt position) over every position it clamps (amendment of
        2026-12-03: at one in-distribution position the bf16 residue alone
        exceeds 10% at L15 and L30)."""
        segs = [tele[c][layer][name] for name in (("prompt", "decode") if c.endswith("_tail") else ("prompt",))]
        pooled = lambda key: sum(seg["positions"] * seg[key] ** 2 for seg in segs) ** 0.5
        return pooled("read_rms_after") / pooled("read_rms_before")

    delivery = {c: {"read_after_over_before_max": max(ratio(c, layer) for layer in LAYERS)} for c in CLAMPS if c in tele}
    for c in delivery:
        delivery[c]["valid"] = bool(delivery[c]["read_after_over_before_max"] <= 0.10)
    if RANDWRITE in tele and PRIMARY in tele:
        load = [tele[RANDWRITE][layer]["prompt"]["mean_edit_norm"] / tele[PRIMARY][layer]["prompt"]["mean_edit_norm"] for layer in LAYERS]
        kept = [ratio(RANDWRITE, layer) for layer in LAYERS]
        delivery[RANDWRITE] = {"edit_norm_over_within": load, "read_after_over_before": kept,
                               "valid": bool(abs(load[0] - 1) <= 0.05 and all(0.5 <= v <= 2 for v in load) and all(abs(v - 1) <= 0.10 for v in kept))}

    def neg(key: str, table: dict = arms) -> bool:
        entry = table.get(key)
        return bool(entry and (entry["dP"] if "dP" in entry else entry)["sign"] == "neg")

    valid = bool(complete and PRIMARY in arms and all(delivery.get(c, {}).get("valid") for c in (PRIMARY, SHUFFLE, RANDWRITE)))
    if not valid:
        branch = "EXECUTION-INVALID"
    elif not neg(PRIMARY):
        branch = "FREE"
    else:
        beyond = [neg(f"{PRIMARY}_minus_{b}", contrasts) for b in (SHUFFLE, RANDWRITE)]
        branch = "COSTLY-BEYOND-CONTROLS" if all(beyond) else ("COSTLY-LIKE-CONTROLS" if not any(beyond) else "COSTLY-MIXED")
    out = {"script": "scripts/stage2_leace_erasure_pool.py", "n_rows": len(rows), "complete": complete, "eraser_sha256_in_shards": sorted(shas),
           "baseline": {"strong_accuracy": float(base.mean()), "on_originally_correct": float(base[orig].mean()), "on_originally_incorrect": float(base[~orig].mean()),
                        "originally_correct_minus_incorrect": float(base[orig].mean() - base[~orig].mean())},
           "arms": arms, "contrasts": contrasts, "delivery": delivery, "telemetry": tele,
           "prediction_54": {"statement": "erase_within is not worse than baseline and than both matched controls (the branch is not COSTLY-BEYOND-CONTROLS)",
                             "pass": bool(valid and branch != "COSTLY-BEYOND-CONTROLS")},
           "tail": {a: {"valid": bool(delivery.get(a, {}).get("valid") and delivery.get(b, {}).get("valid")), "free": not neg(a),
                        "worse_than_control": neg(f"{a}_minus_{b}", contrasts)} for a, b in TAILS if a in arms and b in arms},
           "mde_half_width": (arms[PRIMARY]["dP"]["ci"][1] - arms[PRIMARY]["dP"]["ci"][0]) / 2 if PRIMARY in arms else None, "branch": branch}
    args.out.write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps({k: out[k] for k in ("n_rows", "complete", "baseline", "delivery", "prediction_54", "tail", "mde_half_width", "branch")}, indent=1))
    for c, a in arms.items():
        print(f"{c:28s} acc {a['strong_accuracy']:.3f} dP {a['dP']['mean']:+.3f} [{a['dP']['ci'][0]:+.3f}, {a['dP']['ci'][1]:+.3f}] parse {a['parse_rate']:.2f}")
    for c, a in contrasts.items():
        print(f"{c:52s} {a['mean']:+.3f} [{a['ci'][0]:+.3f}, {a['ci'][1]:+.3f}]")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
