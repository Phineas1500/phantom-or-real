#!/usr/bin/env python3
"""Item DR pooled verdict (registered: docs/causal_handle_directions.md item
DR): does setting the coordinate along a better-penalized correctness probe
change the answer? Set A = item DL's 64 stage-1-incorrect rows pushed toward
correct, set B = its 64 stage-1-correct rows pushed toward incorrect, plus the
primary upward push as the floor guard. Greedy, readout site, five layers.

Primary: up_p4_t3 on set A. 55th prediction = it is not both above baseline and
above its shuffled-label control. Row bootstrap (10k, seed 20260704); gates and
branches are evaluated mechanically.
Usage: stage2_probe_push_pool.py --eraser-sha256 SHA [--set-a GLOB ...]"""
from __future__ import annotations

import argparse
import glob
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from scripts.stage2_leace_erasure_pool import LAYERS, boot  # noqa: E402

arm = "erase_{}_tail".format
PRIMARY, CONTROL = arm("up_p4_t3"), arm("up_ctl_p4_t3")
SETS = {"A": tuple(map(arm, ("up_p4_t1", "up_p4_t3", "up_p3_t3", "up_ctl_p4_t3", "up_cm_t1", "up_cm_t3", "up_ctl_cm_t3"))),
        "B": tuple(map(arm, ("up_p4_t3", "down_p4_t3", "down_ctl_p4_t3", "down_cm_t3", "down_ctl_cm_t3")))}
CONTRASTS = {"A": ((PRIMARY, CONTROL), (arm("up_p3_t3"), CONTROL), (arm("up_cm_t3"), arm("up_ctl_cm_t3"))),
             "B": ((arm("down_p4_t3"), arm("down_ctl_p4_t3")), (arm("down_cm_t3"), arm("down_ctl_cm_t3")))}
INERT_BELOW, FLOOR_SHARE, MIN_BASELINE_MATCH, DELIVERY_MAX = 0.10, 0.5, 62, 0.10


def load(pattern: str) -> dict[str, dict[int, dict]]:
    cells: dict[str, dict[int, dict]] = defaultdict(dict)
    for path in sorted(glob.glob(pattern)):
        for line in open(path):
            row = json.loads(line)
            cells[row["condition"]][int(row["source_row_index"])] = row
    return cells


def delivery(cells: dict[int, dict], condition: str) -> dict:
    """Coordinate RMS about its target, after over before, pooled over the last
    prompt position and the decode steps; the prompt position alone is reported.
    The class-mean arms are gated at L30-L53 (L15 misses offline in bf16)."""
    def ratio(layer: str, segments: tuple[str, ...]) -> float:
        segs = [row["hook_summary"][layer][s] for row in cells.values() for s in segments if s in row["hook_summary"][layer]]
        total = {k: sum(s["positions"] * s[k] ** 2 for s in segs) for k in ("read_rms_after", "read_rms_before")}
        return float((total["read_rms_after"] / total["read_rms_before"]) ** 0.5)

    pooled = {layer: ratio(layer, ("prompt", "decode")) for layer in LAYERS}
    gated = [v for layer, v in pooled.items() if not ("_cm_" in condition and layer == "L15")]
    return {"pooled": pooled, "prompt_only": {layer: ratio(layer, ("prompt",)) for layer in LAYERS}, "valid": bool(max(gated) <= DELIVERY_MAX)}


def branch(dp: dict, contrast: dict, valid: bool, floor: bool) -> str:
    if not valid:
        return "EXECUTION-INVALID"
    if dp["sign"] == "pos":
        return "REPAIRS" if contrast["sign"] == "pos" else "MOVES-LIKE-CONTROL"
    if floor:
        return "FLOOR"
    if dp["sign"] == "neg":
        return "HARMFUL"
    return "INERT" if dp["ci"][1] < INERT_BELOW else "UNRESOLVED"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--set-a", default="results/stage2/erasure/probe_push_27b_property_A?of4.jsonl")
    parser.add_argument("--set-b", default="results/stage2/erasure/probe_push_27b_property_B?of4.jsonl")
    parser.add_argument("--reports", default="docs/probe_push_27b_property_[AB]?of4.json")
    parser.add_argument("--reference", default="results/stage2/erasure/leace_erasure_27b_property_shard?of10.jsonl")
    parser.add_argument("--eraser-sha256", required=True)
    parser.add_argument("--expect-rows", type=int, default=64)
    parser.add_argument("--out", type=Path, default=Path("docs/probe_push_27b_property_pooled.json"))
    args = parser.parse_args()
    reference = load(args.reference)["baseline"]
    shas = {json.loads(Path(f).read_text())["oblique_config"]["eraser_npz_sha256"] for f in glob.glob(args.reports)}
    rng = np.random.default_rng(20260704)
    sets, complete = {}, shas == {args.eraser_sha256}
    for name, pattern in (("A", args.set_a), ("B", args.set_b)):
        cells = load(pattern)
        rows = sorted(cells["baseline"])
        ok = (len(rows) == args.expect_rows and set(cells) == {"baseline", *SETS[name]} and all(sorted(cells[c]) == rows for c in cells)
              and all(bool(cells["baseline"][i]["original_is_correct_strong"]) == (name == "B") for i in rows))
        if not ok:
            raise SystemExit(f"set {name} incomplete: {len(rows)} rows, " + ", ".join(f"{c} {len(v)}" for c, v in sorted(cells.items())))
        strong = {c: np.array([float(cells[c][i]["is_correct_strong"]) for i in rows]) for c in cells}
        base = strong["baseline"]
        match = int(sum(bool(reference[i]["is_correct_strong"]) == bool(b) for i, b in zip(rows, base)))
        sets[name] = {"n_rows": len(rows), "baseline_accuracy": float(base.mean()), "baseline_matches_item_dl": match, "baseline_valid": match >= MIN_BASELINE_MATCH,
                      "baseline_parse_rate": float(np.mean([not cells["baseline"][i]["parse_failed"] for i in rows])),
                      "arms": {c: {"accuracy": float(strong[c].mean()), "dP": boot(strong[c] - base, rng), "gained": int(((base == 0) & (strong[c] == 1)).sum()),
                                   "lost": int(((base == 1) & (strong[c] == 0)).sum()), "parse_rate": float(np.mean([not cells[c][i]["parse_failed"] for i in rows])),
                                   "delivery": delivery(cells[c], c)} for c in SETS[name]},
                      "contrasts": {f"{a}_minus_{b}": boot(strong[a] - strong[b], rng) for a, b in CONTRASTS[name]}}
    a, b = sets["A"], sets["B"]
    floor_guard = {"set_b_accuracy_under_primary_push": b["arms"][PRIMARY]["accuracy"], "set_b_baseline": b["baseline_accuracy"]}
    floor = floor_guard["set_b_accuracy_under_primary_push"] < FLOOR_SHARE * b["baseline_accuracy"]
    gates = complete and a["baseline_valid"] and b["baseline_valid"]

    def read(treated: str, control: str, use_floor: bool) -> str:
        valid = gates and all(a["arms"][c]["delivery"]["valid"] for c in (treated, control)) and (not use_floor or b["arms"][PRIMARY]["delivery"]["valid"])
        return branch(a["arms"][treated]["dP"], a["contrasts"][f"{treated}_minus_{control}"], valid, floor and use_floor)

    primary = read(PRIMARY, CONTROL, True)
    influence = {}
    for treated, control in CONTRASTS["B"]:
        ok = gates and all(b["arms"][c]["delivery"]["valid"] for c in (treated, control))
        influence[treated] = "EXECUTION-INVALID" if not ok else ("INFLUENCES" if b["contrasts"][f"{treated}_minus_{control}"]["sign"] == "neg" else "NOT-SHOWN")
    out = {"script": "scripts/stage2_probe_push_pool.py", "complete": complete, "eraser_sha256_in_shards": sorted(shas), "branch": primary,
           "prediction_55": {"statement": "up_p4_t3 is not both above baseline and above its shuffled-label control on set A",
                             "pass": None if primary in ("EXECUTION-INVALID", "FLOOR") else primary != "REPAIRS"},
           "floor_guard": {**floor_guard, "floor": bool(floor)}, "secondary_up_cm_t3": read(arm("up_cm_t3"), arm("up_ctl_cm_t3"), False),
           "set_b_downward_push": influence, "sets": sets}
    args.out.write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps({k: out[k] for k in ("complete", "branch", "prediction_55", "floor_guard", "secondary_up_cm_t3", "set_b_downward_push")}, indent=1))
    for name, s in sets.items():
        print(f"set {name}: baseline {s['baseline_accuracy']:.3f}, matches DL on {s['baseline_matches_item_dl']}/{s['n_rows']}")
        for c, v in s["arms"].items():
            print(f"  {c:26s} acc {v['accuracy']:.3f} dP {v['dP']['mean']:+.3f} [{v['dP']['ci'][0]:+.3f}, {v['dP']['ci'][1]:+.3f}] +{v['gained']}/-{v['lost']} parse {v['parse_rate']:.2f} delivery max {max(v['delivery']['pooled'].values()):.3f}")
        for c, v in s["contrasts"].items():
            print(f"  {c:54s} {v['mean']:+.3f} [{v['ci'][0]:+.3f}, {v['ci'][1]:+.3f}]")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
