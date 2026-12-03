#!/usr/bin/env python3
"""Offline analysis AA (pre-specified: docs/causal_handle_directions.md) — do
label-free aim signals with different sources agree on the right candidate?
No new model runs: the WE blind strata of the WF real-text frame (59
hint-repairable rows from WX, 100 unrepairable, 60 correct-majority), where
Gemma has a 2x frozen-write branch at every candidate (k = 4).

Aimers, each naming one candidate or none: LOOP (output-first over Gemma's
branches, the WE selector), GAUGE (branch gauge argmax), QWEN (Qwen3.5-27B's
modal standard answer), COT (Gemma's modal chain-of-thought answer), and on
the 119 rows that have them CAD (1.5 logp_ctx - 0.5 logp_noctx) and PTRUE.
A rule "write at the candidate both A and B name, else keep the baseline"
is scored with Gemma's own branch at that candidate. Primary rule: LOOP and
QWEN. Frame net = 276/800 x stratum-weighted yield + 372/800 x collateral,
stratified row bootstrap. --plumbing prints only joins and the LOOP-alone
replication of WE."""
from __future__ import annotations
import argparse, gzip, json, sys
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
from wikihop_common import normalize_answer, parse_cot_answer  # noqa: E402

LS = Path("results/loop_screen")
PAIRS = [("LOOP", "QWEN"), ("LOOP", "COT"), ("QWEN", "COT"), ("GAUGE", "QWEN"), ("LOOP", "CAD"), ("QWEN", "CAD"), ("COT", "CAD")]


def modal(outputs):
    c = Counter(o for o in outputs if o)
    return c.most_common(1)[0][0] if c else None


def branches(files, tie_key):
    recs = [json.loads(l) for f in files for l in open(f)]
    rows = {}
    for i in sorted({r["id"] for r in recs}):
        mine = [r for r in recs if r["id"] == i]
        br = defaultdict(list)
        for r in mine:
            if r["condition"] == "delta_write" and r["rung"] == 2.0:
                br[normalize_answer(r["fired_candidate"])].append(r)
        base = [r for r in mine if r["condition"] == "baseline"]
        af = {c: float(np.mean([x["answers_fired"] for x in v])) for c, v in br.items()}
        gs = {c: (v[0].get("gauge_scores") or {}).get(tie_key, v[0]["gauge_score"]) for c, v in br.items()}
        rows[i] = {"base": float(np.mean([x["correct"] for x in base])), "base_modal": modal([normalize_answer(x["model_output"]) for x in base]),
                   "corr": {c: float(np.mean([x["correct"] for x in v])) for c, v in br.items()},
                   "LOOP": max(br, key=lambda c: (af[c], gs[c])), "GAUGE": max(br, key=lambda c: gs[c])}
    return rows


def grade_modal(path, arm, parse=lambda s: s):
    by = defaultdict(list)
    for l in open(path):
        r = json.loads(l)
        if r["arm"] == arm:
            by[r["id"]].append(normalize_answer(parse(r["model_output"]) or ""))
    return {i: modal(v) for i, v in by.items()}


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pins", type=Path, default=Path("docs/wikihop_we_pinned.json"))
    p.add_argument("--out", type=Path, default=Path("docs/wikihop_aim_agreement.json"))
    p.add_argument("--plumbing", action="store_true")
    args = p.parse_args()
    pins = json.load(open(args.pins))
    w_rep, w_unrep = pins["pool"]["weight_repairable"], pins["pool"]["weight_unrepairable"]
    s_dd, s_ok = pins["pool"]["n_doc_dependent"] / pins["pool"]["n_rows"], pins["pool"]["n_correct_majority"] / pins["pool"]["n_rows"]
    frame = {}
    for l in gzip.open(pins["frame"], "rt"):
        r = json.loads(l)
        frame[r["id"]] = {"gold": normalize_answer(r["answer"])}
    strata = {"repairable": branches([LS / "wikihop_wx_a.jsonl", LS / "wikihop_wx_b.jsonl"], "primary_L38"),
              "unrepairable": branches([LS / "wikihop_we_y1.jsonl", LS / "wikihop_we_y2.jsonl"], "primary_L38"),
              "correct": branches([LS / "wikihop_we_c.jsonl"], "primary_L38")}
    qwen = grade_modal(LS / "wikihop_wq_grades.jsonl", "std")
    cot = grade_modal(LS / "wikihop_wf_cot_grades.jsonl", "cot", parse_cot_answer)
    cad, ptrue = {}, {}
    for l in open(LS / "wz_wikihop_cand_scores.jsonl"):
        r = json.loads(l)
        c = {normalize_answer(k): v for k, v in r["candidates"].items()}
        cad[r["id"]] = max(c, key=lambda k: 1.5 * c[k]["logp_ctx"] - 0.5 * c[k]["logp_noctx"])
        ptrue[r["id"]] = max(c, key=lambda k: c[k]["p_true"])
    for rows in strata.values():
        for i, r in rows.items():
            r["gold"] = frame[i]["gold"]
            for name, src in (("QWEN", qwen), ("COT", cot), ("CAD", cad), ("PTRUE", ptrue)):
                r[name] = src.get(i) if src.get(i) in r["corr"] else None
    aimers = ["LOOP", "GAUGE", "QWEN", "COT", "CAD", "PTRUE"]
    rng = np.random.default_rng(20260822)

    def ci(vals_by_stratum, combine, draws=4000):
        arrs = {k: np.array(v, float) for k, v in vals_by_stratum.items()}
        out = [combine({k: a[rng.integers(0, len(a), len(a))].mean() for k, a in arrs.items()}) for _ in range(draws)]
        return [float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))]

    def rule(pick):
        """pick(row) -> candidate or None; per-stratum deltas vs baseline and the frame net."""
        d = {k: [(r["corr"][pick(r)] if pick(r) else r["base"]) - r["base"] for r in rows.values()] for k, rows in strata.items()}
        yld = lambda m: w_rep * m["repairable"] + w_unrep * m["unrepairable"]
        net = lambda m: s_dd * yld(m) + s_ok * m["correct"]
        mean = {k: float(np.mean(v)) for k, v in d.items()}
        return {"dP": mean, "dP_ci": {k: ci({k: v}, lambda m, k=k: m[k]) for k, v in d.items()},
                "acted": {k: float(np.mean([pick(r) is not None for r in rows.values()])) for k, rows in strata.items()},
                "precision_when_acted": {k: (float(np.mean([pick(r) == r["gold"] for r in rows.values() if pick(r)])) if any(pick(r) for r in rows.values()) else None)
                                         for k, rows in strata.items()},
                "blind_yield": yld(mean), "blind_yield_ci": ci(d, yld), "frame_net": net(mean), "frame_net_ci": ci(d, net)}

    out = {"weights": {"repairable": w_rep, "unrepairable": w_unrep, "doc_dependent_share": s_dd, "correct_share": s_ok},
           "n": {k: len(v) for k, v in strata.items()},
           "names_a_candidate": {a: {k: float(np.mean([r[a] is not None for r in rows.values()])) for k, rows in strata.items()} for a in aimers},
           "loop_alone": rule(lambda r: r["LOOP"])}
    if args.plumbing:
        print(json.dumps({k: out[k] for k in ("n", "names_a_candidate")}, indent=1))
        print("LOOP alone dP", out["loop_alone"]["dP"], "yield", round(out["loop_alone"]["blind_yield"], 4), "frame net", round(out["loop_alone"]["frame_net"], 4))
        return 0

    fail = {**strata["repairable"], **strata["unrepairable"]}
    out["aim_accuracy"] = {a: {k: float(np.mean([r[a] == r["gold"] for r in rows.values()])) for k, rows in strata.items()} for a in aimers}
    out["any_of_four_right"] = {k: float(np.mean([any(r[a] == r["gold"] for a in ("LOOP", "GAUGE", "QWEN", "COT")) for r in rows.values()])) for k, rows in strata.items()}
    out["pairs"] = {}
    for a, b in combinations(aimers, 2):
        rows = [r for r in fail.values() if r[a] and r[b]]
        if len(rows) < 20:
            continue
        ra, rb = np.array([r[a] == r["gold"] for r in rows]), np.array([r[b] == r["gold"] for r in rows])
        both_wrong = [r for r in rows if r[a] != r["gold"] and r[b] != r["gold"]]
        same = np.array([r[a] == r[b] for r in both_wrong], float)
        chance = np.array([1.0 / max(len(r["corr"]) - 1, 1) for r in both_wrong])
        phi = float(np.corrcoef(ra, rb)[0, 1]) if ra.std() > 0 and rb.std() > 0 else None
        excess = same - chance
        out["pairs"][f"{a}+{b}"] = {
            "n_failures_both_name": len(rows), "a_right": float(ra.mean()), "b_right": float(rb.mean()), "both_right": float((ra & rb).mean()),
            "phi": phi, "b_right_given_a_wrong": float(rb[~ra].mean()) if (~ra).any() else None,
            "agree": float(np.mean([r[a] == r[b] for r in rows])), "precision_when_agree": (float(np.mean([r[a] == r["gold"] for r in rows if r[a] == r[b]])) if any(r[a] == r[b] for r in rows) else None),
            "both_wrong": len(both_wrong), "same_wrong_candidate": float(same.mean()) if len(same) else None, "chance_same_wrong": float(chance.mean()) if len(chance) else None,
            "same_wrong_minus_chance_ci": ([float(np.percentile([excess[rng.integers(0, len(excess), len(excess))].mean() for _ in range(4000)], q)) for q in (2.5, 97.5)] if len(excess) else None)}
    agree = lambda a, b: (lambda r: r[a] if r[a] and r[a] == r[b] else None)
    out["rules"] = {f"{a}&{b}": rule(agree(a, b)) for a, b in PAIRS if all(any(r[x] for r in strata["unrepairable"].values()) for x in (a, b))}
    out["rules_119_only"] = {}
    for a, b in PAIRS:
        if f"{a}&{b}" not in out["rules"]:
            full = rule(agree(a, b))
            out["rules_119_only"][f"{a}&{b}"] = {k: {s: full[k][s] for s in ("repairable", "correct")} for k in ("dP", "dP_ci", "acted", "precision_when_acted")}
    out["single_aimers"] = {a: rule(lambda r, a=a: r[a]) for a in ("QWEN", "COT", "GAUGE")}
    qwen_right = {k: float(np.mean([qwen.get(i) == r["gold"] for i, r in rows.items()])) for k, rows in strata.items()}
    out["answer_with_qwen"] = {"accuracy": qwen_right, "minus_gemma_baseline": {k: qwen_right[k] - float(np.mean([r["base"] for r in rows.values()])) for k, rows in strata.items()}}
    prim = out["rules"]["LOOP&QWEN"]
    lq = out["pairs"]["LOOP+QWEN"]
    out["primary"] = {"rule": "LOOP&QWEN", "frame_net": prim["frame_net"], "frame_net_ci": prim["frame_net_ci"], "agreement_aims": bool(prim["frame_net_ci"][0] > 0),
                      "shared_errors": bool(lq["same_wrong_minus_chance_ci"] and lq["same_wrong_minus_chance_ci"][0] > 0)}
    out["verdict"] = ("AGREEMENT-AIMS" if out["primary"]["agreement_aims"] else "AGREEMENT-DOES-NOT-AIM") + " / " + ("SHARED-ERRORS" if out["primary"]["shared_errors"] else "ERRORS-NOT-SHARED-ABOVE-CHANCE")
    args.out.write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps({k: out[k] for k in ("primary", "verdict")}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
