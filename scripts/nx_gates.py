#!/usr/bin/env python3
"""Item NX reader (registered: docs/causal_handle_directions.md item NX).
Stage 2: per-arm gold-address dP vs the in-job baseline; 43rd = NEURON_64
dP >= +0.18 with CI > 0 AND NEURON_64 - RANDOM_64 (draws pooled per row)
row-paired CI > 0. Stage 3: FREEZE_MLP gate (retains >= half of U's repair
-> QK-DIRECT); 44th = U - CLAMP_TOP >= 0.5 x (U - baseline) AND
CLAMP_RAND - CLAMP_TOP row-paired CI > 0. Delivery audit; decomposition
descriptives from the job summaries. Rider NX-r (--route): per row,
(arm - baseline) - 0.5 x (U - baseline); 47th = KEYS_FROZEN's CI < 0
(the keys are needed), 48th = VALUES_FROZEN's CI > 0 (routing suffices);
the two CIs name the route; void if U does not reproduce. Item NXQ
(Qwen3.5-27B) reads the same records through --rider and --route: 49th =
few_heads_suffice, 50th = keys_needed, 51st = values_needed. Rider NXQ-n:
52nd = neuron_write_specific (NEURON_64 - RANDOM_64 CI > 0 AND address
specificity CI > 0); neuron_contrasts are descriptive. Rider NXQ-l (stage 4
on Qwen, --emit-n 64 --emit-matched-seed): 53rd = lever_neurons_less_legible
(source - random win-rate CI < 0); the matched set, the top-16 / top-32
subsets and the per-pole rates are descriptive; --mined adds stage4_post_hoc
(other bars, a bar-free AUROC), written after the read."""
from __future__ import annotations
import argparse, json, sys
from collections import defaultdict
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
from wikihop_w1_gates import boot_ci  # noqa: E402


def load(files):
    gold, nongold, base, audit = defaultdict(lambda: defaultdict(list)), defaultdict(lambda: defaultdict(list)), defaultdict(list), [0, 0]
    for f in files:
        for line in open(f):
            r = json.loads(line)
            if r["condition"] == "baseline":
                base[r["id"]].append(r["correct"])
                continue
            audit[0] += 1
            audit[1] += any(c < 1 for c in r["hook_prefill_calls"]) or any(c < 1 for c in r["hook_positions_touched"]) or not r["hook_prefill_calls"]
            (gold if r["fired_is_gold"] else nongold)[r["condition"]][r["id"]].append(r["correct"])
    m = lambda d: {a: {i: float(np.mean(v)) for i, v in rows.items()} for a, rows in d.items()}
    return m(gold), m(nongold), {i: float(np.mean(v)) for i, v in base.items()}, {"n_fired_records": audit[0], "n_undelivered": audit[1], "valid": audit[1] == 0}


def arm_table(gold, nongold, base):
    out = {}
    for arm, g in sorted(gold.items()):
        rows = sorted(set(g) & set(base))
        d = [g[i] - base[i] for i in rows]
        rec = {"n": len(rows), "gold_rate": float(np.mean([g[i] for i in rows])), "baseline": float(np.mean([base[i] for i in rows])),
               "dP": float(np.mean(d)), "dP_ci": boot_ci(d)}
        if arm in nongold:
            sp = [g[i] - nongold[arm][i] for i in rows if i in nongold[arm]]
            rec.update({"nongold_address_gold_rate": float(np.mean([nongold[arm][i] for i in rows if i in nongold[arm]])),
                        "specificity": float(np.mean(sp)), "specificity_ci": boot_ci(sp)})
        out[arm] = rec
    return out


def paired(a, b):
    rows = sorted(set(a) & set(b))
    d = [a[i] - b[i] for i in rows]
    return {"n": len(rows), "mean": float(np.mean(d)), "ci": boot_ci(d)}


def route_read(gold, base, arms, summaries):
    """Rider NX-r: each frozen arm against half of U's in-job repair, row-paired."""
    rows = sorted(set(gold["U"]) & set(base))
    u = {i: gold["U"][i] - base[i] for i in rows}

    def vs_half(arm):
        d = [gold[arm][i] - base[i] - 0.5 * u[i] for i in rows]
        return {"mean": float(np.mean(d)), "ci": boot_ci(d), "retained_fraction": arms[arm]["dP"] / arms["U"]["dP"] if arms["U"]["dP"] else None}
    kf, vf = vs_half("KEYS_FROZEN"), vs_half("VALUES_FROZEN")
    k_needed, k_spare = kf["ci"][1] < 0, kf["ci"][0] > 0
    v_needed, v_spare = vf["ci"][1] < 0, vf["ci"][0] > 0
    route = {(True, False, False, True): "ROUTING", (False, True, True, False): "CONTENT",
             (True, False, True, False): "CONJUNCTIVE", (False, True, False, True): "REDUNDANT"}.get((k_needed, k_spare, v_needed, v_spare), "MIXED")
    tele = [r for s in summaries for r in json.loads(s.read_text()).get("route", {}).get("rows", [])]
    conds = sorted({a for r in tele for a in r["p_gold_first"]})
    return {"n": len(rows), "keys_frozen_vs_half_u": kf, "values_frozen_vs_half_u": vf,
            "u_minus_keys_frozen": paired(gold["U"], gold["KEYS_FROZEN"]), "u_minus_values_frozen": paired(gold["U"], gold["VALUES_FROZEN"]),
            "keys_frozen_minus_values_frozen": paired(gold["KEYS_FROZEN"], gold["VALUES_FROZEN"]),
            "prediction_47": {"pass": bool(k_needed), "reversed": bool(k_spare)}, "prediction_48": {"pass": bool(v_spare), "reversed": bool(v_needed)},
            "keys_needed": bool(k_needed), "keys_spare": bool(k_spare), "values_needed": bool(v_needed), "values_spare": bool(v_spare),
            "route": route,
            "prefill": {"n_rows": len(tele), "max_both_frozen_tv": max((r["tv"]["BOTH_FROZEN"] for r in tele), default=None),
                        "mean_tv_vs_no_write": {a: float(np.mean([r["tv"][a] for r in tele])) for a in sorted({a for r in tele for a in r["tv"]})},
                        "mean_p_gold_first": {a: float(np.mean([r["p_gold_first"][a] for r in tele])) for a in conds}}}


def emit_neurons(source_npz, summaries, path, n=32, seed=20261020, n_inter=21504, rand_layers=37, matched_seed=None):
    """Stage-4 neuron list: stage-1 top n by c pooled (mean) over the two cross-fit
    jobs' full vectors, pole = sign of the donor-mean activation change; stage-3
    top n by score summed over the jobs' top-256 lists, pole likewise; n seeded
    random neurons from layers 0..rand_layers-1, positive pole. With matched_seed,
    also one seeded random neuron per source neuron from the same layer, read on
    the same pole (set "matched")."""
    flats = [np.load(f)["flat_c"] for f in source_npz]
    if "n_inter" in np.load(source_npz[0]).files:
        n_inter = int(np.load(source_npz[0])["n_inter"][0])
    c = np.mean(flats, axis=0)
    src_layers = np.load(source_npz[0])["src_layers"]
    dact, read_score, read_dact = {}, defaultdict(float), {}
    for s in summaries:
        j = json.loads(s.read_text())
        for t in j.get("top_neurons", []):
            dact.setdefault((t["layer"], t["neuron"]), t["dact_mean"])
        for t in j.get("read_ranking", {}).get("top", []):
            read_score[(t["layer"], t["neuron"])] += t["score"]
            read_dact.setdefault((t["layer"], t["neuron"]), t["dact_mean"])
    out = []
    for i in np.argsort(-c)[:n]:
        L, j = int(src_layers[i // n_inter]), int(i % n_inter)
        out.append({"set": "source", "layer": L, "neuron": j, "pole": 1 if dact.get((L, j), 1.0) >= 0 else -1, "c_pooled": float(c[i])})
    for (L, j), sc in sorted(read_score.items(), key=lambda kv: -kv[1])[:n]:
        out.append({"set": "read", "layer": L, "neuron": j, "pole": 1 if read_dact[(L, j)] >= 0 else -1, "score_pooled": sc})
    for i in np.random.default_rng(seed).choice(rand_layers * n_inter, size=n, replace=False):
        out.append({"set": "random", "layer": int(i // n_inter), "neuron": int(i % n_inter), "pole": 1})
    if matched_seed is not None:
        rng, taken = np.random.default_rng(matched_seed), {(o["layer"], o["neuron"]) for o in out}
        for o in [o for o in out if o["set"] == "source"]:
            j = int(rng.integers(n_inter))
            while (o["layer"], j) in taken:
                j = int(rng.integers(n_inter))
            taken.add((o["layer"], j))
            out.append({"set": "matched", "layer": o["layer"], "neuron": j, "pole": o["pole"]})
    path.write_text(json.dumps({"neurons": out}, indent=1) + "\n")
    return out


def legibility(explanations, scored, frac=0.2):
    """45th: per neuron, fire = max pole-signed activation >= frac x its corpus fire
    scale; win if positives fire more often than near misses."""
    ex = {f"{n['set']}:{n['layer']}:{n['neuron']}": n for n in json.loads(explanations.read_text())["neurons"]}
    per_set = defaultdict(list)
    rows = []
    for rec in json.loads(scored.read_text())["scored"]:
        n = ex[rec["key"]]
        thr = frac * n["fire_scale"]
        rate = {k: float(np.mean([v >= thr for v in vals])) if vals else float("nan") for k, vals in rec["maxact"].items()}
        outcome = "win" if rate["positive"] > rate["near_miss"] else ("tie" if rate["positive"] == rate["near_miss"] else "lose")
        per_set[n["set"]].append(outcome == "win")
        rows.append({"key": rec["key"], "set": n["set"], "pole": n["pole"], "fire_scale": n["fire_scale"], "explanation": n["explanation"],
                     "bin": n["bin"], "fire_rates": rate, "outcome": outcome})
    summary = {}
    for k, v in per_set.items():
        mine = [r for r in rows if r["set"] == k]
        summary[k] = {"n": len(v), "win_rate": float(np.mean(v)),
                      "outcomes": {o: sum(r["outcome"] == o for r in mine) for o in ("win", "tie", "lose")},
                      "bins": {b: sum(r["bin"] == b for r in mine) for b in sorted({r["bin"] for r in rows})},
                      "fire_rate_mean": {kind: float(np.nanmean([r["fire_rates"][kind] for r in mine])) for kind in ("positive", "near_miss", "distant")},
                      "fire_scale_median": float(np.median([r["fire_scale"] for r in mine])),
                      "by_pole": {str(pl): {"n": sum(r["pole"] == pl for r in mine), "wins": sum(r["pole"] == pl and r["outcome"] == "win" for r in mine)}
                                  for pl in sorted({r["pole"] for r in mine})}}
        if k == "source":
            summary[k]["top"] = {str(m): {"n": len(v[:m]), "wins": int(sum(v[:m]))} for m in (16, 32) if len(v) > m}

    def minus(other):
        a, b = np.array(per_set.get("source", []), float), np.array(per_set.get(other, []), float)
        if not len(a) or not len(b):
            return {"diff": None, "ci": None}
        rng = np.random.default_rng(20260822)
        diffs = [rng.choice(a, len(a)).mean() - rng.choice(b, len(b)).mean() for _ in range(4000)]
        return {"diff": float(a.mean() - b.mean()), "ci": [float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))]}

    vs_rand, src = minus("random"), per_set.get("source", [])
    ci = vs_rand["ci"]
    p45 = bool(len(src) and np.mean(src) >= 0.75 and ci and ci[0] > 0)
    out = {"sets": summary, "source_minus_random": vs_rand, "prediction_45": {"pass": p45},
           "lever_neurons_less_legible": bool(ci and ci[1] < 0), "neurons": rows}
    if "matched" in per_set:
        out["source_minus_matched"] = minus("matched")
    return out


def legibility_post_hoc(explanations, scored, mined, fracs=(0.05, 0.1, 0.2, 0.3, 0.5)):
    """Descriptive, added after the NXQ-l read: does the win-rate gap depend on the
    20% bar? Win rates at other bars, a bar-free AUROC of positives over near misses,
    how close the best positive comes to the corpus fire scale, and the share of the
    top-20 contexts that come from the task's documents."""
    key = lambda n: f"{n['set']}:{n['layer']}:{n['neuron']}"
    ex = {key(n): n for n in json.loads(explanations.read_text())["neurons"]}
    task = {key(n): float(np.mean([c["source"] == "wf" for c in n["top_contexts"]])) for n in json.loads(mined.read_text())["neurons"]}
    auc = lambda a, b: float(np.mean((a[:, None] > b[None, :]) + 0.5 * (a[:, None] == b[None, :])))
    per = defaultdict(list)
    for rec in json.loads(scored.read_text())["scored"]:
        n, m = ex[rec["key"]], {k: np.array(v, float) for k, v in rec["maxact"].items()}
        fs = n["fire_scale"]
        per[n["set"]].append({"wins": [bool((m["positive"] >= f * fs).mean() > (m["near_miss"] >= f * fs).mean()) for f in fracs],
                              "best": float(m["positive"].max() / fs), "auc_near": auc(m["positive"], m["near_miss"]),
                              "auc_distant": auc(m["positive"], m["distant"]),
                              "silent": bool(max(m["positive"].max(), m["near_miss"].max()) < 0.2 * fs), "task": task[rec["key"]]})
    out = {s: {"n": len(v), "win_rate_at_bar": {str(f): float(np.mean([r["wins"][j] for r in v])) for j, f in enumerate(fracs)},
               "best_positive_over_fire_scale_median": float(np.median([r["best"] for r in v])),
               "auroc_positive_vs_near_miss_mean": float(np.mean([r["auc_near"] for r in v])),
               "auroc_positive_vs_near_miss_above_half": float(np.mean([r["auc_near"] > 0.5 for r in v])),
               "auroc_positive_vs_distant_mean": float(np.mean([r["auc_distant"] for r in v])),
               "silent_on_positives_and_near_misses": int(sum(r["silent"] for r in v)),
               "top_contexts_from_task_documents": float(np.mean([r["task"] for r in v]))} for s, v in per.items()}
    rng = np.random.default_rng(20260822)
    src = np.array([r["auc_near"] for r in per["source"]])
    for other in ("random", "matched"):
        if other in per:
            b = np.array([r["auc_near"] for r in per[other]])
            diffs = [rng.choice(src, len(src)).mean() - rng.choice(b, len(b)).mean() for _ in range(4000)]
            out[f"auroc_source_minus_{other}"] = {"diff": float(src.mean() - b.mean()), "ci": [float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))]}
    return out


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, nargs="*", default=[])
    p.add_argument("--read", type=Path, nargs="*", default=[])
    p.add_argument("--summaries", type=Path, nargs="*", default=[])
    p.add_argument("--rider", type=Path, nargs="*", default=[], help="rider NX-h records (HEAD_8, RANDOM_HEAD_8_*, NEURON_64_L30)")
    p.add_argument("--route", type=Path, nargs="*", default=[], help="rider NX-r records (U, KEYS_FROZEN, VALUES_FROZEN, BOTH_FROZEN)")
    p.add_argument("--out", type=Path, default=Path("docs/nx_gates.json"))
    p.add_argument("--emit-neurons", type=Path, help="write the stage-4 neuron list (needs --source-npz and --summaries) and exit")
    p.add_argument("--emit-n", type=int, default=32)
    p.add_argument("--emit-seed", type=int, default=20261020)
    p.add_argument("--emit-rand-layers", type=int, default=37)
    p.add_argument("--emit-matched-seed", type=int)
    p.add_argument("--source-npz", type=Path, nargs="*", default=[])
    p.add_argument("--explanations", type=Path)
    p.add_argument("--scored", type=Path)
    p.add_argument("--mined", type=Path, help="with --explanations and --scored: add the descriptive stage4_post_hoc block")
    args = p.parse_args()
    if args.emit_neurons:
        ns = emit_neurons(args.source_npz, args.summaries, args.emit_neurons, n=args.emit_n, seed=args.emit_seed,
                          rand_layers=args.emit_rand_layers, matched_seed=args.emit_matched_seed)
        print(f"{len(ns)} neurons -> {args.emit_neurons}")
        return 0
    out = {"summaries": {}}
    for s in args.summaries:
        j = json.loads(s.read_text())
        out["summaries"][f"{j['stage']}_{j['wx_job']}"] = {k: j.get(k) for k in ("frozen", "decomposition", "arms", "audit", "read_ranking")
                                                          if k in j and k not in ("read_ranking",)} | (
            {"read_top_share_of_score": j["read_ranking"]["top_share_of_score"]} if "read_ranking" in j else {})
    verdict = []
    if args.source:
        gold, nongold, base, audit = load(args.source)
        arms = arm_table(gold, nongold, base)
        rand = defaultdict(list)
        for arm, g in gold.items():
            if arm.startswith("RANDOM_64"):
                for i, v in g.items():
                    rand[i].append(v)
        rand = {i: float(np.mean(v)) for i, v in rand.items()}
        n64 = arms.get("NEURON_64")
        vs_rand = paired(gold["NEURON_64"], rand) if n64 and rand else None
        p43 = bool(n64 and n64["dP"] >= 0.18 and n64["dP_ci"][0] > 0 and vs_rand and vs_rand["ci"][0] > 0)
        out["stage2"] = {"audit": audit, "arms": arms, "neuron64_minus_random64": vs_rand,
                         "u_nomassive_minus_u": paired(gold["U_NOMASSIVE"], gold["U"]) if "U_NOMASSIVE" in gold and "U" in gold else None,
                         "prediction_43": {"pass": p43, "bar_dP": 0.18},
                         "neuron_write_specific": bool(vs_rand and vs_rand["ci"][0] > 0 and n64 and n64.get("specificity_ci", [0])[0] > 0)}
        if "NEURON_64_ALONG_U" in gold:
            g = dict(gold, RANDOM_64=rand)
            summed = next(a for a in gold if a.startswith("NEURON_64_L"))
            out["stage2"]["neuron_contrasts"] = {f"{a}_minus_{b}": paired(g[a], g[b]) for a, b in (
                ("NEURON_64", "U"), ("NEURON_64", "NEURON_64_ALONG_U"), ("NEURON_64_ALONG_U", "U"),
                ("NEURON_64_ALONG_U", "NEURON_64_OFF_U"), ("NEURON_64_OFF_U", "RANDOM_64"), ("NEURON_64", summed),
                (summed, "U"), ("NEURON_16", "NEURON_64"), ("NEURON_1024", "NEURON_64")) if a in g and b in g}
        verdict.append("FEW-NEURONS-SUFFICE" if p43 else "DISTRIBUTED-SOURCE")
        if not audit["valid"]:
            verdict[-1] += " (EXECUTION-INVALID)"
    if args.read:
        gold, nongold, base, audit = load(args.read)
        arms = arm_table(gold, nongold, base)
        rows = sorted(set(gold["U"]) & set(base))
        u_rep = float(np.mean([gold["U"][i] - base[i] for i in rows]))
        freeze_rep = arms["FREEZE_MLP"]["dP"]
        gate_qk = freeze_rep >= 0.5 * u_rep
        removed_top = u_rep - arms["CLAMP_TOP"]["dP"]
        rand_minus_top = paired(gold["CLAMP_RAND"], gold["CLAMP_TOP"])
        p44 = (not gate_qk) and removed_top >= 0.5 * u_rep and rand_minus_top["ci"][0] > 0
        out["stage3"] = {"audit": audit, "arms": arms, "u_in_job_repair": u_rep,
                         "freeze_gate": {"freeze_repair": freeze_rep, "retained_fraction": freeze_rep / u_rep if u_rep else None, "qk_direct": gate_qk},
                         "u_minus_freeze": paired(gold["U"], gold["FREEZE_MLP"]),
                         "clamp_top_removed": removed_top, "clamp_rand_minus_clamp_top": rand_minus_top,
                         "prediction_44": {"read": not gate_qk, "pass": p44}}
        u_ci = arms["U"]["dP_ci"]
        out["stage3"]["u_reproduced"] = u_ci[0] > 0
        if u_ci[0] <= 0:
            out["stage3"]["prediction_44"] = {"read": False, "pass": False}
            verdict.append("U-NOT-REPRODUCED (stage 3 void)")
        else:
            verdict.append("QK-DIRECT" if gate_qk else ("FEW-NEURONS-READ-IT" if p44 else "DISTRIBUTED-READ"))
        if not audit["valid"]:
            verdict[-1] += " (EXECUTION-INVALID)"
    if args.rider:
        gold, nongold, base, audit = load(args.rider)
        arms = arm_table(gold, nongold, base)
        rand = defaultdict(list)
        for arm, g in gold.items():
            if arm.startswith("RANDOM_HEAD_8"):
                for i, v in g.items():
                    rand[i].append(v)
        rand = {i: float(np.mean(v)) for i, v in rand.items()}
        h8 = arms["HEAD_8"]
        vs_rand = paired(gold["HEAD_8"], rand)
        p46 = h8["dP"] >= 0.18 and h8["dP_ci"][0] > 0 and vs_rand["ci"][0] > 0
        out["rider_h"] = {"audit": audit, "arms": arms, "head8_minus_random_head8": vs_rand, "prediction_46": {"pass": bool(p46), "bar_dP": 0.18},
                          "few_heads_suffice": bool(p46), "head8_minus_u": paired(gold["HEAD_8"], gold["U"]) if "U" in gold else None,
                          "u_reproduced": arms["U"]["dP_ci"][0] > 0 if "U" in arms else None}
        verdict.append("FEW-HEADS-SUFFICE" if p46 else "HEADS-NOT-SUFFICIENT")
        if not audit["valid"]:
            verdict[-1] += " (EXECUTION-INVALID)"
    if args.route:
        gold, _, base, audit = load(args.route)
        arms = arm_table(gold, {}, base)
        out["rider_r"] = {"audit": audit, "arms": arms, **route_read(gold, base, arms, args.summaries)}
        out["rider_r"]["u_reproduced"] = arms["U"]["dP_ci"][0] > 0
        if not out["rider_r"]["u_reproduced"]:
            out["rider_r"]["prediction_47"] = out["rider_r"]["prediction_48"] = {"pass": False, "reversed": False}
            out["rider_r"].update({"keys_needed": False, "keys_spare": False, "values_needed": False, "values_spare": False})
            verdict.append("U-NOT-REPRODUCED (route rider void)")
        else:
            verdict.append(out["rider_r"]["route"])
        if not audit["valid"]:
            verdict[-1] += " (EXECUTION-INVALID)"
    if args.explanations and args.scored:
        out["stage4"] = legibility(args.explanations, args.scored)
        verdict.append("SOURCE-NEURONS-LEGIBLE" if out["stage4"]["prediction_45"]["pass"] else "NOT-LEGIBLE-AT-THE-BAR")
        if args.mined:
            out["stage4_post_hoc"] = legibility_post_hoc(args.explanations, args.scored, args.mined)
    out["verdict"] = " / ".join(verdict)
    args.out.write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps({k: v for k, v in out.items() if k != "summaries"}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
