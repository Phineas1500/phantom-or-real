#!/usr/bin/env python3
"""Refit-probe AUC after erasing the class-mean-difference direction (rank 1)
at one layer: the complete linear erasure that item D's INLP stack is not.
Companion to stage2_probe_on_erased_check.py (same data, splits, probe and
mean-ablation). Usage: stage2_meandiff_refit_check.py <layer> <out.json>"""
import json, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
from stage2_probe_on_erased_check import fit_probe, mean_ablate
from src.stage2_probes import load_probe_dataset, read_split_assignments, split_indices_from_assignments

layer, out = int(sys.argv[1]), Path(sys.argv[2])
prefix = ROOT / "results/stage2/activations" / f"gemma3_27b_infer_property_L{layer}"
ds = load_probe_dataset(activation_path=prefix.with_suffix(".safetensors"), sidecar_path=prefix.with_suffix(".example_ids.jsonl"), drop_parse_failed=True)
x, y = ds["x"].astype(np.float64), np.asarray(ds["labels"])
sp = split_indices_from_assignments(ds["sidecar"], assignments=read_split_assignments(ROOT / "results/stage2/splits.jsonl"),
                                    source_file="results/full/with_errortype/gemma3_27b_infer_property.jsonl", split_field="s1_split")
tr, va, te = sp["train"], sp["val"], sp["test"]
cs, seed = (0.01, 0.1, 1.0), 20260472
base = fit_probe(x, list(y), tr, va, te, cs, seed)
delta = x[tr][y[tr] == 1].mean(0) - x[tr][y[tr] == 0].mean(0)
unit = delta / np.linalg.norm(delta)
x1 = mean_ablate(x, unit, tr)
after = fit_probe(x1, list(y), tr, va, te, cs, seed)
gap = lambda a, idx: float(np.linalg.norm(a[idx][y[idx] == 1].mean(0) - a[idx][y[idx] == 0].mean(0)))
res = {"layer": layer, "n_train": len(tr), "n_test": len(te), "baseline_test_auc": base["test_auc"], "after_meandiff_test_auc": after["test_auc"],
       "after_meandiff_val_auc": after["val_auc"], "after_best_c": after["best_c"], "cos_meandiff_probe": float(abs(unit @ base["unit_direction"])),
       "class_mean_gap_train_before": gap(x, tr), "class_mean_gap_train_after": gap(x1, tr), "class_mean_gap_test_before": gap(x, te), "class_mean_gap_test_after": gap(x1, te)}
out.write_text(json.dumps(res, indent=1))
print(json.dumps(res))
