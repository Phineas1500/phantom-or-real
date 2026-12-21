#!/usr/bin/env python3
"""Within-height activation variance along the item-D probe directions, the
within-height class-mean differences and probes refit at stronger penalties,
each as a multiple of the average per-dimension variance (heights 3-4, train
rows). Post hoc check prompted by arXiv 2611.20371 (weakly penalized probes
favor low-variance, inert directions). Companion to
stage2_meandiff_refit_check.py. Usage: stage2_probe_variance_check.py <layer> <out.json>"""
import json, sys
from pathlib import Path
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src.stage2_probes import load_probe_dataset, read_split_assignments, split_indices_from_assignments

layer, out = int(sys.argv[1]), Path(sys.argv[2])
prefix = ROOT / "results/stage2/activations" / f"gemma3_27b_infer_property_L{layer}"
ds = load_probe_dataset(activation_path=prefix.with_suffix(".safetensors"), sidecar_path=prefix.with_suffix(".example_ids.jsonl"), drop_parse_failed=True)
x, y = np.asarray(ds["x"], dtype=np.float32), np.asarray(ds["labels"]).astype(int)
h = np.array([int(row["height"]) for row in ds["sidecar"]])
sp = split_indices_from_assignments(ds["sidecar"], assignments=read_split_assignments(ROOT / "results/stage2/splits.jsonl"),
                                    source_file="results/full/with_errortype/gemma3_27b_infer_property.jsonl", split_field="s1_split")
tr, va, te = (np.asarray(sp[name]) for name in ("train", "val", "test"))
rows = tr[h[tr] >= 3]
z = x[rows].copy()
for height in (3, 4):
    z[h[rows] == height] -= z[h[rows] == height].mean(0)
mean_dim_var = float((z ** 2).sum() / z.size)


def var_ratio(u):
    return float(((z @ (u / np.linalg.norm(u))) ** 2).mean() / mean_dim_var)


def abs_cos(u, v):
    return float(abs(u @ v) / np.linalg.norm(u) / np.linalg.norm(v))


stack = np.load(ROOT / "results/stage2/erasure/inlp_direction_stacks_27b_property_5layer.npz")[f"L{layer}_inlp_stack"].astype(np.float32)
stack = (stack if stack.shape[0] < stack.shape[1] else stack.T)[:9]
rand = [var_ratio(u) for u in np.random.default_rng(0).normal(size=(200, x.shape[1])).astype(np.float32)]
res = {"layer": layer, "n_train": len(tr), "n_rows_variance": len(rows), "item_d_stack_var_ratio": [var_ratio(u) for u in stack],
       "random_direction_var_ratio_p5_p50_p95": [float(v) for v in np.percentile(rand, [5, 50, 95])], "classmean": {}, "probe_by_c": {}}
for height in (3, 4):
    idx = tr[h[tr] == height]
    delta = x[idx][y[idx] == 1].mean(0) - x[idx][y[idx] == 0].mean(0)
    res["classmean"][f"h{height}"] = {"var_ratio": var_ratio(delta), "cos_item_d_probe": abs_cos(delta, stack[0])}
mu, sd = x[tr].mean(0), x[tr].std(0) + 1e-6
xs = (x - mu) / sd
for c in (1e-5, 1e-4, 1e-3, 1e-2):
    clf = LogisticRegression(C=c, class_weight="balanced", max_iter=400).fit(xs[tr], y[tr])
    score, w = clf.decision_function(xs), (clf.coef_[0] / sd).astype(np.float32)
    auc = lambda idx: float(roc_auc_score(y[idx], score[idx]))
    res["probe_by_c"][f"{c:g}"] = {"val_auc": auc(va), "test_auc": auc(te), "test_auc_h3": auc(te[h[te] == 3]), "test_auc_h4": auc(te[h[te] == 4]),
                                   "var_ratio": var_ratio(w), "cos_item_d_probe": abs_cos(w, stack[0])}
out.write_text(json.dumps(res, indent=1))
