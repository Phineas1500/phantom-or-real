#!/usr/bin/env python3
"""Item DL pre-step (activations only, no behavior): build the erasers that
scripts/stage2_subspace_erasure.py reads from --eraser-npz, and check each one
offline on the cached last-prompt-token activations (s1 train / val / test).

Every eraser is x <- x - (read (x - bias)) write with read and write k x d and
bias the train mean:
  within                    rank 2, orthonormal basis of the class-mean
                            differences (correct - incorrect) inside height 3
                            and inside height 4, the heights the run tests
  cellmeans                 rank 7, basis of the eight (height x correct) cell
                            means about the train mean: equal class means pooled
                            and within every height, which removes height too
  meandiff                  rank 1, the pooled class-mean difference (offline
                            record only: it leaves the within-height signal)
  leace                     rank 1, LEACE with the OAS-shrunk covariance:
                            read = S^-1 s / (s' S^-1 s), write = s = cov(x, y)
                            (offline record only)
  control_within_shuffle    rank 2, the within estimator on labels permuted
                            inside each height
  control_within_randwrite  rank 2, read = within, write = random orthonormal
                            directions orthogonal to it (same per-token edit
                            norm as within, class means left apart)
  control_toppc7            rank 7, top principal directions orthogonal to cellmeans
  control_toppc             rank 1, top principal direction orthogonal to meandiff
Offline checks: last-token edit size, and a probe refit on the erased
activations over all heights, heights 3-4, height 3 and height 4. Erased
activations are cast to float16 before refitting, as stored and as the bf16
model would hold them: in float64 an oblique edit leaves a 1e-16-scaled copy of
the read coordinate, which a scale-free AUC ranks as if it were signal.

Usage: stage2_leace_erasers.py build --layer L   (one process per layer)
       stage2_leace_erasers.py merge             (npz + docs json)
       stage2_leace_erasers.py bf16 --layer L    (then bf16 with no layer to merge)
bf16 mode repeats the refit with the edit applied and stored in bfloat16, the
model's own arithmetic, where a small edit along a direction that loads on a
massive coordinate falls below the coordinate's resolution."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from stage2_probe_on_erased_check import fit_probe  # noqa: E402
from src.stage2_probes import load_probe_dataset, read_split_assignments, split_indices_from_assignments  # noqa: E402

LAYERS = (15, 30, 40, 45, 53)
SOURCE = "results/full/with_errortype/gemma3_27b_infer_property.jsonl"
C_VALUES, PROBE_SEED = (0.01, 0.1, 1.0), 20260472
FULL_REFIT = ("within", "cellmeans", "meandiff", "leace")
WITHIN_HEIGHTS = (3, 4)


def oas_rho(eigvals: np.ndarray, n: int) -> float:
    d, tr1, tr2 = len(eigvals), eigvals.sum(), (eigvals ** 2).sum()
    return float(min(1.0, ((1 - 2 / d) * tr2 + tr1 ** 2) / ((n + 1 - 2 / d) * (tr2 - tr1 ** 2 / d))))


def top_complement(cov: np.ndarray, basis: np.ndarray, k: int) -> np.ndarray:
    proj = np.eye(cov.shape[0]) - basis.T @ basis
    vals, vecs = np.linalg.eigh(proj @ cov @ proj)
    return vecs[:, ::-1][:, :k].T


def row_basis(vectors: np.ndarray) -> np.ndarray:
    _, sv, vt = np.linalg.svd(vectors, full_matrices=False)
    return vt[sv > 1e-8 * sv[0]]


def build_layer(layer: int, part_dir: Path, seed: int) -> None:
    started = time.time()
    prefix = ROOT / "results/stage2/activations" / f"gemma3_27b_infer_property_L{layer}"
    ds = load_probe_dataset(activation_path=prefix.with_suffix(".safetensors"),
                            sidecar_path=prefix.with_suffix(".example_ids.jsonl"), drop_parse_failed=True)
    x, y = ds["x"].astype(np.float64), np.asarray(ds["labels"]).astype(int)
    h = np.array([int(s["height"]) for s in ds["sidecar"]])
    sp = split_indices_from_assignments(ds["sidecar"], assignments=read_split_assignments(ROOT / "results/stage2/splits.jsonl"),
                                        source_file=SOURCE, split_field="s1_split")
    tr, va, te = (np.array(sp[k]) for k in ("train", "val", "test"))
    n = len(tr)
    mu = x[tr].mean(0)
    xc = x[tr] - mu
    cov = xc.T @ xc / n
    eigvals, eigvecs = np.linalg.eigh(cov)
    rho = oas_rho(eigvals, n)

    gap = x[tr][y[tr] == 1].mean(0) - x[tr][y[tr] == 0].mean(0)
    dhat = (gap / np.linalg.norm(gap))[None, :]
    q_cells = row_basis(np.stack([x[tr][(h[tr] == k) & (y[tr] == c)].mean(0) - mu for k in sorted(set(h)) for c in (0, 1)]))
    within_gaps = lambda labels: np.stack([x[tr][(h[tr] == k) & (labels == 1)].mean(0) - x[tr][(h[tr] == k) & (labels == 0)].mean(0)
                                           for k in WITHIN_HEIGHTS])
    q_within = row_basis(within_gaps(y[tr]))
    sigma = xc.T @ (y[tr] - y[tr].mean()) / n
    w = eigvecs @ ((eigvecs.T @ sigma) / ((1 - rho) * eigvals + rho * eigvals.mean()))
    shuffled = y[tr].copy()
    perm_rng = np.random.default_rng(seed)
    for k in sorted(set(h)):
        at = np.flatnonzero(h[tr] == k)
        shuffled[at] = perm_rng.permutation(shuffled[at])
    q_shuffle = row_basis(within_gaps(shuffled))
    r = np.random.default_rng(seed + layer).standard_normal((q_within.shape[0], x.shape[1]))
    r = row_basis(r - (r @ q_within.T) @ q_within)
    pc1, pc7 = top_complement(cov, dhat, 1), top_complement(cov, q_cells, q_cells.shape[0])
    erasers = {"within": (q_within, q_within), "cellmeans": (q_cells, q_cells),
               "meandiff": (dhat, dhat), "leace": ((w / (w @ sigma))[None, :], sigma[None, :]),
               "control_within_shuffle": (q_shuffle, q_shuffle), "control_within_randwrite": (q_within, r),
               "control_toppc7": (pc7, pc7), "control_toppc": (pc1, pc1)}

    subsets = {"all": np.ones(len(h), bool), "h34": np.isin(h, (3, 4)), "h3": h == 3, "h4": h == 4}
    floor = lambda idx: float(np.sqrt(eigvals.sum() * (1 / (y[idx] == 1).sum() + 1 / (y[idx] == 0).sum())))
    gap_norm = lambda arr, idx: float(np.linalg.norm(arr[idx][y[idx] == 1].mean(0) - arr[idx][y[idx] == 0].mean(0)))
    refit = lambda arr, keys=tuple(subsets): {k: fit_probe(arr, list(y), list(tr[subsets[k][tr]]), list(va[subsets[k][va]]),
                                                           list(te[subsets[k][te]]), C_VALUES, PROBE_SEED)["test_auc"] for k in keys}
    height_only = lambda idx: float(0.5 + 0.5 * abs((h[idx][y[idx] == 1] == 3).mean() - (h[idx][y[idx] == 0] == 3).mean()))
    stats = {"layer": layer, "n_train": int(n), "n_val": int(len(va)), "n_test": int(len(te)), "oas_rho": rho,
             "train_cells": {f"h{k}_{'correct' if c else 'incorrect'}": int(((h[tr] == k) & (y[tr] == c)).sum()) for k in sorted(set(h)) for c in (0, 1)},
             "resid_norm_mean": float(np.linalg.norm(x[tr], axis=1).mean()), "total_variance": float(eigvals.sum()),
             "top_eigenvalues": [float(v) for v in eigvals[::-1][:8]], "class_gap_norm_train": gap_norm(x, tr), "class_gap_norm_test": gap_norm(x, te),
             "gap_sampling_floor_test": floor(te), "cos_meandiff_pc1": float(abs(dhat[0] @ eigvecs[:, -1])),
             "cos_meandiff_height_axis": float(abs(dhat[0] @ (xc.T @ (h[tr] - h[tr].mean()))) / np.linalg.norm(xc.T @ (h[tr] - h[tr].mean()))),
             "cos_within_gaps": float(abs(within_gaps(y[tr])[0] @ within_gaps(y[tr])[1]) / np.prod(np.linalg.norm(within_gaps(y[tr]), axis=1))),
             "cos_within_gaps_meandiff": [float(abs(g @ dhat[0]) / np.linalg.norm(g)) for g in within_gaps(y[tr])],
             "within_gap_norms": [float(v) for v in np.linalg.norm(within_gaps(y[tr]), axis=1)],
             "height_only_auc_h34_test": height_only(te[subsets["h34"][te]]),
             "refit_test_auc_before": refit(x), "erasers": {}}
    print(f"L{layer} before {stats['refit_test_auc_before']} ({time.time() - started:.0f}s)", flush=True)
    arrays = {}
    for name, (read, write) in erasers.items():
        arrays[f"L{layer}__{name}__read"], arrays[f"L{layer}__{name}__write"] = read.astype(np.float32), write.astype(np.float32)
        arrays[f"L{layer}__{name}__bias"] = mu.astype(np.float32)
    part_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(part_dir / f"L{layer}.npz", **arrays)
    for name, (read, write) in erasers.items():
        edit = ((x - mu) @ read.T) @ write
        x1 = np.clip(x - edit, -65504, 65504).astype(np.float16).astype(np.float64)
        norms = np.linalg.norm(edit, axis=1)
        entry = {"rank": int(read.shape[0]), "edit_rms_train": float(np.sqrt((norms[tr] ** 2).mean())), "edit_rms_test": float(np.sqrt((norms[te] ** 2).mean())),
                 "edit_rms_test_h34": float(np.sqrt((norms[te[subsets["h34"][te]]] ** 2).mean())),
                 "variance_removed_share": float(((norms[tr] ** 2).mean()) / eigvals.sum()),
                 "class_gap_norm_train_after": gap_norm(x1, tr), "class_gap_norm_test_after": gap_norm(x1, te)}
        entry["refit_test_auc_after"] = refit(x1) if name in FULL_REFIT else refit(x1, ("h34",))
        stats["erasers"][name] = entry
        print(f"L{layer} {name} {json.dumps(entry)} ({time.time() - started:.0f}s)", flush=True)
    (part_dir / f"L{layer}.json").write_text(json.dumps(stats, indent=1) + "\n")


def bf16_layer(layer: int, part_dir: Path, npz_path: Path) -> None:
    import torch

    prefix = ROOT / "results/stage2/activations" / f"gemma3_27b_infer_property_L{layer}"
    ds = load_probe_dataset(activation_path=prefix.with_suffix(".safetensors"),
                            sidecar_path=prefix.with_suffix(".example_ids.jsonl"), drop_parse_failed=True)
    xb, y = torch.tensor(ds["x"].astype(np.float32)).to(torch.bfloat16), np.asarray(ds["labels"]).astype(int)
    h = np.array([int(s["height"]) for s in ds["sidecar"]])
    sp = split_indices_from_assignments(ds["sidecar"], assignments=read_split_assignments(ROOT / "results/stage2/splits.jsonl"),
                                        source_file=SOURCE, split_field="s1_split")
    tr, va, te = (np.array(sp[k]) for k in ("train", "val", "test"))
    subsets = {"h34": np.isin(h, (3, 4)), "h3": h == 3, "h4": h == 4}
    te34 = te[subsets["h34"][te]]
    stats = {"layer": layer}
    with np.load(npz_path) as arrays:
        for name in ("within", "cellmeans"):
            read, write, bias = (torch.tensor(arrays[f"L{layer}__{name}__{part}"]) for part in ("read", "write", "bias"))
            coef = (xb.float() - bias) @ read.T
            erased = xb - (coef @ write).to(torch.bfloat16)
            after = (erased.float() - bias) @ read.T
            arr = erased.float().numpy().astype(np.float64)
            stats[name] = {"read_rms_before_h34_test": float(coef[te34].pow(2).sum(-1).mean().sqrt()),
                           "read_rms_after_h34_test": float(after[te34].pow(2).sum(-1).mean().sqrt()),
                           "corr_after_before_first_coordinate": float(np.corrcoef(coef[te34, 0].numpy(), after[te34, 0].numpy())[0, 1]),
                           "largest_write_loadings": [float(v) for v in write.abs().max(0).values.topk(3).values],
                           "refit_test_auc_after": {k: fit_probe(arr, list(y), list(tr[m[tr]]), list(va[m[va]]), list(te[m[te]]), C_VALUES, PROBE_SEED)["test_auc"]
                                                    for k, m in subsets.items()}}
            print(f"L{layer} {name} {json.dumps(stats[name])}", flush=True)
    (part_dir / f"bf16_L{layer}.json").write_text(json.dumps(stats, indent=1) + "\n")


def merge(part_dir: Path, out_npz: Path, output: Path, seed: int) -> None:
    arrays, layers = {}, {}
    for layer in LAYERS:
        with np.load(part_dir / f"L{layer}.npz") as part:
            arrays.update({k: part[k] for k in part.files if "_tail__" not in k})
        layers[f"L{layer}"] = json.loads((part_dir / f"L{layer}.json").read_text())
    out_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_npz, **arrays)
    report = {"script": "scripts/stage2_leace_erasers.py", "eraser_npz": str(out_npz.relative_to(ROOT)), "eraser_npz_sha256": hashlib.sha256(out_npz.read_bytes()).hexdigest(),
              "seed": seed, "probe": {"c_values": C_VALUES, "seed": PROBE_SEED}, "layers": layers}
    output.write_text(json.dumps(report, indent=1) + "\n")
    print(f"wrote {out_npz} sha256={report['eraser_npz_sha256']}\nwrote {output}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("build", "merge", "bf16"))
    parser.add_argument("--layer", type=int)
    parser.add_argument("--seed", type=int, default=20261203)
    parser.add_argument("--part-dir", type=Path, default=ROOT / "results/stage2/erasure/leace_eraser_parts")
    parser.add_argument("--out-npz", type=Path, default=ROOT / "results/stage2/erasure/leace_erasers_27b_property.npz")
    parser.add_argument("--output", type=Path, default=ROOT / "docs/leace_erasers_27b_property.json")
    args = parser.parse_args()
    if args.mode == "build":
        build_layer(args.layer, args.part_dir, args.seed)
    elif args.mode == "bf16" and args.layer is not None:
        bf16_layer(args.layer, args.part_dir, args.out_npz)
    elif args.mode == "bf16":
        out = args.output.with_name("leace_erasers_bf16_check_27b_property.json")
        out.write_text(json.dumps({"script": "scripts/stage2_leace_erasers.py bf16", "eraser_npz_sha256": hashlib.sha256(args.out_npz.read_bytes()).hexdigest(),
                                   "layers": {f"L{layer}": json.loads((args.part_dir / f"bf16_L{layer}.json").read_text()) for layer in LAYERS}}, indent=1) + "\n")
        print(f"wrote {out}")
    else:
        merge(args.part_dir, args.out_npz, args.output, args.seed)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
