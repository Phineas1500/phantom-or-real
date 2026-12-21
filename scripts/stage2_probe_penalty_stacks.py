#!/usr/bin/env python3
"""Item DR pre-step (activations only, no behavior): item D's nine-direction
nullspace stack rebuilt at stronger probe penalties, in the eraser format
scripts/stage2_subspace_erasure.py reads from --eraser-npz.

Item D fitted its probe at C=0.01, the edge of its grid, and the later rounds
at C=1.0. Here every round uses one C. Erasers, all rank 9 with read = write =
orthonormal basis and bias = train mean:
  stack_c0p001, stack_c0p0001            the correctness labels
  control_shuffle_c0p001, ..._c0p0001    labels permuted inside each height
Offline record per stack: probe AUC by round, within-height variance ratio of
each direction (as in stage2_probe_variance_check.py), edit size, share of the
within-height class-mean gaps inside the stack, and a probe refit on the erased
float16 activations.

The targets mode writes item DR's push arms in the same format: rank 1, read =
write = u, bias = t u, so that x <- x - (u.x - t) u sets the coordinate along u
to t. One gap is the correct-minus-incorrect difference along u inside a height,
averaged over heights 3 and 4. up_ arms go from the incorrect mean toward and
past the correct one, down_ arms the other way: t1 stops at the other class's
mean, t3 goes two gaps past it. A control starts from its own mean on the
pushed class and moves by the raw shift of the arm it controls. Delivery is
checked with the harness's own hook on bf16 test rows.

Usage: stage2_probe_penalty_stacks.py build --layer L --c C [--shuffle]
       stage2_probe_penalty_stacks.py merge
       stage2_probe_penalty_stacks.py targets"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from stage2_leace_erasers import LAYERS, PROBE_SEED, SOURCE  # noqa: E402
from stage2_probe_on_erased_check import fit_probe, mean_ablate  # noqa: E402
from src.stage2_probes import load_probe_dataset, read_split_assignments, split_indices_from_assignments  # noqa: E402

PENALTIES, ROUNDS = (0.001, 0.0001), 9
REFIT_C = (0.0001, 0.001, 0.01)
SHUFFLE_SEED = 20261221


def stack_name(c: float, shuffle: bool) -> str:
    return f"{'control_shuffle' if shuffle else 'stack'}_c{np.format_float_positional(c).replace('.', 'p')}"


def build(layer: int, c: float, shuffle: bool, part_dir: Path) -> None:
    prefix = ROOT / "results/stage2/activations" / f"gemma3_27b_infer_property_L{layer}"
    ds = load_probe_dataset(activation_path=prefix.with_suffix(".safetensors"),
                            sidecar_path=prefix.with_suffix(".example_ids.jsonl"), drop_parse_failed=True)
    x, y = np.asarray(ds["x"], dtype=np.float32), np.asarray(ds["labels"]).astype(int)
    h = np.array([int(s["height"]) for s in ds["sidecar"]])
    sp = split_indices_from_assignments(ds["sidecar"], assignments=read_split_assignments(ROOT / "results/stage2/splits.jsonl"),
                                        source_file=SOURCE, split_field="s1_split")
    tr, va, te = (np.array(sp[k]) for k in ("train", "val", "test"))
    fit_labels = y.copy()
    if shuffle:
        rng = np.random.default_rng(SHUFFLE_SEED)
        for idx in (tr, va):
            for k in sorted(set(h)):
                at = idx[h[idx] == k]
                fit_labels[at] = rng.permutation(fit_labels[at])
    rows = tr[h[tr] >= 3]
    z = x[rows].copy()
    for k in (3, 4):
        z[h[rows] == k] -= z[h[rows] == k].mean(0)
    mean_dim_var = float((z ** 2).sum() / z.size)
    directions, rounds, xr = [], [], x
    for _ in range(ROUNDS):
        probe = fit_probe(xr, list(fit_labels), tr, va, te, (c,), PROBE_SEED)
        unit = probe["unit_direction"].astype(np.float32)
        directions.append(unit)
        rounds.append({"val_auc": probe["val_auc"], "test_auc": probe["test_auc"], "var_ratio": float(((z @ unit) ** 2).mean() / mean_dim_var),
                       "train_projection_sd": float((x[tr] @ unit).std())})
        xr = mean_ablate(xr, unit, tr).astype(np.float32)
    q = np.linalg.qr(np.stack(directions).astype(np.float64).T)[0].T
    mu = x[tr].mean(0, dtype=np.float64)
    edit = ((x - mu) @ q.T) @ q
    erased = np.clip(x - edit, -65504, 65504).astype(np.float16).astype(np.float32)
    subsets = {"all": np.ones(len(h), bool), "h3": h == 3, "h4": h == 4}
    refit = {k: fit_probe(erased, list(y), tr[s[tr]], va[s[va]], te[s[te]], REFIT_C, PROBE_SEED)["test_auc"]
             for k, s in subsets.items() if not (shuffle and k == "all")}
    gaps = {f"h{k}": x[tr][(h[tr] == k) & (y[tr] == 1)].mean(0) - x[tr][(h[tr] == k) & (y[tr] == 0)].mean(0) for k in (3, 4)}
    te34 = te[h[te] >= 3]
    norms = np.linalg.norm(edit, axis=1)
    report = {"layer": layer, "c": c, "shuffled_labels": shuffle, "rank": len(q), "rounds": rounds, "refit_test_auc_after": refit,
              "edit_rms_test_h34": float(np.sqrt((norms[te34] ** 2).mean())),
              "variance_removed_share": float((norms[tr] ** 2).mean() / x[tr].var(0, dtype=np.float64).sum()),
              "resid_norm_mean": float(np.linalg.norm(x[tr], axis=1).mean()),
              "class_mean_gap_share_in_stack": {k: float(np.linalg.norm(q @ g) / np.linalg.norm(g)) for k, g in gaps.items()}}
    part_dir.mkdir(parents=True, exist_ok=True)
    stem = part_dir / f"L{layer}__{stack_name(c, shuffle)}"
    np.savez_compressed(stem.with_suffix(".npz"), read=q.astype(np.float32), write=q.astype(np.float32), bias=mu.astype(np.float32))
    stem.with_suffix(".json").write_text(json.dumps(report, indent=1) + "\n")


def merge(part_dir: Path, out_npz: Path, output: Path) -> None:
    arrays, layers = {}, {}
    for layer in LAYERS:
        for c in PENALTIES:
            for shuffle in (False, True):
                stem = part_dir / f"L{layer}__{stack_name(c, shuffle)}"
                with np.load(stem.with_suffix(".npz")) as part:
                    arrays.update({f"{stem.name}__{k}": part[k] for k in part.files})
                layers.setdefault(f"L{layer}", {})[stack_name(c, shuffle)] = json.loads(stem.with_suffix(".json").read_text())
    np.savez_compressed(out_npz, **arrays)
    sha = hashlib.sha256(out_npz.read_bytes()).hexdigest()
    output.write_text(json.dumps({"script": "scripts/stage2_probe_penalty_stacks.py", "eraser_npz": str(out_npz.relative_to(ROOT)),
                                  "eraser_npz_sha256": sha, "shuffle_seed": SHUFFLE_SEED, "refit_c_values": REFIT_C, "layers": layers}, indent=1) + "\n")
    print(f"wrote {out_npz} sha256={sha}\nwrote {output}")


def push_targets(stack_npz: Path, out_npz: Path, output: Path) -> None:
    import torch
    from scripts.stage2_subspace_erasure import make_oblique_erasure_hook

    arrays, layers = {}, {}
    with np.load(stack_npz) as f:
        stacks = {k: f[k] for k in f.files if k.endswith("__read")}
    for layer in LAYERS:
        prefix = ROOT / "results/stage2/activations" / f"gemma3_27b_infer_property_L{layer}"
        ds = load_probe_dataset(activation_path=prefix.with_suffix(".safetensors"),
                                sidecar_path=prefix.with_suffix(".example_ids.jsonl"), drop_parse_failed=True)
        x, y = np.asarray(ds["x"], dtype=np.float32), np.asarray(ds["labels"]).astype(int)
        h = np.array([int(s["height"]) for s in ds["sidecar"]])
        sp = split_indices_from_assignments(ds["sidecar"], assignments=read_split_assignments(ROOT / "results/stage2/splits.jsonl"),
                                            source_file=SOURCE, split_field="s1_split")
        tr, te = np.array(sp["train"]), np.array(sp["test"])
        mean = {c: np.mean([x[tr][(h[tr] == k) & (y[tr] == c)].mean(0, dtype=np.float64) for k in (3, 4)], axis=0) for c in (0, 1)}
        gap = mean[1] - mean[0]
        rand = np.random.default_rng(layer).standard_normal(x.shape[1])
        u = {"p4": stacks[f"L{layer}__stack_c0p0001__read"][0], "p3": stacks[f"L{layer}__stack_c0p001__read"][0], "cm": gap,
             "ctl_p4": stacks[f"L{layer}__control_shuffle_c0p0001__read"][0], "ctl_cm": rand}
        u = {k: (v * (1.0 if v @ gap >= 0 else -1.0) / np.linalg.norm(v)).astype(np.float64) for k, v in u.items()}
        entry = {"gap": {k: float(v @ gap) for k, v in u.items()}, "arms": {}}
        for direction, sign, start in (("up", 1.0, 0), ("down", -1.0, 1)):
            pushed = te[(h[te] >= 3) & (y[te] == start)]
            for arm, gaps in (("p4", 1), ("p4", 3), ("p3", 3), ("ctl_p4", 3), ("cm", 1), ("cm", 3), ("ctl_cm", 3)):
                name = f"{direction}_{arm}_t{gaps}"
                shift = sign * gaps * entry["gap"][arm.removeprefix("ctl_")]
                target = float(u[arm] @ mean[start]) + shift
                arrays[f"L{layer}__{name}__read"] = arrays[f"L{layer}__{name}__write"] = u[arm][None, :].astype(np.float32)
                arrays[f"L{layer}__{name}__bias"] = (target * u[arm]).astype(np.float32)
                hook, state = make_oblique_erasure_hook(**{k: arrays[f"L{layer}__{name}__{k}"].astype(np.float64) for k in ("write", "read", "bias")},
                                                        skip_first_position=True, tail_only=True)
                hook(torch.tensor(x[pushed][:, None, :]).to(torch.bfloat16), None)
                seg = state["oblique"]["decode"]
                entry["arms"][name] = {"target": target, "mean_shift": shift, "bf16_left_over_before": (seg["read_sq_after"] / seg["read_sq_before"]) ** 0.5,
                                       "edit_share_of_resid": seg["edit_norm_sum"] / seg["resid_norm_sum"]}
        layers[f"L{layer}"] = entry
    np.savez_compressed(out_npz, **arrays)
    sha = hashlib.sha256(out_npz.read_bytes()).hexdigest()
    output.write_text(json.dumps({"script": "scripts/stage2_probe_penalty_stacks.py targets", "eraser_npz": str(out_npz.relative_to(ROOT)), "eraser_npz_sha256": sha,
                                  "stack_npz_sha256": hashlib.sha256(stack_npz.read_bytes()).hexdigest(), "layers": layers}, indent=1) + "\n")
    print(f"wrote {out_npz} sha256={sha}\nwrote {output}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("build", "merge", "targets"))
    parser.add_argument("--layer", type=int)
    parser.add_argument("--c", type=float)
    parser.add_argument("--shuffle", action="store_true")
    parser.add_argument("--part-dir", type=Path, default=ROOT / "results/stage2/erasure/probe_penalty_parts")
    parser.add_argument("--out-npz", type=Path, default=ROOT / "results/stage2/erasure/probe_penalty_erasers_27b_property.npz")
    parser.add_argument("--output", type=Path, default=ROOT / "docs/probe_penalty_erasers_27b_property.json")
    args = parser.parse_args()
    if args.mode == "build":
        build(args.layer, args.c, args.shuffle, args.part_dir)
    elif args.mode == "targets":
        push_targets(args.out_npz, ROOT / "results/stage2/erasure/probe_push_targets_27b_property.npz", ROOT / "docs/probe_push_targets_27b_property.json")
    else:
        merge(args.part_dir, args.out_npz, args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
