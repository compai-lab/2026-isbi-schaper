#!/usr/bin/env python3
"""
Compute comprehensive quantitative metrics on the test set + 95 % bootstrap CIs.

Usage
-----
python evaluate_quantitative.py <config_path>

All main F-β metrics are reported as the **boot-strapped mean**.
95 % CIs are stored as *_lo / *_hi keys and printed to console.
"""

import sys, os, argparse, pickle, gzip, json
from pathlib import Path
from typing import Tuple

import numpy as np
import torch
import pandas as pd
from sklearn.metrics import (
    precision_score, recall_score, fbeta_score, average_precision_score
)
from tqdm.auto import tqdm

# ───────────────── project imports ──────────────────────────────────────────
project_root = os.path.abspath(os.path.join(os.getcwd(), ".."))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from utils.config import load_config
from utils.hierarchy_metrics import overlap_score, distance_score, distance_score_adj
from utils.plots import analyze_label_confusion
from utils.poset import Poset

# ─── BOOTSTRAP & METRIC HELPERS ─────────────────────────────────────────────
def per_sample_flat_fbeta(y_true: np.ndarray, y_pred: np.ndarray,
                          beta: float = 1.0) -> np.ndarray:
    """Vectorised per-sample micro-Fβ, shape (N,)."""
    tp = (y_true & y_pred).sum(1)
    fp = (~y_true & y_pred).sum(1)
    fn = (y_true & ~y_pred).sum(1)
    beta2 = beta**2
    denom = beta2 * tp + fp + fn
    with np.errstate(divide='ignore', invalid='ignore'):
        f = np.where(denom == 0, 0.0, (1 + beta2) * tp / denom)
    return f


def bootstrap_ci(vec: np.ndarray, B: int = 1000,
                 alpha: float = 0.05, seed: int = 0) -> Tuple[float, float, float]:
    """Non-parametric CI for a per-sample metric vector."""
    rng = np.random.default_rng(seed)
    N   = vec.size
    boot = [vec[rng.integers(0, N, N)].mean() for _ in tqdm(range(B), desc="Bootstrapping (vec)")]
    lo, hi = np.percentile(boot, [100*alpha/2, 100*(1-alpha/2)])
    return vec.mean(), lo, hi


def bootstrap_ci_metric(metric_fn, y_true, y_pred,
                        B: int = 1000, alpha: float = 0.05,
                        seed: int = 0) -> Tuple[float, float, float]:
    """Resample studies (rows) & recompute the scalar metric each time."""
    rng = np.random.default_rng(seed)
    N   = y_true.shape[0]
    boot = []
    for _ in tqdm(range(B), desc="Bootstrapping (metric_fn)"):
        idx = rng.integers(0, N, N)
        boot.append(metric_fn(y_true[idx], y_pred[idx]))
    lo, hi = np.percentile(boot, [100*alpha/2, 100*(1-alpha/2)])
    return np.mean(boot), lo, hi


def flat_micro_fbeta(y_true, y_pred, beta=1.0):
    tp = (y_true & y_pred).sum()
    fp = (~y_true & y_pred).sum()
    fn = (y_true & ~y_pred).sum()
    beta2 = beta**2
    return (1 + beta2) * tp / ((1 + beta2) * tp + beta2 * fn + fp + 1e-12)

# ─── MAIN ───────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("config_path", help="Path to YAML/JSON config")
    args = parser.parse_args()

    cfg      = load_config(args.config_path)
    run_dir  = Path("runs") / cfg["run_tag"]
    out_dir  = run_dir / "quantitative_ci"
    out_dir.mkdir(parents=True, exist_ok=True)

    metrics_file = out_dir / "thesis_main_metrics.json"
    if metrics_file.exists():
        print(f"✓ Quantitative evaluation already done: {metrics_file}")
        return

    # ── Threshold selection (validation) ────────────────────────────────────
    cer_max   = 0.01                       # 1 %
    sweep_csv = run_dir / "threshold/threshold_sweep_results.csv"
    df = pd.read_csv(sweep_csv)
    ok = df[df["catastrophic_rate"] <= cer_max]
    if ok.empty:
        raise ValueError("No threshold achieves desired CER.")
    threshold = ok.loc[ok["threshold"].idxmax(), "threshold"]
    print(f"Selected threshold {threshold:.4f} (CER ≤ {cer_max:.2%})")

    # ── Load inference results ───────────────────────────────────────────────
    with gzip.open(run_dir / "intermediate_results.pkl.gz", "rb") as f:
        res = pickle.load(f)

    y_true_test = res["y_true_test"].numpy().astype(bool)
    y_pred_test = res["y_pred_test"]          # float32 tensor or bool
    labels      = res["labels"]
    beta        = cfg.get("beta", 2.0)

    if np.all(np.isin(y_pred_test, [0, 1])):
        y_pred_bin = y_pred_test.to(dtype=torch.bool).numpy()
    else:
        y_pred_bin = (y_pred_test >= threshold).cpu().numpy()

    N, M = y_true_test.shape
    print(f"Test set: N={N} studies, M={M} labels")

    # ── Load & trim poset ────────────────────────────────────────────────────
    poset = Poset.from_csv(cfg["PADCHEST_GR_POSET_EDGES_PATH"],
                           cfg["PADCHEST_GR_POSET_LABELS_PATH"])
    poset = poset.induced_subposet([e for e in poset.elements()
                                    if not e.startswith("L0")])

    # label ↔ node mapping helpers
    label_rename = {"dai": "DAI (implantable cardioverter-defibrillator)"}
    label_to_node = {lab: nid for nid, lab in poset.label_map.items() if lab in labels}
    def idx2id(i):    # index → node id
        lab = label_rename.get(labels[i], labels[i])
        return label_to_node.get(lab)

    # ── Flat metrics (point estimates) ───────────────────────────────────────
    flat_micro_precision = precision_score(y_true_test, y_pred_bin, average="micro", zero_division=0)
    flat_micro_recall    = recall_score   (y_true_test, y_pred_bin, average="micro", zero_division=0)
    flat_macro_precision = precision_score(y_true_test, y_pred_bin, average="macro", zero_division=0)
    flat_macro_recall    = recall_score   (y_true_test, y_pred_bin, average="macro", zero_division=0)

    # ── Hierarchical metrics (with per-sample vectors) ───────────────────────
    ov_global,  ov_ps  = overlap_score (y_true_test, y_pred_bin, poset, idx2id,
                                        beta=beta, return_sample_scores=True)
    dist_lbl,  dist_ps = distance_score(y_true_test, y_pred_bin, poset, idx2id,
                                        alpha=0.5, beta=beta, return_sample_scores=True)
    dist_macro_f = np.mean([v["f_beta"] for v in dist_lbl.values()])
    dist_macro_P = np.mean([v["precision"] for v in dist_lbl.values()])
    dist_macro_R = np.mean([v["recall"]    for v in dist_lbl.values()])

    # distance-adjusted (per label, no per-sample)
    dist_adj_lbl = distance_score_adj(y_true_test, y_pred_bin, poset, idx2id,
                                      alpha=0.5, beta=beta)
    dist_adj_macro_f = np.mean([v["f_beta_adj"] for v in dist_adj_lbl.values()])

    # ── AUPR (point) ─────────────────────────────────────────────────────────
    flat_macro_aupr = average_precision_score(y_true_test, y_pred_test, average="macro")
    flat_micro_aupr = average_precision_score(y_true_test, y_pred_test, average="micro")

    # ── Boot-strap CIs ───────────────────────────────────────────────────────
    print("Boot-strapping 95 % CIs …")
    def flat_macro_fbeta_metric(yt, yp):
        return fbeta_score(yt, yp, beta=beta, average="macro", zero_division=0)
    
    def dist_macro_fbeta_metric(yt, yp):
        lbl, _ = distance_score(yt, yp, poset, idx2id,
                             alpha=0.5, beta=beta)
        return np.mean([v["f_beta"] for v in lbl.values()])
    

    flat_macro_mean, flat_macro_lo, flat_macro_hi = bootstrap_ci_metric(flat_macro_fbeta_metric, y_true_test, y_pred_bin)
        
    ov_vec     = ov_ps  [:, 2]
    dist_vec   = dist_ps[:, 2]

    ov_mean,          ov_lo,          ov_hi          = bootstrap_ci(ov_vec)
    dist_mean, dist_lo, dist_hi = bootstrap_ci_metric(dist_macro_fbeta_metric, y_true_test, y_pred_bin)

    flat_micro_mean, flat_micro_lo, flat_micro_hi = bootstrap_ci_metric(
        lambda yt, yp: flat_micro_fbeta(yt, yp, beta), y_true_test, y_pred_bin)

    def dist_adj_macro(yt, yp):
        lbl = distance_score_adj(              # ← one return value only
            yt, yp, poset, idx2id,
            alpha=0.5, beta=beta, n_runs=30)  # return_sample_scores default False
        return np.mean([v["f_beta_adj"] for v in lbl.values()])
    
    dist_adj_mean, dist_adj_lo, dist_adj_hi = bootstrap_ci_metric(
        dist_adj_macro, y_true_test, y_pred_bin, B=100)

    # ── Error analysis figure ────────────────────────────────────────────────
    analyze_label_confusion(y_true_test, y_pred_bin, labels, out_dir, top_k=len(labels))

    # ── Save main metrics JSON ───────────────────────────────────────────────
    main_metrics = {
        # point or boot-strapped means
        "flat_micro_precision": flat_micro_precision,
        "flat_micro_recall"   : flat_micro_recall,
        "flat_micro_f"        : flat_micro_mean,
        "flat_macro_precision": flat_macro_precision,
        "flat_macro_recall"   : flat_macro_recall,
        "flat_macro_f"        : flat_macro_mean,
        "hier_overlap_precision": ov_global["precision"],
        "hier_overlap_recall"   : ov_global["recall"],
        "hier_overlap_f"        : ov_mean,
        "hier_distance_macro_precision": dist_macro_P,
        "hier_distance_macro_recall"   : dist_macro_R,
        "hier_distance_macro_f"        : dist_mean,
        "hier_distance_adj_macro_f"    : dist_adj_mean,
        "flat_macro_aupr" : flat_macro_aupr,
        "flat_micro_aupr" : flat_micro_aupr,
        "hier_overlap_aupr"  : None,      # filled later
        "hier_distance_aupr" : None,
        "threshold" : float(threshold),
        # CIs
        "flat_micro_f_lo" : flat_micro_lo, "flat_micro_f_hi" : flat_micro_hi,
        "flat_macro_f_lo" : flat_macro_lo, "flat_macro_f_hi" : flat_macro_hi,
        "hier_overlap_f_lo": ov_lo, "hier_overlap_f_hi": ov_hi,
        "hier_distance_macro_f_lo": dist_lo, "hier_distance_macro_f_hi": dist_hi,
        "hier_distance_adj_macro_f_lo": dist_adj_lo,
        "hier_distance_adj_macro_f_hi": dist_adj_hi,
    }
    with open(metrics_file, "w") as f:
        json.dump(main_metrics, f, indent=2)

    # ── Print summary ────────────────────────────────────────────────────────
    print("\n=== TEST-SET PERFORMANCE (boot-strapped) ===")
    print(f"Flat Macro F{beta}: {flat_macro_mean:.3f} "
          f"(95 % CI {flat_macro_lo:.3f}–{flat_macro_hi:.3f})")
    print(f"Flat Micro F{beta}: {flat_micro_mean:.3f} "
          f"(95 % CI {flat_micro_lo:.3f}–{flat_micro_hi:.3f})")
    print(f"Overlap-micro F{beta}: {ov_mean:.3f} "
          f"(95 % CI {ov_lo:.3f}–{ov_hi:.3f})")
    print(f"Distance-macro F{beta}: {dist_mean:.3f} "
          f"(95 % CI {dist_lo:.3f}–{dist_hi:.3f})")
    print(f"Distance-adj-macro F{beta}: {dist_adj_mean:.3f} "
          f"(95 % CI {dist_adj_lo:.3f}–{dist_adj_hi:.3f})")
    print(f"Flat Macro AUPR: {flat_macro_aupr:.3f}")
    print(f"Flat Micro AUPR: {flat_micro_aupr:.3f}")

    print(f"\n✓ Results saved to {out_dir}")

# ────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    main()
