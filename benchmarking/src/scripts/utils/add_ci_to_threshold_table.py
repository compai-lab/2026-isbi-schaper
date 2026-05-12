#!/usr/bin/env python3
"""
Add bootstrapped CIs for each threshold row to the evaluation table.
Usage:
    python add_ci_to_threshold_table.py --csv <threshold_csv> --results <inference.pkl.gz> --poset_edges <edges.csv> --poset_labels <labels.csv>
"""

import os
import sys

project_root = os.path.abspath(os.path.join(os.getcwd(), ".."))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

import argparse
import pandas as pd
import numpy as np
import gzip
import pickle
from tqdm import tqdm
from sklearn.metrics import fbeta_score

from utils.hierarchy_metrics import overlap_score, distance_score, distance_score_adj
from utils.poset import Poset

def bootstrap_ci_metric(metric_fn, y_true, y_pred, B: int = 1000, alpha: float = 0.05, seed: int = 0):
    rng = np.random.default_rng(seed)
    N = y_true.shape[0]
    boot = []
    for _ in tqdm(range(B), desc="Bootstrapping (metric_fn)", leave=False):
        idx = rng.integers(0, N, N)
        boot.append(metric_fn(y_true[idx], y_pred[idx]))
    lo, hi = np.percentile(boot, [100*alpha/2, 100*(1-alpha/2)])
    return np.mean(boot), lo, hi

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--csv', required=True, help='Threshold table CSV (per threshold rule)')
    parser.add_argument('--results', required=True, help='Inference results .pkl.gz')
    parser.add_argument('--poset_edges', required=True, help='Poset edges CSV')
    parser.add_argument('--poset_labels', required=True, help='Poset labels CSV')
    parser.add_argument('--beta', type=float, default=1.0, help='F-beta parameter (default: 1.0)')
    args = parser.parse_args()

    df = pd.read_csv(args.csv)
    with gzip.open(args.results, "rb") as f:
        results = pickle.load(f)
    y_pred_scores = results["y_pred_test"]
    if hasattr(y_pred_scores, "cpu"):
        y_pred_scores = y_pred_scores.cpu().numpy()
    y_true = results["y_true_test"].cpu().numpy().astype(bool)
    labels = results["labels"]
    beta = args.beta

    poset = Poset.from_csv(args.poset_edges, args.poset_labels)
    poset = poset.induced_subposet([e for e in poset.elements() if not e.startswith("L0")])
    label_to_node_id = {label: node_id for node_id, label in poset.label_map.items() if label in labels}
    def idx2id(i):
        label = labels[i]
        return label_to_node_id.get(label, label)

    flat_macro_ci, overlap_micro_ci, dist_macro_ci, dist_adj_macro_ci = [], [], [], []

    for i, row in df.iterrows():
        threshold = float(row['threshold'])
        y_pred_bin = (y_pred_scores >= threshold).astype(bool)
        y_true_bin = y_true.astype(bool)
        y_pred_bin = y_pred_bin.astype(bool)

        # Flat Macro F1
        def flat_macro_metric(yt, yp):
            return fbeta_score(yt, yp, beta=beta, average="macro", zero_division=0)
        flat_f1_mean, flat_f1_lo, flat_f1_hi = bootstrap_ci_metric(
            flat_macro_metric, y_true_bin, y_pred_bin, B=1000)
        flat_macro_ci.append(f"{flat_f1_mean*100:.2f} [{flat_f1_lo*100:.2f}, {flat_f1_hi*100:.2f}]")

        # Overlap Micro F1
        def overlap_micro_metric(yt, yp):
            g, _ = overlap_score(yt, yp, poset, idx2id, beta=beta, return_sample_scores=False)
            return g["f_beta"]
        ov_f1_mean, ov_f1_lo, ov_f1_hi = bootstrap_ci_metric(
            overlap_micro_metric, y_true_bin, y_pred_bin, B=1000)
        overlap_micro_ci.append(f"{ov_f1_mean*100:.2f} [{ov_f1_lo*100:.2f}, {ov_f1_hi*100:.2f}]")

        # Distance Macro F1
        def distance_macro_metric(yt, yp):
            lbl, _ = distance_score(yt, yp, poset, idx2id, alpha=0.5, beta=beta, return_sample_scores=False)
            return np.mean([v["f_beta"] for v in lbl.values()])
        dist_f1_mean, dist_f1_lo, dist_f1_hi = bootstrap_ci_metric(
            distance_macro_metric, y_true_bin, y_pred_bin, B=1000)
        dist_macro_ci.append(f"{dist_f1_mean*100:.2f} [{dist_f1_lo*100:.2f}, {dist_f1_hi*100:.2f}]")

        # Distance-Adjusted Macro F1
        def dist_adj_macro_metric(yt, yp):
            lbl = distance_score_adj(yt, yp, poset, idx2id, alpha=0.5, beta=beta, n_runs=30)
            return np.mean([v["f_beta_adj"] for v in lbl.values()])
        dist_adj_mean, dist_adj_lo, dist_adj_hi = bootstrap_ci_metric(
            dist_adj_macro_metric, y_true_bin, y_pred_bin, B=50)
        dist_adj_macro_ci.append(f"{dist_adj_mean:.4f} [{dist_adj_lo:.4f}, {dist_adj_hi:.4f}]")

    df['Flat F1 95% CI'] = flat_macro_ci
    df['Overlap F1 95% CI'] = overlap_micro_ci
    df['Distance F1 95% CI'] = dist_macro_ci
    df['Adj. Distance F1 95% CI'] = dist_adj_macro_ci

    out_path = args.csv.replace('.csv', '_ci.csv')
    df.to_csv(out_path, index=False)
    print(f"Saved table with CIs to {out_path}")

if __name__ == "__main__":
    main()
