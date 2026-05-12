#!/usr/bin/env python3
"""
Compute comprehensive quantitative metrics on test set.
Usage: python evaluate_quantitative.py <config_path>
"""

import sys
import os
import argparse
from pathlib import Path
import pickle
import gzip
import json
import numpy as np
import torch
import pandas as pd
from sklearn.metrics import (
    precision_score, recall_score, fbeta_score, 
    average_precision_score
)

# Add project root to path
project_root = os.path.abspath(os.path.join(os.getcwd(), ".."))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from utils.config import load_config
from utils.hierarchy_metrics import overlap_score, distance_score, distance_score_adj
from utils.metrics import compute_pr_curves
from utils.plots import plot_pr_curves, analyze_label_confusion
from utils.poset import Poset


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("config_path", help="Path to config file")
    args = parser.parse_args()

    # Load config
    cfg = load_config(args.config_path)
    run_dir = Path("runs") / cfg["run_tag"]
    (run_dir/ "quantitative").mkdir(parents=True, exist_ok=True)

    # Check if already done
    metrics_file = run_dir / "quantitative/thesis_main_metrics.json"
    if metrics_file.exists():
        print(f"Quantitative evaluation already done: {metrics_file}")
        return

    # Load inference results
    results_file = run_dir / "intermediate_results.pkl.gz"
    if not results_file.exists():
        print(f"Need to run inference first: {results_file} not found")
        return

    # Load threshold
    threshold_file = run_dir / "threshold/optimal_threshold.json"
    if not threshold_file.exists():
        print(f"Need to select threshold first: {threshold_file} not found")
        return

    print("Loading results and threshold...")
    with gzip.open(results_file, "rb") as f:
        results = pickle.load(f)
    
    with open(threshold_file, 'r') as f:
        threshold_data = json.load(f)

    y_pred_test = results["y_pred_test"]
    y_true_test = results["y_true_test"].numpy()
    labels = results["labels"]
    threshold = threshold_data["threshold"]
    beta = cfg.get("beta", 2.0)

    print(f"Test samples: {len(y_true_test)}, Labels: {len(labels)}, Threshold: {threshold:.4f}")

    if np.all(np.isin(y_pred_test, [0, 1])):
        # Chat model detected - predictions are already binary
        y_pred_bin = y_pred_test.to(dtype=torch.bool).numpy()
    else:
        # CLIP model - apply threshold as usual
        y_pred_bin = (y_pred_test >= threshold).cpu().numpy()

    # Load poset
    print("Loading poset...")
    poset = Poset.from_csv(cfg["PADCHEST_GR_POSET_EDGES_PATH"], cfg["PADCHEST_GR_POSET_LABELS_PATH"])
    poset = poset.induced_subposet([e for e in poset.elements() if not e.startswith("L0")])

    # Setup label mappings
    label_name_map = {"dai": "DAI (implantable cardioverter-defibrillator)"}
    label_to_node_id = {label: node_id for node_id, label in poset.label_map.items() if label in labels}

    def index_to_node_id(i):
        label = labels[i]
        mapped_label = label_name_map.get(label, label)
        return label_to_node_id.get(mapped_label)

    # Compute flat metrics
    print("Computing flat metrics...")
    flat_micro_precision = precision_score(y_true_test, y_pred_bin, average='micro', zero_division=0)
    flat_micro_recall = recall_score(y_true_test, y_pred_bin, average='micro', zero_division=0)
    flat_micro_f = fbeta_score(y_true_test, y_pred_bin, average='micro', beta=beta, zero_division=0)
    flat_macro_precision = precision_score(y_true_test, y_pred_bin, average='macro', zero_division=0)
    flat_macro_recall = recall_score(y_true_test, y_pred_bin, average='macro', zero_division=0)
    flat_macro_f = fbeta_score(y_true_test, y_pred_bin, average='macro', beta=beta, zero_division=0)
    flat_per_label_f = fbeta_score(y_true_test, y_pred_bin, average=None, beta=beta, zero_division=0)

    # Compute hierarchical metrics
    print("Computing hierarchical metrics...")
    hier_overlap_metrics = overlap_score(y_true_test, y_pred_bin, poset, index_to_node_id, beta=beta)[0]
    hier_overlap_precision = hier_overlap_metrics['precision']
    hier_overlap_recall = hier_overlap_metrics['recall']
    hier_overlap_f = hier_overlap_metrics['f_beta']

    # Distance-based metrics
    sib_metrics, _ = distance_score(y_true_test, y_pred_bin, poset, index_to_node_id, alpha=0.5, beta=beta)
    hier_sib_precision_scores = [sib_metrics[v]['precision'] for v in sib_metrics]
    hier_sib_recall_scores = [sib_metrics[v]['recall'] for v in sib_metrics]
    hier_sib_f_scores = [sib_metrics[v]['f_beta'] for v in sib_metrics]
    hier_sib_macro_recall = np.mean(hier_sib_recall_scores)
    hier_sib_macro_precision = np.mean(hier_sib_precision_scores)
    hier_sib_macro_f = np.mean(hier_sib_f_scores)

    distance_scores_adj = distance_score_adj(y_true_test, y_pred_bin, poset, index_to_node_id, alpha=0.5, beta=beta)
    distance_scores_adj_f_scores = [distance_scores_adj[v]['f_beta_adj'] for v in distance_scores_adj]
    distance_scores_adj_macro_f = np.mean(distance_scores_adj_f_scores)

    # AUPR metrics
    print("Computing AUPR metrics...")
    flat_macro_aupr = average_precision_score(y_true_test, y_pred_test, average='macro')
    flat_micro_aupr = average_precision_score(y_true_test, y_pred_test, average='micro')
    flat_per_label_aupr = [
        average_precision_score(y_true_test[:, i], y_pred_test[:, i]) if y_true_test[:, i].sum() > 0 else np.nan
        for i in range(len(labels))
    ]

    # Compute PR curves
    print("Computing PR curves...")
    max_pr_points = cfg.get("max_pr_points", 1000)
    pr_curves, hier_overlap_aupr, distance_aupr, distance_per_label_aupr = compute_pr_curves(
        y_true_test, y_pred_test, poset, index_to_node_id, labels, 
        label_to_node_id, label_name_map, beta, max_pr_points
    )

    # Per-label hierarchical metrics
    node_id_for_label = [label_to_node_id.get(label_name_map.get(l, l)) for l in labels]
    distance_per_label_f = [sib_metrics.get(nid, {}).get('f_beta', np.nan) for nid in node_id_for_label]
    distance_adj_per_label_f = [distance_scores_adj.get(nid, {}).get('f_beta_adj', np.nan) for nid in node_id_for_label]

    # Error analysis
    print("Computing error analysis...")
    analyze_label_confusion(y_true_test, y_pred_bin, labels, run_dir / "quantitative", top_k=len(labels))

    # Save main metrics
    thesis_metrics = {
        'flat_micro_precision': flat_micro_precision,
        'flat_micro_recall': flat_micro_recall,
        'flat_micro_f': flat_micro_f,
        'flat_macro_precision': flat_macro_precision,
        'flat_macro_recall': flat_macro_recall,
        'flat_macro_f': flat_macro_f,
        'hier_overlap_precision': hier_overlap_precision,
        'hier_overlap_recall': hier_overlap_recall,
        'hier_overlap_f': hier_overlap_f,
        'hier_distance_macro_f': hier_sib_macro_f,
        'hier_distance_adj_macro_f': distance_scores_adj_macro_f,
        'flat_macro_aupr': flat_macro_aupr,
        'flat_micro_aupr': flat_micro_aupr,
        'hier_overlap_aupr': hier_overlap_aupr,
        'hier_distance_aupr': distance_aupr,
        'threshold': threshold,
    }

    with open(metrics_file, 'w') as f:
        json.dump(thesis_metrics, f, indent=2)

    # Save detailed results
    threshold_based_summary = pd.DataFrame({
        'Metric_Type': [
            'Flat Micro Avg', 'Flat Micro Avg', 'Flat Micro Avg',
            'Flat Macro Avg', 'Flat Macro Avg', 'Flat Macro Avg',
            'Hier Overlap (Micro)', 'Hier Overlap (Micro)', 'Hier Overlap (Micro)',
            'Hier Distance (Macro)', 'Hier Distance (Macro)', 'Hier Distance (Macro)', 'Hier Distance Adj. (Macro)'
        ],
        'Measure': [
            'Precision', 'Recall', f'F{beta}',
            'Precision', 'Recall', f'F{beta}',
            'Precision', 'Recall', f'F{beta}',
            'Precision', 'Recall', f'F{beta}', f'F{beta}'
        ],
        'Value': [
            flat_micro_precision, flat_micro_recall, flat_micro_f,
            flat_macro_precision, flat_macro_recall, flat_macro_f,
            hier_overlap_precision, hier_overlap_recall, hier_overlap_f,
            hier_sib_macro_precision, hier_sib_macro_recall, hier_sib_macro_f, distance_scores_adj_macro_f
        ]
    })

    per_label_results = pd.DataFrame({
        'Label': labels,
        'Flat_F_Score': flat_per_label_f,
        'Distance_F_Score': distance_per_label_f,
        'Distance_Adj_F_Score': distance_adj_per_label_f,
        'Flat_AUPR': flat_per_label_aupr,
        'Distance_AUPR': distance_per_label_aupr
    })

    threshold_agnostic_summary = pd.DataFrame({
        'Metric': [
            'Flat AUPR (Macro)', 'Flat AUPR (Micro)',
            'Hierarchical Overlap AUPR', 'Hierarchical Distance AUPR'
        ],
        'Value': [flat_macro_aupr, flat_micro_aupr, hier_overlap_aupr, distance_aupr]
    })

    # Save CSV files
    threshold_based_summary.to_csv(run_dir / "quantitative/threshold_based_metrics.csv", index=False)
    per_label_results.to_csv(run_dir / "quantitative/per_label_metrics.csv", index=False)
    threshold_agnostic_summary.to_csv(run_dir / "quantitative/threshold_agnostic_metrics.csv", index=False)

    # Save PR curves
    with open(run_dir / 'quantitative/pr_curves.pkl', 'wb') as f:
        pickle.dump(pr_curves, f)
    
    plot_pr_curves(pr_curves, run_dir / "quantitative")

    selected_f_scores = {
    'F-beta_flat-micro': flat_micro_f,
    'F-beta_flat-macro': flat_macro_f,
    'F-beta_overlap-micro': hier_overlap_f,
    'F-beta_distance-macro': hier_sib_macro_f,
    'F-beta_distance-macro-adj': distance_scores_adj_macro_f
    }

    # Save as CSV
    pd.DataFrame([selected_f_scores]).to_csv(run_dir / "quantitative/fbeta_summary.csv", index=False)

    # Print summary
    print("\n=== TEST SET PERFORMANCE ===")
    print(f"Flat Macro F{beta}: {flat_macro_f:.3f}")
    print(f"Hier Overlap F{beta}: {hier_overlap_f:.3f}")
    print(f"Hier Distance F{beta}: {hier_sib_macro_f:.3f}")
    print(f"Flat Macro AUPR: {flat_macro_aupr:.3f}")
    print(f"Hier Overlap AUPR: {hier_overlap_aupr:.3f}")
    print(f"Hier Distance AUPR: {distance_aupr:.3f}")
    
    print(f"\nResults saved to: {run_dir}")
    print(f"Main metrics: {metrics_file}")


if __name__ == "__main__":
    main()