#!/usr/bin/env python3
"""
Select optimal threshold using validation set.
Usage: python select_threshold.py <config_path>
"""

import sys
import os
import argparse
from pathlib import Path
import pickle
import gzip
import json
import numpy as np

# Add project root to path
project_root = os.path.abspath(os.path.join(os.getcwd(), ".."))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from utils.config import load_config
from utils.hierarchy_metrics import overlap_score, distance_score
from utils.plots import sweep_all_metrics
from utils.poset import Poset


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("config_path", help="Path to config file")
    args = parser.parse_args()

    # Load config
    cfg = load_config(args.config_path)
    run_dir = Path("runs") / cfg["run_tag"]
    
    # Check if already done
    threshold_file = run_dir / "threshold/optimal_threshold.json"
    if threshold_file.exists():
        print(f"Threshold already selected: {threshold_file}")
        return

    # Load inference results
    results_file = run_dir / "intermediate_results.pkl.gz"
    if not results_file.exists():
        print(f"Need to run inference first: {results_file} not found")
        return

    print("Loading inference results...")
    with gzip.open(results_file, "rb") as f:
        results = pickle.load(f)

    y_pred_val = results["y_pred_val"]
    y_true_val = results["y_true_val"].numpy()
    labels = results["labels"]

    # Load poset
    print("Loading poset...")
    poset = Poset.from_csv(cfg["PADCHEST_GR_POSET_EDGES_PATH"], cfg["PADCHEST_GR_POSET_LABELS_PATH"])
    poset = poset.induced_subposet([e for e in poset.elements() if not e.startswith("L0")])

    # Setup label mappings
    label_name_map = {"dai": "DAI (implantable cardioverter-defibrillator)"}
    label_to_index = {label: i for i, label in enumerate(labels)}
    label_to_node_id = {label: node_id for node_id, label in poset.label_map.items() if label in labels}

    def index_to_node_id(i):
        label = labels[i]
        mapped_label = label_name_map.get(label, label)
        return label_to_node_id.get(mapped_label)

    # Find optimal threshold
    print("Finding optimal threshold...")
    beta = cfg.get("beta", 2.0)
    
    best_row = sweep_all_metrics(
        y_true_val, y_pred_val,
        beta=beta,
        poset=poset,
        index_to_node_id=index_to_node_id,
        weights=(1.0, 1.0, 1.0),
        outdir=run_dir / "threshold"
    )

    optimal_threshold = best_row["threshold"]
    
    # Save optimal threshold
    threshold_data = {
        "threshold": float(optimal_threshold),
        "beta": beta,
        "selection_method": "sweep_all_metrics",
        "best_metrics": {k: float(v) if isinstance(v, (int, float, np.number)) else v 
                        for k, v in best_row.items()}
    }
    
    with open(threshold_file, 'w') as f:
        json.dump(threshold_data, f, indent=2)

    print(f"Optimal threshold: {optimal_threshold:.4f}")
    print(f"Saved to: {threshold_file}")


if __name__ == "__main__":
    main()