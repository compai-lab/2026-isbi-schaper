import os
import sys

project_root = os.path.abspath(os.path.join(os.getcwd(), ".."))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

import json
import gzip
import pickle
import numpy as np
import pandas as pd
from pathlib import Path
from tqdm.auto import tqdm
from sklearn.metrics import multilabel_confusion_matrix, fbeta_score, precision_score

from utils.config import load_config
from utils.poset import Poset
from utils.hierarchy_metrics import overlap_score, distance_score, distance_score_adj

def per_sample_prf(y_true, y_pred, *, beta=1.0, zero_division=0):
    mcm = multilabel_confusion_matrix(y_true, y_pred, samplewise=True)
    TN = mcm[:, 0, 0]
    FP = mcm[:, 0, 1]
    FN = mcm[:, 1, 0]
    TP = mcm[:, 1, 1]
    with np.errstate(divide='ignore', invalid='ignore'):
        precision = np.where(TP + FP > 0, TP / (TP + FP), zero_division)
        recall    = np.where(TP + FN > 0, TP / (TP + FN), zero_division)
    b2 = 1.0 ** 2
    numer = (1 + b2) * precision * recall
    denom = b2 * precision + recall
    fbeta = np.full_like(precision, zero_division, dtype=float)
    mask = denom > 0
    fbeta[mask] = numer[mask] / denom[mask]
    return precision, recall, fbeta

def compute_stats(y_true, y_pred_scores, threshold, poset, idx2node, beta=1.0):
    y_pred = (y_pred_scores >= threshold).astype(int)
    flat_p, flat_r, flat_f = per_sample_prf(y_true, y_pred, beta=beta)
    
    # Overlap score (returns global)
    overlap_global, ov_samples = overlap_score(y_true, y_pred, poset, idx2node, beta=beta, return_sample_scores=True)
    micro_fbeta_overlap = overlap_global['f_beta']
    
    # Distance score (returns per-leaf dict)
    distance_per_label, d_samples = distance_score(y_true, y_pred, poset, idx2node, beta=beta, return_sample_scores=True)
    macro_fbeta_distance = np.mean([v["f_beta"] for v in distance_per_label.values()])
    
    # Adjusted distance score (returns per-leaf dict)
    distance_adj_per_label = distance_score_adj(y_true, y_pred, poset, idx2node, beta=beta)
    macro_fbeta_distance_adj = np.mean([v["f_beta_adj"] for v in distance_adj_per_label.values()])
    
    n_samples = len(flat_f)
    n_mistake = int(np.sum(flat_f == 0))
    n_cat = int(np.sum((flat_f == 0) & (ov_samples[:,2] == 0) & (d_samples[:,2] == 0)))
    cer_frac = n_cat / n_mistake if n_mistake > 0 else 0
    cer_percent = cer_frac * 100
    macro_fbeta = fbeta_score(y_true, y_pred, beta=beta, average="macro", zero_division=0)
    macro_precision = precision_score(y_true, y_pred, average="macro", zero_division=0)
    return {
        "threshold": threshold,
        "catastrophic_errors": n_cat,
        "mistakes": n_mistake,
        "total_samples": n_samples,
        "cer_frac": cer_frac,
        "cer_percent": cer_percent,
        "macro_fbeta": macro_fbeta,
        "macro_precision": macro_precision,
        "macro_fbeta_overlap": micro_fbeta_overlap,
        "macro_fbeta_distance": macro_fbeta_distance,
        "macro_fbeta_distance_adj": macro_fbeta_distance_adj,
    }


def compute_auc_cer_percentile(y_true, y_pred_scores, poset, idx2node, beta=1.0, n_quant=1000):
    quantiles = np.linspace(0, 1, n_quant)
    thresholds = np.quantile(y_pred_scores.flatten(), quantiles)
    cer_curve = []

    for thr in tqdm(thresholds):
        y_pred = (y_pred_scores >= thr).astype(int)
        _, _, flat_f = per_sample_prf(y_true, y_pred, beta=beta)
        _, ov_samples = overlap_score(y_true, y_pred, poset, idx2node, beta=beta, return_sample_scores=True)
        _, d_samples  = distance_score(y_true, y_pred, poset, idx2node, beta=beta, return_sample_scores=True)
        cat_mask = (flat_f == 0) & (ov_samples[:,2] == 0) & (d_samples[:,2] == 0)
        n_cat = np.sum(cat_mask)
        n_samples = len(flat_f)
        cer = n_cat / n_samples
        cer_curve.append(cer)

    auc_cer = np.trapz(cer_curve, x=quantiles)
    return auc_cer


def main(config_path):
    cfg = load_config(config_path)
    RUN_TAG = cfg["run_tag"]

    # --- Paths
    RESULTS_PATH = Path(f"/home/iml/ben.schaper/masters-thesis/medical-vlm/thesis/code/scripts/runs/{RUN_TAG}/intermediate_results.pkl.gz")
    THRESH_JSON = RESULTS_PATH.parent / "threshold" / "optimal_threshold.json"
    SWEEP_FILE = RESULTS_PATH.parent / "threshold" / "threshold_sweep_results.csv"
    EDGES_CSV   = cfg["PADCHEST_GR_POSET_EDGES_PATH"]
    LABELS_CSV  = cfg["PADCHEST_GR_POSET_LABELS_PATH"]

    OUT_DIR = Path(f"runs/{RUN_TAG}")
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # --- Load results
    with gzip.open(RESULTS_PATH, "rb") as f:
        results = pickle.load(f)
    y_pred_scores = results["y_pred_test"]
    if hasattr(y_pred_scores, 'cpu'):
        y_pred_scores = y_pred_scores.cpu().numpy()
    y_true = results["y_true_test"]
    if hasattr(y_true, 'cpu'):
        y_true = y_true.cpu().numpy()
    labels = results["labels"]

    # --- Load poset and idx2node
    poset = Poset.from_csv(EDGES_CSV, LABELS_CSV)
    poset = poset.induced_subposet([n for n in poset.elements() if not n.startswith("L0")])
    label_name_map = {"dai": "DAI (implantable cardioverter-defibrillator)"}
    def make_index_to_node(labels: list):
        mapping = {poset.label_map[node_id]: node_id for node_id in poset.label_map}
        def idx2node(i: int) -> str:
            lbl = labels[i]
            mapped = label_name_map.get(lbl, lbl)
            return mapping[mapped]
        return idx2node
    idx2node = make_index_to_node(labels)

    # --- Load thresholds
    with open(THRESH_JSON, "r") as f:
        thr_data = json.load(f)
    threshold_f1 = thr_data.get("threshold", 0.1)
    beta = thr_data.get("beta", 1.0)

    auc_cer_percentile = compute_auc_cer_percentile(y_true, y_pred_scores, poset, idx2node, beta=beta, n_quant=1000)
    print(f"Percentile-based AUC-CER: {auc_cer_percentile:.4f}")

    sweep_file = SWEEP_FILE
    df_sweep = pd.read_csv(sweep_file)

    cer_max_list = [0.0, 0.01, 0.03]
    cer_thresholds = []
    for cer_max in cer_max_list:
        ok = df_sweep[df_sweep["catastrophic_rate"] <= cer_max]
        if not ok.empty:
            best_idx = ok["threshold"].idxmax()
            threshold_cer = df_sweep.loc[best_idx, "threshold"]
            cer_thresholds.append((cer_max, threshold_cer))
        else:
            print(f"No threshold achieves CER ≤ {cer_max:.2%}")
            cer_thresholds.append((cer_max, None))

    # --- Collect results
    results = []
    results.append({**compute_stats(y_true, y_pred_scores, threshold_f1, poset, idx2node, beta), "auc_cer_percentile": auc_cer_percentile, "source": "f1_max"})
    for cer_max, threshold_cer in cer_thresholds:
        if threshold_cer is not None:
            results.append({
                **compute_stats(y_true, y_pred_scores, threshold_cer, poset, idx2node, beta),
                "auc_cer_percentile": auc_cer_percentile,
                "source": f"cer_le_{cer_max:.2%}"
            })

    # --- Write to CSV
    out_path = OUT_DIR / "catastrophic_error_comparison.csv"
    pd.DataFrame(results).to_csv(out_path, index=False)
    print(f"Saved catastrophic error comparison table to: {out_path}")
    print(pd.DataFrame(results))

if __name__ == "__main__":
    if len(sys.argv) != 2:
        print(f"Usage: python {sys.argv[0]} <config_path>")
        sys.exit(1)
    main(sys.argv[1])
