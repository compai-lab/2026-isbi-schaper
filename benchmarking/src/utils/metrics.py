from sklearn.metrics import (
    fbeta_score,
    roc_auc_score,
    average_precision_score,
)

import numpy as np 
from typing import List, Dict, Tuple
from sklearn.metrics import precision_recall_curve
from tqdm import tqdm
from utils.hierarchy_metrics import overlap_score, distance_score

def flat_metrics(y_true, y_bin, y_prob, beta):
    return {
        "flat_macro_Fβ": fbeta_score(y_true, y_bin, average="macro",
                                     beta=beta, zero_division=0),
        "flat_micro_Fβ": fbeta_score(y_true, y_bin, average="micro",
                                     beta=beta, zero_division=0),
        "macro_AUROC":   roc_auc_score(y_true, y_prob, average="macro"),
        "micro_AUROC":   roc_auc_score(y_true, y_prob, average="micro"),
        "macro_AUPRC":   average_precision_score(y_true, y_prob, average="macro"),
        "micro_AUPRC":   average_precision_score(y_true, y_prob, average="micro"),
    }

def _prf(tp: float, fp: float, fn: float, β2: float) -> Tuple[float, float, float]:
    """Return (precision, recall, f_beta) given counts."""
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f = (1 + β2) * p * r / (β2 * p + r) if (p or r) else 0.0
    return p, r, f


def flat_fscore_per_sample(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    *,
    beta: float = 1.0,
) -> List[Dict[str, float]]:
    """
    Classic multi-label micro metric per image –
    no poset, no sibling penalty, just exact-label overlap.
    """
    if y_true.shape != y_pred.shape:
        raise ValueError("y_true and y_pred must have identical shape")

    β2  = beta ** 2
    out = []

    for i in range(y_true.shape[0]):
        t_idx = np.flatnonzero(y_true[i])
        p_idx = np.flatnonzero(y_pred[i])

        tp = len(np.intersect1d(t_idx, p_idx, assume_unique=True))
        fp = len(p_idx) - tp
        fn = len(t_idx) - tp

        p, r, f = _prf(tp, fp, fn, β2)
        out.append(dict(tp=tp, fp=fp, fn=fn,
                        precision=p, recall=r, f_beta=f))
    return out

def compute_pr_curves(y_true_test, y_pred_test, poset, index_to_node_id, labels, 
                     label_to_node_id, label_name_map, beta, max_points=1000):
    """Compute PR curves for different metrics."""
    # Get unique thresholds for PR curves
    all_thresholds = np.unique(y_pred_test.ravel())
    
    if len(all_thresholds) > max_points:
        rng = np.random.default_rng(42)
        all_thresholds = np.sort(rng.choice(all_thresholds, size=max_points, replace=False))

    # Flat PR curve (micro)
    prec_flat, rec_flat, thr_flat = precision_recall_curve(y_true_test.ravel(), y_pred_test.ravel())

    # Hierarchical overlap PR curve
    print("Computing Hierarchical Overlap PR curve...")
    hier_overlap_prec, hier_overlap_rec = [], []
    for thr in tqdm(all_thresholds, desc="Overlap PR"):
        yb = y_pred_test >= thr
        metrics, _ = overlap_score(y_true_test, yb, poset, index_to_node_id, beta=beta)
        hier_overlap_prec.append(metrics['precision'])
        hier_overlap_rec.append(metrics['recall'])

    # Sort by recall for AUPR calculation
    s = np.argsort(hier_overlap_rec)
    hier_overlap_aupr = np.trapz(np.array(hier_overlap_prec)[s], np.array(hier_overlap_rec)[s])

    # Sibling-weighted per-label PR curves
    print("Computing Sibling-weighted Per-label PR curves...")
    all_sib_metrics_per_thr = []
    for thr in tqdm(all_thresholds, desc="Distance PR"):
        yb = y_pred_test >= thr
        metrics, _ = distance_score(
            y_true_test, yb, poset, index_to_node_id, alpha=0.5, beta=beta
        )
        all_sib_metrics_per_thr.append(metrics)
    # Compute per-label AUPR
    node_id_for_label = [label_to_node_id.get(label_name_map.get(l, l)) for l in labels]
    distance_per_label_pr = {l: {'precision': [], 'recall': []} for l in labels}
    
    for l, nid in zip(labels, node_id_for_label):
        for m in all_sib_metrics_per_thr:
            res = m.get(nid, {})
            distance_per_label_pr[l]['precision'].append(res.get('precision', 0.0))
            distance_per_label_pr[l]['recall'].append(res.get('recall', 0.0))

    distance_per_label_aupr = []
    for l in labels:
        rec = np.array(distance_per_label_pr[l]['recall'])
        prec = np.array(distance_per_label_pr[l]['precision'])
        s = np.argsort(rec)
        rec, prec = rec[s], prec[s]
        aupr = np.trapz(prec, rec) if len(rec) > 1 else np.nan
        distance_per_label_aupr.append(aupr)
    
    distance_aupr = np.nanmean(distance_per_label_aupr)

    # Store PR curves
    pr_curve_dict = {
        'flat': {
            'precision': prec_flat,
            'recall': rec_flat,
            'thresholds': thr_flat
        },
        'hier_overlap': {
            'precision': np.array(hier_overlap_prec),
            'recall': np.array(hier_overlap_rec),
            'thresholds': all_thresholds
        },
        'distance_sib_macro': {
            'precision': [np.mean([m.get(nid, {}).get('precision', 0.0) for nid in node_id_for_label]) for m in all_sib_metrics_per_thr],
            'recall': [np.mean([m.get(nid, {}).get('recall', 0.0) for nid in node_id_for_label]) for m in all_sib_metrics_per_thr],
            'thresholds': all_thresholds
        },
    }

    return pr_curve_dict, hier_overlap_aupr, distance_aupr, distance_per_label_aupr