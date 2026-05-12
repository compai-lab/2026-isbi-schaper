import numpy as np
from typing import Callable, Dict, Tuple, Optional

def overlap_score(
    y_true: np.ndarray,  # shape (N, M) - binary or bool
    y_pred: np.ndarray,  # shape (N, M)
    poset: "Poset",      # must expose upper_closure(nodes: Set[str]) -> Set[str]
    index_to_node_id: Callable[[int], str],  # 0-based column index → node_id
    beta: float = 1.0,   # F-score β (β=1 → F1)
    return_sample_scores: bool = False,
) -> Tuple[Dict[str, float], Optional[np.ndarray]]:
    """
    Hierarchical precision, recall and F-β based on upper closures in a poset.
    Always returns a tuple: (global_metrics, per_sample_scores_or_None).

    Parameters
    ----------
    y_true, y_pred : (N, M) binary ndarray
        Multi-label indicator matrices.
    poset : Poset
        Must implement upper_closure(nodes: Set[str]) -> Set[str],
        where the closure includes the nodes themselves.
    index_to_node_id : Callable[[int], str]
        Maps column index to node id. Must not return None.
    beta : float, optional
        Weight of recall relative to precision in the F-score.
    return_sample_scores : bool, optional
        Whether to compute and return per-sample precision, recall, and Fβ.

    Returns
    -------
    Tuple[Dict[str, float], np.ndarray | None]
        - First element: {'precision': P, 'recall': R, 'f_beta': F}
        - Second element: (N, 3) array of [precision_i, recall_i, f_beta_i] 
          if return_sample_scores=True, else None
    """
    if y_true.shape != y_pred.shape:
        raise ValueError(
            f"Shape mismatch: y_true {y_true.shape} vs y_pred {y_pred.shape}"
        )

    β2 = beta**2
    N = y_true.shape[0]
    counts = {"True": 0, "Predicted": 0, "Intersection": 0}

    # Optional: storage for per-sample scores
    if return_sample_scores:
        prec_i = np.zeros(N, dtype=float)
        rec_i  = np.zeros(N, dtype=float)
        f1_i   = np.zeros(N, dtype=float)

    for i in range(N):
        t_idx = np.flatnonzero(y_true[i])
        p_idx = np.flatnonzero(y_pred[i])

        # Map indices to node IDs
        try:
            true_nodes = {index_to_node_id(int(j)) for j in t_idx}
            pred_nodes = {index_to_node_id(int(j)) for j in p_idx}
        except KeyError as e:
            raise ValueError(f"Row {i}: Column index maps to unknown node: {e}")

        # Expand to upper closure
        true_closure = poset.upper_closure(true_nodes)
        pred_closure = poset.upper_closure(pred_nodes)

        inter = len(true_closure & pred_closure)

        # Global aggregation
        counts["True"]        += len(true_closure)
        counts["Predicted"]   += len(pred_closure)
        counts["Intersection"] += inter

        # Per-sample scores
        if return_sample_scores:
            p_i = inter / len(pred_closure) if pred_closure else 0.0
            r_i = inter / len(true_closure) if true_closure else 0.0
            f_i = (1 + β2) * p_i * r_i / (β2 * p_i + r_i) if (p_i or r_i) else 0.0
            prec_i[i], rec_i[i], f1_i[i] = p_i, r_i, f_i

    # Global scores
    P = counts["Intersection"] / counts["Predicted"] if counts["Predicted"] else 0.0
    R = counts["Intersection"] / counts["True"]      if counts["True"]      else 0.0
    F = (1 + β2) * P * R / (β2 * P + R) if (P or R) else 0.0

    result = {
        "precision": P,
        "recall": R,
        "f_beta": F,
    }

    # Always return tuple for consistency
    if return_sample_scores:
        sample_scores = np.stack([prec_i, rec_i, f1_i], axis=1)  # shape (N, 3)
        return result, sample_scores
    else:
        return result, None

def distance_score(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    poset: "Poset",
    index_to_node_id: Callable[[int], str],
    *,
    alpha: float = 0.5,
    beta:  float = 1.0,
    eps:   float = 1e-12,
    return_sample_scores: bool = False,      # new
) -> Tuple[
        Dict[str, Dict[str, float]],         # per-label metrics
        Optional[np.ndarray]                    # (N, 3) per-sample or None
     ]:
    # ------- unchanged setup -------------------------------------------------
    D, leaf_to_pos = poset.minimal_dist_matrix()
    leaves   = list(leaf_to_pos)
    n_labels = len(leaves)

    col_to_leaf = np.fromiter(
        (leaf_to_pos[index_to_node_id(j)] for j in range(y_true.shape[1])),
        int, count=y_true.shape[1]
    )

    TP = np.zeros(n_labels); FP = np.zeros_like(TP); FN = np.zeros_like(TP)

    # -------- storage for per-sample scores ----------------------------------
    if return_sample_scores:
        N = y_true.shape[0]
        sample_prec = np.zeros(N)
        sample_rec  = np.zeros(N)
        sample_f1   = np.zeros(N)

    # ===== per-sample loop ====================================================
    β2   = beta**2
    N    = y_true.shape[0]

    for i in range(N):
        g_idx = np.flatnonzero(y_true[i])
        p_idx = np.flatnonzero(y_pred[i])

        # quick exits (empty cases) -------------------------------------------
        if g_idx.size == 0 and p_idx.size == 0:
            if return_sample_scores:
                sample_prec[i] = sample_rec[i] = sample_f1[i] = 0.0
            continue
        if p_idx.size == 0:          # only gold labels present
            FN[col_to_leaf[g_idx]] += 0.5
            if return_sample_scores:
                sample_prec[i] = 0.0
                sample_rec[i]  = 0.0          # recall = 0 by definition
                sample_f1[i]   = 0.0
            continue
        if g_idx.size == 0:          # only predictions present
            FP[col_to_leaf[p_idx]] += 0.5
            if return_sample_scores:
                sample_prec[i] = 0.0          # precision = 0
                sample_rec[i]  = 0.0
                sample_f1[i]   = 0.0
            continue

        # non-empty gold & pred ----------------------------------------------
        g_leaf = col_to_leaf[g_idx]
        p_leaf = col_to_leaf[p_idx]

        d_sub  = D[np.ix_(g_leaf, p_leaf)]
        w_sub  = np.where(np.isinf(d_sub), 0.0, np.power(alpha, d_sub))

        # true-side pass
        p_star = w_sub.argmax(axis=1)
        w_t    = w_sub[np.arange(w_sub.shape[0]), p_star]
        TP[g_leaf] += 0.5 * w_t
        FN[g_leaf] += 0.5 * (1 - w_t)

        # pred-side pass
        t_star = w_sub.argmax(axis=0)
        w_p    = w_sub[t_star, np.arange(w_sub.shape[1])]
        TP[p_leaf] += 0.5 * w_p
        FP[p_leaf] += 0.5 * (1 - w_p)

        # -------- per-sample precision / recall -----------------------------
        if return_sample_scores:
            rec_i  = w_t.mean()              # (1 / |T_i|) Σ max_w(t,p)
            prec_i = w_p.mean()              # (1 / |P_i|) Σ max_w(t,p)
            f1_i   = 2 * prec_i * rec_i / (prec_i + rec_i + eps)
            sample_prec[i], sample_rec[i], sample_f1[i] = prec_i, rec_i, f1_i

    # ===== per-label aggregation =============================================
    out: Dict[str, Dict[str, float]] = {}
    for k, leaf in enumerate(leaves):
        tp, fp, fn = TP[k], FP[k], FN[k]
        P = tp / (tp + fp + eps)
        R = tp / (tp + fn + eps)
        F = (1 + β2) * P * R / (β2 * P + R + eps)
        out[leaf] = dict(
            support   = tp + fn,
            precision = P,
            recall    = R,
            f_beta    = F,
        )

    # ===== return =============================================================
    if return_sample_scores:
        # shape (N, 3) → columns: precision, recall, f1
        per_sample = np.stack([sample_prec, sample_rec, sample_f1], axis=1)
        return out, per_sample
    else:
        return out, None

import numpy as np
from typing import Dict

def distance_score_adj(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    poset,
    index_to_node_id,
    *,
    alpha: float = 0.5,
    beta:  float = 1.0,
    n_runs: int = 200,
    rng: Optional[np.random.Generator] = None,
    **kw,                        # pass through e.g. return_sample_scores
) -> Dict[str, Dict[str, float]]:
    """
    Distance score with chance-correction.
    Adds key 'f_beta_adj' to each per-label dict.
    """
    rng = rng or np.random.default_rng()
    raw, _ = distance_score(y_true, y_pred, poset, index_to_node_id,
                            alpha=alpha, beta=beta, **kw)

    # --- Monte-Carlo baseline ----------------------------------------------
    F0_sum = {leaf: 0.0 for leaf in raw}
    for _ in range(n_runs):
        # Preserve per-sample label counts
        rand_pred = np.zeros_like(y_pred, dtype=bool)
        for i, k in enumerate((y_pred > 0).sum(1)):
            rand_pred[i, rng.choice(y_pred.shape[1], k, replace=False)] = True

        r, _ = distance_score(y_true, rand_pred, poset, index_to_node_id,
                              alpha=alpha, beta=beta)
        for leaf in raw:
            F0_sum[leaf] += r[leaf]["f_beta"]

    F0 = {leaf: v / n_runs for leaf, v in F0_sum.items()}

    # --- add adjusted score -------------------------------------------------
    eps = 1e-12
    for leaf in raw:
        F_raw = raw[leaf]["f_beta"]
        F_rand = F0[leaf]
        raw[leaf]["f_beta_adj"] = (F_raw - F_rand) / (1 - F_rand + eps)

    return raw
