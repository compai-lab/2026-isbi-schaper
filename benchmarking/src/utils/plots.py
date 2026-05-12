"""
Utility plotting helpers for PadChest‑GR CLIP evaluation.

Each routine saves a high‑dpi (300 dpi) PNG **only if** `savepath` is
supplied.  Every function returns the created `matplotlib.figure.Figure`
so callers can further customise it when needed.
"""
from __future__ import annotations

from pathlib import Path
from typing import Callable, Mapping, Optional, Tuple

import matplotlib.cm as cm
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
from tqdm.auto import tqdm
from utils.hierarchy_metrics import overlap_score, distance_score
from utils.metrics import fbeta_score
import pandas as pd

import seaborn as sns
from sklearn.metrics import multilabel_confusion_matrix

import re

# ---------------------------------------------------------------------
# Threshold–sweep curve ------------------------------------------------
# ---------------------------------------------------------------------

def plot_threshold_sweep(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    metric_fn: Callable[[np.ndarray, np.ndarray], float],
    *,
    beta: float = 0.5,
    max_points: Optional[int] = 20_000,
    title: str | None = None,
    ax: plt.Axes | None = None,
    savepath: str | Path | None = None,
    show_progress: bool = True,
) -> Tuple[np.ndarray, np.ndarray, float, float]:
    """Sweep over **all unique** prediction scores and plot metric vs threshold.

    Returns
    -------
    thresh_sorted : ndarray
    metric_vals   : ndarray
    best_t        : float – threshold yielding the maximum metric
    best_metric   : float – best metric value
    """
    # 1. candidate thresholds -------------------------------------------------
    thresh = np.unique(y_pred.ravel())
    if max_points and len(thresh) > max_points:
        rng = np.random.default_rng(0)
        thresh = np.sort(rng.choice(thresh, size=max_points, replace=False))

    # 2. evaluate -------------------------------------------------------------
    metric_vals = np.empty_like(thresh, dtype=float)
    iterator = tqdm(enumerate(thresh), total=len(thresh), desc="Threshold sweep", disable=not show_progress)
    for i, t in iterator:
        y_bin = (y_pred >= t).astype(np.int8)
        metric_vals[i] = metric_fn(y_true, y_bin)

    best_idx = metric_vals.argmax()
    best_t, best_val = float(thresh[best_idx]), float(metric_vals[best_idx])

    # 3. plot -----------------------------------------------------------------
    if ax is None:
        fig, ax = plt.subplots(figsize=(6, 4), dpi=100)
    else:
        fig = ax.figure

    ax.plot(thresh, metric_vals, lw=1)
    ax.axvline(best_t, ls="--", color="red", label=f"best: {best_val:.3f}@{best_t:.4f}")
    ax.set_xlabel("Threshold")
    ax.set_ylabel("Metric")
    ax.set_title(title or f"Metric vs threshold (β={beta})")
    ax.legend()
    ax.grid(True, ls=":")

    fig.tight_layout()
    if savepath is not None:
        Path(savepath).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(savepath, dpi=300, bbox_inches="tight")

    return thresh, metric_vals, best_t, best_val

def per_sample_prf(y_true, y_pred, *, beta=1.0, zero_division=0):
    mcm = multilabel_confusion_matrix(y_true, y_pred, samplewise=True)
    TN = mcm[:, 0, 0]
    FP = mcm[:, 0, 1]
    FN = mcm[:, 1, 0]
    TP = mcm[:, 1, 1]

    with np.errstate(divide='ignore', invalid='ignore'):
        precision = np.where(TP + FP > 0, TP / (TP + FP), zero_division)
        recall    = np.where(TP + FN > 0, TP / (TP + FN), zero_division)

    b2      = beta ** 2
    numer   = (1 + b2) * precision * recall
    denom   = b2 * precision + recall

    fbeta   = np.full_like(precision, zero_division, dtype=float)
    mask    = denom > 0
    fbeta[mask] = numer[mask] / denom[mask]

    return precision, recall, fbeta

def compute_catastrophic_rate(y_true, y_pred_bin, poset, index_to_node_id, beta):
    # Sample-wise flat F
    flat_p, flat_r, flat_f = per_sample_prf(y_true, y_pred_bin, beta=beta)
    # Hierarchical metrics
    _, ov_samples = overlap_score(y_true, y_pred_bin, poset, index_to_node_id, beta=beta, return_sample_scores=True)
    _, d_samples = distance_score(y_true, y_pred_bin, poset, index_to_node_id, beta=beta, return_sample_scores=True)
    # Catastrophic: all three F1==0
    cat_idx = np.where((flat_f == 0) & (ov_samples[:,2] == 0) & (d_samples[:,2] == 0))[0]
    return len(cat_idx) / len(y_true)

# Also get the combined optimizer threshold

def sweep_all_metrics(
    y_true,
    y_pred,
    beta,
    poset,
    index_to_node_id,
    weights=(1.0, 1.0, 1.0),
    outdir=Path("runs/experimental")
):
    from sklearn.preprocessing import minmax_scale
    from tqdm import tqdm

    y_pred = y_pred.detach().cpu().numpy() if hasattr(y_pred, "detach") else np.array(y_pred)
    y_true = y_true.detach().cpu().numpy() if hasattr(y_true, "detach") else np.array(y_true)

    outdir.mkdir(parents=True, exist_ok=True)

    thresholds = np.unique(y_pred.ravel())
    flat_vals, hier_vals, dist_vals = [], [], []
    catastrophic_rates = []

    for t in tqdm(thresholds, desc="Metric sweep"):
        y_bin = (y_pred >= t).astype(np.int8)

        flat_f = fbeta_score(y_true, y_bin, average="macro", beta=beta, zero_division=0)

        hier_f = overlap_score(y_true, y_bin, poset, index_to_node_id, beta=beta)[0]["f_beta"]

        dist_per_label, _ = distance_score(y_true, y_bin, poset, index_to_node_id, beta=beta, alpha=0.5)
        dist_f = np.mean([v["f_beta"] for v in dist_per_label.values()])
        cer = compute_catastrophic_rate(y_true, y_bin, poset, index_to_node_id, beta)
    
        catastrophic_rates.append(cer)
        flat_vals.append(flat_f)
        hier_vals.append(hier_f)
        dist_vals.append(dist_f)

    # Normalize
    flat_norm = minmax_scale(flat_vals)
    hier_norm = minmax_scale(hier_vals)
    dist_norm = minmax_scale(dist_vals)

    # Weighted joint score
    w1, w2, w3 = weights
    joint_scores = w1 * flat_norm + w2 * hier_norm + w3 * dist_norm

    # Store dataframe
    df = pd.DataFrame({
        "threshold": thresholds,
        "flat_f": flat_vals,
        "hier_f": hier_vals,
        "dist_f": dist_vals,
        "flat_norm": flat_norm,
        "hier_norm": hier_norm,
        "dist_norm": dist_norm,
        "joint_score": joint_scores,
        "catastrophic_rate": catastrophic_rates
    })

    df.to_csv(outdir / "threshold_sweep_results.csv", index=False)

    # --- Plot individual metrics ---
    for metric in ["flat_f", "hier_f", "dist_f"]:
        plt.figure(figsize=(6, 4))
        plt.plot(df["threshold"], df[metric], label=metric)
        best_idx = df[metric].idxmax()
        best_t = df["threshold"].iloc[best_idx]
        best_val = df[metric].iloc[best_idx]
        plt.axvline(best_t, ls="--", color="red", label=f"best: {best_val:.3f}@{best_t:.4f}")
        plt.xlabel("Threshold")
        plt.ylabel(metric)
        plt.title(f"{metric} vs threshold")
        plt.legend()
        plt.grid(True, linestyle=":")
        plt.tight_layout()
        plt.savefig(outdir / f"{metric}_thresh_curve.png", dpi=300)
        plt.close()

    # --- Plot normalized joint score ---
    plt.figure(figsize=(7, 4))
    for col in ["flat_norm", "hier_norm", "dist_norm", "joint_score"]:
        plt.plot(df["threshold"], df[col], label=col)
    best_idx = df["joint_score"].idxmax()
    best_t = df["threshold"].iloc[best_idx]
    best_val = df["joint_score"].iloc[best_idx]
    plt.axvline(best_t, ls="--", color="red", label=f"best: {best_val:.3f}@{best_t:.4f}")
    plt.xlabel("Threshold")
    plt.ylabel("Normalized score")
    plt.title("Normalized Fβ scores and joint score")
    plt.legend()
    plt.grid(True, linestyle=":")
    plt.tight_layout()
    plt.savefig(outdir / "val_joint_thresh_curve.png", dpi=300)
    plt.close()

    return df.iloc[best_idx]

# ---------------------------------------------------------------------
# Radial heat‑map on the poset ----------------------------------------
# ---------------------------------------------------------------------

def _build_color_map(
    node_values: Mapping[str, float],
    cmap_name: str,
    vmin: Optional[float] = None,
    vmax: Optional[float] = None,
):
    """Return per‑node colours + a ScalarMappable for a colour‑bar."""
    vals = np.array(list(node_values.values()))
    vmin = float(vals.min() if vmin is None else vmin)
    vmax = float(vals.max() if vmax is None else vmax)

    norm = mcolors.Normalize(vmin=vmin, vmax=vmax)
    cmap = cm.get_cmap(cmap_name)
    node_color = {n: mcolors.to_hex(cmap(norm(v))) for n, v in node_values.items()}
    sm = cm.ScalarMappable(norm=norm, cmap=cmap)
    return node_color, sm


def plot_radial_heatmap(
    node_values: Mapping[str, float],
    poset,
    *,
    title: str = "",
    cmap: str = "YlOrRd",
    vmin: float | None = 0.0,
    vmax: float | None = 1.0,
    figsize: Tuple[int, int] = (10, 10),
    font_size: int = 8,
    dpi: int = 100,
    savepath: str | Path | None = None,
):
    """Colour‑codes nodes in *poset* according to *node_values* on a radial tree."""
    node_color, sm = _build_color_map(node_values, cmap, vmin, vmax)

    fig = poset.visualize_radial_tree(
        title=title,
        node_color=node_color,
        scalar_mappable=sm,
        figsize=figsize,
        font_size=font_size,
        dpi=dpi,
    )

    if savepath is not None:
        Path(savepath).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(savepath, dpi=300, bbox_inches="tight")

    return fig


# ---------------------------------------------------------------------
# Precision–Recall curve ----------------------------------------------
# ---------------------------------------------------------------------

def plot_pr_curve(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    *,
    title: str = "Precision–Recall",
    ax: plt.Axes | None = None,
    savepath: str | Path | None = None,
):
    """Plot the micro‑averaged precision–recall curve and return the Figure."""
    from sklearn.metrics import auc, precision_recall_curve

    prec, rec, _ = precision_recall_curve(y_true.ravel(), y_prob.ravel())
    auprc = auc(rec, prec)

    if ax is None:
        fig, ax = plt.subplots(figsize=(4, 4), dpi=100)
    else:
        fig = ax.figure

    ax.plot(rec, prec, lw=1)
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title(f"{title} (AUPRC = {auprc:.3f})")
    ax.grid(True, ls=":")

    fig.tight_layout()
    if savepath is not None:
        Path(savepath).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(savepath, dpi=300, bbox_inches="tight")

    return fig

def plot_pr_curves(pr_curves, out_dir):
    """Plot PR curves for different metrics."""
    # Flat PR curve
    plt.figure(figsize=(6, 5))
    plt.plot(pr_curves['flat']['recall'], pr_curves['flat']['precision'], label='Flat (Micro)')
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("Flat Micro-Average Precision-Recall Curve")
    plt.grid(True, alpha=0.2)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_dir / "pr_curve_flat.png", dpi=150, bbox_inches="tight")
    plt.close()

    # Hierarchical overlap PR curve
    plt.figure(figsize=(6, 5))
    plt.plot(pr_curves['hier_overlap']['recall'], pr_curves['hier_overlap']['precision'], 
             label='Hierarchical Overlap (Micro)')
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("Hierarchical Overlap Micro-Average PR Curve")
    plt.grid(True, alpha=0.2)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_dir / "pr_curve_hier_overlap.png", dpi=150, bbox_inches="tight")
    plt.close()

    # Distance+sibling macro PR curve
    plt.figure(figsize=(6, 5))
    plt.plot(pr_curves['distance_sib_macro']['recall'], pr_curves['distance_sib_macro']['precision'], 
             label='Distance+Sibling (Macro)')
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("Hierarchical Distance+Sibling Macro-Average PR Curve")
    plt.grid(True, alpha=0.2)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_dir / "pr_curve_distance_sib.png", dpi=150, bbox_inches="tight")
    plt.close()


def analyze_label_confusion(y_true, y_pred_bin, labels, out_dir, top_k=10):
    """Analyze confusion patterns for most frequent conditions."""
    # Focus on most frequent labels
    label_freq = y_true.sum(axis=0)
    top_indices = np.argsort(label_freq)[-top_k:]
    
    confusion_matrices = multilabel_confusion_matrix(
        y_true[:, top_indices], y_pred_bin[:, top_indices]
    )
    
    # Plot confusion for each label
    fig, axes = plt.subplots(
        nrows=len(top_indices) // 3 + (len(top_indices) % 3 > 0),
        ncols=3,
        figsize=(15, 5 * (len(top_indices) // 3 + (len(top_indices) % 3 > 0))),
        squeeze=False
    )
    axes = axes.flatten()
    
    for i, (cm, label_idx) in enumerate(zip(confusion_matrices, top_indices)):
        ax = axes[i]
        cm_percent = cm.astype('float') / cm.sum(axis=1, keepdims=True)
        cm_percent = np.nan_to_num(cm_percent)  # Handle division by zero

        sns.heatmap(cm_percent, annot=True, fmt='.1f', ax=ax, cmap='Blues', 
                vmin=0, vmax=1, cbar_kws={'label': 'Proportion (by row)'})
        ax.set_title(f'{labels[label_idx]}\n(freq: {label_freq[label_idx]:.0f})')
        ax.set_xlabel('Predicted')
        ax.set_ylabel('Actual')
    
    plt.tight_layout()
    fig.savefig(out_dir / "confusion_analysis.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    
    return confusion_matrices, top_indices

def visualize_sample_predictions_minimal(
    y_true_sample, y_pred_sample, labels, poset, index_to_node_id,
    threshold=0.5, figsize=(10, 10), save_path=None
):
    """Radial visualization with explicit TP/FP/FN coloring."""
    # Map indices → node IDs
    true_nodes = {
        index_to_node_id(i)
        for i in np.where(y_true_sample == 1)[0]
        if index_to_node_id(i) in poset.elements()
    }
    pred_nodes = {
        index_to_node_id(i)
        for i in np.where(y_pred_sample >= threshold)[0]
        if index_to_node_id(i) in poset.elements()
    }

    # Partition into TP, FP, FN
    tp = true_nodes & pred_nodes
    fn = true_nodes - pred_nodes
    fp = pred_nodes - true_nodes

    highlight_sets = {
        "True Positive": tp,
        "False Positive": fp,
        "False Negative": fn,
    }
    colors = {
        "True Positive": "#9eff3d",  
        "False Positive": "#fdb462",  
        "False Negative": "#86a4ff", 
    }

    return poset.visualize_radial_tree(
        figsize=figsize,
        title="Predictions vs Ground Truth",
        highlight_sets=highlight_sets,
        colors=colors,
        edge_color="black",
        font_size=9,
        save_path=save_path,
        dpi=100,
    )

def draw_radial_confusers(label, mis_df, poset, label_to_node_id, label_name_map, 
                         top_k=5, cmap_name="Reds", save_dir="radial_confusers_prob"):
    """Draw radial tree highlighting top confusers for a given label."""
    # Map human label to poset node ID
    nid = label_to_node_id.get(label_name_map.get(label, label))
    if nid is None:
        print(f"⚠️ No node ID for '{label}'; skipped.")
        return

    # Ensure output directory exists
    Path(save_dir).mkdir(parents=True, exist_ok=True)

    # Build table of false-negative confusions and select top-K
    sub = (
        mis_df[mis_df["true"] == nid]
            .sort_values("pct_FN", ascending=False)
            .head(top_k)
    )
    if sub.empty:
        print(f"ℹ️  Label '{label}' has no false-negative confusers.")
        return

    # Highlight sets: the true label and its confusers
    hl_true = {nid}
    hl_confusers = set(sub["pred"])

    # Backup base labels for confuser nodes
    old_labels = {}
    for node in hl_confusers:
        match = re.match(r"^([^\n]+)", poset.label_map[node])
        base = match.group(1) if match else poset.label_map[node]
        old_labels[node] = base

    # Annotate confuser nodes with percentage text
    for row in sub.itertuples():
        pid = row.pred
        pct_txt = f"{row.pct_FN * 100:.1f}%"
        poset.label_map[pid] = f"{old_labels[pid]}\n{pct_txt}"

    # Create per-node color mapping
    cmap = cm.get_cmap(cmap_name)
    norm = mcolors.Normalize(0, 1)
    node_cols = {row.pred: mcolors.to_hex(cmap(norm(row.pct_FN))) for row in sub.itertuples()}

    # Define group-level colors
    group_colors = {
        "True label": "#6699ff",
        "Confusers": "#dddddd"
    }

    # Draw radial tree
    fig = poset.visualize_radial_tree(
        highlight_sets={
            "True label": hl_true,
            "Confusers": hl_confusers
        },
        colors=group_colors,
        node_color=node_cols,
        edge_color="black",
        font_size=8,
        figsize=(8, 8),
        title=f"'{label}' → mistaken as",
        save_path=None,
        dpi=80
    )

    # Save
    out_path = Path(save_dir) / f"{label.replace(' ', '_')}.png"
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)

    # Restore original labels
    poset.label_map.update(old_labels)