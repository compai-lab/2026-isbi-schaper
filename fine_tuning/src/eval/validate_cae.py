from pathlib import Path
from typing import Dict

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import fbeta_score
import os
import sys

# Add project root to path
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from utils.hierarchy_metrics import (
    overlap_score, distance_score, distance_score_adj
)

def _get_image_embedding(img_ids, model, cache_dir, device):
    imgs = torch.stack([torch.load(cache_dir / f"{i}.pt") for i in img_ids]).to(device)
    feat = model.visual_projection(model.vision_model(pixel_values=imgs).pooler_output)
    return F.normalize(feat, dim=-1)

def _get_text_embedding(texts, model, processor, device):
    toks  = processor(text=texts, padding=True, truncation=True,
                      return_tensors="pt").to(device)
    feat  = model.text_projection(model.text_model(**toks).pooler_output)
    return F.normalize(feat, dim=-1)

def _get_image_emb_pixels(pixels, model):
    return F.normalize(model.get_image_features(pixel_values=pixels), dim=-1)

# Catastrophic abstraction error helper
def is_cae_sample(poset, y_true_vec, y_pred_vec, idx2node, root_ids=None):
    true_nodes = set(idx2node(i) for i in np.where(y_true_vec)[0])
    pred_nodes = set(idx2node(i) for i in np.where(y_pred_vec)[0])
    if not true_nodes or not pred_nodes:
        return False  # ignore or count separately if desired
    for t in true_nodes:
        for p in pred_nodes:
            if not poset.incomparable(t, p):
                if root_ids and set(poset.upper_closure({t, p})).intersection(root_ids):
                    continue
                return False
    return True

def cae_rate(y_true, y_bin, poset, idx2node, root_ids=None):
    n, n_cae = len(y_true), 0
    for i in range(n):
        if is_cae_sample(poset, y_true[i], y_bin[i], idx2node, root_ids=root_ids):
            n_cae += 1
    return n_cae / n

@torch.no_grad()
def validate(
    model,
    loss_fn,
    *,
    caption_loader,                 # DataLoader
    cls_loader,                     # DataLoader
    processor,
    label_features: torch.Tensor,   # (L, D)
    poset,
    idx2node,
    cache_dir: Path,
    beta_report: int = 1,
    cer_max: float = 0.01,
    root_ids=None,                  # set of root node IDs if needed
) -> Dict[str, float]:
    """Run caption loss + classification metrics and return a dict."""
    device = next(model.parameters()).device

    # 1) Caption-pair contrastive loss
    cap_loss = 0.0
    for img_ids, texts, pos_mask in caption_loader:
        img_emb = _get_image_embedding(img_ids, model, cache_dir, device)
        txt_emb = _get_text_embedding(texts, model, processor, device)
        cap_loss += loss_fn(img_emb, txt_emb, pos_mask.to(device)).item()
    cap_loss /= len(caption_loader)

    # 2) Classification logits
    y_prob, y_true = [], []
    t, b = loss_fn.t_prime.exp(), loss_fn.bias

    for batch in cls_loader:
        px  = batch["image"].to(device, non_blocking=True)
        tgt = batch["labels"].bool()
        logits = _get_image_emb_pixels(px, model) @ label_features.T * t + b
        y_prob.append(torch.sigmoid(logits).cpu())
        y_true.append(tgt.cpu())

    y_prob = torch.cat(y_prob).numpy()
    y_true = torch.cat(y_true).numpy()

    # 3) Threshold sweeps for F1-max and CER-constrained
    percentiles = np.linspace(0, 100, 1001)
    strides = np.unique(np.percentile(y_prob, percentiles))
    best_f1, best_thr_f1 = -1.0, 0.5
    best_f1_cer, best_thr_cer = -1.0, None
    best_cer_cer = 1.0

    for τ in strides:
        y_bin = (y_prob >= τ).astype(int)
        f1 = fbeta_score(y_true, y_bin, beta=1, average="macro", zero_division=0)
        cer = cae_rate(y_true, y_bin, poset, idx2node, root_ids)
        # F1-max threshold
        if f1 > best_f1:
            best_f1, best_thr_f1 = f1, τ
        # CER-constrained: maximize F1 under CER <= cer_max
        if cer <= cer_max and f1 > best_f1_cer:
            best_f1_cer, best_thr_cer = f1, τ
            best_cer_cer = cer

    # 4) Metrics at both thresholds
    results = {}

    # F1-max threshold
    y_bin_f1 = (y_prob >= best_thr_f1).astype(int)
    results.update({
        "caption_loss"      : cap_loss,
        "thr_f1"            : best_thr_f1,
        "flat_micro_f1"     : fbeta_score(y_true, y_bin_f1, average="micro", beta=beta_report, zero_division=0),
        "flat_macro_f1"     : fbeta_score(y_true, y_bin_f1, average="macro", beta=beta_report, zero_division=0),
        "cae_rate_f1"       : cae_rate(y_true, y_bin_f1, poset, idx2node, root_ids),
        "ov_f1"             : overlap_score(y_true, y_bin_f1, poset, idx2node, beta=beta_report)[0]["f_beta"],
        "dist_macro_f1"     : np.mean([v["f_beta"] for v in distance_score(y_true, y_bin_f1, poset, idx2node, alpha=0.5, beta=beta_report)[0].values()]),
        "dist_adj_macro_f1" : np.mean([v["f_beta_adj"] for v in distance_score_adj(y_true, y_bin_f1, poset, idx2node, alpha=0.5, beta=beta_report).values()]),
    })

    # CER-constrained threshold (if found)
    if best_thr_cer is not None:
        y_bin_cer = (y_prob >= best_thr_cer).astype(int)
        results.update({
            "thr_cer"             : best_thr_cer,
            "flat_micro_cer"      : fbeta_score(y_true, y_bin_cer, average="micro", beta=beta_report, zero_division=0),
            "flat_macro_cer"      : fbeta_score(y_true, y_bin_cer, average="macro", beta=beta_report, zero_division=0),
            "cae_rate_cer"        : cae_rate(y_true, y_bin_cer, poset, idx2node, root_ids),
            "ov_cer"              : overlap_score(y_true, y_bin_cer, poset, idx2node, beta=beta_report)[0]["f_beta"],
            "dist_macro_cer"      : np.mean([v["f_beta"] for v in distance_score(y_true, y_bin_cer, poset, idx2node, alpha=0.5, beta=beta_report)[0].values()]),
            "dist_adj_macro_cer"  : np.mean([v["f_beta_adj"] for v in distance_score_adj(y_true, y_bin_cer, poset, idx2node, alpha=0.5, beta=beta_report).values()]),
            "cer_used"            : best_cer_cer,
        })
    else:
        results["thr_cer"] = None

    return results
