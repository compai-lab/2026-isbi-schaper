#!/usr/bin/env python3
"""
Run zero-/few-shot inference on PadChest with the MedSigLIP dual-encoder.
Usage: python run_inference_medsiglip.py <config_path>
"""

import argparse, gzip, os, pickle, sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from transformers import AutoProcessor, SiglipModel

# --------------------------------------------------------------------------- #
#  Local project utilities (unchanged)                                        #
# --------------------------------------------------------------------------- #
project_root = os.path.abspath(os.path.join(os.getcwd(), ".."))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from utils.config      import load_config
from utils.inference   import infer_generic, encode_text_features
from utils.data        import PadChestMultiLabelDatasetMedSigLIP
from utils.prompts     import load_prompt_json, sample_prompts   # used by encode_text_features

os.environ["TOKENIZERS_PARALLELISM"] = "false"


# --------------------------------------------------------------------------- #
#  1. Load model & processor                                                 #
# --------------------------------------------------------------------------- #
def load_siglip(device="cuda", cfg=None):
    """Return (model, processor) ready for eval."""
    ckpt      = cfg["checkpoint_path"]
    processor = AutoProcessor.from_pretrained(ckpt)
    model     = SiglipModel.from_pretrained(ckpt).eval().to(device)
    return model, processor


# --------------------------------------------------------------------------- #
#  2. Build PadChest datasets & loaders                                       #
# --------------------------------------------------------------------------- #
def create_padchest_datasets(cfg, labels, processor):
    """Return (val_ds, test_ds, val_df, test_df)."""
    val_csv  = os.path.join(cfg["PADCHEST_GR_ONE_HOT_LABEL_GROUP_PATH"], "validation_split.csv")
    test_csv = os.path.join(cfg["PADCHEST_GR_ONE_HOT_LABEL_GROUP_PATH"], "test_split.csv")

    val_df  = pd.read_csv(val_csv,  index_col=0)
    test_df = pd.read_csv(test_csv, index_col=0)

    val_df  = val_df[labels][val_df[labels].sum(axis=1)  > 0]
    test_df = test_df[labels][test_df[labels].sum(axis=1) > 0]

    val_ds  = PadChestMultiLabelDatasetMedSigLIP(val_df,
                                                 cfg["PADCHEST_GR_8BIT_PNG_PATH"],
                                                 labels, processor)
    test_ds = PadChestMultiLabelDatasetMedSigLIP(test_df,
                                                 cfg["PADCHEST_GR_8BIT_PNG_PATH"],
                                                 labels, processor)
    return val_ds, test_ds, val_df, test_df


# --------------------------------------------------------------------------- #
#  3. Main                                                                   #
# --------------------------------------------------------------------------- #
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("config_path", help="YAML config for this run")
    args = parser.parse_args()

    cfg      = load_config(args.config_path)
    run_dir  = Path("runs") / cfg["run_tag"]
    run_dir.mkdir(parents=True, exist_ok=True)

    out_file = run_dir / "intermediate_results.pkl.gz"
    if out_file.exists():
        print(f"[✓] Results already exist at {out_file}")
        return

    print(f"[•] Starting MedSigLIP inference: {cfg['run_tag']}")
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # 3-a  Model & processor
    model, processor = load_siglip(device, cfg)

    # 3-b  Construct label list
    val_csv      = os.path.join(cfg["PADCHEST_GR_ONE_HOT_LABEL_GROUP_PATH"], "validation_split.csv")
    label_cols   = pd.read_csv(val_csv, index_col=0).columns.tolist()
    for lab in ["Other Entities", "Normal"]:          # optional removals
        if lab in label_cols:
            label_cols.remove(lab)

    # 3-c  Datasets & loaders
    val_ds, test_ds, val_df, test_df = create_padchest_datasets(cfg, label_cols, processor)
    val_loader  = DataLoader(val_ds,  batch_size=32, shuffle=False, num_workers=4, pin_memory=True)
    test_loader = DataLoader(test_ds, batch_size=32, shuffle=False, num_workers=4, pin_memory=True)
    print(f"[•] Val images: {len(val_df)} | Test images: {len(test_df)} | Labels: {len(label_cols)}")

    # 3-d  Encode text features (prompt ensembling stays in utils)
    text_feats, prompts = encode_text_features(cfg, label_cols, model, processor,
                                               is_medclip=False, is_openclip=False,
                                               is_medsiglip=True)

    # 3-e  Inference
    print("[•] Running inference …")
    y_pred_val, y_true_val = infer_generic(model, val_loader, text_feats, is_medclip=False)
    y_pred_test, y_true_test = infer_generic(model, test_loader, text_feats, is_medclip=False)

    # 3-f  Save results
    results = {
        "y_pred_val":  torch.from_numpy(y_pred_val),
        "y_true_val":  torch.from_numpy(y_true_val),
        "y_pred_test": torch.from_numpy(y_pred_test),
        "y_true_test": torch.from_numpy(y_true_test),
        "text_features": text_feats.cpu(),
        "labels":  label_cols,
        "prompts": prompts,
        "cfg":     cfg,
        "model_type": "medsiglip"
    }

    with gzip.open(out_file, "wb") as f:
        pickle.dump(results, f, protocol=4)

    print(f"[✓] Done! Saved to {out_file}")


if __name__ == "__main__":
    main()
