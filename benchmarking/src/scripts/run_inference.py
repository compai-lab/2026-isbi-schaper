#!/usr/bin/env python3
"""
Run inference for PadChest CLIP evaluation with support for OpenCLIP models.
Usage: python run_inference.py <config_path>
"""

import sys
import os
import argparse
from pathlib import Path
import torch
import pandas as pd
import numpy as np
import pickle
import gzip
from torch.utils.data import DataLoader
from transformers import CLIPModel, AutoProcessor

# Add project root to path
project_root = os.path.abspath(os.path.join(os.getcwd(), ".."))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from utils.config import load_config
from utils.inference import infer_generic, infer_openclip, encode_text_features
from utils.data import PadChestMultiLabelDataset, PadChestMultiLabelDatasetMedCLIP
from utils.prompts import load_prompt_json, sample_prompts

# Import OpenCLIP
try:
    from open_clip import create_model_from_pretrained, get_tokenizer
    OPENCLIP_AVAILABLE = True
except ImportError:
    OPENCLIP_AVAILABLE = False
    print("Warning: open_clip not available. OpenCLIP models will not be supported.")

os.environ["TOKENIZERS_PARALLELISM"] = "false"

def load_model_and_processor(cfg):
    """
    Load model and processor based on configuration.
    Returns: (model, processor/tokenizer, is_medclip, is_openclip, preprocess_fn)
    """
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    # Check for OpenCLIP model
    if cfg.get("openclip", False):
        if not OPENCLIP_AVAILABLE:
            raise ImportError("OpenCLIP requested but open_clip package not available")
        
        print("Loading OpenCLIP model...")
        model, preprocess = create_model_from_pretrained(cfg["checkpoint_path"])
        tokenizer = get_tokenizer(cfg["checkpoint_path"])
        model.to(device).eval()
        return model, tokenizer, False, True, preprocess
    
    # Check for MedCLIP model
    elif cfg.get("medclip", False):
        print("Loading MedCLIP model...")
        from medclip import MedCLIPModel, MedCLIPVisionModelViT, MedCLIPProcessor
        processor = MedCLIPProcessor()
        clip = MedCLIPModel(vision_cls=MedCLIPVisionModelViT)
        clip.from_pretrained()
        clip.eval().to(device)
        return clip, processor, True, False, None
    
    # Default: Transformers CLIP model
    else:
        print("Loading Transformers CLIP model...")
        if "base_checkpoint" in cfg:
            processor = AutoProcessor.from_pretrained(cfg["base_checkpoint"])
        else:
            processor = AutoProcessor.from_pretrained(cfg["checkpoint_path"])

        clip = CLIPModel.from_pretrained(cfg["checkpoint_path"], ignore_mismatched_sizes=True).eval().to(device)

        if "base_checkpoint" in cfg:
            try:
                weights = torch.load(os.path.join(cfg["checkpoint_path"], "pytorch_model.bin"), map_location="cpu")
                clip.load_state_dict({k: v for k, v in weights.items() 
                                    if k in clip.state_dict() and v.shape == clip.state_dict()[k].shape}, strict=False)
                clip.eval().to(device)
            except:
                pass
        
        return clip, processor, False, False, None


def create_datasets(cfg, labels, is_medclip, is_openclip, processor_or_preprocess):
    """Create datasets based on model type."""
    val_csv = os.path.join(cfg["PADCHEST_GR_ONE_HOT_LABEL_GROUP_PATH"], "validation_split.csv")
    test_csv = os.path.join(cfg["PADCHEST_GR_ONE_HOT_LABEL_GROUP_PATH"], "test_split.csv")
    
    val_df = pd.read_csv(val_csv, index_col=0)
    test_df = pd.read_csv(test_csv, index_col=0)
    
    val_df = val_df[labels][val_df[labels].sum(axis=1) > 0]
    test_df = test_df[labels][test_df[labels].sum(axis=1) > 0]
    
    if is_openclip:
        from utils.data import PadChestMultiLabelDatasetOpenCLIP
        val_dataset = PadChestMultiLabelDatasetOpenCLIP(val_df, cfg["PADCHEST_GR_8BIT_PNG_PATH"], labels, processor_or_preprocess)
        test_dataset = PadChestMultiLabelDatasetOpenCLIP(test_df, cfg["PADCHEST_GR_8BIT_PNG_PATH"], labels, processor_or_preprocess)
    elif is_medclip:
        from utils.data import PadChestMultiLabelDatasetMedCLIP
        val_dataset = PadChestMultiLabelDatasetMedCLIP(val_df, cfg["PADCHEST_GR_8BIT_PNG_PATH"], labels)
        test_dataset = PadChestMultiLabelDatasetMedCLIP(test_df, cfg["PADCHEST_GR_8BIT_PNG_PATH"], labels)
    else:
        val_dataset = PadChestMultiLabelDataset(val_df, cfg["PADCHEST_GR_8BIT_PNG_PATH"], labels, processor_or_preprocess)
        test_dataset = PadChestMultiLabelDataset(test_df, cfg["PADCHEST_GR_8BIT_PNG_PATH"], labels, processor_or_preprocess)
    
    return val_dataset, test_dataset, val_df, test_df

def run_inference(cfg, model, data_loader, text_features, is_medclip, is_openclip):
    """Run inference based on model type."""
    device = next(model.parameters()).device
    
    if is_openclip:
        return infer_openclip(model, data_loader, text_features, device)
    else:
        return infer_generic(model, data_loader, text_features, is_medclip=is_medclip)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("config_path", help="Path to config file")
    args = parser.parse_args()

    # Load config
    cfg = load_config(args.config_path)
    run_dir = Path("runs") / cfg["run_tag"]
    run_dir.mkdir(parents=True, exist_ok=True)

    # Check if already done
    result_file = run_dir / "intermediate_results.pkl.gz"
    if result_file.exists():
        print(f"Results already exist at {result_file}")
        return

    print(f"Starting inference for {cfg['run_tag']}")

    # Load model and processor
    model, processor_tokenizer, is_medclip, is_openclip, preprocess = load_model_and_processor(cfg)

    # Load data and create labels list
    print("Loading data...")
    val_csv = os.path.join(cfg["PADCHEST_GR_ONE_HOT_LABEL_GROUP_PATH"], "validation_split.csv")
    temp_df = pd.read_csv(val_csv, index_col=0)
    labels = temp_df.columns.tolist()
    for lab in ["Other Entities", "Normal"]:
        if lab in labels:
            labels.remove(lab)

    # Create datasets
    val_dataset, test_dataset, val_df, test_df = create_datasets(
        cfg, labels, is_medclip, is_openclip, 
        processor_tokenizer if not is_openclip else preprocess
    )
    
    print(f"Val: {len(val_df)}, Test: {len(test_df)}, Labels: {len(labels)}")
    
    val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False, num_workers=4, pin_memory=True)
    test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False, num_workers=4, pin_memory=True)

    # Encode text features
    text_features, prompts = encode_text_features(
        cfg, labels, model, processor_tokenizer, is_medclip, is_openclip
    )

    # Run inference
    print("Running inference...")
    y_pred_val, y_true_val = run_inference(cfg, model, val_loader, text_features, is_medclip, is_openclip)
    y_pred_test, y_true_test = run_inference(cfg, model, test_loader, text_features, is_medclip, is_openclip)

    # Convert to consistent format
    if is_openclip:
        # OpenCLIP returns tensors, convert to numpy for consistency
        if isinstance(y_true_val, torch.Tensor):
            y_true_val = y_true_val.numpy()
        if isinstance(y_true_test, torch.Tensor):
            y_true_test = y_true_test.numpy()
    else:
        # Regular inference returns numpy arrays, convert to tensors for consistency
        y_pred_val = torch.from_numpy(y_pred_val)
        y_pred_test = torch.from_numpy(y_pred_test)

    # Save results
    print("Saving results...")
    results = {
        "y_pred_val": y_pred_val,
        "y_true_val": torch.from_numpy(y_true_val) if isinstance(y_true_val, np.ndarray) else y_true_val,
        "y_pred_test": y_pred_test,
        "y_true_test": torch.from_numpy(y_true_test) if isinstance(y_true_test, np.ndarray) else y_true_test,
        "text_features": text_features.cpu(),
        "labels": labels,
        "prompts": prompts,
        "cfg": cfg,
        "model_type": "openclip" if is_openclip else ("medclip" if is_medclip else "transformers_clip")
    }
    
    with gzip.open(result_file, "wb") as f:
        pickle.dump(results, f, protocol=4)

    print(f"Done! Saved to {result_file}")


if __name__ == "__main__":
    main()