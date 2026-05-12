from tqdm import tqdm
import numpy as np
import torch
from utils.prompts import load_prompt_json, sample_prompts

def infer(model, dataloader, text_feats, device="cuda"):
    preds, gts = [], []
    for batch in tqdm(dataloader):
        imgs = batch["image"].to(device)
        gts.append(batch["labels"].cpu().numpy())

        with torch.no_grad():
            imgs_f = model.get_image_features(imgs)
            imgs_f = imgs_f / imgs_f.norm(dim=-1, keepdim=True)
            logits = imgs_f @ text_feats.T * model.logit_scale.exp()
            preds.append(logits.cpu().numpy())

    return np.vstack(preds), np.vstack(gts)

def infer_generic(model, dataloader, text_features, is_medclip=False):
    """Generic inference for both CLIP and MedCLIP models."""
    model.eval()
    all_preds, all_labels = [], []
    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Running inference"):
            if is_medclip:
                images = batch["image"].to("cuda")
                feats = model.encode_image(images)
            else:
                images = batch["image"].to("cuda")
                feats = model.get_image_features(pixel_values=images)
            
            labels = batch["labels"]
            feats = feats / feats.norm(dim=-1, keepdim=True)
            sims = feats @ text_features.T
            all_preds.append(sims.cpu())
            all_labels.append(labels)
    return torch.cat(all_preds).numpy(), torch.cat(all_labels).numpy()

def encode_prompt_ensemble(prompts_dict, processor, model, checkpoint_path, normalize=True, is_medsiglip=False):
    """Encode prompts and compute ensemble text features."""
    all_prompts = [p for label in prompts_dict for p in prompts_dict[label]]

    # MedSigLIP: always use this branch
    if "siglip" in checkpoint_path or is_medsiglip:
        tokens = processor(text=all_prompts, padding=True, return_tensors="pt").to("cuda")
    else:
        tokens = processor(text=all_prompts, padding=True, return_tensors="pt", return_token_type_ids=False).to("cuda")

    with torch.no_grad():
        feats = model.get_text_features(**tokens)
        if normalize:
            feats = feats / feats.norm(dim=-1, keepdim=True)

    n_labels = len(prompts_dict)
    n_prompts = len(next(iter(prompts_dict.values())))
    label_feats = torch.stack([
        feats[i * n_prompts:(i + 1) * n_prompts].mean(dim=0)
        for i in range(n_labels)
    ])
    if normalize:
        label_feats = label_feats / label_feats.norm(dim=-1, keepdim=True)
    return label_feats


def encode_prompt_ensemble_medclip(prompts_dict, processor, model, normalize=True):
    """Encode prompts for MedCLIP model."""
    all_prompts = [p for label in prompts_dict for p in prompts_dict[label]]
    tokens = processor(text=all_prompts, padding=True, return_tensors="pt", return_token_type_ids=False).to("cuda")
    with torch.no_grad():
        feats = model.encode_text(**tokens)
        if normalize:
            feats = feats / feats.norm(dim=-1, keepdim=True)
    n_labels = len(prompts_dict)
    n_prompts = len(next(iter(prompts_dict.values())))
    label_feats = torch.stack([
        feats[i * n_prompts:(i + 1) * n_prompts].mean(dim=0)
        for i in range(n_labels)
    ])
    if normalize:
        label_feats = label_feats / label_feats.norm(dim=-1, keepdim=True)
    return label_feats

def encode_prompt_ensemble_openclip(prompts_dict, tokenizer, model, context_length, normalize=True, device="cpu"):
    """
    Encode prompts using OpenCLIP model.
    Returns: (n_labels, dim) tensor on `device`.
    """
    all_prompts = [p for label in prompts_dict for p in prompts_dict[label]]
    tok = tokenizer(all_prompts, context_length=context_length).to(device)

    with torch.no_grad():
        text_feats = model.encode_text(tok)
        if normalize:
            text_feats = text_feats / text_feats.norm(dim=-1, keepdim=True)

    n_labels = len(prompts_dict)
    n_prompts = len(next(iter(prompts_dict.values())))
    label_feats = torch.stack([
        text_feats[i * n_prompts:(i + 1) * n_prompts].mean(dim=0)
        for i in range(n_labels)
    ])
    if normalize:
        label_feats = label_feats / label_feats.norm(dim=-1, keepdim=True)
    return label_feats


def infer_openclip(model, data_loader, text_features, device):
    """
    Inference for OpenCLIP models.
    Returns:
      - y_pred_logits: torch.Tensor (N, n_labels) - raw logits
      - y_true: numpy.ndarray (N, n_labels)
    """
    from tqdm import tqdm
    import numpy as np
    
    all_preds = []
    all_trues = []
    model.eval()

    with torch.no_grad():
        for batch in tqdm(data_loader, desc="OpenCLIP Inference"):
            imgs = batch["image"].to(device)
            trues = batch["labels"].cpu().numpy()

            # Get image features and normalize
            img_feats = model.encode_image(imgs)
            img_feats = img_feats / img_feats.norm(dim=-1, keepdim=True)
            
            # Compute logits
            logits = img_feats @ text_features.T * model.logit_scale.exp()
            
            all_preds.append(logits.cpu())
            all_trues.append(trues)

    y_pred = torch.vstack(all_preds)
    y_true = np.vstack(all_trues)
    return y_pred, y_true

def encode_text_features(cfg, labels, model, processor_tokenizer, is_medclip, is_openclip, is_medsiglip=False):
    """Encode text features based on model type."""
    print("Computing text features...")
    label_prompts = load_prompt_json(cfg["PADCHEST_GR_PROMPT_DICT_PATH"])
    n_prompts = cfg.get("n_prompt_samples", 5)
    prompts = sample_prompts(labels, label_prompts, seed=42, n=n_prompts)

    if is_openclip:
        context_length = cfg.get("context_length", 256)
        device = next(model.parameters()).device
        text_features = encode_prompt_ensemble_openclip(
            prompts, processor_tokenizer, model, context_length, 
            normalize=True, device=device
        )
    elif is_medclip:
        text_features = encode_prompt_ensemble_medclip(prompts, processor_tokenizer, model)
    elif is_medsiglip:
        text_features = encode_prompt_ensemble(
            prompts, processor_tokenizer, model, cfg["checkpoint_path"], is_medsiglip=True
        )
    else:
        text_features = encode_prompt_ensemble(prompts, processor_tokenizer, model, cfg["checkpoint_path"])
    
    return text_features, prompts
