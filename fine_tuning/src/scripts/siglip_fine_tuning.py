# Adapted from the SigLIP paper and official code from https://github.com/google-research/big_vision/blob/46b2456f54b9d4f829d1925b78943372b376153d/big_vision/trainers/proj/image_text/siglip.py#L287-L308

import os, sys, random, json
from pathlib import Path
from typing import List, Tuple

# Add project root to path
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from transformers import CLIPModel, AutoProcessor

from utils.config import load_config, parse_args
from utils.data import PadChestMultiLabelDataset
from utils.poset import Poset
from eval.validate_cae import validate

os.environ["TOKENIZERS_PARALLELISM"] = "false"

# ----------------------------------------------------------------------
#  Helpers & datasets (unchanged)
# ----------------------------------------------------------------------
def seed_everything(seed: int):
    random.seed(seed); np.random.seed(seed)
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)

def get_image_embedding(img_ids, model, cache_dir, device):
    imgs = torch.stack([torch.load(cache_dir / f"{i}.pt") for i in img_ids]).to(device)
    feat = model.visual_projection(model.vision_model(pixel_values=imgs).pooler_output)
    return F.normalize(feat, dim=-1)

def get_text_embedding(texts, model, processor, device):
    toks  = processor(text=texts, padding=True, truncation=True,
                      return_tensors="pt").to(device)
    feat  = model.text_projection(model.text_model(**toks).pooler_output)
    return F.normalize(feat, dim=-1)

class MultiCaptionDataset(Dataset):
    def __init__(self, df: pd.DataFrame, caption_col="captions"):
        self.img_ids = df["image_id"].tolist()
        self.captions = df[caption_col].apply(
            lambda x: json.loads(x) if isinstance(x, str) else x).tolist()
    def __len__(self): return len(self.img_ids)
    def __getitem__(self, idx): return self.img_ids[idx], self.captions[idx]

def collate_siglip(batch: List[Tuple[str, List[str]]]):
    img_ids, caps = zip(*batch)
    flat_txt, row, col = [], [], []
    for i, cap_list in enumerate(caps):
        for cap in cap_list:
            j = len(flat_txt); flat_txt.append(cap); row.append(i); col.append(j)
    pos_mask = torch.zeros(len(img_ids), len(flat_txt), dtype=torch.bool)
    pos_mask[row, col] = True
    return list(img_ids), flat_txt, pos_mask

class SigLIPLoss(torch.nn.Module):
    def __init__(self, init_temp=10., init_bias=-10.):
        super().__init__()
        self.t_prime = torch.nn.Parameter(torch.tensor(np.log(init_temp)))
        self.bias    = torch.nn.Parameter(torch.tensor(init_bias))
    def forward(self, img_emb, txt_emb, pos_mask):
        t = self.t_prime.exp()
        logits = img_emb @ txt_emb.T * t + self.bias
        labels = torch.where(pos_mask, torch.ones_like(logits), -torch.ones_like(logits))
        return 0.5 * (
            -torch.nn.functional.logsigmoid(labels * logits).mean() +
            -torch.nn.functional.logsigmoid(labels.T * logits.T).mean()
        )

# ----------------------------------------------------------------------
#  Main
# ----------------------------------------------------------------------
def main():
    args = parse_args()
    cfg  = load_config(args.config, args.override)
    seed_everything(cfg.training.seed)

    wandb_enabled = getattr(cfg.logging.wandb, "enabled", False)
    if wandb_enabled:
        import wandb
        wandb.init(project=cfg.logging.wandb.project,
                   name=cfg.logging.wandb.name, config=cfg)
        
    out_dir = Path(cfg.output.dir) / "checkpoints"
    out_dir.mkdir(parents=True, exist_ok=True)

    # ---------- data ---------------------------------------------------
    df_train = pd.read_csv(cfg.dataset.csv)
    caption_col = getattr(cfg.dataset, "caption_col", "captions")
    val_csv = getattr(cfg.dataset, "val_csv", None)
    if val_csv:
        df_val = pd.read_csv(val_csv)
    else:
        idx = np.arange(len(df_train)); np.random.shuffle(idx)
        split = int(len(df_train)*(1-getattr(cfg.dataset, "val_ratio", .1)))
        df_train, df_val = df_train.iloc[idx[:split]], df_train.iloc[idx[split:]]

    train_loader = DataLoader(
        MultiCaptionDataset(df_train, caption_col),
        batch_size=cfg.training.batch_size,
        shuffle=True, collate_fn=collate_siglip,
        num_workers=getattr(cfg.dataset, "num_workers", 4))

    val_caption_loader = DataLoader(
        MultiCaptionDataset(df_val, caption_col),
        batch_size=cfg.training.batch_size,
        shuffle=False, collate_fn=collate_siglip,
        num_workers=getattr(cfg.dataset, "num_workers", 4))

    # Create processor once and reuse
    processor = AutoProcessor.from_pretrained(cfg.model.base_checkpoint)

    # ---- classification split
    val_cls_df  = pd.read_csv(
        Path(cfg.PADCHEST_GR_ONE_HOT_LABEL_GROUP_PATH) / "validation_split.csv",
        index_col=0)
    val_cls_df.index = val_cls_df.index.str.replace('.png', '.jpg')
    labels = [c for c in val_cls_df.columns if c not in ("Other Entities", "Normal")]
    val_cls_loader = DataLoader(
        PadChestMultiLabelDataset(val_cls_df[labels],
            cfg.PADCHEST_GR_8BIT_PNG_PATH, labels, processor),
        batch_size=getattr(getattr(cfg, "validation", None), "batch_size",
                           cfg.training.batch_size),
        shuffle=False, num_workers=4, pin_memory=True)

    # ---------- model & optimiser -------------------------------------
    device = torch.device(cfg.training.device)
    model  = CLIPModel.from_pretrained(cfg.model.base_checkpoint).to(device)
    loss_fn = SigLIPLoss(init_temp=8.0, init_bias=-10.)

    # 1) make all weights non-trainable
    for p in model.parameters():
        p.requires_grad = False        

    # 2) turn the two projection MLPs back on
    for p in model.visual_projection.parameters():
        p.requires_grad = True
    for p in model.text_projection.parameters():
        p.requires_grad = True

    # (optional) also keep CLIP’s logit_scale trained:
    model.logit_scale.requires_grad_(True)

    # 3) if you want the SigLIP loss learnable params too
    for p in loss_fn.parameters():
        p.requires_grad = True

    proj_params = (
        list(model.visual_projection.parameters()) +
        list(model.text_projection.parameters()) +
        [model.logit_scale] +                  # if you kept it trainable
        list(loss_fn.parameters())             # temperature / bias
    )

    opt = torch.optim.AdamW(
        proj_params,
        lr=cfg.training.learning_rate,
        weight_decay=cfg.training.weight_decay
    )

    cache_dir  = Path(cfg.dataset.pt_cache_dir)
    label_prompts = [f"a chest x-ray showing {lab.replace('_', ' ')}" for lab in labels]

    # ---------- hierarchy ---------------------------------------------
    poset = Poset.from_csv(cfg.PADCHEST_GR_POSET_EDGES_PATH,
                           cfg.PADCHEST_GR_POSET_LABELS_PATH)
    poset = poset.induced_subposet([e for e in poset.elements() if not e.startswith("L0")])
    lbl2node = {lab: nid for nid, lab in poset.label_map.items() if lab in labels}
    def idx2node(i): return lbl2node[labels[i]]

    # ==================================================================
    best_dm, patience, waited = -1.0, 10, 0
    for epoch in range(cfg.training.epochs):
        print(f"epoch {epoch}, lr {opt.param_groups[0]['lr']}")

        model.train(); epoch_loss = 0.0
        opt.zero_grad(set_to_none=True)
        
        for img_ids, texts, pos_mask in train_loader:
            img_emb = get_image_embedding(img_ids, model, cache_dir, device)
            txt_emb = get_text_embedding(texts, model, processor, device)
            loss = loss_fn(img_emb, txt_emb, pos_mask.to(device))

            loss.backward()
            opt.step()                # step after each batch
            opt.zero_grad()
            epoch_loss += loss.item()

            if wandb_enabled:
                import wandb
                wandb.log({"train/loss": loss.item()})

        print(f"[Epoch {epoch+1}] train loss = {epoch_loss/len(train_loader):.4f}")

        # --------------- VALIDATION (single call) ----------------------
        if (epoch + 1) % 5 == 0 or (epoch + 1) == cfg.training.epochs:
            with torch.no_grad():
                label_features = get_text_embedding(
                    label_prompts, model, processor, device)
            
            stats = validate(
                model, loss_fn,
                caption_loader=val_caption_loader,
                cls_loader=val_cls_loader,
                processor=processor,
                label_features=label_features,
                poset=poset, idx2node=idx2node,
                cache_dir=cache_dir,
                beta_report=1,
                cer_max=0.01,          # or whatever threshold you want
                root_ids=None          # or poset.minimal_elements() if you want root logic
            )

            dm = stats["dist_adj_macro_cer"] if stats.get("dist_adj_macro_cer") is not None else stats["dist_adj_macro"]
            if dm > best_dm + 1e-4:
                best_dm, waited = dm, 0
                model.save_pretrained(out_dir / "best")
            else:
                waited += 1
                if waited >= patience:
                    print("Early-stop triggered on dist_adj_macro* metric"); break

            print(f"[Epoch {epoch+1}] val (F1-max threshold):")
            print(f"  flat_macro_f1 = {stats['flat_macro_f1']:.4f}, cae_rate_f1 = {stats['cae_rate_f1']:.4f}, thr_f1 = {stats['thr_f1']:.4f}")
            print(f"[Epoch {epoch+1}] val (CAE-constrained):")
            if stats["thr_cer"] is not None:
                print(f"  flat_macro_cer = {stats['flat_macro_cer']:.4f}, cae_rate_cer = {stats['cae_rate_cer']:.4f}, thr_cer = {stats['thr_cer']:.4f}")
            else:
                print("  No CER-constrained threshold found.")

            if wandb_enabled:
                wandb.log({f"val/{k}": v for k, v in stats.items()})
                wandb.log({"epoch": epoch+1})

    # -------- save -----------------------------------------------------
    model.save_pretrained(out_dir / "baseline")
    processor.save_pretrained(out_dir / "baseline")
    torch.save(loss_fn.state_dict(), out_dir / "baseline_siglip_loss.pt")
    print("Baseline model saved ->", out_dir / "baseline")

if __name__ == "__main__":
    main()
