# Changes from original:
# - Replaced argparse with YAML config system.
# - Added config-based hierarchy evaluation (evaluate_poset).
# - Integrated Weights & Biases logging.
# - Expanded save_outputs to store config, logs, and hierarchy plots.
# - Refactored to pass config object throughout instead of argparse.Namespace.

import os

os.environ["TOKENIZERS_PARALLELISM"] = "false"

import sys
import json
import torch
import pandas as pd
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm, trange
from transformers import AutoProcessor, CLIPModel, CLIPTextModelWithProjection
from transformers import logging as transformers_logging
from collections import namedtuple

# Add project root to path
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

# Import from our project
from utils.config import parse_args, load_config, save_config
from eval.evaluate_poset import evaluate_poset, plot_hierarchy_metrics


class DS(Dataset):
    def __init__(self, df):
        self.df = df

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        poss = row.positive
        negs = row.negative
        return poss.split(" => "), negs.split(" => ")


def load_model_and_tokenizer(config):
    """Load CLIP model and processor based on config."""
    model = (
        CLIPModel.from_pretrained(config.model.base_checkpoint)
        .to(config.training.device)
        .train()
    )

    # Freeze all parameters by default
    for param in model.parameters():
        param.requires_grad = False

    # Unfreeze text model parameters
    for param in model.text_model.parameters():
        param.requires_grad = True

    # Unfreeze text projection parameters
    for param in model.text_projection.parameters():
        param.requires_grad = True

    proc = AutoProcessor.from_pretrained(config.model.base_checkpoint)

    return model, proc


def load_data(config):
    """Load and prepare datasets based on config."""
    print("Reading data from file:", config.dataset.training.path)
    df = pd.read_csv(config.dataset.training.path)
    print(f"Data read; {len(df)} items")

    if config.dataset.training.debug:
        print("Debug mode: using subset of data")
        df = df.head(10000)
        print(f"Subset used: {len(df)} items")

    do_val = config.validation.enabled and config.validation.split_ratio > 0

    if do_val:
        df["split"] = "train"
        if config.validation.split_ratio > 0:
            n_val = int(len(df) * config.validation.split_ratio)
            df.loc[df.index[-n_val:], "split"] = "val"
        print("Train/val split:")
        print(df.split.value_counts())
    else:
        print("Not using validation split")

    ds = DS(df[df.split == "train"] if do_val else df)
    dl = DataLoader(
        ds, shuffle=True, batch_size=config.training.batch_size, num_workers=0
    )

    if do_val:
        ds_val = DS(df[df.split == "val"])
        dl_val = DataLoader(
            ds_val, shuffle=False, batch_size=config.training.batch_size, num_workers=0
        )
    else:
        dl_val = None

    return dl, dl_val, do_val


def print_config_summary(config):
    """Print a summary of important config values."""
    print("\n=== Configuration Summary ===")
    print(f"Training:")
    print(f"  Epochs: {config.training.epochs}")
    print(f"  Batch Size: {config.training.batch_size}")
    print(f"  Learning Rate: {config.training.learning_rate}")
    print(f"  Device: {config.training.device}")
    print(f"Model:")
    print(f"  Base Checkpoint: {config.model.base_checkpoint}")
    print(f"Loss Weights:")
    print(f"  lambda_p: {config.loss.lambda_p}")
    print(f"  lambda_e: {config.loss.lambda_e}")
    print(f"  lambda_m: {config.loss.lambda_m}")
    print(f"Validation:")
    print(f"  Enabled: {config.validation.enabled}")
    print(f"  Split Ratio: {config.validation.split_ratio}")
    print(f"  Frequency: {config.validation.frequency}")

    # Print hierarchy evaluation settings if enabled
    if (
        hasattr(config.evaluation, "hierarchies")
        and config.evaluation.hierarchies.enabled
    ):
        print(f"Hierarchy Evaluation:")
        print(f"  Enabled: {config.evaluation.hierarchies.enabled}")
        print(f"  Edges Path: {config.evaluation.hierarchies.edges_path}")
        print(f"  Labels Path: {config.evaluation.hierarchies.labels_path}")
        print(f"  Frequency: {config.evaluation.hierarchies.iteration_frequency}")

    if config.logging.wandb.enabled:
        print(f"Wandb Logging:")
        print(f"  Enabled: {config.logging.wandb.enabled}")
        print(
            f"  Project: {config.logging.wandb.project}"
        )
        print(
            f"  Run Name: {config.logging.wandb.name or config.output.weights_filename}"
        )
    print("==============================\n")


class PullbackLossScorer:
    """Calculate pullback loss between fine-tuned and original CLIP embeddings."""

    def __init__(self, base_checkpoint, device):
        self.model = CLIPTextModelWithProjection.from_pretrained(base_checkpoint)
        self.model.eval()
        self.model.to(device)

    def calculate_loss(self, inp, E):
        with torch.no_grad():
            orig = self.model(**inp).text_embeds
            orig = orig / orig.norm(dim=-1)[:, None]

        sim = torch.einsum("bi,bi->b", E, orig).mean()
        return (1 - sim) / 2.0


BatchLosses = namedtuple("BatchLosses", "ploss eloss total_loss")


def batch2losses(config, model, proc, pullback, B):
    """Compute all losses for a batch."""
    device = config.training.device
    max_length = config.training.max_length
    lambda_p = config.loss.lambda_p
    lambda_e = config.loss.lambda_e
    lambda_m = config.loss.lambda_m

    inp = proc(
        text="",
        padding=True,
        truncation=True,
        return_tensors="pt",
        max_length=max_length,
    ).to(device)

    root = model.get_text_features(**inp)[0]
    root = root / root.norm()

    # B: [poss, negs]
    poss = B[0]
    negs = B[1]
    assert len(poss) == len(negs) == 4
    bsz = len(poss[0])
    all_texts = [y for x in poss + negs for y in x]

    inp = proc(
        text=all_texts,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=max_length,
    ).to(device)

    E = model.get_text_features(**inp)
    E = E / E.norm(dim=-1)[:, None]

    ploss = pullback.calculate_loss(inp, E)

    Ev = E.view(2, 4, bsz, -1)
    Evv = Ev.view(8, bsz, -1)

    def ij2ext(i, j):
        a = Evv[i] - root
        b = Evv[j] - root
        b_ = b - a

        an = a.norm(dim=-1)
        bn = b_.norm(dim=-1)
        ext_c = (a * b_).sum(dim=-1) / (an * bn)
        ext_a = ext_c.clip(min=-1.0, max=1.0).acos()
        return ext_a

    pos_indices = [(i, i + 1) for i in range(3)]
    neg_indices = [(i, i + 4) for i in range(3)]

    P = torch.stack([ij2ext(*indices) for indices in pos_indices])
    N = torch.stack([-ij2ext(*indices) for indices in neg_indices])

    eloss = P.mean() + N.mean()
    Pr = P.ravel()
    Nr = N.ravel()
    PNr = Pr + Nr
    i, j = Pr.argmax(), Nr.argmax()
    mloss = PNr[i] + PNr[j]

    total_loss = lambda_p * ploss + lambda_e * eloss + lambda_m * mloss
    return BatchLosses(ploss, eloss, total_loss)


def train(config, model, proc, dl, dl_val, do_val):
    """Train the model based on config."""

    optimizer = torch.optim.AdamW(model.parameters(), lr=config.training.learning_rate)
    pullback = PullbackLossScorer(
        base_checkpoint=config.model.base_checkpoint, device=config.training.device
    )

    print_config_summary(config)
    print("Training...")

    loss_logs = {"train": []}
    if do_val:
        loss_logs["val"] = []

    hierarchy_metrics_enabled = (
        hasattr(config.evaluation, "hierarchies")
        and config.evaluation.hierarchies.enabled
    )
    if hierarchy_metrics_enabled:
        loss_logs["hierarchy_metrics"] = []

    if config.logging.wandb.enabled:
        import wandb

        if not wandb.run:
            wandb_config = {
                "epochs": config.training.epochs,
                "batch_size": config.training.batch_size,
                "learning_rate": config.training.learning_rate,
                "lambda_p": config.loss.lambda_p,
                "lambda_e": config.loss.lambda_e,
                "lambda_m": config.loss.lambda_m,
                "base_checkpoint": config.model.base_checkpoint,
                "max_length": config.training.max_length,
            }

            wandb.init(
                project=config.logging.wandb.project,
                entity=config.logging.wandb.entity,
                name=config.logging.wandb.name or config.output.weights_filename,
                config=wandb_config,
                tags=config.logging.wandb.tags,
                notes=config.logging.wandb.notes,
            )

    total_iter_counter = 0
    for epoch in trange(config.training.epochs, desc="Epoch"):
        pbar = tqdm(dl, desc="Train iteration")
        for batch_idx, batch in enumerate(pbar):
            # Validation loop (if enabled)
            if (
                do_val
                and config.validation.frequency > 0
                and total_iter_counter % config.validation.frequency == 0
            ):
                model.eval()
                val_losses = {"ploss": 0.0, "eloss": 0.0, "total_loss": 0.0}
                val_count = 0

                with torch.no_grad():
                    for val_idx, val_batch in enumerate(
                        tqdm(dl_val, desc="Validating", leave=False)
                    ):
                        val_losses_obj = batch2losses(
                            config, model, proc, pullback, val_batch
                        )

                        val_losses["ploss"] += val_losses_obj.ploss.item()
                        val_losses["eloss"] += val_losses_obj.eloss.item()
                        val_losses["total_loss"] += val_losses_obj.total_loss.item()
                        val_count += 1

                        val_losses_dict = {
                            k: v.item() for k, v in val_losses_obj._asdict().items()
                        }
                        val_losses_dict["epoch"] = epoch
                        val_losses_dict["iter"] = val_idx
                        val_losses_dict["total_iter"] = total_iter_counter
                        loss_logs["val"].append(val_losses_dict)

                if val_count > 0:
                    for k in val_losses:
                        val_losses[k] /= val_count

                    if config.logging.wandb.enabled:
                        wandb.log(
                            {
                                "val/ploss": val_losses["ploss"],
                                "val/eloss": val_losses["eloss"],
                                "val/total_loss": val_losses["total_loss"],
                                "epoch": epoch,
                                "iteration": total_iter_counter,
                            }
                        )

                    if config.logging.console.verbose:
                        print(f"Validation Loss: {val_losses['total_loss']:.4f}")

                # Hierarchy evaluation at the same cadence as validation
                if hierarchy_metrics_enabled and (
                    total_iter_counter % config.evaluation.hierarchies.iteration_frequency
                    == 0
                ):
                    hierarchy_metrics = evaluate_poset(
                        model=model,
                        processor=proc,
                        config=config,
                        current_epoch=epoch,
                        iteration=total_iter_counter,
                        log_to_wandb=config.logging.wandb.enabled,
                        verbose=config.logging.console.verbose,
                    )

                    if hierarchy_metrics:
                        loss_logs["hierarchy_metrics"].append(hierarchy_metrics)
                        print(
                            f"[Epoch {epoch}, Iter {total_iter_counter}] "
                            f"Avg τ: {hierarchy_metrics['avg_tau']:.4f}, "
                            f"Median: {hierarchy_metrics['median_tau']:.4f}, "
                            f"Min/Max: {hierarchy_metrics['min_tau']:.4f}/{hierarchy_metrics['max_tau']:.4f}"
                        )

                model.train()

            # Training step
            optimizer.zero_grad()

            batch_losses = batch2losses(config, model, proc, pullback, batch)
            batch_losses_dict = {k: v.item() for k, v in batch_losses._asdict().items()}
            batch_losses_dict["epoch"] = epoch
            batch_losses_dict["iter"] = batch_idx
            batch_losses_dict["total_iter"] = total_iter_counter
            loss_logs["train"].append(batch_losses_dict)

            if config.logging.wandb.enabled:
                wandb.log(
                    {
                        "train/ploss": batch_losses.ploss.item(),
                        "train/eloss": batch_losses.eloss.item(),
                        "train/total_loss": batch_losses.total_loss.item(),
                        "epoch": epoch,
                        "iteration": total_iter_counter,
                        "lr": config.training.learning_rate,
                    }
                )

            batch_losses.total_loss.backward()
            optimizer.step()

            total_iter_counter += 1

            pbar.set_description(f"Train iter (L={batch_losses.total_loss.item():.4f})")

    if config.logging.wandb.enabled:
        wandb.summary["checkpoint_path"] = os.path.join(
            config.output.dir, "checkpoints", config.output.weights_filename
        )
        wandb.summary["model_type"] = config.model.base_checkpoint
        wandb.summary["epochs_trained"] = config.training.epochs
        wandb.save(os.path.join(config.output.dir, "config.yaml"))

    return loss_logs


def save_outputs(config, model, proc, loss_logs):
    """Save model, tokenizer, and logs."""

    print("Making directory (if missing):", config.output.dir)
    os.makedirs(config.output.dir, exist_ok=True)
    os.makedirs(os.path.join(config.output.dir, "checkpoints"), exist_ok=True)

    # Save config
    config_path = os.path.join(config.output.dir, "config.yaml")
    save_config(config, config_path)

    # Save model and processor
    print("Saving weights (& processor)...")
    out_path = os.path.join(
        config.output.dir, "checkpoints", config.output.weights_filename
    )
    if os.path.exists(out_path):
        print("Warning: weights path exists, overwriting:", out_path)
    model.save_pretrained(out_path)
    proc.save_pretrained(out_path)
    print("Weights (& processor) saved to:", out_path)

    # Save loss logs
    print("Saving loss logs....")
    logs_dir = os.path.join(config.output.dir, "logs", config.output.weights_filename)
    os.makedirs(logs_dir, exist_ok=True)

    log_path = os.path.join(logs_dir, config.output.logs_filename)
    if os.path.exists(log_path):
        print("Warning: log file exists, overwriting:", log_path)
    with open(log_path, "w") as f:
        json.dump(loss_logs, f, indent=4)
    print("Loss logs saved to:", log_path)

    # Generate and save hierarchy metrics plot if available
    if "hierarchy_metrics" in loss_logs and loss_logs["hierarchy_metrics"]:
        plot_path = os.path.join(
            config.output.dir,
            "logs",
            config.output.weights_filename,
            "hierarchy_metrics.png",
        )
        plot_hierarchy_metrics(loss_logs["hierarchy_metrics"], save_path=plot_path)


def main():
    """Main function to run training with config."""
    transformers_logging.set_verbosity_error()

    # Parse command line arguments and load config
    args = parse_args()
    config = load_config(args.config, args.override)

    # Create output directory
    os.makedirs(config.output.dir, exist_ok=True)

    # Validate config values
    assert config.dataset.training.path is not None, "Missing training data path"
    assert (
        0 <= config.validation.split_ratio <= 1
    ), f"Invalid value for validation.split_ratio: {config.validation.split_ratio}"
    if config.validation.enabled and config.validation.split_ratio > 0:
        assert (
            config.validation.frequency > 0
        ), "If validation is used, validation.frequency must be positive"

    print("Loading model and processor...")
    print("Base checkpoint:", config.model.base_checkpoint)
    model, proc = load_model_and_tokenizer(config)
    print("Model and processor loaded")

    print("Loading data...")
    dl, dl_val, do_val = load_data(config)
    print("Data loaded")

    print("Training...")
    loss_logs = train(config, model, proc, dl, dl_val, do_val)
    print("Done training")

    print("Saving outputs")
    save_outputs(config, model, proc, loss_logs)
    print("Outputs saved")


if __name__ == "__main__":
    main()
