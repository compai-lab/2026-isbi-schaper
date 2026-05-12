import torch
import numpy as np
import scipy.stats
from tqdm.auto import tqdm
import os
import sys
import matplotlib.pyplot as plt

# Ensure the project root is in the path
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

# Import the existing Poset class
from utils.poset import Poset


def compute_hierarchy_metrics(model, processor, poset, device="cuda", verbose=False):
    """
    Compute metrics that measure how well the embedding space respects the poset hierarchy.

    Args:
        model: The CLIP model being trained
        processor: The CLIP processor
        poset: A Poset object representing the hierarchy
        device: Device to run computations on
        verbose: Whether to print detailed output (set to False during training)

    Returns:
        dict: Dictionary of metrics including Kendall's τ for hierarchical alignment
    """
    if verbose:
        print("Computing hierarchy metrics...")

    # Get the root embedding (empty string - should be closest to a general CXR concept)
    with torch.no_grad():
        inp = processor(
            text=[""], padding=True, truncation=True, return_tensors="pt"
        ).to(device)
        root = model.get_text_features(**inp)[0]
        root = root / root.norm()

        # Use a cache for chains to avoid recalculating them every time
        # This is useful if this function is called repeatedly during training
        if (
            not hasattr(compute_hierarchy_metrics, "chains_cache")
            or compute_hierarchy_metrics.chains_cache is None
        ):
            chains = []
            minimal_elements = poset.minimal_elements()
            maximal_elements = poset.maximal_elements()

            if verbose:
                print(f"Minimal elements: {[poset.label(e) for e in minimal_elements]}")
                print(f"Maximal elements: {[poset.label(e) for e in maximal_elements]}")

            # Find all chains from minimal to maximal elements
            for minimal in minimal_elements:
                for maximal in maximal_elements:
                    try:
                        # Using NetworkX simple paths through the poset graph
                        import networkx as nx

                        for path in nx.all_simple_paths(
                            poset.graph, source=minimal, target=maximal
                        ):
                            if (
                                len(path) >= 3
                            ):  # Only consider chains of length at least 3
                                chains.append(path)
                    except nx.NetworkXNoPath:
                        # Skip if there's no path between these nodes
                        continue

            # Store chains for future use
            compute_hierarchy_metrics.chains_cache = chains

            if verbose:
                print(f"Found {len(chains)} chains of length >= 3")
                # Print a few example chains for debugging
                for i, chain in enumerate(chains[:3]):
                    chain_labels = [poset.label(elem) for elem in chain]
                    print(f"Example chain {i+1}: {' -> '.join(chain_labels)}")
        else:
            chains = compute_hierarchy_metrics.chains_cache

        # Using all available chains for most accurate metrics
        evaluation_chains = chains
        if not evaluation_chains:
            if verbose:
                print(
                    "Warning: No valid chains found in the poset. Cannot compute tau metrics."
                )
            return {
                "avg_tau": 0.0,
                "min_tau": 0.0,
                "max_tau": 0.0,
                "median_tau": 0.0,
                "num_chains": 0,
            }

        # Compute tau for each chain
        tau_scores = []

        # Show progress only in verbose mode
        chain_iter = (
            tqdm(evaluation_chains, desc="Processing chains")
            if verbose
            else evaluation_chains
        )

        for chain in chain_iter:
            # Get labels for the chain elements
            labels = [poset.label(elem) for elem in chain]

            # Embed the labels
            inp = processor(
                text=labels, padding=True, truncation=True, return_tensors="pt"
            ).to(device)
            embeddings = model.get_text_features(**inp)
            embeddings = embeddings / embeddings.norm(dim=-1)[:, None]

            # Compute distances to root
            distances = torch.norm(embeddings - root, dim=1).cpu().numpy()

            # Use reversed order - minimal elements should have larger distances,
            # maximal elements should have smaller distances
            expected_order = np.arange(len(chain))[::-1]  # Reversed order

            # Compute Kendall's tau with the reversed expected order
            tau, _ = scipy.stats.kendalltau(distances, expected_order)
            tau_scores.append(tau)

            # Print sample chains for inspection (only in verbose mode)
            if verbose and len(tau_scores) <= 3:
                print(f"Chain: {labels}")
                print(f"Distances: {distances}")
                print(f"Tau (with reversed order): {tau}")
                print("---")

        # Compute average tau across all chains
        avg_tau = np.mean(tau_scores) if tau_scores else 0.0

        # Detailed metrics
        result = {
            "avg_tau": avg_tau,
            "min_tau": min(tau_scores) if tau_scores else 0.0,
            "max_tau": max(tau_scores) if tau_scores else 0.0,
            "median_tau": np.median(tau_scores) if tau_scores else 0.0,
            "num_chains": len(evaluation_chains),
        }

        # Compute tau distribution (only when verbose)
        if verbose:
            bins = [-1.0, -0.5, 0, 0.5, 0.75, 0.9, 1.0]
            hist, _ = np.histogram(tau_scores, bins=bins)
            for i, (start, end) in enumerate(zip(bins[:-1], bins[1:])):
                result[f"tau_{start:.1f}_{end:.1f}"] = (
                    hist[i] / len(tau_scores) if tau_scores else 0
                )

    return result


def evaluate_poset(
    model,
    processor,
    config,
    current_epoch=0,
    iteration=0,
    log_to_wandb=False,
    verbose=True,
):
    """
    Evaluate model on poset hierarchy.

    Args:
        model: The CLIP model to evaluate
        processor: Text/image processor for the model
        config: Configuration object with evaluation settings
        current_epoch: Current training epoch (for logging)
        iteration: Current training iteration (for logging)
        log_to_wandb: Whether to log results to wandb
        verbose: Whether to print results

    Returns:
        dict: Dictionary of evaluation metrics
    """
    poset_config = config.evaluation.hierarchies
    device = config.training.device

    # Skip if evaluation is disabled
    if not poset_config.enabled:
        return None

    if verbose:
        print("Evaluating hierarchical alignment...")

    # Validate paths
    required_paths = [poset_config.edges_path, poset_config.labels_path]
    if any(path is None for path in required_paths):
        if verbose:
            print("Error: Missing required paths for poset evaluation")
            print(f"  edges_path: {poset_config.edges_path}")
            print(f"  labels_path: {poset_config.labels_path}")
        return None

    try:
        # Load poset
        poset = Poset.from_csv(poset_config.edges_path, poset_config.labels_path)
        if verbose:
            print(f"Loaded poset with {len(poset)} elements")
            print(f"Minimal elements: {len(poset.minimal_elements())}")
            print(f"Maximal elements: {len(poset.maximal_elements())}")

            # Create visualizations for debugging if desired
            if getattr(poset_config, "create_visualization", False):
                viz_path = os.path.join(config.output.dir, "poset_visualization.png")
                poset.visualize(title="Chest X-ray Hierarchy", save_path=viz_path)
                print(f"Saved poset visualization to {viz_path}")

                # Also create a radial tree visualization which can be better for larger hierarchies
                radial_path = os.path.join(
                    config.output.dir, "poset_radial_visualization.png"
                )
                poset.visualize_radial_tree(
                    title="Chest X-ray Hierarchy (Radial)", save_path=radial_path
                )
                print(f"Saved radial poset visualization to {radial_path}")

        # Remember model's training state
        model_was_training = model.training
        model.eval()

        # Compute metrics
        metrics = compute_hierarchy_metrics(
            model=model,
            processor=processor,
            poset=poset,
            device=device,
            verbose=verbose,
        )

        # Add epoch and iteration info
        metrics["epoch"] = current_epoch
        metrics["iteration"] = iteration

        # Restore model's training state
        if model_was_training:
            model.train()

        # Log to wandb
        if log_to_wandb and config.logging.wandb.enabled:
            import wandb

            # Format metrics for wandb
            wandb_metrics = {
                "poset/avg_tau": metrics["avg_tau"],
                "poset/median_tau": metrics["median_tau"],
                "poset/min_tau": metrics["min_tau"],
                "poset/max_tau": metrics["max_tau"],
                "epoch": current_epoch,
                "iteration": iteration,
            }
            wandb.log(wandb_metrics)

        # Print results
        if verbose:
            print(f"Hierarchy Alignment Metrics:")
            print(f"  Average τ: {metrics['avg_tau']:.4f}")
            print(f"  Median τ: {metrics['median_tau']:.4f}")
            print(f"  Min/Max τ: {metrics['min_tau']:.4f}/{metrics['max_tau']:.4f}")
            print(f"  Chains evaluated: {metrics['num_chains']}")

        return metrics

    except Exception as e:
        if verbose:
            print(f"Error during poset evaluation: {e}")
            import traceback

            traceback.print_exc()
        return None


def plot_hierarchy_metrics(metrics_list, save_path=None):
    """
    Plot the hierarchy metrics tracked during training.
    Uses iteration as x-axis if available, otherwise falls back to epoch.

    Args:
        metrics_list: List of metric dictionaries from evaluate_poset
        save_path: Optional path to save the figure

    Returns:
        None
    """
    try:
        if not metrics_list:
            print("No metrics found to plot")
            return

        use_iter = any("iteration" in m for m in metrics_list)
        x_vals = [m.get("iteration", m["epoch"]) for m in metrics_list]
        x_label = "Iteration" if use_iter else "Epoch"

        avg_taus = [m["avg_tau"] for m in metrics_list]
        median_taus = [m.get("median_tau", m["avg_tau"]) for m in metrics_list]
        min_taus = [m["min_tau"] for m in metrics_list]
        max_taus = [m["max_tau"] for m in metrics_list]

        fig, ax = plt.subplots(figsize=(10, 6))

        ax.plot(x_vals, avg_taus, "b-", marker="o", label="Average τ")
        ax.plot(x_vals, median_taus, "g-", marker="s", label="Median τ")
        ax.fill_between(
            x_vals, min_taus, max_taus, alpha=0.2, color="blue", label="Min-Max Range"
        )

        ax.axhline(y=1.0, color="green", linestyle=":", label="Perfect alignment (τ=1)")
        ax.axhline(y=0.0, color="red", linestyle=":", label="Random alignment (τ=0)")
        ax.axhline(
            y=-1.0, color="orange", linestyle=":", label="Inverse alignment (τ=-1)"
        )

        ax.set_xlabel(x_label)
        ax.set_ylabel("Kendall's τ")
        ax.set_title("Hierarchy Alignment During Training")
        ax.set_ylim(-1.1, 1.1)
        ax.legend(loc="lower right")
        ax.grid(True, alpha=0.3)

        # Add final metrics summary box
        final = metrics_list[-1]
        info_text = (
            f"Final metrics ({x_label.lower()} {x_vals[-1]}):\n"
            f"Avg τ: {final['avg_tau']:.4f}\n"
            f"Median τ: {final.get('median_tau', final['avg_tau']):.4f}\n"
            f"Min/Max: {final['min_tau']:.4f}/{final['max_tau']:.4f}\n"
            f"Chains: {final['num_chains']}"
        )
        plt.figtext(
            0.02, 0.02, info_text, fontsize=9, bbox=dict(facecolor="white", alpha=0.8)
        )

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, bbox_inches="tight", dpi=300)
            print(f"Saved hierarchy metrics plot to {save_path}")

        plt.close()

    except Exception as e:
        print(f"Error plotting hierarchy metrics: {e}")
