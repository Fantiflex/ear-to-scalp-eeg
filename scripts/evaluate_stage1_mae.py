"""Evaluate Stage 1 scalp EEG MAE on held-out test subjects."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from eeg_reconstruction.data.mae_data_processing import EarSAADNumpyDataset
from eeg_reconstruction.data.normalization import normalize_batch
from eeg_reconstruction.models.mae import ScalpMAE


# ============================================================
# CONFIG
# ============================================================

DATA_DIR = Path("data/processed/numpy")
OUTPUT_DIR = Path("outputs/stage1_mae")

PATCH_SIZE = 10
MASK_RATIO = 0.75

D_MODEL = 128
NHEAD = 4
NUM_LAYERS = 4
DIM_FEEDFORWARD = 256
DROPOUT = 0.1

BATCH_SIZE = 32
NUM_WORKERS = 0

SEED = 42


# ============================================================
# REPRODUCIBILITY
# ============================================================

def set_seed(seed=42):
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ============================================================
# METRICS
# ============================================================

def compute_metrics(prediction, target, mask):
    """
    Compute metrics over selected valid samples.

    prediction, target, mask: (B, C, T)
    """

    prediction = prediction[mask]
    target = target[mask]

    if prediction.numel() == 0:
        return {
            "mse": float("nan"),
            "mae": float("nan"),
            "pearson": float("nan"),
            "n_samples": 0,
        }

    mse = torch.mean((prediction - target) ** 2).item()
    mae = torch.mean(torch.abs(prediction - target)).item()

    # Pearson correlation over all selected samples.
    pred_centered = prediction - prediction.mean()
    target_centered = target - target.mean()

    denom = (
        torch.sqrt(torch.sum(pred_centered ** 2))
        * torch.sqrt(torch.sum(target_centered ** 2))
    )

    if denom.item() > 1e-12:
        pearson = (
            torch.sum(pred_centered * target_centered) / denom
        ).item()
    else:
        pearson = float("nan")

    return {
        "mse": mse,
        "mae": mae,
        "pearson": pearson,
        "n_samples": int(prediction.numel()),
    }


def compute_channel_metrics(prediction, target, mask):
    """
    Compute metrics separately for each scalp channel.

    Returns one dictionary per channel.
    """

    results = []

    n_channels = prediction.shape[1]

    for channel_idx in range(n_channels):

        pred = prediction[:, channel_idx, :]
        true = target[:, channel_idx, :]
        valid = mask[:, channel_idx, :]

        metrics = compute_metrics(pred, true, valid)

        metrics["channel"] = channel_idx

        results.append(metrics)

    return results


# ============================================================
# TEST DATA
# ============================================================

def make_test_loader(test_subject_id):

    dataset = EarSAADNumpyDataset(
        data_dir=DATA_DIR,
        subject_ids=[test_subject_id],
        window_seconds=4.0,
        stride_seconds=4.0,
    )

    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=torch.cuda.is_available(),
        drop_last=False,
    )

    return loader


# ============================================================
# CHECKPOINT
# ============================================================

def load_checkpoint(checkpoint_path, device):

    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=False,
    )

    model = ScalpMAE(
        n_channels=29,
        patch_size=PATCH_SIZE,
        d_model=D_MODEL,
        nhead=NHEAD,
        num_layers=NUM_LAYERS,
        dim_feedforward=DIM_FEEDFORWARD,
        dropout=DROPOUT,
        mask_ratio=MASK_RATIO,
    )

    model.load_state_dict(checkpoint["model_state_dict"])

    model.to(device)
    model.eval()

    return model, checkpoint


# ============================================================
# EVALUATION
# ============================================================

@torch.no_grad()
def evaluate_fold(fold_idx, device):

    fold_dir = OUTPUT_DIR / f"fold_{fold_idx:02d}"
    checkpoint_path = fold_dir / "best_model.pt"

    if not checkpoint_path.exists():
        raise FileNotFoundError(
            f"Checkpoint not found: {checkpoint_path}"
        )

    model, checkpoint = load_checkpoint(
        checkpoint_path,
        device,
    )

    stats = checkpoint["stats"]
    split = checkpoint["split"]

    test_subject_id = split["test"]

    # Accommodate split values stored as lists.
    if isinstance(test_subject_id, (list, tuple)):
        if len(test_subject_id) != 1:
            raise ValueError(
                f"Expected one test subject, got {test_subject_id}"
            )
        test_subject_id = test_subject_id[0]

    test_subject_id = int(test_subject_id)

    loader = make_test_loader(test_subject_id)

    print(
        f"\nEvaluating Fold {fold_idx:02d} "
        f"| Test Subject {test_subject_id}"
    )

    all_predictions = []
    all_targets = []
    all_masks = []

    for batch in loader:

        batch = normalize_batch(
            batch,
            stats,
            device,
        )

        target = batch["scalp"]
        observed_mask = batch["scalp_observed_mask"].bool()

        # MAE evaluation: random masking is generated by the model.
        prediction, patch_mask = model(
            target,
            observed_mask,
        )

        # Expand patch-level masking to sample-level.
        sample_mask = patch_mask.repeat_interleave(
            PATCH_SIZE,
            dim=-1,
        )

        # Intersect with originally observed target samples.
        eval_mask = (
            sample_mask
            & observed_mask
            & torch.isfinite(target)
        )

        all_predictions.append(prediction.cpu())
        all_targets.append(target.cpu())
        all_masks.append(eval_mask.cpu())

    prediction = torch.cat(all_predictions, dim=0)
    target = torch.cat(all_targets, dim=0)
    mask = torch.cat(all_masks, dim=0)

    metrics = compute_metrics(
        prediction,
        target,
        mask,
    )

    channel_metrics = compute_channel_metrics(
        prediction,
        target,
        mask,
    )

    metrics["fold"] = fold_idx
    metrics["test_subject_id"] = test_subject_id
    metrics["best_epoch"] = checkpoint["epoch"]

    print(
        f"Fold {fold_idx:02d} | "
        f"MSE: {metrics['mse']:.6f} | "
        f"MAE: {metrics['mae']:.6f} | "
        f"Pearson: {metrics['pearson']:.6f}"
    )

    return metrics, channel_metrics


# ============================================================
# MAIN
# ============================================================

def main():

    set_seed(SEED)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print(f"Device: {device}")

    fold_dirs = sorted(
        OUTPUT_DIR.glob("fold_*")
    )

    fold_indices = [
        int(path.name.split("_")[-1])
        for path in fold_dirs
        if (path / "best_model.pt").exists()
    ]

    if not fold_indices:
        raise RuntimeError(
            f"No trained checkpoints found in {OUTPUT_DIR}"
        )

    fold_results = []
    channel_results = []

    for fold_idx in fold_indices:

        metrics, per_channel = evaluate_fold(
            fold_idx,
            device,
        )

        fold_results.append(metrics)

        for row in per_channel:
            row["fold"] = fold_idx
            row["test_subject_id"] = metrics["test_subject_id"]
            channel_results.append(row)

    # --------------------------------------------------------
    # Fold-level results
    # --------------------------------------------------------

    results_df = pd.DataFrame(fold_results)

    results_path = OUTPUT_DIR / "test_results.csv"

    results_df.to_csv(
        results_path,
        index=False,
    )

    # --------------------------------------------------------
    # Channel-level results
    # --------------------------------------------------------

    channel_df = pd.DataFrame(channel_results)

    channel_path = OUTPUT_DIR / "test_channel_results.csv"

    channel_df.to_csv(
        channel_path,
        index=False,
    )

    # --------------------------------------------------------
    # Summary
    # --------------------------------------------------------

    summary = {}

    for metric in ["mse", "mae", "pearson"]:

        values = results_df[metric].dropna()

        summary[metric] = {
            "mean": float(values.mean()),
            "std": float(values.std(ddof=1))
            if len(values) > 1
            else 0.0,
        }

    summary["n_folds"] = len(results_df)

    summary_path = OUTPUT_DIR / "test_summary.json"

    with open(summary_path, "w") as f:
        json.dump(
            summary,
            f,
            indent=4,
        )

    # --------------------------------------------------------
    # Print final summary
    # --------------------------------------------------------

    print("\n" + "=" * 60)
    print("STAGE 1 MAE TEST SUMMARY")
    print("=" * 60)

    for metric in ["mse", "mae", "pearson"]:

        print(
            f"{metric.upper():10s}: "
            f"{summary[metric]['mean']:.6f} "
            f"+/- {summary[metric]['std']:.6f}"
        )

    print(f"\nFold results: {results_path}")
    print(f"Channel results: {channel_path}")
    print(f"Summary: {summary_path}")


if __name__ == "__main__":
    main()