"""Evaluate Stage 2 around-ear to scalp reconstruction."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from eeg_reconstruction.data.mae_data_processing import EarSAADNumpyDataset
from eeg_reconstruction.data.normalization import normalize_batch
from eeg_reconstruction.models.ear_to_scalp import EarToScalpCNN


# ============================================================
# CONFIG
# ============================================================

DATA_DIR = Path("data/processed/numpy")
OUTPUT_DIR = Path("outputs/stage2")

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
    Calculate metrics over valid samples.

    prediction, target, mask: (B, C, T)
    """

    valid = mask.bool() & torch.isfinite(target)

    prediction = prediction[valid]
    target = target[valid]

    if prediction.numel() == 0:

        return {
            "mse": float("nan"),
            "mae": float("nan"),
            "pearson": float("nan"),
            "n_samples": 0,
        }

    mse = torch.mean(
        (prediction - target) ** 2
    ).item()

    mae = torch.mean(
        torch.abs(prediction - target)
    ).item()

    pred_centered = (
        prediction - prediction.mean()
    )

    target_centered = (
        target - target.mean()
    )

    denom = (
        torch.sqrt(
            torch.sum(pred_centered ** 2)
        )
        *
        torch.sqrt(
            torch.sum(target_centered ** 2)
        )
    )

    if denom.item() > 1e-12:

        pearson = (
            torch.sum(
                pred_centered * target_centered
            ) / denom
        ).item()

    else:

        pearson = float("nan")

    return {
        "mse": mse,
        "mae": mae,
        "pearson": pearson,
        "n_samples": int(prediction.numel()),
    }


# ============================================================
# DATA
# ============================================================

def make_test_loader(subject_id, config):

    dataset = EarSAADNumpyDataset(
        data_dir=DATA_DIR,
        subject_ids=[subject_id],
        window_seconds=config.get(
            "window_seconds", 4.0
        ),
        stride_seconds=config.get(
            "stride_seconds", 4.0
        ),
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
# MODEL
# ============================================================

def load_model(checkpoint, device):

    config = checkpoint["config"]

    model = EarToScalpCNN(
        n_input_channels=config.get(
            "n_input_channels", 19
        ),
        n_output_channels=config.get(
            "n_output_channels", 29
        ),
        hidden_channels=config.get(
            "hidden_channels", 128
        ),
        kernel_size=config.get(
            "kernel_size", 5
        ),
        dropout=config.get(
            "dropout", 0.1
        ),
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.to(device)
    model.eval()

    return model


# ============================================================
# EVALUATE FOLD
# ============================================================

@torch.no_grad()
def evaluate_fold(fold_idx, device):

    fold_dir = (
        OUTPUT_DIR / f"fold_{fold_idx:02d}"
    )

    checkpoint_path = (
        fold_dir / "best_model.pt"
    )

    if not checkpoint_path.exists():

        raise FileNotFoundError(
            f"Checkpoint not found: {checkpoint_path}"
        )

    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=False,
    )

    model = load_model(
        checkpoint,
        device,
    )

    stats = checkpoint["stats"]
    split = checkpoint["split"]
    config = checkpoint["config"]

    test_subject_id = int(
        split["test"][0]
    )

    loader = make_test_loader(
        test_subject_id,
        config,
    )

    print(
        f"\nEvaluating Fold {fold_idx:02d} "
        f"| Test Subject {test_subject_id}"
    )

    all_predictions = []
    all_targets = []
    all_masks = []

    # --------------------------------------------------------
    # Inference
    # --------------------------------------------------------

    for batch in loader:

        batch = normalize_batch(
            batch,
            stats,
            device,
        )

        x = batch["around_ear"]

        input_mask = batch[
            "around_ear_observed_mask"
        ].bool()

        target = batch["scalp"]

        target_mask = batch[
            "scalp_observed_mask"
        ].bool()

        prediction = model(
            x,
            input_mask,
        )

        valid_target_mask = (
            target_mask
            & torch.isfinite(target)
        )

        all_predictions.append(
            prediction.detach().cpu()
        )

        all_targets.append(
            target.detach().cpu()
        )

        all_masks.append(
            valid_target_mask.detach().cpu()
        )

    prediction = torch.cat(
        all_predictions,
        dim=0,
    )

    target = torch.cat(
        all_targets,
        dim=0,
    )

    mask = torch.cat(
        all_masks,
        dim=0,
    )

    # --------------------------------------------------------
    # Overall metrics
    # --------------------------------------------------------

    metrics = compute_metrics(
        prediction,
        target,
        mask,
    )

    metrics["fold"] = fold_idx
    metrics["test_subject_id"] = test_subject_id
    metrics["best_epoch"] = checkpoint["epoch"]
    metrics["best_val_loss"] = (
        checkpoint["best_val_loss"]
    )

    # --------------------------------------------------------
    # Channel-level metrics
    # --------------------------------------------------------

    channel_results = []

    for channel_idx in range(
        prediction.shape[1]
    ):

        channel_metrics = compute_metrics(
            prediction[:, channel_idx:channel_idx + 1, :],
            target[:, channel_idx:channel_idx + 1, :],
            mask[:, channel_idx:channel_idx + 1, :],
        )

        channel_metrics["channel"] = channel_idx
        channel_metrics["fold"] = fold_idx
        channel_metrics["test_subject_id"] = (
            test_subject_id
        )

        channel_results.append(
            channel_metrics
        )

    # --------------------------------------------------------
    # Window-level metrics
    # --------------------------------------------------------

    window_results = []

    for window_idx in range(
        prediction.shape[0]
    ):

        window_metrics = compute_metrics(
            prediction[window_idx:window_idx + 1],
            target[window_idx:window_idx + 1],
            mask[window_idx:window_idx + 1],
        )

        window_metrics["fold"] = fold_idx
        window_metrics["test_subject_id"] = (
            test_subject_id
        )
        window_metrics["window_idx"] = (
            window_idx
        )

        window_results.append(
            window_metrics
        )

    print(
        f"Fold {fold_idx:02d} | "
        f"MSE: {metrics['mse']:.6f} | "
        f"MAE: {metrics['mae']:.6f} | "
        f"Pearson: {metrics['pearson']:.6f}"
    )

    return (
        metrics,
        channel_results,
        window_results,
    )


# ============================================================
# MAIN
# ============================================================

def main():

    set_seed(SEED)

    device = torch.device(
        "cuda" if torch.cuda.is_available()
        else "cpu"
    )

    print("Device:", device)

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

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
            "No Stage 2 checkpoints found."
        )

    fold_results = []
    channel_results = []
    window_results = []

    for fold_idx in fold_indices:

        (
            metrics,
            channels,
            windows,
        ) = evaluate_fold(
            fold_idx,
            device,
        )

        fold_results.append(metrics)
        channel_results.extend(channels)
        window_results.extend(windows)

    # ========================================================
    # SAVE FOLD RESULTS
    # ========================================================

    fold_df = pd.DataFrame(
        fold_results
    )

    fold_df.to_csv(
        OUTPUT_DIR / "test_results.csv",
        index=False,
    )

    # ========================================================
    # SAVE CHANNEL RESULTS
    # ========================================================

    channel_df = pd.DataFrame(
        channel_results
    )

    channel_df.to_csv(
        OUTPUT_DIR / "test_channel_results.csv",
        index=False,
    )

    # ========================================================
    # SAVE WINDOW RESULTS
    # ========================================================

    window_df = pd.DataFrame(
        window_results
    )

    window_df.to_csv(
        OUTPUT_DIR / "test_window_results.csv",
        index=False,
    )

    # ========================================================
    # SUMMARY
    # ========================================================

    summary = {}

    for metric in [
        "mse",
        "mae",
        "pearson",
    ]:

        values = fold_df[
            metric
        ].dropna()

        summary[metric] = {
            "mean": float(
                values.mean()
            ),
            "std": float(
                values.std(ddof=1)
            ) if len(values) > 1 else 0.0,
        }

    summary["n_folds"] = len(fold_df)

    with open(
        OUTPUT_DIR / "test_summary.json",
        "w",
    ) as f:

        json.dump(
            summary,
            f,
            indent=4,
        )

    # ========================================================
    # PRINT SUMMARY
    # ========================================================

    print("\n" + "=" * 70)
    print("STAGE 2 TEST SUMMARY")
    print("=" * 70)

    for metric in [
        "mse",
        "mae",
        "pearson",
    ]:

        print(
            f"{metric.upper():10s}: "
            f"{summary[metric]['mean']:.6f} "
            f"+/- "
            f"{summary[metric]['std']:.6f}"
        )

    print(
        "\nSaved results to:",
        OUTPUT_DIR,
    )


if __name__ == "__main__":
    main()