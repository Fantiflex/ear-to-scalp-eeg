"""Train around-ear to scalp EEG reconstruction with subject-wise CV."""

import json
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from eeg_reconstruction.data.mae_data_processing import EarSAADNumpyDataset
from eeg_reconstruction.data.normalization import (
    fit_normalization,
    normalize_batch,
)
from eeg_reconstruction.models.ear_to_scalp import (
    EarToScalpCNN,
)


# ============================================================
# CONFIG
# ============================================================

DATA_DIR = Path("data/processed/numpy")
OUTPUT_DIR = Path("outputs/stage2")

WINDOW_SECONDS = 4.0
STRIDE_SECONDS = 4.0

BATCH_SIZE = 32
NUM_EPOCHS = 100
PATIENCE = 15

LEARNING_RATE = 1e-4
WEIGHT_DECAY = 1e-4

HIDDEN_CHANNELS = 128
KERNEL_SIZE = 5
DROPOUT = 0.1

NORMALIZATION_MODE = "channel"

NUM_WORKERS = 0
SEED = 42


# ============================================================
# REPRODUCIBILITY
# ============================================================

def set_seed(seed=42):

    random.seed(seed)
    np.random.seed(seed)

    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ============================================================
# SUBJECTS & SPLITS
# ============================================================

def discover_subject_ids(data_dir):

    subject_ids = []

    for json_path in data_dir.glob("subject_*.json"):

        try:
            with open(json_path, "r") as f:
                metadata = json.load(f)

            subject_ids.append(
                int(metadata["subject_id"])
            )

        except (ValueError, KeyError, json.JSONDecodeError):
            continue

    subject_ids = sorted(set(subject_ids))

    if len(subject_ids) < 3:
        raise RuntimeError(
            "At least 3 subjects are required "
            "for train/validation/test splitting."
        )

    return subject_ids


def make_patient_splits(subject_ids):

    splits = []

    n_subjects = len(subject_ids)

    for fold_idx in range(n_subjects):

        test_id = subject_ids[fold_idx]

        val_id = subject_ids[
            (fold_idx + 1) % n_subjects
        ]

        train_ids = [
            subject_id
            for subject_id in subject_ids
            if subject_id not in {test_id, val_id}
        ]

        splits.append({
            "fold": fold_idx,
            "train": train_ids,
            "val": [val_id],
            "test": [test_id],
        })

    return splits


# ============================================================
# DATA
# ============================================================

def make_dataset(subject_ids):

    return EarSAADNumpyDataset(
        data_dir=DATA_DIR,
        subject_ids=subject_ids,
        window_seconds=WINDOW_SECONDS,
        stride_seconds=STRIDE_SECONDS,
    )


def make_loader(dataset, shuffle=False):

    return DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=shuffle,
        num_workers=NUM_WORKERS,
        pin_memory=torch.cuda.is_available(),
        drop_last=False,
    )


# ============================================================
# LOSS
# ============================================================

def masked_mse_loss(
    prediction,
    target,
    observed_mask,
):
    """
    MSE only on observed target samples.

    prediction, target, observed_mask: (B, C, T)
    """

    valid = (
        observed_mask.bool()
        & torch.isfinite(target)
    )

    if not valid.any():
        raise RuntimeError(
            "No valid target samples in batch."
        )

    squared_error = (
        prediction[valid] - target[valid]
    ) ** 2

    return squared_error.mean(), int(valid.sum().item())


# ============================================================
# TRAIN / VALIDATION EPOCH
# ============================================================

def run_epoch(
    model,
    loader,
    stats,
    device,
    optimizer=None,
):

    training = optimizer is not None

    model.train(training)

    total_loss = 0.0
    total_valid_samples = 0

    context = (
        torch.enable_grad()
        if training
        else torch.no_grad()
    )

    with context:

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

            loss, n_valid = masked_mse_loss(
                prediction,
                target,
                target_mask,
            )

            if not torch.isfinite(loss):
                raise RuntimeError(
                    "Non-finite loss detected."
                )

            if training:

                optimizer.zero_grad()

                loss.backward()

                torch.nn.utils.clip_grad_norm_(
                    model.parameters(),
                    max_norm=1.0,
                )

                optimizer.step()

            total_loss += (
                loss.item() * n_valid
            )

            total_valid_samples += n_valid

    if total_valid_samples == 0:
        raise RuntimeError(
            "Epoch contained no valid target samples."
        )

    return total_loss / total_valid_samples


# ============================================================
# TRAIN FOLD
# ============================================================

def train_fold(split, device):

    fold_idx = split["fold"]

    fold_dir = OUTPUT_DIR / f"fold_{fold_idx:02d}"

    fold_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    print("\n" + "=" * 70)
    print(f"FOLD {fold_idx:02d}")
    print("=" * 70)

    print("Train subjects:", split["train"])
    print("Validation subject:", split["val"])
    print("Test subject:", split["test"])

    # --------------------------------------------------------
    # Dataset
    # --------------------------------------------------------

    train_dataset = make_dataset(
        split["train"]
    )

    val_dataset = make_dataset(
        split["val"]
    )

    train_loader = make_loader(
        train_dataset,
        shuffle=True,
    )

    val_loader = make_loader(
        val_dataset,
        shuffle=False,
    )

    # --------------------------------------------------------
    # Normalization: train subjects only
    # --------------------------------------------------------

    stats = fit_normalization(
        train_loader,
        mode=NORMALIZATION_MODE,
        modalities=(
            "around_ear",
            "scalp",
        ),
        eps=1e-6,
    )

    normalization_path = (
        fold_dir / "normalization.json"
    )

    # Convert statistics to JSON-serializable values.
    serializable_stats = {}

    for modality, modality_stats in stats.items():

        serializable_stats[modality] = {}

        for key, value in modality_stats.items():

            if torch.is_tensor(value):

                serializable_stats[modality][key] = (
                    value.detach().cpu().tolist()
                )

            else:

                serializable_stats[modality][key] = value

    with open(normalization_path, "w") as f:

        json.dump(
            serializable_stats,
            f,
            indent=4,
        )

    # --------------------------------------------------------
    # Model
    # --------------------------------------------------------

    model = EarToScalpCNN(
        n_input_channels=19,
        n_output_channels=29,
        hidden_channels=HIDDEN_CHANNELS,
        kernel_size=KERNEL_SIZE,
        dropout=DROPOUT,
    ).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
    )

    scheduler = (
        torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode="min",
            factor=0.5,
            patience=5,
        )
    )

    # --------------------------------------------------------
    # Training
    # --------------------------------------------------------

    best_val_loss = float("inf")
    best_epoch = 0
    patience_counter = 0

    history = []

    for epoch in range(1, NUM_EPOCHS + 1):

        train_loss = run_epoch(
            model,
            train_loader,
            stats,
            device,
            optimizer=optimizer,
        )

        val_loss = run_epoch(
            model,
            val_loader,
            stats,
            device,
            optimizer=None,
        )

        scheduler.step(val_loss)

        current_lr = (
            optimizer.param_groups[0]["lr"]
        )

        record = {
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "lr": current_lr,
        }

        history.append(record)

        print(
            f"Fold {fold_idx:02d} | "
            f"Epoch {epoch:03d}/{NUM_EPOCHS} | "
            f"Train: {train_loss:.6f} | "
            f"Val: {val_loss:.6f} | "
            f"LR: {current_lr:.2e}"
        )

        # ----------------------------------------------------
        # Save best model
        # ----------------------------------------------------

        if val_loss < best_val_loss:

            best_val_loss = val_loss
            best_epoch = epoch
            patience_counter = 0

            checkpoint = {
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "epoch": epoch,
                "best_val_loss": best_val_loss,
                "stats": stats,
                "config": {
                    "n_input_channels": 19,
                    "n_output_channels": 29,
                    "hidden_channels": HIDDEN_CHANNELS,
                    "kernel_size": KERNEL_SIZE,
                    "dropout": DROPOUT,
                    "normalization_mode": NORMALIZATION_MODE,
                    "window_seconds": WINDOW_SECONDS,
                    "stride_seconds": STRIDE_SECONDS,
                },
                "split": split,
            }

            torch.save(
                checkpoint,
                fold_dir / "best_model.pt",
            )

        else:

            patience_counter += 1

        # ----------------------------------------------------
        # Save history
        # ----------------------------------------------------

        with open(
            fold_dir / "history.json",
            "w",
        ) as f:

            json.dump(
                history,
                f,
                indent=4,
            )

        # ----------------------------------------------------
        # Early stopping
        # ----------------------------------------------------

        if patience_counter >= PATIENCE:

            print(
                f"Early stopping at epoch {epoch}"
            )

            break

    # --------------------------------------------------------
    # Fold summary
    # --------------------------------------------------------

    summary = {
        "fold": fold_idx,
        "train_subjects": split["train"],
        "val_subject": split["val"],
        "test_subject": split["test"],
        "best_epoch": best_epoch,
        "best_val_loss": best_val_loss,
        "epochs_trained": len(history),
    }

    with open(
        fold_dir / "summary.json",
        "w",
    ) as f:

        json.dump(
            summary,
            f,
            indent=4,
        )

    print(
        f"\nFold {fold_idx:02d} finished | "
        f"Best epoch: {best_epoch} | "
        f"Best validation loss: "
        f"{best_val_loss:.6f}"
    )

    return summary


# ============================================================
# MAIN
# ============================================================

def main():

    set_seed(SEED)

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    device = torch.device(
        "cuda" if torch.cuda.is_available()
        else "cpu"
    )

    print("Device:", device)

    subject_ids = discover_subject_ids(
        DATA_DIR
    )

    print("Subjects:", subject_ids)

    splits = make_patient_splits(
        subject_ids
    )

    # --------------------------------------------------------
    # Smoke-test: temporarily train only Fold 0.
    # Remove this line to run all folds.
    # --------------------------------------------------------

    splits = splits[:1]

    summaries = []

    for split in splits:

        set_seed(
            SEED + split["fold"]
        )

        summary = train_fold(
            split,
            device,
        )

        summaries.append(summary)

    # --------------------------------------------------------
    # CV summaries
    # --------------------------------------------------------

    summary_path = (
        OUTPUT_DIR / "cv_summary.json"
    )

    with open(summary_path, "w") as f:

        json.dump(
            summaries,
            f,
            indent=4,
        )

    print("\n" + "=" * 70)
    print("STAGE 2 TRAINING SUMMARY")
    print("=" * 70)

    for summary in summaries:

        print(
            f"Fold {summary['fold']:02d} | "
            f"Best epoch: {summary['best_epoch']} | "
            f"Validation loss: "
            f"{summary['best_val_loss']:.6f}"
        )

    print(
        "\nSummary saved to:",
        summary_path,
    )


if __name__ == "__main__":
    main()