
"""Patient-level cross-validation training for Scalp MAE."""

import json
import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from eeg_reconstruction.data.mae_data_processing import (
    EarSAADNumpyDataset,
)
from eeg_reconstruction.data.normalization import (
    fit_normalization,
    normalize_batch,
)
from eeg_reconstruction.models.mae import (
    ScalpMAE,
    masked_patch_mse,
)


# ============================================================
# Configuration
# ============================================================

DATA_DIR = "data/processed/numpy"
OUTPUT_DIR = Path("outputs/stage1_mae")

WINDOW_SECONDS = 4.0
STRIDE_SECONDS = 4.0

PATCH_SIZE = 10
MASK_RATIO = 0.75

D_MODEL = 128
NHEAD = 4
NUM_LAYERS = 4
DIM_FEEDFORWARD = 256
DROPOUT = 0.1

BATCH_SIZE = 32
NUM_EPOCHS = 100
PATIENCE = 15
LEARNING_RATE = 1e-4
WEIGHT_DECAY = 1e-4

NORMALIZATION_MODE = "channel"

SEED = 42
NUM_WORKERS = 0


# ============================================================
# Reproducibility
# ============================================================

def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ============================================================
# Utilities
# ============================================================

def discover_subject_ids(data_dir):
    """Discover subject IDs from JSON metadata files."""

    data_dir = Path(data_dir)

    files = sorted(data_dir.glob("subject_*.json"))

    subject_ids = []

    for file in files:
        meta = json.loads(file.read_text(encoding="utf-8"))
        subject_ids.append(int(meta["subject_id"]))

    subject_ids = sorted(set(subject_ids))

    if len(subject_ids) < 3:
        raise ValueError(
            "At least 3 subjects are required for "
            "train/validation/test splits."
        )

    return subject_ids


def make_patient_splits(subject_ids):
    """Create cyclic leave-one-test/one-validation-out splits."""

    subject_ids = sorted(subject_ids)
    n_subjects = len(subject_ids)

    splits = []

    for fold_idx in range(n_subjects):
        test_subject = subject_ids[fold_idx]

        val_subject = subject_ids[
            (fold_idx + 1) % n_subjects
        ]

        train_subjects = [
            s for s in subject_ids
            if s not in {test_subject, val_subject}
        ]

        splits.append(
            {
                "fold": fold_idx + 1,
                "train": train_subjects,
                "val": [val_subject],
                "test": [test_subject],
            }
        )

    return splits


def make_loader(
    subject_ids,
    shuffle,
):
    """Construct a dataset and dataloader."""

    dataset = EarSAADNumpyDataset(
        data_dir=DATA_DIR,
        subject_ids=subject_ids,
        window_seconds=WINDOW_SECONDS,
        stride_seconds=STRIDE_SECONDS,
    )

    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=shuffle,
        num_workers=NUM_WORKERS,
        pin_memory=torch.cuda.is_available(),
        drop_last=False,
    )

    return dataset, loader


# ============================================================
# Epoch
# ============================================================

def run_epoch(
    model,
    loader,
    stats,
    device,
    optimizer=None,
):
    """Run training or validation."""

    training = optimizer is not None

    model.train(training)

    total_loss = 0.0
    total_valid_targets = 0

    for batch in loader:

        # Normalize only scalp modality.
        normalized = normalize_batch(
            batch,
            stats,
            device=device,
        )

        x = normalized["scalp"]

        observed_mask = batch[
            "scalp_observed_mask"
        ].to(device).bool()

        # Normalized scalp EEG is both input and target.
        target = x

        if training:
            optimizer.zero_grad(set_to_none=True)

        with torch.set_grad_enabled(training):

            prediction, patch_mask = model(
                x,
                observed_mask,
            )

            loss = masked_patch_mse(
                prediction=prediction,
                target=target,
                patch_mask=patch_mask,
                observed_mask=observed_mask,
            )

            if not torch.isfinite(loss):
                raise RuntimeError(
                    "Non-finite loss detected"
                )

            if training:
                loss.backward()

                torch.nn.utils.clip_grad_norm_(
                    model.parameters(),
                    max_norm=1.0,
                )

                optimizer.step()

        # Count actual masked observed targets.
        expanded_patch_mask = (
            patch_mask.repeat_interleave(
                PATCH_SIZE,
                dim=-1,
            )
        )

        loss_mask = (
            expanded_patch_mask
            & observed_mask
        )

        n_valid = loss_mask.sum().item()

        total_loss += loss.item() * n_valid
        total_valid_targets += n_valid

    if total_valid_targets == 0:
        raise RuntimeError(
            "Epoch contained no valid reconstruction targets"
        )

    return total_loss / total_valid_targets


# ============================================================
# Fold training
# ============================================================

def train_fold(
    split,
    device,
):
    fold = split["fold"]

    fold_dir = OUTPUT_DIR / f"fold_{fold:02d}"
    fold_dir.mkdir(parents=True, exist_ok=True)

    print("\n" + "=" * 70)
    print(f"FOLD {fold}")
    print("=" * 70)

    print("Train:", split["train"])
    print("Validation:", split["val"])
    print("Test:", split["test"])

    # --------------------------------------------------------
    # Load datasets.
    # --------------------------------------------------------

    train_dataset, train_loader = make_loader(
        split["train"],
        shuffle=True,
    )

    val_dataset, val_loader = make_loader(
        split["val"],
        shuffle=False,
    )

    # Test dataset is deliberately not loaded during training.
    # Its evaluation will be performed after model selection.
    print(f"Train windows: {len(train_dataset)}")
    print(f"Val windows: {len(val_dataset)}")

    # --------------------------------------------------------
    # Train-only normalization.
    # --------------------------------------------------------

    stats = fit_normalization(
        train_loader,
        mode=NORMALIZATION_MODE,
        modalities=("scalp",),
    )

    with open(
        fold_dir / "normalization.json",
        "w",
        encoding="utf-8",
    ) as f:
        json.dump(stats, f, indent=2)

    # --------------------------------------------------------
    # Model.
    # --------------------------------------------------------

    model = ScalpMAE(
        n_channels=29,
        patch_size=PATCH_SIZE,
        d_model=D_MODEL,
        nhead=NHEAD,
        num_layers=NUM_LAYERS,
        dim_feedforward=DIM_FEEDFORWARD,
        dropout=DROPOUT,
        mask_ratio=MASK_RATIO,
    ).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
    )

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=0.5,
        patience=5,
    )

    # --------------------------------------------------------
    # Training loop.
    # --------------------------------------------------------

    best_val_loss = float("inf")
    best_epoch = 0
    patience_counter = 0

    history = {
        "train_loss": [],
        "val_loss": [],
        "lr": [],
    }

    for epoch in range(1, NUM_EPOCHS + 1):

        train_loss = run_epoch(
            model=model,
            loader=train_loader,
            stats=stats,
            device=device,
            optimizer=optimizer,
        )

        # Fixed validation mask RNG for comparable
        # validation losses across epochs.
        set_seed(SEED + fold)

        val_loss = run_epoch(
            model=model,
            loader=val_loader,
            stats=stats,
            device=device,
            optimizer=None,
        )

        scheduler.step(val_loss)

        current_lr = optimizer.param_groups[0]["lr"]

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["lr"].append(current_lr)

        print(
            f"Fold {fold:02d} | "
            f"Epoch {epoch:03d}/{NUM_EPOCHS} | "
            f"Train {train_loss:.6f} | "
            f"Val {val_loss:.6f} | "
            f"LR {current_lr:.2e}"
        )

        # ----------------------------------------------------
        # Save best validation checkpoint.
        # ----------------------------------------------------

        if val_loss < best_val_loss:

            best_val_loss = val_loss
            best_epoch = epoch
            patience_counter = 0

            torch.save(
                {
                    "fold": fold,
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": (
                        optimizer.state_dict()
                    ),
                    "best_val_loss": best_val_loss,
                    "stats": stats,
                    "config": {
                        "patch_size": PATCH_SIZE,
                        "mask_ratio": MASK_RATIO,
                        "d_model": D_MODEL,
                        "nhead": NHEAD,
                        "num_layers": NUM_LAYERS,
                        "dim_feedforward": (
                            DIM_FEEDFORWARD
                        ),
                        "n_channels": 29,
                    },
                    "split": split,
                },
                fold_dir / "best_model.pt",
            )

        else:
            patience_counter += 1

        # ----------------------------------------------------
        # Save history after each epoch.
        # ----------------------------------------------------

        with open(
            fold_dir / "history.json",
            "w",
            encoding="utf-8",
        ) as f:
            json.dump(history, f, indent=2)

        if patience_counter >= PATIENCE:

            print(
                f"Early stopping at epoch {epoch}"
            )

            break

    print(
        f"\nFold {fold} finished."
    )

    print(
        f"Best epoch: {best_epoch}"
    )

    print(
        f"Best val loss: {best_val_loss:.6f}"
    )

    # Save fold summary.
    summary = {
        "fold": fold,
        "train_subjects": split["train"],
        "val_subjects": split["val"],
        "test_subjects": split["test"],
        "best_epoch": best_epoch,
        "best_val_loss": best_val_loss,
        "epochs_trained": len(history["train_loss"]),
    }

    with open(
        fold_dir / "summary.json",
        "w",
        encoding="utf-8",
    ) as f:
        json.dump(summary, f, indent=2)

    return summary


# ============================================================
# Main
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

    subject_ids = discover_subject_ids(DATA_DIR)

    print("Subjects:", subject_ids)

    splits = make_patient_splits(subject_ids)

    summaries = []

    for split in splits:

        set_seed(SEED)

        summary = train_fold(
            split=split,
            device=device,
        )

        summaries.append(summary)

    # --------------------------------------------------------
    # Save cross-validation summaries.
    # --------------------------------------------------------

    with open(
        OUTPUT_DIR / "cv_summary.json",
        "w",
        encoding="utf-8",
    ) as f:
        json.dump(summaries, f, indent=2)

    val_losses = [
        s["best_val_loss"]
        for s in summaries
    ]

    print("\n" + "=" * 70)
    print("CROSS-VALIDATION SUMMARY")
    print("=" * 70)

    for summary in summaries:
        print(
            f"Fold {summary['fold']:02d} | "
            f"Test subject {summary['test_subjects']} | "
            f"Best val loss "
            f"{summary['best_val_loss']:.6f}"
        )

    print(
        f"\nMean best val loss: "
        f"{np.mean(val_losses):.6f}"
    )

    print(
        f"Std best val loss: "
        f"{np.std(val_losses):.6f}"
    )


if __name__ == "__main__":
    main()
