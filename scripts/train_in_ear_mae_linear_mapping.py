"""Train In-ear -> Linear channel mapping -> frozen pretrained ScalpMAE.

Run from repository root. Requires existing dataset and normalization helpers.
"""
import json, random, csv
from pathlib import Path
import numpy as np
import torch
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader

from eeg_reconstruction.data.mae_data_processing import EarSAADNumpyDataset
from eeg_reconstruction.data.normalization import fit_normalization, normalize_batch
from eeg_reconstruction.models.mae import ScalpMAE
from eeg_reconstruction.models.in_ear_mae_linear_mapping import InEarMAELinearMapping

DATA_DIR = "data/processed/numpy"
STAGE1_DIR = Path("outputs/stage1_mae")
OUT_DIR = Path("outputs/in_ear_mae_linear_mapping")
WINDOW_SECONDS = 4.0
STRIDE_SECONDS = 4.0
PATCH_SIZE = 10
BATCH_SIZE = 32
NUM_EPOCHS = 100
PATIENCE = 15
LR = 1e-3
WEIGHT_DECAY = 1e-4
SEED = 42
NUM_WORKERS = 0
START_FOLD = 1  # Fold numbering follows Stage 1 (1-based). Change to resume folds.


def seed_everything(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)


def discover_subject_ids():
    ids = []
    for p in sorted(Path(DATA_DIR).glob("subject_*.json")):
        ids.append(int(json.loads(p.read_text(encoding="utf-8"))["subject_id"]))
    return sorted(set(ids))


def make_splits(subject_ids):
    ids = sorted(subject_ids); n = len(ids); splits = []
    for i in range(n):
        test = ids[i]; val = ids[(i + 1) % n]
        splits.append({"fold": i + 1, "train": [s for s in ids if s not in {test, val}],
                      "val": [val], "test": [test]})
    return splits


def loader(subjects, shuffle):
    ds = EarSAADNumpyDataset(data_dir=DATA_DIR, subject_ids=subjects,
        window_seconds=WINDOW_SECONDS, stride_seconds=STRIDE_SECONDS)
    return ds, DataLoader(ds, batch_size=BATCH_SIZE, shuffle=shuffle,
        num_workers=NUM_WORKERS, pin_memory=torch.cuda.is_available(), drop_last=False)


def masked_mse(pred, target, mask):
    mask = mask.bool() & torch.isfinite(target)
    if not mask.any():
        raise RuntimeError("No valid scalp target samples in batch")
    safe_target = torch.where(mask, target, torch.zeros_like(target))
    return (pred - safe_target).square()[mask].mean(), mask.sum().item()


def epoch_run(model, loader_, stats, device, optimizer=None):
    train = optimizer is not None
    model.train(train)
    sum_sq_loss, count = 0.0, 0
    for batch in loader_:
        norm = normalize_batch(batch, stats, device=device)
        ear = norm["in_ear"]
        ear_mask = batch["in_ear_observed_mask"].to(device).bool()
        target = norm["scalp"]
        target_mask = batch["scalp_observed_mask"].to(device).bool() & torch.isfinite(target)
        if train: optimizer.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(train):
            pred = model(ear, ear_mask)
            loss, nvalid = masked_mse(pred, target, target_mask)
            if train:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.channel_mapping.parameters(), 1.0)
                optimizer.step()
        sum_sq_loss += loss.item() * nvalid
        count += nvalid
    if not count: raise RuntimeError("Epoch contained no valid targets")
    return sum_sq_loss / count


def build_mae_from_checkpoint(ckpt, device):
    cfg = ckpt.get("config", {})
    model = ScalpMAE(n_channels=cfg.get("n_channels", 29),
        patch_size=cfg.get("patch_size", PATCH_SIZE),
        d_model=cfg.get("d_model", 128), nhead=cfg.get("nhead", 4),
        num_layers=cfg.get("num_layers", 4),
        dim_feedforward=cfg.get("dim_feedforward", 256),
        dropout=0.1, mask_ratio=cfg.get("mask_ratio", 0.75))
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device).eval()
    for p in model.parameters(): p.requires_grad = False
    return model



def evaluate_and_visualize(model, loader_, stats, device, out_dir):
    """Test metrics and expanded EEG visualization suite (normalized units)."""
    model.eval()
    preds, targets, masks = [], [], []
    with torch.no_grad():
        for batch in loader_:
            norm = normalize_batch(batch, stats, device=device)
            ear = norm["in_ear"]
            ear_mask = batch["in_ear_observed_mask"].to(device).bool()
            target = norm["scalp"]
            target_mask = batch["scalp_observed_mask"].to(device).bool() & torch.isfinite(target)
            pred = model(ear, ear_mask)
            preds.append(pred.cpu().numpy())
            targets.append(target.cpu().numpy())
            masks.append(target_mask.cpu().numpy())
    pred = np.concatenate(preds, axis=0)  # windows, channels, samples
    target = np.concatenate(targets, axis=0)
    mask = np.concatenate(masks, axis=0)
    pred = np.nan_to_num(pred, nan=0.0, posinf=0.0, neginf=0.0)
    target = np.nan_to_num(target, nan=0.0, posinf=0.0, neginf=0.0)
    err = pred - target
    valid_err = err[mask]
    mse = float(np.square(valid_err).mean())
    mae = float(np.abs(valid_err).mean())

    per_ch_mse, per_ch_mae, per_ch_corr, std_ratio = [], [], [], []
    for c in range(target.shape[1]):
        valid = mask[:, c, :].reshape(-1)
        pc, tc = pred[:, c, :].reshape(-1)[valid], target[:, c, :].reshape(-1)[valid]
        per_ch_mse.append(float(np.square(pc-tc).mean()) if valid.any() else float("nan"))
        per_ch_mae.append(float(np.abs(pc-tc).mean()) if valid.any() else float("nan"))
        per_ch_corr.append(float(np.corrcoef(pc, tc)[0,1]) if len(pc)>1 and np.std(pc)>0 and np.std(tc)>0 else float("nan"))
        std_ratio.append(float(np.std(pc)/np.std(tc)) if len(pc)>1 and np.std(tc)>0 else float("nan"))

    # Per-channel CSV (normalized metrics)
    with open(out_dir / "test_channel_metrics.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["channel_index", "mse_normalized", "mae_normalized", "pearson_r", "std_ratio_pred_target"])
        for c, row in enumerate(zip(per_ch_mse, per_ch_mae, per_ch_corr, std_ratio)):
            writer.writerow([c, *row])

    # 1) MSE and Pearson by channel
    for vals, ylabel, title, filename in [
        (per_ch_mse, "Normalized MSE", "Held-out test MSE by scalp channel", "test_channel_mse.png"),
        (per_ch_corr, "Pearson r", "Held-out test Pearson r by scalp channel", "test_channel_pearson.png")]:
        fig, ax = plt.subplots(figsize=(12, 4))
        ax.bar(np.arange(len(vals)), vals)
        ax.set_xlabel("Scalp channel index"); ax.set_ylabel(ylabel); ax.set_title(title); ax.grid(axis="y", alpha=.25)
        fig.tight_layout(); fig.savefig(out_dir / filename, dpi=160); plt.close(fig)

    # 2) Three representative channels requested by the user: 0, 14, 28.
    sample = next((i for i in range(len(mask)) if mask[i].any()), 0)
    selected_channels = [0, 14, 28]
    fig, axes = plt.subplots(3, 1, figsize=(14, 9), sharex=True)
    t = np.arange(target.shape[-1]) / 20.0
    for ax, c in zip(axes, selected_channels):
        valid = mask[sample, c]
        ax.plot(t, np.where(valid, target[sample, c], np.nan), label="Ground truth", linewidth=1.4)
        ax.plot(t, pred[sample, c], label="Prediction", linewidth=1.1)
        ax.set_ylabel(f"Ch {c}"); ax.grid(alpha=.25); ax.legend(loc="upper right")
    axes[-1].set_xlabel("Time (s)")
    fig.suptitle(f"Test reconstruction comparison — channels 0, 14, 28 (window {sample})")
    fig.tight_layout(); fig.savefig(out_dir / "test_reconstruction_channels_0_14_28.png", dpi=160); plt.close(fig)
    # Retain compatibility filename.
    fig.savefig(out_dir / "test_reconstruction.png", dpi=160); plt.close(fig)

    # 3) Scatter: pooled observed samples, and per-channel scatter grid.
    all_t, all_p = target[mask], pred[mask]
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.scatter(all_t, all_p, s=5, alpha=.25)
    lo, hi = float(min(all_t.min(), all_p.min())), float(max(all_t.max(), all_p.max()))
    ax.plot([lo, hi], [lo, hi], linestyle="--")
    ax.set_xlabel("Ground truth (normalized)"); ax.set_ylabel("Prediction (normalized)")
    ax.set_title("Pooled test prediction vs ground truth"); ax.grid(alpha=.25)
    fig.tight_layout(); fig.savefig(out_dir / "test_scatter_pooled.png", dpi=160); plt.close(fig)

    fig, axes = plt.subplots(5, 6, figsize=(18, 14)); axes = axes.ravel()
    for c, ax in enumerate(axes[:target.shape[1]]):
        v = mask[:, c, :].reshape(-1)
        tc, pc = target[:, c, :].reshape(-1)[v], pred[:, c, :].reshape(-1)[v]
        ax.scatter(tc, pc, s=4, alpha=.2)
        if len(tc):
            l, h = float(min(tc.min(), pc.min())), float(max(tc.max(), pc.max()))
            ax.plot([l, h], [l, h], linestyle="--", linewidth=.7)
        ax.set_title(f"Ch {c}: r={per_ch_corr[c]:.2f}", fontsize=9); ax.grid(alpha=.2)
    for ax in axes[target.shape[1]:]: ax.axis("off")
    fig.suptitle("Per-channel test prediction vs ground truth")
    fig.tight_layout(); fig.savefig(out_dir / "test_scatter_per_channel.png", dpi=160); plt.close(fig)

    # 4) Amplitude attenuation/variance ratio plot.
    fig, ax = plt.subplots(figsize=(12, 4))
    ax.plot(np.arange(len(std_ratio)), std_ratio, marker="o", label="Prediction / target std")
    ax.axhline(1.0, linestyle="--", label="Ideal ratio = 1")
    ax.set_xlabel("Scalp channel index"); ax.set_ylabel("Std ratio")
    ax.set_title("EEG amplitude attenuation by channel"); ax.grid(alpha=.25); ax.legend()
    fig.tight_layout(); fig.savefig(out_dir / "test_amplitude_ratio.png", dpi=160); plt.close(fig)

    # 5) PSD comparison, pooled over all observed samples, channel-averaged.
    fs = 20.0
    psd_true, psd_pred = [], []
    for c in range(target.shape[1]):
        vals_t = target[:, c, :][mask[:, c, :]]
        vals_p = pred[:, c, :][mask[:, c, :]]
        if len(vals_t) >= 32 and len(vals_p) >= 32:
            from scipy.signal import welch
            f, pt = welch(vals_t, fs=fs, nperseg=min(256, len(vals_t)))
            _, pp = welch(vals_p, fs=fs, nperseg=min(256, len(vals_p)))
            psd_true.append(pt); psd_pred.append(pp)
    if psd_true:
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.semilogy(f, np.mean(psd_true, axis=0), label="Ground truth scalp")
        ax.semilogy(f, np.mean(psd_pred, axis=0), label="Reconstructed scalp")
        ax.set_xlabel("Frequency (Hz)"); ax.set_ylabel("PSD (normalized units²/Hz)")
        ax.set_title("Test average power spectral density"); ax.grid(alpha=.25); ax.legend()
        fig.tight_layout(); fig.savefig(out_dir / "test_psd_comparison.png", dpi=160); plt.close(fig)

    # 6) Residual distribution.
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(valid_err, bins=80)
    ax.set_xlabel("Prediction − ground truth (normalized)"); ax.set_ylabel("Count")
    ax.set_title("Test reconstruction error distribution"); ax.grid(alpha=.25)
    fig.tight_layout(); fig.savefig(out_dir / "test_residual_distribution.png", dpi=160); plt.close(fig)

    # 7) Topographic maps using MNE standard 10-20 layout, if MNE is installed.
    # Channel order below follows the 29-channel montage used in the project's figures.
    channel_names = ["Fp1", "Fp2", "F7", "F3", "Fz", "F4", "F8", "FC5", "FC1", "FC2", "FC6",
                     "C3", "Cz", "C4", "T7", "CP5", "CP1", "CP2", "CP6", "T8", "P7", "P3", "Pz", "P4", "P8", "O1", "O2", "M1", "M2"]
    try:
        import mne
        montage = mne.channels.make_standard_montage("standard_1020")
        pos = montage.get_positions()["ch_pos"]
        available = [n for n in channel_names if n in pos]
        indices = [channel_names.index(n) for n in available]
        coords = np.array([pos[n][:2] for n in available])
        for values, title, filename in [(per_ch_mse, "Test MSE topography", "test_mse_topography.png"),
                                       (per_ch_corr, "Test Pearson r topography", "test_pearson_topography.png")]:
            v = np.asarray(values)[indices]
            fig, ax = plt.subplots(figsize=(7, 6))
            sc = ax.scatter(coords[:, 0], coords[:, 1], c=v, s=450, cmap="viridis")
            for x, y, n in zip(coords[:, 0], coords[:, 1], available): ax.text(x, y, n, ha="center", va="center", fontsize=8)
            ax.set_title(title); ax.set_aspect("equal"); ax.axis("off")
            fig.colorbar(sc, ax=ax, label=title.split(" ")[1]); fig.tight_layout()
            fig.savefig(out_dir / filename, dpi=160); plt.close(fig)
    except Exception as e:
        print(f"Topographic plots skipped (MNE/layout issue): {e}")

    return {"test_mse_normalized": mse, "test_mae_normalized": mae,
            "per_channel_mse": per_ch_mse, "per_channel_mae": per_ch_mae,
            "per_channel_pearson_r": per_ch_corr, "per_channel_std_ratio": std_ratio}

def train_fold(split, device):
    fold = split["fold"]
    ckpt_path = STAGE1_DIR / f"fold_{fold:02d}" / "best_model.pt"
    if not ckpt_path.exists():
        print(f"Skipping fold {fold}: missing Stage 1 checkpoint {ckpt_path}")
        return None
    out = OUT_DIR / f"fold_{fold:02d}"; out.mkdir(parents=True, exist_ok=True)
    print(f"\n===== MAE+Linear Mapping FOLD {fold} =====\nSplit: {split}")
    train_ds, train_loader = loader(split["train"], True)
    _, val_loader = loader(split["val"], False)
    _, test_loader = loader(split["test"], False)

    # Fit input-ear statistics only on this fold's training subjects.
    stats = fit_normalization(train_loader, mode="channel", modalities=("in_ear", "scalp"))
    stage1_ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    # Use the original Stage 1 scalp statistics so inputs/targets match pretrained MAE scale.
    stats["scalp"] = stage1_ckpt["stats"]["scalp"]
    with open(out / "normalization.json", "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)

    mae = build_mae_from_checkpoint(stage1_ckpt, device)
    model = InEarMAELinearMapping(mae).to(device)
    optimizer = torch.optim.AdamW(model.channel_mapping.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=5)
    best, best_epoch, wait = float("inf"), 0, 0
    history = {"train_loss": [], "val_loss": []}

    for epoch in range(1, NUM_EPOCHS + 1):
        tr = epoch_run(model, train_loader, stats, device, optimizer)
        seed_everything(SEED + fold)  # consistent validation randomness (mapping itself is deterministic)
        va = epoch_run(model, val_loader, stats, device)
        scheduler.step(va)
        history["train_loss"].append(tr); history["val_loss"].append(va)
        print(f"Fold {fold:02d} Epoch {epoch:03d}/{NUM_EPOCHS} | train={tr:.6f} val={va:.6f}")
        if va < best:
            best, best_epoch, wait = va, epoch, 0
            torch.save({"fold": fold, "epoch": epoch, "model_state_dict": model.state_dict(),
                "mapping_state_dict": model.channel_mapping.state_dict(), "best_val_loss": best,
                "stats": stats, "split": split, "stage1_checkpoint": str(ckpt_path)}, out / "best_model.pt")
        else:
            wait += 1
        with open(out / "history.json", "w", encoding="utf-8") as f: json.dump(history, f, indent=2)
        if wait >= PATIENCE:
            print(f"Early stopping at epoch {epoch}"); break

    # Save train/validation loss curves.
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(range(1, len(history["train_loss"])+1), history["train_loss"], label="Train")
    ax.plot(range(1, len(history["val_loss"])+1), history["val_loss"], label="Validation")
    ax.axvline(best_epoch, linestyle="--", linewidth=1, label=f"Best epoch {best_epoch}")
    ax.set_xlabel("Epoch"); ax.set_ylabel("Normalized MSE")
    ax.set_title(f"Fold {fold:02d} training curve"); ax.legend(); ax.grid(alpha=.25)
    fig.tight_layout(); fig.savefig(out / "loss_curve.png", dpi=160); plt.close(fig)

    # Test only after selecting the best epoch/model from validation.
    best_ckpt = torch.load(out / "best_model.pt", map_location=device, weights_only=False)
    model.load_state_dict(best_ckpt["model_state_dict"])
    test_metrics = evaluate_and_visualize(model, test_loader, stats, device, out)
    summary = {"fold": fold, "test_subject": split["test"], "best_epoch": best_epoch,
               "best_val_loss": best, "epochs_trained": len(history["train_loss"]), **test_metrics}
    with open(out / "summary.json", "w", encoding="utf-8") as f: json.dump(summary, f, indent=2)
    print(f"Fold {fold} test normalized MSE: {test_metrics['test_mse_normalized']:.6f}; MAE: {test_metrics['test_mae_normalized']:.6f}")
    return summary


def main():
    seed_everything(SEED)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)
    splits = make_splits(discover_subject_ids())
    summaries = []
    for split in splits:
        if split["fold"] < START_FOLD: continue
        seed_everything(SEED)
        result = train_fold(split, device)
        if result is not None: summaries.append(result)
    existing = []
    for p in sorted(OUT_DIR.glob("fold_*/summary.json")):
        existing.append(json.loads(p.read_text(encoding="utf-8")))
    with open(OUT_DIR / "cv_summary.json", "w", encoding="utf-8") as f: json.dump(existing, f, indent=2)
    if existing:
        vals = [s["test_mse_normalized"] for s in existing]
        maes = [s["test_mae_normalized"] for s in existing]
        print(f"CV test MSE mean={np.mean(vals):.6f} std={np.std(vals):.6f} (folds with summaries)")
        print(f"CV test MAE mean={np.mean(maes):.6f} std={np.std(maes):.6f}")

if __name__ == "__main__": main()
