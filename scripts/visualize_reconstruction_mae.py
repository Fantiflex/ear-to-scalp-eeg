"""Visualize Stage 2 around-ear to scalp EEG reconstruction."""

from pathlib import Path

import numpy as np
import torch
import matplotlib.pyplot as plt

from scipy.signal import welch

from eeg_reconstruction.data.npy_dataset import EarSAADNumpyDataset
from eeg_reconstruction.data.normalization import normalize_batch
from eeg_reconstruction.models.ear_to_scalp import EarToScalpCNN


# ============================================================
# CONFIG
# ============================================================

DATA_DIR = Path("data/processed/numpy")
OUTPUT_DIR = Path("outputs/stage2")

FIGURE_DIR = OUTPUT_DIR / "figures"
FIGURE_DIR.mkdir(parents=True, exist_ok=True)

FOLD = 0

# Dataset sample index within the test subject.
WINDOW_INDEX = 0

# Scalp channel to visualize (0-based).
CHANNEL_INDEX = 0

FS = 20.0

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
# CHECKPOINT
# ============================================================

def load_checkpoint(fold_idx, device):

    checkpoint_path = (
        OUTPUT_DIR
        / f"fold_{fold_idx:02d}"
        / "best_model.pt"
    )

    if not checkpoint_path.exists():

        raise FileNotFoundError(
            f"Missing checkpoint: {checkpoint_path}"
        )

    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=False,
    )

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

    return model, checkpoint


# ============================================================
# INVERSE NORMALIZATION
# ============================================================

def inverse_normalize_scalp(
    signal,
    stats,
):
    """
    signal: (B, C, T), normalized.
    stats: scalp normalization statistics.
    """

    mean = stats["scalp"]["mean"]
    std = stats["scalp"]["std"]

    mean = torch.as_tensor(
        mean,
        dtype=signal.dtype,
        device=signal.device,
    )

    std = torch.as_tensor(
        std,
        dtype=signal.dtype,
        device=signal.device,
    )

    # Channel-wise normalization.
    if mean.ndim == 1:

        mean = mean.view(
            1, -1, 1
        )

        std = std.view(
            1, -1, 1
        )

    return signal * std + mean


# ============================================================
# LOAD TEST WINDOW
# ============================================================

def get_test_window(
    test_subject_id,
    config,
    window_index,
):

    dataset = EarSAADNumpyDataset(
        data_dir=DATA_DIR,
        subject_ids=[test_subject_id],
        window_seconds=config.get(
            "window_seconds", 4.0
        ),
        stride_seconds=config.get(
            "stride_seconds", 4.0
        ),
    )

    if len(dataset) == 0:

        raise RuntimeError(
            "Test dataset contains no valid windows."
        )

    if window_index >= len(dataset):

        raise IndexError(
            f"Window index {window_index} exceeds "
            f"dataset size {len(dataset)}"
        )

    batch = dataset[window_index]

    # Add batch dimension.
    for key, value in batch.items():

        if torch.is_tensor(value):

            batch[key] = value.unsqueeze(0)

    return batch


# ============================================================
# PSD
# ============================================================

def compute_psd(signal, fs):

    signal = np.asarray(
        signal,
        dtype=np.float64,
    )

    freqs, psd = welch(
        signal,
        fs=fs,
        nperseg=min(
            len(signal),
            80,
        ),
    )

    return freqs, psd


# ============================================================
# VISUALIZATION
# ============================================================

def plot_waveform(
    true_signal,
    predicted_signal,
    channel_idx,
    output_path,
):

    time = np.arange(
        len(true_signal)
    ) / FS

    plt.figure(
        figsize=(12, 4)
    )

    plt.plot(
        time,
        true_signal,
        label="Ground Truth",
    )

    plt.plot(
        time,
        predicted_signal,
        label="Reconstruction",
        alpha=0.8,
    )

    plt.xlabel("Time (s)")
    plt.ylabel("EEG amplitude")

    plt.title(
        f"Scalp EEG Reconstruction "
        f"| Channel {channel_idx}"
    )

    plt.legend()
    plt.tight_layout()

    plt.savefig(
        output_path,
        dpi=300,
    )

    plt.close()


def plot_psd(
    true_signal,
    predicted_signal,
    channel_idx,
    output_path,
):

    freqs_true, psd_true = compute_psd(
        true_signal,
        FS,
    )

    freqs_pred, psd_pred = compute_psd(
        predicted_signal,
        FS,
    )

    plt.figure(
        figsize=(8, 4)
    )

    plt.plot(
        freqs_true,
        10 * np.log10(
            np.maximum(psd_true, 1e-12)
        ),
        label="Ground Truth",
    )

    plt.plot(
        freqs_pred,
        10 * np.log10(
            np.maximum(psd_pred, 1e-12)
        ),
        label="Reconstruction",
        alpha=0.8,
    )

    plt.xlabel("Frequency (Hz)")
    plt.ylabel("PSD (dB)")

    plt.title(
        f"PSD Comparison "
        f"| Channel {channel_idx}"
    )

    plt.legend()
    plt.tight_layout()

    plt.savefig(
        output_path,
        dpi=300,
    )

    plt.close()


# ============================================================
# MAIN
# ============================================================

@torch.no_grad()
def main():

    set_seed(SEED)

    device = torch.device(
        "cuda" if torch.cuda.is_available()
        else "cpu"
    )

    print("Device:", device)

    model, checkpoint = load_checkpoint(
        FOLD,
        device,
    )

    split = checkpoint["split"]
    config = checkpoint["config"]
    stats = checkpoint["stats"]

    test_subject_id = int(
        split["test"][0]
    )

    print(
        f"Fold: {FOLD} | "
        f"Test subject: {test_subject_id}"
    )

    # --------------------------------------------------------
    # Load one window
    # --------------------------------------------------------

    batch = get_test_window(
        test_subject_id,
        config,
        WINDOW_INDEX,
    )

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

    # --------------------------------------------------------
    # Inference
    # --------------------------------------------------------

    prediction = model(
        x,
        input_mask,
    )

    # --------------------------------------------------------
    # Inverse normalization
    # --------------------------------------------------------

    target_raw = inverse_normalize_scalp(
        target,
        stats,
    )

    prediction_raw = inverse_normalize_scalp(
        prediction,
        stats,
    )

    target_raw = target_raw.cpu().numpy()[0]
    prediction_raw = (
        prediction_raw.cpu().numpy()[0]
    )

    target_mask_np = (
        target_mask.cpu().numpy()[0]
    )

    # --------------------------------------------------------
    # Select channel
    # --------------------------------------------------------

    if not (
        0 <= CHANNEL_INDEX
        < target_raw.shape[0]
    ):

        raise IndexError(
            "Invalid channel index."
        )

    true_signal = (
        target_raw[CHANNEL_INDEX]
    )

    predicted_signal = (
        prediction_raw[CHANNEL_INDEX]
    )

    valid = (
        target_mask_np[CHANNEL_INDEX]
    )

    # --------------------------------------------------------
    # Handle missing target samples for visualization.
    # --------------------------------------------------------

    true_signal_plot = true_signal.copy()

    true_signal_plot[~valid] = np.nan

    # --------------------------------------------------------
    # Save plots
    # --------------------------------------------------------

    prefix = (
        f"fold_{FOLD:02d}"
        f"_subject_{test_subject_id}"
        f"_window_{WINDOW_INDEX}"
        f"_channel_{CHANNEL_INDEX}"
    )

    waveform_path = (
        FIGURE_DIR
        / f"{prefix}_waveform.png"
    )

    psd_path = (
        FIGURE_DIR
        / f"{prefix}_psd.png"
    )

    plot_waveform(
        true_signal_plot,
        predicted_signal,
        CHANNEL_INDEX,
        waveform_path,
    )

    # PSD only on fully observed windows.
    if valid.all():

        plot_psd(
            true_signal,
            predicted_signal,
            CHANNEL_INDEX,
            psd_path,
        )

        print(
            "PSD saved:",
            psd_path,
        )

    else:

        print(
            "Target channel contains missing samples. "
            "PSD comparison skipped."
        )

    print(
        "Waveform saved:",
        waveform_path,
    )


if __name__ == "__main__":
    main()