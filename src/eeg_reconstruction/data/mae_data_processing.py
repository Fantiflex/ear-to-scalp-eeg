
"""Metadata-driven EAR-SAAD EEG window dataset."""

from functools import lru_cache
from pathlib import Path
import json

import numpy as np
import torch
from torch.utils.data import Dataset

from eeg_reconstruction.data.quality import is_valid_eeg_window


@lru_cache(maxsize=15)
def _load_numpy(path):
    """Memory-map a subject recording."""
    return np.load(path, mmap_mode="r", allow_pickle=False)


class EarSAADNumpyDataset(Dataset):
    """Trial-aware dataset for around-ear to scalp EEG reconstruction.

    Each sample contains:
        around_ear: (19, T)
        scalp: (29, T)
        around_ear_observed_mask: (19, T)
        scalp_observed_mask: (29, T)
        target_mask: (29, T)

    Missing and non-finite values are zero-filled, while their
    original observation status is preserved in masks.
    """

    def __init__(
        self,
        data_dir="data/processed/numpy",
        subject_ids=None,
        window_seconds=4.0,
        stride_seconds=4.0,
        min_valid_fraction=0.0,
    ):
        self.data_dir = Path(data_dir)
        self.samples = []
        self.metadata = {}
        self.fs = None

        if window_seconds <= 0 or stride_seconds <= 0:
            raise ValueError("Window and stride must be positive")

        if not 0.0 <= min_valid_fraction <= 1.0:
            raise ValueError("min_valid_fraction must be in [0, 1]")

        # Find metadata files.
        if subject_ids is None:
            files = sorted(self.data_dir.glob("subject_*.json"))
        else:
            ids = sorted({int(s) for s in subject_ids})
            files = [
                self.data_dir / f"subject_{s:02d}.json"
                for s in ids
            ]

        if not files:
            raise FileNotFoundError(
                f"No subject metadata found in {self.data_dir}"
            )

        for metadata_path in files:
            if not metadata_path.is_file():
                raise FileNotFoundError(metadata_path)

            meta = json.loads(metadata_path.read_text())
            subject_id = int(meta["subject_id"])
            fs = float(meta["fs"])

            if self.fs is None:
                self.fs = fs
            elif not np.isclose(self.fs, fs):
                raise ValueError(
                    f"Inconsistent sampling rates: "
                    f"{self.fs} vs {fs} (subject {subject_id})"
                )

            signal_path = self.data_dir / (
                f"subject_{subject_id:02d}.npy"
            )

            if not signal_path.is_file():
                raise FileNotFoundError(signal_path)

            signal = _load_numpy(str(signal_path))

            if signal.ndim != 2:
                raise ValueError(
                    f"Expected 2D recording for subject {subject_id}, "
                    f"got shape {signal.shape}"
                )

            offsets = meta["trial_offsets"]
            indices = meta["indices"]

            for modality in ("around_ear", "scalp"):
                if modality not in indices:
                    raise KeyError(
                        f"Missing channel indices for {modality} "
                        f"in subject {subject_id}"
                    )

            around_indices = np.asarray(
                indices["around_ear"], dtype=int
            )
            scalp_indices = np.asarray(
                indices["scalp"], dtype=int
            )

            if len(around_indices) != 19:
                raise ValueError(
                    f"Subject {subject_id}: expected 19 around-ear "
                    f"channels, got {len(around_indices)}"
                )

            if len(scalp_indices) != 29:
                raise ValueError(
                    f"Subject {subject_id}: expected 29 scalp "
                    f"channels, got {len(scalp_indices)}"
                )

            if (
                np.any(around_indices < 0)
                or np.any(scalp_indices < 0)
                or np.any(around_indices >= signal.shape[1])
                or np.any(scalp_indices >= signal.shape[1])
            ):
                raise IndexError(
                    f"Channel index out of bounds for subject "
                    f"{subject_id}"
                )

            self.metadata[subject_id] = meta

            window_size = round(window_seconds * fs)
            stride_size = round(stride_seconds * fs)

            # Each trial is processed independently.
            for trial_idx in range(len(offsets) - 1):
                trial_start = int(offsets[trial_idx])
                trial_end = int(offsets[trial_idx + 1])

                if trial_end > signal.shape[0] or trial_start < 0:
                    raise ValueError(
                        f"Invalid trial offsets for subject "
                        f"{subject_id}, trial {trial_idx + 1}"
                    )

                window_idx = 0

                for start in range(
                    trial_start,
                    trial_end - window_size + 1,
                    stride_size,
                ):
                    end = start + window_size

                    # Match teammate's known QC exclusion.
                    if not is_valid_eeg_window(
                        subject_id=subject_id,
                        trial_id=trial_idx + 1,
                        window_idx=window_idx,
                    ):
                        window_idx += 1
                        continue

                    # Optional sample-level QC based on the
                    # proportion of observed scalp/around-ear values.
                    if min_valid_fraction > 0:
                        window = signal[start:end, :]

                        around = window[:, around_indices]
                        scalp = window[:, scalp_indices]

                        around_fraction = np.isfinite(around).mean()
                        scalp_fraction = np.isfinite(scalp).mean()

                        if (
                            around_fraction < min_valid_fraction
                            or scalp_fraction < min_valid_fraction
                        ):
                            window_idx += 1
                            continue

                    self.samples.append(
                        (
                            str(signal_path),
                            subject_id,
                            trial_idx,
                            start,
                            window_size,
                            window_idx,
                        )
                    )

                    window_idx += 1

        if len(self.samples) == 0:
            raise ValueError("Dataset contains no valid windows")

        self.window_seconds = window_seconds
        self.stride_seconds = stride_seconds
        self.window_size = round(window_seconds * self.fs)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        (
            path,
            subject_id,
            trial_idx,
            start,
            size,
            window_idx,
        ) = self.samples[idx]

        signals = _load_numpy(path)
        window = signals[start : start + size, :]

        meta = self.metadata[subject_id]
        indices = meta["indices"]

        result = {}

        for modality in ("around_ear", "scalp"):
            channel_indices = np.asarray(
                indices[modality], dtype=int
            )

            # (T, C) -> (C, T)
            signal = window[:, channel_indices].T.copy()

            # Preserve observed status before zero filling.
            observed = np.isfinite(signal)

            clean = np.where(
                observed,
                signal,
                0.0,
            ).astype(np.float32)

            mask = torch.from_numpy(observed.copy())

            result[modality] = torch.from_numpy(clean)
            result[f"{modality}_observed_mask"] = mask

        # Legacy target mask key used by teammate's training code.
        result["target_mask"] = (
            result["scalp_observed_mask"].clone()
        )

        trial_start = int(
            meta["trial_offsets"][trial_idx]
        )

        result["subject_id"] = subject_id
        result["trial_id"] = trial_idx + 1
        result["window_idx"] = window_idx
        result["start_sample"] = start - trial_start

        return result
