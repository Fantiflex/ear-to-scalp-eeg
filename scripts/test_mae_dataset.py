
"""Test the metadata-driven EAR-SAAD dataset."""

from collections import defaultdict

import torch

from eeg_reconstruction.data.mae_data_processing import (
    EarSAADNumpyDataset,
)


def main():
    data_dir = "data/processed/numpy"

    dataset = EarSAADNumpyDataset(
        data_dir=data_dir,
        subject_ids=None,
        window_seconds=4.0,
        stride_seconds=4.0,
    )

    print("=" * 60)
    print("DATASET SUMMARY")
    print("=" * 60)

    print(f"Total windows: {len(dataset)}")
    print(f"Sampling rate: {dataset.fs} Hz")
    print(f"Window size: {dataset.window_size}")
    print(f"Window duration: {dataset.window_seconds} sec")
    print(f"Stride: {dataset.stride_seconds} sec")

    # Count windows by subject and trial.
    counts = defaultdict(int)

    for sample in dataset.samples:
        _, subject_id, trial_idx, _, _, _ = sample
        counts[(subject_id, trial_idx + 1)] += 1

    print("\nWindows by subject:")

    subject_counts = defaultdict(int)
    for (subject_id, trial_id), count in counts.items():
        subject_counts[subject_id] += count

    for subject_id in sorted(subject_counts):
        print(
            f"Subject {subject_id:02d}: "
            f"{subject_counts[subject_id]} windows"
        )

    print("\nWindows by trial:")
    for (subject_id, trial_id), count in sorted(counts.items()):
        print(
            f"Subject {subject_id:02d}, "
            f"Trial {trial_id:02d}: {count}"
        )

    # Inspect a sample.
    sample = dataset[0]

    print("\nFirst sample:")
    for key, value in sample.items():
        if isinstance(value, torch.Tensor):
            print(
                f"{key}: shape={tuple(value.shape)}, "
                f"dtype={value.dtype}"
            )
        else:
            print(f"{key}: {value}")

    # Verify expected dimensions.
    assert sample["around_ear"].shape == (
        19,
        dataset.window_size,
    )

    assert sample["scalp"].shape == (
        29,
        dataset.window_size,
    )

    assert sample["around_ear_observed_mask"].shape == (
        19,
        dataset.window_size,
    )

    assert sample["scalp_observed_mask"].shape == (
        29,
        dataset.window_size,
    )

    # Check finite values after zero-fill.
    for key in ("around_ear", "scalp"):
        assert torch.isfinite(sample[key]).all(), (
            f"Non-finite values found in {key}"
        )

    # Check mask dtype.
    for key in (
        "around_ear_observed_mask",
        "scalp_observed_mask",
        "target_mask",
    ):
        assert sample[key].dtype == torch.bool

    # Check missingness.
    around_mask = sample["around_ear_observed_mask"]
    scalp_mask = sample["scalp_observed_mask"]

    print("\nFirst sample missingness:")
    print(
        f"Around-ear observed: "
        f"{around_mask.float().mean().item():.2%}"
    )
    print(
        f"Scalp observed: "
        f"{scalp_mask.float().mean().item():.2%}"
    )

    print("\nDataset test passed!")


if __name__ == "__main__":
    main()
