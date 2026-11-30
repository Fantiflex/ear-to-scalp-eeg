"""Summarize Stage 1 and Stage 2 test results."""

from pathlib import Path

import pandas as pd


# ============================================================
# CONFIG
# ============================================================

STAGE1_DIR = Path("outputs/stage1_mae")
STAGE2_DIR = Path("outputs/stage2")

OUTPUT_DIR = Path("outputs/comparison")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# LOAD
# ============================================================

def load_results(path, stage_name):

    if not path.exists():

        print(f"Missing results: {path}")
        return None

    df = pd.read_csv(path)

    df["stage"] = stage_name

    return df


# ============================================================
# MAIN
# ============================================================

def main():

    stage1 = load_results(
        STAGE1_DIR / "test_results.csv",
        "Stage1_MAE",
    )

    stage2 = load_results(
        STAGE2_DIR / "test_results.csv",
        "Stage2_EarToScalp",
    )

    if stage1 is None and stage2 is None:

        raise FileNotFoundError(
            "Neither Stage 1 nor Stage 2 results exist."
        )

    results = []

    if stage1 is not None:

        results.append(stage1)

    if stage2 is not None:

        results.append(stage2)

    combined = pd.concat(
        results,
        ignore_index=True,
    )

    combined.to_csv(
        OUTPUT_DIR / "combined_test_results.csv",
        index=False,
    )

    # --------------------------------------------------------
    # Stage-wise summary
    # --------------------------------------------------------

    metrics = [
        "mse",
        "mae",
        "pearson",
    ]

    available_metrics = [
        metric
        for metric in metrics
        if metric in combined.columns
    ]

    summary = (
        combined.groupby("stage")[available_metrics]
        .agg(["mean", "std"])
    )

    summary.to_csv(
        OUTPUT_DIR / "stage_summary.csv"
    )

    # --------------------------------------------------------
    # Fold-wise comparison
    # --------------------------------------------------------

    fold_table = combined[
        [
            "stage",
            "fold",
            "test_subject_id",
            *available_metrics,
        ]
    ]

    fold_table.to_csv(
        OUTPUT_DIR / "fold_comparison.csv",
        index=False,
    )

    # --------------------------------------------------------
    # Print
    # --------------------------------------------------------

    print("\n" + "=" * 70)
    print("TEST RESULTS")
    print("=" * 70)

    print(combined)

    print("\n" + "=" * 70)
    print("STAGE SUMMARY")
    print("=" * 70)

    print(summary)

    print("\nSaved to:", OUTPUT_DIR)


if __name__ == "__main__":
    main()