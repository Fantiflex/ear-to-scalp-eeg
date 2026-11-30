import numpy as np
from pathlib import Path

DATA_DIR = Path("data/numpy")

SCALP_INDICES = np.arange(0, 29)

files = sorted(DATA_DIR.glob("subject_*.npy"))

print("Found files:", len(files))

for file in files:
    data = np.load(file)

    scalp = data[:, SCALP_INDICES]

    nan_count = np.isnan(scalp).sum()
    inf_count = np.isinf(scalp).sum()

    print(f"\n{file.name}")
    print("Shape:", data.shape)
    print("NaN:", nan_count)
    print("Inf:", inf_count)
    print("Finite:", np.isfinite(scalp).sum())


    for ch in range(scalp.shape[1]):
        nan_count = np.isnan(scalp[:, ch]).sum()
        nan_pct = nan_count / len(scalp) * 100

        print(
            f"Channel {ch}: "
            f"NaN={nan_count}, "
            f"NaN%={nan_pct:.2f}%"
        )