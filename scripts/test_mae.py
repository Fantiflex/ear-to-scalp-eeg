"""Smoke test for missing-data-aware ScalpMAE."""

import torch

from eeg_reconstruction.models.mae import (
    ScalpMAE,
    masked_patch_mse,
)


def main():
    torch.manual_seed(42)

    B = 4
    C = 29
    T = 80

    x = torch.randn(B, C, T)

    # Simulate missing samples.
    observed_mask = torch.rand(B, C, T) > 0.1

    x = torch.where(
        observed_mask,
        x,
        torch.zeros_like(x),
    )

    model = ScalpMAE(
        n_channels=29,
        patch_size=10,
        d_model=128,
        nhead=4,
        num_layers=4,
        dim_feedforward=256,
        mask_ratio=0.75,
    )

    prediction, patch_mask = model(
        x,
        observed_mask,
    )

    loss = masked_patch_mse(
        prediction=prediction,
        target=x,
        patch_mask=patch_mask,
        observed_mask=observed_mask,
    )

    print("Prediction shape:", prediction.shape)
    print("Patch mask shape:", patch_mask.shape)
    print("Masked patches:", patch_mask.sum().item())
    print("Loss:", loss.item())

    assert prediction.shape == (B, C, T)
    assert patch_mask.shape == (B, C, 8)
    assert torch.isfinite(prediction).all()
    assert torch.isfinite(loss)

    loss.backward()

    print("Backward pass passed!")
    print("MAE smoke test passed!")


if __name__ == "__main__":
    main()