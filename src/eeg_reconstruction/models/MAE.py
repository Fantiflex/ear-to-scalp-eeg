"""Missing-data-aware Scalp Masked Autoencoder."""

import torch
from torch import nn


class ScalpMAE(nn.Module):
    """Masked autoencoder for scalp EEG reconstruction.

    Input:
        x: (B, C, T)
        observed_mask: (B, C, T), True for observed samples

    Output:
        reconstruction: (B, C, T)
        patch_mask: (B, C, P), True for masked patches
    """

    def __init__(
        self,
        n_channels=29,
        patch_size=10,
        d_model=128,
        nhead=4,
        num_layers=4,
        dim_feedforward=256,
        dropout=0.1,
        mask_ratio=0.75,
    ):
        super().__init__()

        if patch_size <= 0:
            raise ValueError("patch_size must be positive")

        if not 0.0 < mask_ratio < 1.0:
            raise ValueError("mask_ratio must be between 0 and 1")

        if d_model % nhead != 0:
            raise ValueError("d_model must be divisible by nhead")

        self.n_channels = n_channels
        self.patch_size = patch_size
        self.d_model = d_model
        self.mask_ratio = mask_ratio

        # Embed EEG signal patches.
        self.patch_embed = nn.Linear(patch_size, d_model)

        # Embed the original sample-level observation pattern.
        self.observed_embed = nn.Linear(
            patch_size,
            d_model,
            bias=False,
        )

        # Channel-specific embeddings.
        self.channel_embed = nn.Parameter(
            torch.randn(1, n_channels, 1, d_model) * 0.02
        )

        # Temporal positional embeddings.
        # Initialized for 4-second windows at 20 Hz,
        # using patch_size=10 (8 temporal patches).
        self.max_patches = 128

        self.temporal_embed = nn.Parameter(
            torch.randn(1, 1, self.max_patches, d_model) * 0.02
        )

        # Learnable masked-token representation.
        self.mask_token = nn.Parameter(
            torch.zeros(1, 1, 1, d_model)
        )

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )

        self.encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_layers,
        )

        self.norm = nn.LayerNorm(d_model)

        # Reconstruct one temporal patch per token.
        self.reconstruction_head = nn.Linear(
            d_model,
            patch_size,
        )

        nn.init.normal_(self.mask_token, std=0.02)

    def _patchify(self, x):
        """Convert (B, C, T) into (B, C, P, patch_size)."""

        B, C, T = x.shape

        if T % self.patch_size != 0:
            raise ValueError(
                f"T={T} must be divisible by "
                f"patch_size={self.patch_size}"
            )

        P = T // self.patch_size

        x = x.reshape(
            B,
            C,
            P,
            self.patch_size,
        )

        return x

    def _random_patch_mask(self, B, C, P, device):
        """Generate a random mask with a fixed number of masked patches.

        True indicates a masked patch.

        Each channel within each sample is masked independently.
        """

        if P < 2:
            raise ValueError(
                "At least 2 patches are required for MAE masking"
            )

        n_masked = round(P * self.mask_ratio)

        # Ensure at least one masked and one visible patch.
        n_masked = max(1, min(n_masked, P - 1))

        noise = torch.rand(
            B,
            C,
            P,
            device=device,
        )

        indices = noise.argsort(dim=-1)

        mask = torch.zeros(
            B,
            C,
            P,
            dtype=torch.bool,
            device=device,
        )

        mask.scatter_(
            dim=-1,
            index=indices[..., :n_masked],
            value=True,
        )

        return mask

    def forward(self, x, observed_mask=None):
        """Forward pass.

        Parameters
        ----------
        x : Tensor
            Shape (B, C, T). Missing values should be zero-filled.
        observed_mask : Tensor or None
            Shape (B, C, T). True indicates original observed samples.

        Returns
        -------
        reconstruction : Tensor
            Shape (B, C, T).
        patch_mask : Tensor
            Shape (B, C, P). True indicates masked patches.
        """

        if x.ndim != 3:
            raise ValueError("Expected x with shape (B, C, T)")

        B, C, T = x.shape

        if C != self.n_channels:
            raise ValueError(
                f"Expected {self.n_channels} channels, got {C}"
            )

        if T % self.patch_size != 0:
            raise ValueError(
                f"T={T} must be divisible by patch_size="
                f"{self.patch_size}"
            )

        if not torch.isfinite(x).all():
            raise ValueError(
                "Input contains NaN or Inf. "
                "Zero-fill missing values before model input."
            )

        if observed_mask is None:
            observed_mask = torch.isfinite(x)

        if observed_mask.shape != x.shape:
            raise ValueError(
                "observed_mask must have the same shape as x"
            )

        observed_mask = observed_mask.to(
            device=x.device,
            dtype=torch.bool,
        )

        P = T // self.patch_size

        if P > self.max_patches:
            raise ValueError(
                f"Number of patches ({P}) exceeds "
                f"max_patches ({self.max_patches})"
            )

        # Convert signal and observed mask into patches.
        x_patches = self._patchify(x)

        mask_patches = self._patchify(
            observed_mask.to(dtype=x.dtype)
        )

        # Embeddings.
        signal_tokens = self.patch_embed(x_patches)

        observed_tokens = self.observed_embed(
            mask_patches
        )

        tokens = signal_tokens + observed_tokens

        tokens = (
            tokens
            + self.channel_embed
            + self.temporal_embed[:, :, :P, :]
        )

        # Randomly mask patches.
        patch_mask = self._random_patch_mask(
            B,
            C,
            P,
            x.device,
        )

        tokens = torch.where(
            patch_mask.unsqueeze(-1),
            self.mask_token.expand(B, C, P, -1),
            tokens,
        )

        # Flatten channel and temporal patch dimensions.
        tokens = tokens.reshape(
            B,
            C * P,
            self.d_model,
        )

        # Transformer encoder.
        tokens = self.encoder(tokens)
        tokens = self.norm(tokens)

        # Predict EEG patches.
        predictions = self.reconstruction_head(tokens)

        predictions = predictions.reshape(
            B,
            C,
            P,
            self.patch_size,
        )

        # Restore original temporal dimension.
        reconstruction = predictions.reshape(
            B,
            C,
            T,
        )

        return reconstruction, patch_mask


def masked_patch_mse(
    prediction,
    target,
    patch_mask,
    observed_mask,
):
    """MAE loss on masked patches and originally observed samples.

    Parameters
    ----------
    prediction : Tensor
        (B, C, T)
    target : Tensor
        (B, C, T)
    patch_mask : Tensor
        (B, C, P), True for masked patches.
    observed_mask : Tensor
        (B, C, T), True for originally observed samples.

    Returns
    -------
    Tensor
        Scalar reconstruction loss.
    """

    if prediction.shape != target.shape:
        raise ValueError(
            "Prediction and target shapes must match"
        )

    if prediction.ndim != 3:
        raise ValueError(
            "Expected prediction and target with shape (B, C, T)"
        )

    B, C, T = target.shape

    if observed_mask.shape != target.shape:
        raise ValueError(
            "observed_mask must match target shape"
        )

    if not torch.isfinite(prediction).all():
        raise ValueError(
            "Prediction contains NaN or Inf"
        )

    observed_mask = observed_mask.bool()
    observed_mask = observed_mask & torch.isfinite(target)

    P = patch_mask.shape[-1]

    if T % P != 0:
        raise ValueError(
            "Target length must be divisible by number of patches"
        )

    patch_size = T // P

    # Expand patch mask into sample-level mask.
    sample_patch_mask = patch_mask.repeat_interleave(
        patch_size,
        dim=-1,
    )

    # Only score deliberately masked and originally observed samples.
    loss_mask = sample_patch_mask & observed_mask

    if not loss_mask.any():
        raise ValueError(
            "No valid masked reconstruction targets in batch"
        )

    # Zero out invalid target locations before subtraction.
    safe_target = torch.where(
        observed_mask,
        target,
        torch.zeros_like(target),
    )

    squared_error = (
        prediction - safe_target
    ).square()

    return squared_error[loss_mask].mean()