"""Around-ear channel mapping + frozen pretrained scalp MAE."""
import torch
from torch import nn


class AroundEarMAELinearMapping(nn.Module):
    """Map 19 around-ear channels to 29 scalp channels, then use a pretrained MAE.

    Input x/mask: (B, 19, T). Output: (B, 29, T).
    The 19 signals and their observation masks are concatenated before the
    pointwise linear channel mapping. Pretrained MAE parameters are frozen.
    """
    def __init__(self, pretrained_mae):
        super().__init__()
        self.channel_mapping = nn.Linear(38, 29)
        self.mae = pretrained_mae
        for p in self.mae.parameters():
            p.requires_grad = False
        self.mae.eval()

    def train(self, mode=True):
        super().train(mode)
        # Keep the pretrained MAE frozen and in eval mode (dropout disabled).
        self.mae.eval()
        return self

    def forward(self, ear, ear_observed_mask):
        if ear.ndim != 3 or ear.shape[1] != 19:
            raise ValueError(f"Expected ear shape (B,19,T), got {tuple(ear.shape)}")
        if ear_observed_mask.shape != ear.shape:
            raise ValueError("ear_observed_mask must match ear shape")
        ear_observed_mask = ear_observed_mask.bool()
        ear = torch.where(ear_observed_mask, ear, torch.zeros_like(ear))
        # (B,C,T) -> (B,T,C), append observation indicators, map 38 -> 29.
        features = torch.cat([ear, ear_observed_mask.to(ear.dtype)], dim=1)
        mapped = self.channel_mapping(features.transpose(1, 2)).transpose(1, 2)

        B, C, T = mapped.shape
        patch_size = self.mae.patch_size
        if T % patch_size:
            raise ValueError(f"T={T} must be divisible by patch_size={patch_size}")
        P = T // patch_size
        if P > self.mae.max_patches:
            raise ValueError(f"P={P} exceeds MAE max_patches={self.mae.max_patches}")

        patches = mapped.reshape(B, C, P, patch_size)
        # The mapped signal is treated as fully observed scalp-like input.
        obs_patches = torch.ones_like(patches)
        tokens = self.mae.patch_embed(patches)
        tokens = tokens + self.mae.observed_embed(obs_patches)
        tokens = tokens + self.mae.channel_embed + self.mae.temporal_embed[:, :, :P, :]
        tokens = tokens.reshape(B, C * P, self.mae.d_model)
        tokens = self.mae.encoder(tokens)
        tokens = self.mae.norm(tokens)
        pred_patches = self.mae.reconstruction_head(tokens).reshape(B, C, P, patch_size)
        return pred_patches.reshape(B, C, T)
