"""In-ear channel mapping + frozen pretrained scalp MAE."""
import torch
from torch import nn


class InEarMAELinearMapping(nn.Module):
    """Map 12 in-ear channels to 29 scalp channels, then use a pretrained MAE.

    Input x/mask: (B, 12, T). Output: (B, 29, T).
    The 12 signals and their observation masks are concatenated before the
    pointwise linear channel mapping. Pretrained MAE parameters are frozen.
    """
    def __init__(self, pretrained_mae):
        super().__init__()
        self.channel_mapping = nn.Linear(24, 29)
        self.mae = pretrained_mae
        for p in self.mae.parameters():
            p.requires_grad = False
        self.mae.eval()

    def train(self, mode=True):
        super().train(mode)
        # Keep the pretrained MAE frozen and in eval mode (dropout disabled).
        self.mae.eval()
        return self

    def forward(self, in_ear, in_ear_observed_mask):
        if in_ear.ndim != 3 or in_ear.shape[1] != 12:
            raise ValueError(f"Expected in-ear shape (B,12,T), got {tuple(in_ear.shape)}")
        if in_ear_observed_mask.shape != in_ear.shape:
            raise ValueError("in_ear_observed_mask must match in-ear shape")
        in_ear_observed_mask = in_ear_observed_mask.bool()
        in_ear = torch.where(in_ear_observed_mask, in_ear, torch.zeros_like(in_ear))
        # (B,C,T) -> (B,T,C), append observation indicators, map 24 -> 29.
        features = torch.cat([in_ear, in_ear_observed_mask.to(in_ear.dtype)], dim=1)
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
