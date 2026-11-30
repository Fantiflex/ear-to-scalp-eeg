"""Around-ear EEG to scalp EEG reconstruction model."""

import torch
import torch.nn as nn


class ResidualTemporalBlock(nn.Module):
    """Residual temporal convolution block."""

    def __init__(
        self,
        channels: int,
        kernel_size: int = 5,
        dilation: int = 1,
        dropout: float = 0.1,
    ):
        super().__init__()

        padding = dilation * (kernel_size - 1) // 2

        self.conv1 = nn.Conv1d(
            channels,
            channels,
            kernel_size=kernel_size,
            padding=padding,
            dilation=dilation,
        )

        self.norm1 = nn.BatchNorm1d(channels)

        self.conv2 = nn.Conv1d(
            channels,
            channels,
            kernel_size=kernel_size,
            padding=padding,
            dilation=dilation,
        )

        self.norm2 = nn.BatchNorm1d(channels)

        self.activation = nn.GELU()
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):

        residual = x

        x = self.conv1(x)
        x = self.norm1(x)
        x = self.activation(x)
        x = self.dropout(x)

        x = self.conv2(x)
        x = self.norm2(x)

        x = x + residual
        x = self.activation(x)

        return x


class EarToScalpCNN(nn.Module):
    """Reconstruct 29-channel scalp EEG from around-ear EEG."""

    def __init__(
        self,
        n_input_channels: int = 19,
        n_output_channels: int = 29,
        hidden_channels: int = 128,
        kernel_size: int = 5,
        dropout: float = 0.1,
    ):
        super().__init__()

        # Signal + observed mask.
        input_channels = n_input_channels * 2

        self.input_projection = nn.Sequential(
            nn.Conv1d(
                input_channels,
                hidden_channels,
                kernel_size=kernel_size,
                padding=kernel_size // 2,
            ),
            nn.BatchNorm1d(hidden_channels),
            nn.GELU(),
        )

        self.blocks = nn.Sequential(
            ResidualTemporalBlock(
                hidden_channels,
                kernel_size,
                dilation=1,
                dropout=dropout,
            ),
            ResidualTemporalBlock(
                hidden_channels,
                kernel_size,
                dilation=2,
                dropout=dropout,
            ),
            ResidualTemporalBlock(
                hidden_channels,
                kernel_size,
                dilation=4,
                dropout=dropout,
            ),
            ResidualTemporalBlock(
                hidden_channels,
                kernel_size,
                dilation=8,
                dropout=dropout,
            ),
        )

        self.output_projection = nn.Sequential(
            nn.Conv1d(
                hidden_channels,
                hidden_channels,
                kernel_size=3,
                padding=1,
            ),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Conv1d(
                hidden_channels,
                n_output_channels,
                kernel_size=1,
            ),
        )

    def forward(
        self,
        around_ear,
        observed_mask,
    ):
        """
        Parameters
        ----------
        around_ear : torch.Tensor
            Zero-filled around-ear EEG, (B, 19, T).

        observed_mask : torch.Tensor
            Boolean mask, (B, 19, T).

        Returns
        -------
        torch.Tensor
            Predicted scalp EEG, (B, 29, T).
        """

        if around_ear.ndim != 3:
            raise ValueError(
                "around_ear must have shape (B, C, T)"
            )

        if observed_mask.shape != around_ear.shape:
            raise ValueError(
                "observed_mask must match around_ear shape"
            )

        if not torch.isfinite(around_ear).all():
            raise ValueError(
                "around_ear contains non-finite values"
            )

        observed_mask = observed_mask.to(
            dtype=around_ear.dtype
        )

        # Explicitly zero out unobserved values.
        around_ear = around_ear * observed_mask

        x = torch.cat(
            [around_ear, observed_mask],
            dim=1,
        )

        x = self.input_projection(x)
        x = self.blocks(x)
        prediction = self.output_projection(x)

        return prediction