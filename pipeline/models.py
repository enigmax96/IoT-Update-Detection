"""Lightweight model definitions for the FL pipeline."""

from __future__ import annotations

import torch
import torch.nn as nn


class TabularAutoencoder(nn.Module):
    """Configurable symmetric MLP autoencoder for tabular anomaly detection."""

    def __init__(
        self,
        input_dim: int,
        hidden_dims: list | None = None,
        latent_dim: int | None = None,
        dropout: float = 0.0,
        output_mode: str = "reconstruct_all",
    ):
        super().__init__()
        hidden_dims = hidden_dims or [256, 128]
        hidden_dims = [int(h) for h in hidden_dims if int(h) > 0]
        if not hidden_dims:
            raise ValueError("hidden_dims must contain at least one positive integer.")
        latent_dim = int(latent_dim) if latent_dim is not None else hidden_dims[-1]
        if latent_dim <= 0:
            raise ValueError("latent_dim must be > 0.")
        self.output_mode = output_mode
        self.loss_train = nn.MSELoss(reduction="mean")
        self.loss_score = nn.MSELoss(reduction="none")

        enc_layers = []
        prev = input_dim
        for h in hidden_dims:
            enc_layers.append(nn.Linear(prev, h))
            enc_layers.append(nn.ReLU())
            if dropout > 0.0:
                enc_layers.append(nn.Dropout(dropout))
            prev = h
        enc_layers.append(nn.Linear(prev, latent_dim))
        self.encoder = nn.Sequential(*enc_layers)

        dec_layers = []
        prev = latent_dim
        for h in reversed(hidden_dims):
            dec_layers.append(nn.Linear(prev, h))
            dec_layers.append(nn.ReLU())
            if dropout > 0.0:
                dec_layers.append(nn.Dropout(dropout))
            prev = h
        dec_layers.append(nn.Linear(prev, input_dim))
        self.decoder = nn.Sequential(*dec_layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.encoder(x)
        return self.decoder(z)

    def compute_loss(self, batch) -> torch.Tensor:
        """Compute loss mirroring ML BaseModel for reconstruct_all."""
        if self.output_mode != "reconstruct_all":
            raise ValueError(f"Unsupported output_mode '{self.output_mode}' for TabularAutoencoder.")
        if isinstance(batch, torch.Tensor):
            input_x = batch
            target_x = batch
        else:
            input_x = batch[0]
            if len(batch) > 1 and isinstance(batch[1], torch.Tensor) and batch[1].shape == input_x.shape:
                target_x = batch[1]
            else:
                target_x = input_x
        pred = self(input_x)
        return self.loss_train(pred, target_x)

    @torch.no_grad()
    def compute_anomaly_score(self, batch) -> torch.Tensor:
        """Return a 1-D anomaly score per sample (higher = more anomalous)."""
        if self.output_mode != "reconstruct_all":
            raise ValueError(f"Unsupported output_mode '{self.output_mode}' for TabularAutoencoder.")
        if isinstance(batch, torch.Tensor):
            input_x = batch
            target_x = batch
        else:
            input_x = batch[0]
            if len(batch) > 1 and isinstance(batch[1], torch.Tensor) and batch[1].shape == input_x.shape:
                target_x = batch[1]
            else:
                target_x = input_x
        pred = self(input_x)
        err = self.loss_score(pred, target_x)
        dims = tuple(range(1, err.ndim))
        return err.mean(dim=dims)
