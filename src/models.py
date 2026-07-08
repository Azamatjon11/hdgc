from __future__ import annotations

import torch
from torch import nn


class Encoder(nn.Module):
    """Convolutional encoder for 1x28x28 grayscale images."""

    def __init__(self, latent_dim: int = 32):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
        )
        self.fc = nn.Linear(128 * 4 * 4, latent_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.conv(x)
        return self.fc(torch.flatten(features, start_dim=1))


class Decoder(nn.Module):
    """Decoder that mirrors the encoder and reconstructs 1x28x28 images."""

    def __init__(self, latent_dim: int = 32):
        super().__init__()
        self.fc = nn.Linear(latent_dim, 128 * 4 * 4)
        self.deconv = nn.Sequential(
            nn.ConvTranspose2d(128, 64, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(64, 32, kernel_size=3, stride=2, padding=1, output_padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(32, 1, kernel_size=3, stride=2, padding=1, output_padding=1),
            nn.Sigmoid(),
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        x = self.fc(z).view(-1, 128, 4, 4)
        return self.deconv(x)


class SigLIPProjectionHead(nn.Module):
    """Project student latent vectors into frozen SigLIP feature space."""

    def __init__(
        self,
        latent_dim: int,
        feature_dim: int,
        hidden_dim: int = 256,
        dropout: float = 0.0,
    ):
        super().__init__()
        layers: list[nn.Module] = [
            nn.Linear(latent_dim, hidden_dim),
            nn.GELU(),
        ]
        if dropout > 0.0:
            layers.append(nn.Dropout(dropout))
        layers.append(nn.Linear(hidden_dim, feature_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.net(z)


class Autoencoder(nn.Module):
    """Encoder plus decoder wrapper."""

    def __init__(
        self,
        latent_dim: int = 32,
        siglip_feature_dim: int | None = None,
        siglip_projection_hidden_dim: int = 256,
        siglip_projection_dropout: float = 0.0,
    ):
        super().__init__()
        self.encoder = Encoder(latent_dim)
        self.decoder = Decoder(latent_dim)
        self.siglip_projection_head = (
            SigLIPProjectionHead(
                latent_dim,
                int(siglip_feature_dim),
                hidden_dim=int(siglip_projection_hidden_dim),
                dropout=float(siglip_projection_dropout),
            )
            if siglip_feature_dim is not None
            else None
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        z = self.encoder(x)
        recon = self.decoder(z)
        return recon, z

    def predict_siglip(self, z: torch.Tensor) -> torch.Tensor | None:
        if self.siglip_projection_head is None:
            return None
        return self.siglip_projection_head(z)


class ClusterHead(nn.Module):
    """Dynamic pseudo-label classifier whose output size follows HDBSCAN."""

    def __init__(self, latent_dim: int, num_clusters: int):
        super().__init__()
        if num_clusters < 1:
            raise ValueError("num_clusters must be positive")
        self.num_clusters = num_clusters
        self.net = nn.Sequential(
            nn.Linear(latent_dim, 128),
            nn.ReLU(inplace=True),
            nn.Linear(128, num_clusters),
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.net(z)
