"""Generateur de la baseline cGAN : bruit + attributs -> visage 128x128.

Le vecteur latent porte l'identite, la condition porte les attributs a
respecter. Les deux sont concatenes puis projetes sur une carte 4x4 a 1024
canaux, que cinq etages successifs doublent jusqu'a 128x128.

Choix technique : les etages agrandissent par interpolation au plus proche
voisin suivie d'une convolution 3x3, et non par convolution transposee. Une
convolution transposee de noyau 4 et de pas 2 ne recouvre pas uniformement sa
sortie, ce qui imprime un damier regulier tres visible sur les visages generes.
Le surcout de l'interpolation est negligeable a cette resolution.

La sortie passe par une ``Tanh``, donc vit dans [-1, 1], exactement l'intervalle
dans lequel la Phase 1 normalise les images reelles. Sans cette correspondance
le discriminateur separerait vrai et faux sur la seule echelle des valeurs,
sans jamais regarder le contenu de l'image.
"""

from __future__ import annotations

import math

import torch
from torch import nn

from src.models.cgan.conditioning import ConditionEncoder

MIN_CHANNELS = 32


def dcgan_init(module: nn.Module) -> None:
    """Initialisation gaussienne etroite de la recette DCGAN."""
    if isinstance(module, (nn.Conv2d, nn.Linear)):
        nn.init.normal_(module.weight, 0.0, 0.02)
        if module.bias is not None:
            nn.init.zeros_(module.bias)
    elif isinstance(module, nn.BatchNorm2d):
        nn.init.normal_(module.weight, 1.0, 0.02)
        nn.init.zeros_(module.bias)


class UpBlock(nn.Module):
    """Double la resolution et reduit le nombre de canaux."""

    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="nearest"),
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class Generator(nn.Module):
    def __init__(
        self,
        z_dim: int = 128,
        embedding_dim: int = 16,
        base_channels: int = 1024,
        res: int = 128,
    ) -> None:
        super().__init__()
        if res < 8 or res & (res - 1):
            raise ValueError("res doit etre une puissance de 2 >= 8, recu {}".format(res))

        self.z_dim = z_dim
        self.res = res
        self.base_channels = base_channels
        self.condition = ConditionEncoder(embedding_dim)

        num_up = int(math.log2(res // 4))
        channels = [max(base_channels // 2**i, MIN_CHANNELS) for i in range(num_up + 1)]

        self.project = nn.Linear(z_dim + self.condition.output_dim, base_channels * 4 * 4)
        self.norm0 = nn.BatchNorm2d(base_channels)
        self.activation0 = nn.ReLU(inplace=True)
        self.blocks = nn.Sequential(
            *[UpBlock(channels[i], channels[i + 1]) for i in range(num_up)]
        )
        self.to_rgb = nn.Conv2d(channels[-1], 3, kernel_size=3, padding=1)

        self.apply(dcgan_init)

    def sample_z(self, batch_size: int, device: torch.device | str) -> torch.Tensor:
        return torch.randn(batch_size, self.z_dim, device=device)

    def forward(
        self,
        z: torch.Tensor,
        age_id: torch.Tensor,
        gender_id: torch.Tensor,
        group_id: torch.Tensor,
    ) -> torch.Tensor:
        condition = self.condition(age_id, gender_id, group_id)
        x = self.project(torch.cat([z, condition], dim=1))
        x = x.view(-1, self.base_channels, 4, 4)
        x = self.activation0(self.norm0(x))
        x = self.blocks(x)
        return torch.tanh(self.to_rgb(x))
