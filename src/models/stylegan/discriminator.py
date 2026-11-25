"""Discriminateur StyleGAN2 a blocs residuels et conditionnement par projection.

Deux differences majeures avec le discriminateur de la baseline cGAN, et toutes
deux repondent a un probleme constate sur celle-ci.

**Les blocs sont residuels.** La baseline nous a appris, mesure a l'appui, qu'une
pile convolutive sans chemin direct attenue le signal etage apres etage. Ici
chaque bloc additionne sa sortie a une projection de son entree, donc le signal
et le gradient disposent toujours d'une voie courte. C'est aussi ce qui rend la
normalisation spectrale utilisable dans SNGAN alors qu'elle etouffait notre pile
simple.

**Le conditionnement se fait par projection, pas par concatenation.** Sur la
baseline, concatener 48 valeurs de condition a un vecteur de features en
laissait peser une fraction negligeable, et le discriminateur pouvait l'ignorer.
Ici la tete produit un vecteur de meme dimension que l'attribut projete, et le
logit est leur produit scalaire. La condition n'est plus une entree parmi
d'autres : elle choisit la direction dans laquelle la sortie est lue. Un couple
(image, attributs) incoherent produit mecaniquement un score faible, sans que le
reseau ait le choix de s'en desinteresser.

Le canal d'ecart-type intra-lot ajoute avant la tete est la parade explicite a
l'effondrement de mode, celui-la meme qui a detruit notre premiere tentative.
"""

from __future__ import annotations

import math

import torch
from torch import nn

from src.models.stylegan.generator import channel_plan
from src.models.stylegan.layers import (
    EqualizedConv2d,
    EqualizedLinear,
    MinibatchStdDev,
)
from src.models.stylegan.mapping import ConditionEmbedding


class DiscriminatorBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.conv0 = EqualizedConv2d(in_channels, in_channels, 3, activation=True)
        self.conv1 = EqualizedConv2d(
            in_channels, out_channels, 3, down=2, activation=True
        )
        self.skip = EqualizedConv2d(
            in_channels, out_channels, 1, bias=False, down=2
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = self.skip(x)
        x = self.conv1(self.conv0(x))
        # Additionner deux chemins double la variance : le facteur la ramene a 1.
        return (x + residual) * (1.0 / math.sqrt(2))


class Discriminator(nn.Module):
    def __init__(
        self,
        res: int = 128,
        embedding_dim: int = 64,
        cmap_dim: int = 512,
        channel_base: int = 16384,
        channel_max: int = 512,
        mbstd_group: int = 4,
    ) -> None:
        super().__init__()
        self.res = res
        self.cmap_dim = cmap_dim
        channels = channel_plan(res, channel_base, channel_max)
        resolutions = sorted(channels, reverse=True)

        self.from_rgb = EqualizedConv2d(3, channels[res], 1, activation=True)

        blocks: list[nn.Module] = []
        for resolution in resolutions[:-1]:
            blocks.append(
                DiscriminatorBlock(channels[resolution], channels[resolution // 2])
            )
        self.blocks = nn.Sequential(*blocks)

        final_channels = channels[4]
        self.mbstd = MinibatchStdDev(group_size=mbstd_group)
        self.conv_out = EqualizedConv2d(
            final_channels + 1, final_channels, 3, activation=True
        )
        self.fc = EqualizedLinear(
            final_channels * 4 * 4, final_channels, activation="lrelu"
        )
        self.out = EqualizedLinear(final_channels, cmap_dim)
        self.condition = ConditionEmbedding(embedding_dim, output_dim=cmap_dim)

    def forward(
        self,
        images: torch.Tensor,
        age_id: torch.Tensor,
        gender_id: torch.Tensor,
        group_id: torch.Tensor,
    ) -> torch.Tensor:
        x = self.blocks(self.from_rgb(images))
        x = self.conv_out(self.mbstd(x))
        x = self.fc(x.flatten(1))
        x = self.out(x)

        cmap = self.condition(age_id, gender_id, group_id)
        return (x * cmap).sum(dim=1, keepdim=True) / math.sqrt(self.cmap_dim)
