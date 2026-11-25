"""Reseau de synthese StyleGAN2 et generateur complet.

La synthese ne part pas du bruit mais d'une constante 4x4 apprise, identique
pour toutes les images. Toute l'information d'identite et d'attributs entre par
la modulation : a chaque etage, le style issu de w regle les canaux de la
convolution. C'est ce qui donne son sens au mot « style » et permet de mélanger
deux latents a des profondeurs differentes.

Architecture dite « skip » : chaque etage produit sa propre contribution RGB,
ajoutee a la version sur-echantillonnee de l'etage precedent. L'image finale est
donc une somme de contributions a toutes les echelles, ce qui donne un chemin de
gradient court vers les couches profondes et evite le besoin d'entrainement
progressif de StyleGAN1.

Repartition des styles pour 128x128 : l'etage 4x4 en consomme deux (une
convolution et un toRGB), les cinq etages suivants en consomment trois chacun,
soit 17 au total.
"""

from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F

from src.models.stylegan.layers import Blur, ModulatedConv2d, NoiseInjection
from src.models.stylegan.mapping import MappingNetwork


def channel_plan(res: int, channel_base: int = 16384, channel_max: int = 512) -> dict[int, int]:
    """Nombre de canaux par resolution.

    channel_base = 16384 est la valeur que StyleGAN2-ADA retient
    automatiquement en dessous de 512 pixels : au-dela le modele devient
    inutilement large pour la quantite de donnees disponible.
    """
    resolutions = [2**i for i in range(2, int(math.log2(res)) + 1)]
    return {r: min(channel_base // r, channel_max) for r in resolutions}


class SynthesisBlock(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        w_dim: int,
        is_first: bool = False,
    ) -> None:
        super().__init__()
        self.is_first = is_first
        self.out_channels = out_channels

        if is_first:
            self.const = nn.Parameter(torch.randn(out_channels, 4, 4))
            self.conv0 = None
        else:
            self.conv0 = ModulatedConv2d(in_channels, out_channels, 3, w_dim, up=2)
            self.noise0 = NoiseInjection()
            self.bias0 = nn.Parameter(torch.zeros(out_channels))

        self.conv1 = ModulatedConv2d(out_channels, out_channels, 3, w_dim)
        self.noise1 = NoiseInjection()
        self.bias1 = nn.Parameter(torch.zeros(out_channels))

        self.to_rgb = ModulatedConv2d(out_channels, 3, 1, w_dim, demodulate=False)
        self.rgb_bias = nn.Parameter(torch.zeros(3))
        self.upsample_rgb = None if is_first else Blur(up=2)

        self.num_ws = 2 if is_first else 3

    @staticmethod
    def _activate(x: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
        return F.leaky_relu(x + bias.view(1, -1, 1, 1), 0.2) * math.sqrt(2)

    def forward(
        self,
        x: torch.Tensor | None,
        ws: torch.Tensor,
        rgb: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self.is_first:
            x = self.const.unsqueeze(0).repeat(ws.shape[0], 1, 1, 1)
            x = self._activate(self.noise1(self.conv1(x, ws[:, 0])), self.bias1)
            style_index = 1
        else:
            x = self._activate(self.noise0(self.conv0(x, ws[:, 0])), self.bias0)
            x = self._activate(self.noise1(self.conv1(x, ws[:, 1])), self.bias1)
            style_index = 2

        y = self.to_rgb(x, ws[:, style_index]) + self.rgb_bias.view(1, -1, 1, 1)
        if rgb is not None:
            y = y + self.upsample_rgb(rgb)
        return x, y


class SynthesisNetwork(nn.Module):
    def __init__(
        self,
        res: int = 128,
        w_dim: int = 512,
        channel_base: int = 16384,
        channel_max: int = 512,
    ) -> None:
        super().__init__()
        self.res = res
        channels = channel_plan(res, channel_base, channel_max)

        self.blocks = nn.ModuleList()
        previous = channels[4]
        for index, resolution in enumerate(sorted(channels)):
            block = SynthesisBlock(
                previous, channels[resolution], w_dim, is_first=index == 0
            )
            self.blocks.append(block)
            previous = channels[resolution]

        self.num_ws = sum(block.num_ws for block in self.blocks)

    def forward(self, ws: torch.Tensor) -> torch.Tensor:
        x, rgb = None, None
        cursor = 0
        for block in self.blocks:
            x, rgb = block(x, ws[:, cursor : cursor + block.num_ws], rgb)
            cursor += block.num_ws
        return rgb


class Generator(nn.Module):
    def __init__(
        self,
        z_dim: int = 512,
        w_dim: int = 512,
        res: int = 128,
        embedding_dim: int = 64,
        mapping_layers: int = 8,
        channel_base: int = 16384,
        channel_max: int = 512,
    ) -> None:
        super().__init__()
        self.z_dim = z_dim
        self.res = res
        self.synthesis = SynthesisNetwork(res, w_dim, channel_base, channel_max)
        self.mapping = MappingNetwork(
            z_dim=z_dim,
            w_dim=w_dim,
            num_ws=self.synthesis.num_ws,
            num_layers=mapping_layers,
            embedding_dim=embedding_dim,
        )
        self.num_ws = self.synthesis.num_ws

    def sample_z(self, batch_size: int, device: torch.device | str) -> torch.Tensor:
        return torch.randn(batch_size, self.z_dim, device=device)

    def forward(
        self,
        z: torch.Tensor,
        age_id: torch.Tensor,
        gender_id: torch.Tensor,
        group_id: torch.Tensor,
        truncation_psi: float = 1.0,
        update_w_avg: bool = False,
        style_mixing_prob: float = 0.0,
        return_ws: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        ws = self.mapping(
            z,
            age_id,
            gender_id,
            group_id,
            truncation_psi=truncation_psi,
            update_w_avg=update_w_avg,
        )

        if style_mixing_prob > 0 and torch.rand(()) < style_mixing_prob:
            # Melange de styles : au-dela d'un etage tire au hasard, on
            # substitue un second latent. Le generateur ne peut donc pas
            # supposer que toutes les echelles proviennent du meme w, ce qui
            # decourage la correlation entre niveaux de detail.
            cutoff = int(torch.randint(1, ws.shape[1], ()).item())
            other = self.mapping(
                torch.randn_like(z), age_id, gender_id, group_id
            )
            ws = torch.cat([ws[:, :cutoff], other[:, cutoff:]], dim=1)

        images = self.synthesis(ws)
        return (images, ws) if return_ws else images
