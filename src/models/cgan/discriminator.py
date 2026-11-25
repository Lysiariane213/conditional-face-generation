"""Discriminateur conditionnel de la baseline cGAN.

Il recoit une image et la condition, et produit un logit unique : positif pour
« reelle », negatif pour « generee ». Recevoir la condition est essentiel. Sans
elle il ne jugerait que le realisme, et le generateur pourrait livrer un homme
jeune en reponse a une commande de femme agee sans jamais etre penalise.

Trois ecarts assumes par rapport a la recette DCGAN d'origine :

1. La condition est fusionnee apres une reduction spatiale globale, pas apres un
   aplatissement. Aplatir la carte finale 1024x4x4 donne 16 384 valeurs, contre
   48 pour la condition : celle-ci pesant 0,3 % de l'entree de la tete, le
   reseau n'a aucun interet a s'en servir et l'ignore. Apres reduction il reste
   1024 valeurs, et la condition compte pour 4,5 %, un rapport ou elle est
   reellement exploitable.
2. La reduction spatiale est une *somme*, pas une moyenne. Sommer les 16
   positions de la carte 4x4 plutot que les moyenner evite de diviser le signal
   par seize, ce qui est la convention de SNGAN.
3. La normalisation spectrale existe mais reste **desactivee par defaut**, a
   l'inverse de ce que l'intuition suggere. Elle a ete mesuree comme nuisible
   sur cette architecture precise : elle borne la plus grande valeur singuliere
   de chaque couche a 1, mais une pile convolutive sans connexion residuelle
   n'a aucun chemin par lequel l'energie tombee dans les directions de faible
   valeur singuliere puisse survivre. L'attenuation se compose donc sur les cinq
   etages et le discriminateur devient muet. Mesure a l'initialisation, sur le
   meme lot, avec somme globale dans les deux cas :

       avec normalisation spectrale : logits ~ 0,07 | gradient embeddings 1,2e-2
       sans normalisation spectrale : logits ~ 0,80 | gradient embeddings 3,6e-1

   Un ordre de grandeur sur les logits, trente sur le gradient qui atteint la
   condition. En pratique le discriminateur repondait « je ne sais pas » a tout,
   sa perte se figeait a 2*ln(2) = 1,386, et le generateur, prive de tout
   gradient informatif, s'effondrait sur l'image moyenne. SNGAN echappe a ce
   piege parce que ses blocs sont residuels ; cette pile simple, non. La
   stabilite est donc obtenue par la penalite R1, cote entrainement.

Aucune ``Sigmoid`` finale : la perte utilisee est ``BCEWithLogitsLoss``, qui
integre le sigmoide de facon numeriquement stable.
"""

from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn.utils.parametrizations import spectral_norm

from src.models.cgan.conditioning import ConditionEncoder

MAX_CHANNELS = 1024


def _conv(in_channels: int, out_channels: int, spectral: bool) -> nn.Module:
    conv = nn.Conv2d(in_channels, out_channels, kernel_size=4, stride=2, padding=1)
    nn.init.normal_(conv.weight, 0.0, 0.02)
    nn.init.zeros_(conv.bias)
    return spectral_norm(conv) if spectral else conv


def _linear(in_features: int, out_features: int, spectral: bool) -> nn.Module:
    linear = nn.Linear(in_features, out_features)
    nn.init.normal_(linear.weight, 0.0, 0.02)
    nn.init.zeros_(linear.bias)
    return spectral_norm(linear) if spectral else linear


class DownBlock(nn.Module):
    """Divise la resolution par deux et augmente le nombre de canaux."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        spectral: bool,
        norm: bool,
    ) -> None:
        super().__init__()
        layers: list[nn.Module] = [_conv(in_channels, out_channels, spectral)]
        if norm:
            batch_norm = nn.BatchNorm2d(out_channels)
            nn.init.normal_(batch_norm.weight, 1.0, 0.02)
            nn.init.zeros_(batch_norm.bias)
            layers.append(batch_norm)
        layers.append(nn.LeakyReLU(0.2, inplace=True))
        self.block = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class Discriminator(nn.Module):
    def __init__(
        self,
        embedding_dim: int = 16,
        base_channels: int = 64,
        hidden_dim: int = 256,
        res: int = 128,
        spectral: bool = False,
        pooling: str = "sum",
    ) -> None:
        super().__init__()
        if res < 8 or res & (res - 1):
            raise ValueError("res doit etre une puissance de 2 >= 8, recu {}".format(res))
        if pooling not in ("sum", "mean"):
            raise ValueError("pooling doit valoir sum ou mean, recu {}".format(pooling))

        self.res = res
        self.spectral = spectral
        self.pooling = pooling
        self.condition = ConditionEncoder(embedding_dim)

        num_down = int(math.log2(res // 4))
        channels = [min(base_channels * 2**i, MAX_CHANNELS) for i in range(num_down)]

        blocks: list[nn.Module] = []
        in_channels = 3
        for depth, out_channels in enumerate(channels):
            # Pas de BatchNorm sur le premier bloc, conformement a DCGAN, et
            # aucune quand la normalisation spectrale est active : les deux se
            # marchent dessus, la seconde suffit.
            blocks.append(
                DownBlock(
                    in_channels,
                    out_channels,
                    spectral=spectral,
                    norm=depth > 0 and not spectral,
                )
            )
            in_channels = out_channels

        self.features = nn.Sequential(*blocks)
        self.feature_dim = in_channels

        head_dim = self.feature_dim + self.condition.output_dim
        self.head = nn.Sequential(
            _linear(head_dim, hidden_dim, spectral),
            nn.LeakyReLU(0.2, inplace=True),
            _linear(hidden_dim, 1, spectral),
        )

    def forward(
        self,
        images: torch.Tensor,
        age_id: torch.Tensor,
        gender_id: torch.Tensor,
        group_id: torch.Tensor,
    ) -> torch.Tensor:
        maps = self.features(images)
        features = maps.sum(dim=(2, 3)) if self.pooling == "sum" else maps.mean(dim=(2, 3))
        condition = self.condition(age_id, gender_id, group_id)
        return self.head(torch.cat([features, condition], dim=1))
