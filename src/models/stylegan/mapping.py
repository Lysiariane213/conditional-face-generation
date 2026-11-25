"""Reseau de correspondance z -> w et conditionnement par attributs.

C'est la piece qui distingue StyleGAN d'un GAN convolutif ordinaire. Au lieu
d'injecter le bruit a l'entree du generateur, on le fait d'abord traverser huit
couches entierement connectees. L'espace w obtenu est beaucoup moins contraint
que la gaussienne de depart : il peut se deformer pour epouser la distribution
reelle des visages, ce qui produit un espace latent nettement mieux demele. En
pratique c'est ce qui rend possibles l'interpolation propre et le melange de
styles.

Le taux d'apprentissage de ces couches est divise par cent. Ce reglage est
contre-intuitif mais essentiel : w agit sur toutes les couches de synthese a la
fois, donc un pas de meme amplitude qu'ailleurs le ferait osciller violemment
et deteriorerait tout le generateur d'un coup.

Le conditionnement suit StyleGAN2-ADA : les attributs sont projetes puis
concatenes au latent normalise, et c'est le melange des deux qui traverse le
reseau. Les attributs participent donc a la construction du style, au lieu
d'etre ajoutes par-dessus.
"""

from __future__ import annotations

import torch
from torch import nn

from src.config import NUM_AGE, NUM_GENDER, NUM_RACE
from src.models.stylegan.layers import EqualizedLinear


def normalize_second_moment(x: torch.Tensor, dim: int = 1) -> torch.Tensor:
    return x * x.square().mean(dim=dim, keepdim=True).add(1e-8).rsqrt()


class ConditionEmbedding(nn.Module):
    """Attributs categoriels -> vecteur dense normalise."""

    def __init__(self, embedding_dim: int = 64, output_dim: int = 512) -> None:
        super().__init__()
        self.age = nn.Embedding(NUM_AGE, embedding_dim)
        self.gender = nn.Embedding(NUM_GENDER, embedding_dim)
        self.group = nn.Embedding(NUM_RACE, embedding_dim)
        self.projection = EqualizedLinear(embedding_dim * 3, output_dim)
        self.output_dim = output_dim

    def forward(
        self,
        age_id: torch.Tensor,
        gender_id: torch.Tensor,
        group_id: torch.Tensor,
    ) -> torch.Tensor:
        attributes = torch.cat(
            [self.age(age_id), self.gender(gender_id), self.group(group_id)], dim=1
        )
        return normalize_second_moment(self.projection(attributes))


class MappingNetwork(nn.Module):
    def __init__(
        self,
        z_dim: int = 512,
        w_dim: int = 512,
        num_ws: int = 17,
        num_layers: int = 8,
        embedding_dim: int = 64,
        lr_multiplier: float = 0.01,
        w_avg_beta: float = 0.995,
    ) -> None:
        super().__init__()
        self.z_dim = z_dim
        self.w_dim = w_dim
        self.num_ws = num_ws
        self.w_avg_beta = w_avg_beta

        self.condition = ConditionEmbedding(embedding_dim, output_dim=w_dim)

        layers: list[nn.Module] = []
        in_features = z_dim + w_dim
        for _ in range(num_layers):
            layers.append(
                EqualizedLinear(
                    in_features,
                    w_dim,
                    lr_multiplier=lr_multiplier,
                    activation="lrelu",
                )
            )
            in_features = w_dim
        self.layers = nn.Sequential(*layers)

        # Moyenne courante de w, utilisee par la troncature a l'inference : se
        # rapprocher d'elle augmente la qualite au prix de la diversite.
        self.register_buffer("w_avg", torch.zeros(w_dim))

    def forward(
        self,
        z: torch.Tensor,
        age_id: torch.Tensor,
        gender_id: torch.Tensor,
        group_id: torch.Tensor,
        truncation_psi: float = 1.0,
        update_w_avg: bool = False,
    ) -> torch.Tensor:
        x = torch.cat(
            [
                normalize_second_moment(z),
                self.condition(age_id, gender_id, group_id),
            ],
            dim=1,
        )
        w = self.layers(x)

        if update_w_avg and self.training:
            with torch.no_grad():
                self.w_avg.lerp_(w.detach().float().mean(dim=0), 1.0 - self.w_avg_beta)

        w = w.unsqueeze(1).repeat(1, self.num_ws, 1)
        if truncation_psi != 1.0:
            # w_avg est tenu en fp32 pour que sa moyenne mobile ne derive pas,
            # mais w sort du reseau en bf16 sous autocast : sans cet alignement
            # de type, lerp refuse de melanger les deux.
            w = self.w_avg.view(1, 1, -1).to(w.dtype).lerp(w, truncation_psi)
        return w
