"""Embeddings PyTorch des attributs FairFace.

Le preprocessing ne doit produire que des identifiants stables. Les embeddings
sont des paramètres appris : ils appartiennent donc au modèle et sont optimisés
avec lui, pas calculés ou figés dans les CSV.
"""

from __future__ import annotations

import torch
from torch import nn

from src.config import NUM_AGE, NUM_GENDER, NUM_RACE


class AttributeEmbedding(nn.Module):
    """Transforme (age_id, gender_id, group_id) en vecteur conditionnel.

    Chaque table possède une entrée supplémentaire « null ». Elle sera utilisée
    plus tard pour la classifier-free guidance du modèle de diffusion.
    """

    def __init__(self, embedding_dim: int = 256) -> None:
        super().__init__()
        self.age = nn.Embedding(NUM_AGE + 1, embedding_dim)
        self.gender = nn.Embedding(NUM_GENDER + 1, embedding_dim)
        self.group = nn.Embedding(NUM_RACE + 1, embedding_dim)
        self.projection = nn.Sequential(
            nn.SiLU(),
            nn.Linear(embedding_dim * 3, embedding_dim),
        )

    def forward(
        self,
        age_id: torch.Tensor,
        gender_id: torch.Tensor,
        group_id: torch.Tensor,
    ) -> torch.Tensor:
        attributes = torch.cat(
            [self.age(age_id), self.gender(gender_id), self.group(group_id)],
            dim=-1,
        )
        return self.projection(attributes)
