"""Encodeur conditionnel de la baseline cGAN.

Les trois attributs sont categoriels. Un indice brut ne peut pas etre donne tel
quel au reseau : il lirait « 40-49 » (indice 2) comme le double de « 30-39 »
(indice 1), alors qu'aucune relation d'ordre multiplicatif n'existe entre des
tranches. Chaque categorie recoit donc sa propre ligne de parametres, apprise
par descente de gradient comme n'importe quel poids du modele.

Les cardinalites viennent de :mod:`src.config` et ne sont jamais ecrites en dur.
La Phase 1 a filtre le dataset sur les tranches 20-69 : il y a donc 5 tranches
d'age et non les 9 de FairFace brut, et une table de 9 entrees laisserait
quatre lignes sans jamais recevoir de gradient.

Le generateur et le discriminateur possedent chacun leur propre instance : ce
sont deux reseaux distincts, qui n'ont aucune raison de partager cette
representation.
"""

from __future__ import annotations

import torch
from torch import nn

from src.config import NUM_AGE, NUM_GENDER, NUM_RACE


class ConditionEncoder(nn.Module):
    """Transforme un triplet d'indices d'attributs en un vecteur dense.

    Avec ``embedding_dim=16`` la sortie fait 48 dimensions : 16 par attribut,
    concatenees dans l'ordre age, genre, groupe.
    """

    def __init__(self, embedding_dim: int = 16) -> None:
        super().__init__()
        self.embedding_dim = embedding_dim
        self.age = nn.Embedding(NUM_AGE, embedding_dim)
        self.gender = nn.Embedding(NUM_GENDER, embedding_dim)
        self.group = nn.Embedding(NUM_RACE, embedding_dim)
        self.output_dim = embedding_dim * 3

    def forward(
        self,
        age_id: torch.Tensor,
        gender_id: torch.Tensor,
        group_id: torch.Tensor,
    ) -> torch.Tensor:
        return torch.cat(
            [self.age(age_id), self.gender(gender_id), self.group(group_id)],
            dim=1,
        )
