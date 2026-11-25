"""Classifieur d'attributs : l'instrument de mesure du controle.

Une planche de visages ne prouve rien. Affirmer que le modele « respecte l'age
demande » exige de faire lire les images generees par un juge independant,
entraine uniquement sur des visages reels, qui n'a jamais vu le generateur.
C'est le role de ce reseau : on lui donne une image generee sous la condition
« femme, 30-39 ans, africain » et on regarde s'il retrouve ces trois etiquettes.

Un tronc commun ResNet-18 et trois tetes lineaires, plutot que trois reseaux
separes. Les trois attributs partagent l'essentiel de ce qu'il faut extraire
d'un visage, et ils sont correles dans les donnees : un tronc partage apprend
donc mieux qu'un reseau isole, pour un tiers du cout.

Point capital sur l'interpretation. Ce classifieur a sa propre erreur, et elle
plafonne la mesure : s'il ne reconnait l'origine que dans 75 % des cas sur des
photos reelles, un score de 75 % sur les images generees signifie que le
generateur est parfait, pas qu'il echoue une fois sur quatre. Toute precision
mesuree sur du genere doit donc etre lue par rapport a la precision du juge sur
du reel, jamais par rapport a 100 %.
"""

from __future__ import annotations

import torch
from torch import nn
from torchvision.models import ResNet18_Weights, resnet18

from src.config import NUM_AGE, NUM_GENDER, NUM_RACE


class AttributeClassifier(nn.Module):
    def __init__(self, pretrained: bool = True, dropout: float = 0.2) -> None:
        super().__init__()
        weights = ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        backbone = resnet18(weights=weights)
        feature_dim = backbone.fc.in_features
        backbone.fc = nn.Identity()
        self.backbone = backbone
        self.dropout = nn.Dropout(dropout)
        self.age = nn.Linear(feature_dim, NUM_AGE)
        self.gender = nn.Linear(feature_dim, NUM_GENDER)
        self.race = nn.Linear(feature_dim, NUM_RACE)

    def forward(self, images: torch.Tensor) -> dict[str, torch.Tensor]:
        features = self.dropout(self.backbone(images))
        return {
            "age": self.age(features),
            "gender": self.gender(features),
            "race": self.race(features),
        }

    @torch.no_grad()
    def predict(self, images: torch.Tensor) -> dict[str, torch.Tensor]:
        return {
            name: logits.argmax(dim=1) for name, logits in self(images).items()
        }
