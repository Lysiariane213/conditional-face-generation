"""Moyenne mobile exponentielle des poids du generateur.

Utilisee pour echantillonner, jamais pour entrainer. Un entrainement adversaire
oscille autour de son equilibre : les poids d'un pas donne sont une realisation
bruitee, et leur moyenne lissee produit des images nettement meilleures pour un
cout d'une copie du reseau.

La decroissance est bridee pendant les premiers pas. Sans ce rodage, une
decroissance de 0,998 laisse encore 45 % de l'initialisation aleatoire dans la
copie apres 400 pas : les planches de suivi montreraient du bruit alors que le
generateur vivant progresse deja, et on conclurait a tort a un effondrement.
"""

from __future__ import annotations

import copy

import torch
from torch import nn


class ExponentialMovingAverage:
    def __init__(self, model: nn.Module, decay: float) -> None:
        self.decay = decay
        self.module = copy.deepcopy(model).eval()
        for parameter in self.module.parameters():
            parameter.requires_grad_(False)

    @torch.no_grad()
    def update(self, model: nn.Module, step: int) -> None:
        decay = min(self.decay, (1.0 + step) / (10.0 + step))
        for target, source in zip(self.module.parameters(), model.parameters()):
            target.lerp_(source.detach(), 1.0 - decay)
        # Les tampons ne sont pas des parametres appris : on les recopie.
        for target, source in zip(self.module.buffers(), model.buffers()):
            target.copy_(source)


def decay_from_kimg(batch_size: int, ema_kimg: float) -> float:
    """Convertit une demi-vie exprimee en milliers d'images en decroissance.

    C'est la parametrisation de StyleGAN2 : elle rend le lissage independant de
    la taille de lot, alors qu'une decroissance fixe lisse deux fois moins
    longtemps si l'on double le lot.
    """
    if ema_kimg <= 0:
        return 0.0
    return 0.5 ** (batch_size / (ema_kimg * 1000.0))
