"""Manipulation de visages : identite fixe, interpolation, melange de styles.

Le generateur savait produire un visage conforme a une commande. Ce module lui
apprend a *modifier* : garder la meme personne en changeant son age, passer
continument d'un visage a un autre, ou combiner la structure de l'un avec la
texture de l'autre.

**Tout se passe dans l'espace W, jamais dans Z.** C'est la decision centrale du
module et elle merite d'etre comprise, parce qu'interpoler dans Z serait le
reflexe naturel et donnerait de mauvais resultats.

Z est l'espace du tirage au sort : une gaussienne, sans structure. Les attributs
y sont enchevetres, si bien qu'un deplacement en ligne droite entre deux points
traverse des regions ou plusieurs caracteristiques bougent en meme temps, et
passe meme par des zones peu peuplees ou le generateur n'a rien appris.

W est ce que le reseau de correspondance a construit a partir de Z pendant
l'entrainement, et c'est precisement ce que StyleGAN2 apporte : un espace ou les
directions ont un sens. Un deplacement en ligne droite dans W change les
caracteristiques progressivement et proprement. C'est ce que la litterature
appelle le *feature disentanglement*, et c'est ce qui rend l'interpolation
possible.

**Sur la conservation de l'identite.** Garder le meme z en changeant la commande
donne « la meme personne, autrement ». Mais l'identite n'est pas rigoureusement
preservee : la commande entre elle aussi dans le reseau de correspondance, donc
elle deplace w. Le visage reste tres reconnaissable, il ne reste pas identique.
Une conservation stricte exigerait de contraindre les etages fins de w, ce que
permet justement :meth:`FaceStudio.style_mix`.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from src.config import AGE_GROUPS, GENDERS, RACES
from src.eval.generators import load_generator
from src.models.stylegan import set_noise_mode

Condition = tuple[int, int, int]


class FaceStudio:
    def __init__(
        self,
        checkpoint: str | Path = "checkpoints/stylegan/v1/step_0078125.pt",
        device: str | torch.device | None = None,
        noise_seed: int = 0,
    ) -> None:
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)
        self.bundle = load_generator(checkpoint, self.device)
        if self.bundle.kind != "stylegan":
            raise ValueError(
                "La manipulation exige l'espace W de StyleGAN. La baseline cGAN "
                "n'a pas de reseau de correspondance : son latent va directement "
                "dans le generateur, sans espace intermediaire ou interpoler."
            )
        self.model = self.bundle.model
        self.res = self.bundle.res
        self.num_ws = self.model.num_ws
        # Bruit figé : sans cela, deux appels avec la meme graine donneraient
        # deux images legerement differentes, et chaque etape d'interpolation
        # aurait son propre grain de peau, ce qui se voit comme un scintillement.
        # L'evaluation, elle, garde le bruit aleatoire : c'est le regime dans
        # lequel le FID doit etre mesure.
        self.noise_layers = set_noise_mode(self.model, fixed=True, seed=noise_seed)

    # --- briques de base ---------------------------------------------------

    def latent(self, seed: int) -> torch.Tensor:
        """Tirage reproductible. Le tirage est fait sur CPU volontairement : les
        generateurs aleatoires CUDA ne donnent pas la meme suite que ceux du CPU,
        donc une meme graine ne redonnerait pas le meme visage d'une machine a
        l'autre. La reproductibilite passe avant la microseconde gagnee."""
        generator = torch.Generator().manual_seed(int(seed))
        z = torch.randn(1, self.bundle.z_dim, generator=generator)
        return z.to(self.device)

    @torch.no_grad()
    def styles(
        self,
        condition: Condition,
        seed: int,
        truncation_psi: float = 1.0,
    ) -> torch.Tensor:
        """Renvoie w de forme (1, num_ws, w_dim) pour une commande et une graine."""
        z = self.latent(seed)
        ids = [
            torch.tensor([value], device=self.device, dtype=torch.long)
            for value in condition
        ]
        with self._autocast():
            ws = self.model.mapping(z, *ids, truncation_psi=truncation_psi)
        return ws.float()

    @torch.no_grad()
    def render(self, ws: torch.Tensor) -> list[np.ndarray]:
        """w -> images uint8 (H, W, 3), pretes a l'affichage."""
        with self._autocast():
            images = self.model.synthesis(ws.to(self.device))
        images = images.float().add(1.0).mul(127.5).clamp(0, 255)
        return list(images.permute(0, 2, 3, 1).round().to(torch.uint8).cpu().numpy())

    def _autocast(self):
        return torch.autocast(
            "cuda", dtype=torch.bfloat16, enabled=self.device.type == "cuda"
        )

    # --- generation --------------------------------------------------------

    def generate(
        self,
        condition: Condition,
        seed: int,
        truncation_psi: float = 0.7,
    ) -> np.ndarray:
        return self.render(self.styles(condition, seed, truncation_psi))[0]

    def variations(
        self,
        condition: Condition,
        seeds: list[int],
        truncation_psi: float = 0.7,
    ) -> list[np.ndarray]:
        """Plusieurs personnes pour une meme commande, en un seul passage."""
        ws = torch.cat(
            [self.styles(condition, seed, truncation_psi) for seed in seeds], dim=0
        )
        return self.render(ws)

    # --- interpolation ----------------------------------------------------

    def morph_attribute(
        self,
        seed: int,
        source: Condition,
        target: Condition,
        steps: int = 8,
        truncation_psi: float = 0.7,
    ) -> list[np.ndarray]:
        """Meme personne, transition continue d'une commande a une autre.

        Les attributs etant categoriels, il n'existe pas de « 35 ans » a demander
        au reseau : on ne peut pas interpoler la commande elle-meme. On calcule
        donc les deux styles extremes, puis on interpole entre eux. Les etapes
        intermediaires sont des visages que le modele n'a jamais recu l'ordre de
        produire, et c'est exactement l'interet de la manoeuvre.
        """
        start = self.styles(source, seed, truncation_psi)
        end = self.styles(target, seed, truncation_psi)
        return self._walk(start, end, steps)

    def morph_identity(
        self,
        condition: Condition,
        seed_a: int,
        seed_b: int,
        steps: int = 8,
        truncation_psi: float = 0.7,
    ) -> list[np.ndarray]:
        """Meme commande, transition d'une personne a une autre."""
        start = self.styles(condition, seed_a, truncation_psi)
        end = self.styles(condition, seed_b, truncation_psi)
        return self._walk(start, end, steps)

    def age_sweep(
        self,
        seed: int,
        gender: int,
        race: int,
        steps: int = 8,
        truncation_psi: float = 0.7,
    ) -> list[np.ndarray]:
        """Vieillissement continu de la tranche la plus jeune a la plus agee."""
        return self.morph_attribute(
            seed,
            (0, gender, race),
            (len(AGE_GROUPS) - 1, gender, race),
            steps,
            truncation_psi,
        )

    def attribute_row(
        self,
        seed: int,
        axis: str,
        condition: Condition,
        truncation_psi: float = 0.7,
    ) -> tuple[list[np.ndarray], list[str]]:
        """Meme personne declinee sur toutes les valeurs d'un attribut.

        Version discrete de :meth:`morph_attribute` : au lieu d'un continuum, une
        image par valeur reellement demandable. C'est la vue qui montre le mieux
        que le controle fonctionne, puisque chaque case correspond a une commande
        explicite.
        """
        vocabulary = {"age": AGE_GROUPS, "gender": GENDERS, "race": RACES}[axis]
        position = {"age": 0, "gender": 1, "race": 2}[axis]

        styles = []
        for value in range(len(vocabulary)):
            variant = list(condition)
            variant[position] = value
            styles.append(self.styles(tuple(variant), seed, truncation_psi))
        return self.render(torch.cat(styles, dim=0)), list(vocabulary)

    def style_mix(
        self,
        condition_coarse: Condition,
        condition_fine: Condition,
        seed_coarse: int,
        seed_fine: int,
        cutoff: int = 4,
        truncation_psi: float = 0.7,
    ) -> np.ndarray:
        """Structure d'un visage, apparence d'un autre.

        Les styles de StyleGAN2 sont injectes etage par etage, des plus basses
        resolutions aux plus hautes. Les premiers etages decident de la pose et
        de la forme du visage, les derniers de la couleur de peau, de la texture
        et des details. Prendre les premiers d'un visage et les derniers d'un
        autre produit donc un hybride controle, et c'est la demonstration la plus
        directe que les niveaux de detail sont bien separes.
        """
        cutoff = max(1, min(int(cutoff), self.num_ws - 1))
        coarse = self.styles(condition_coarse, seed_coarse, truncation_psi)
        fine = self.styles(condition_fine, seed_fine, truncation_psi)
        mixed = torch.cat([coarse[:, :cutoff], fine[:, cutoff:]], dim=1)
        return self.render(mixed)[0]

    def _walk(
        self, start: torch.Tensor, end: torch.Tensor, steps: int
    ) -> list[np.ndarray]:
        alphas = torch.linspace(0.0, 1.0, max(int(steps), 2), device=start.device)
        ws = torch.cat(
            [torch.lerp(start, end, float(alpha)) for alpha in alphas], dim=0
        )
        return self.render(ws)
