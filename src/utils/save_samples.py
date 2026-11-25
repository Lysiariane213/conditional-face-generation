"""Grille de suivi fixe et sauvegarde des echantillons.

Le principe est celui d'une photo prise au meme endroit chaque jour : on tire
une fois pour toutes un ensemble de vecteurs latents et de conditions, et on
regenere exactement la meme grille a intervalles reguliers. Si on retirait de
nouveaux vecteurs a chaque fois, on ne saurait jamais si un changement observe
vient du modele ou du hasard.

Disposition retenue : une ligne par condition, une colonne par vecteur latent.
Parcourir une ligne montre la diversite d'identites a attributs constants ;
parcourir une colonne montre l'effet des attributs a identite constante. Les
deux questions que l'on se pose sur un cGAN se lisent donc sur la meme planche.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import torch

from src.config import describe
from src.dataset import denormalize_pm1

# Combinaisons choisies pour balayer les trois axes : les cinq tranches d'age,
# les deux genres et six des sept groupes apparaissent au moins une fois.
FIXED_CONDITIONS: tuple[tuple[int, int, int], ...] = (
    (0, 1, 0),  # 20-29, femme, europeen
    (0, 0, 3),  # 20-29, homme, asiatique de l'est
    (1, 1, 1),  # 30-39, femme, africain
    (1, 0, 2),  # 30-39, homme, latino
    (2, 1, 5),  # 40-49, femme, indien
    (3, 0, 6),  # 50-59, homme, moyen-orient
    (4, 1, 4),  # 60-69, femme, asiatique du sud-est
    (4, 0, 0),  # 60-69, homme, europeen
)


def make_fixed_inputs(
    z_dim: int,
    num_latents: int = 8,
    seed: int = 0,
    device: torch.device | str = "cpu",
) -> dict[str, torch.Tensor | list[str]]:
    """Prepare les entrees immuables de la grille de suivi."""
    rows = len(FIXED_CONDITIONS)
    generator = torch.Generator().manual_seed(seed)
    latents = torch.randn(num_latents, z_dim, generator=generator)

    ages = torch.tensor([c[0] for c in FIXED_CONDITIONS], dtype=torch.long)
    genders = torch.tensor([c[1] for c in FIXED_CONDITIONS], dtype=torch.long)
    groups = torch.tensor([c[2] for c in FIXED_CONDITIONS], dtype=torch.long)

    return {
        "z": latents.repeat(rows, 1).to(device),
        "age_id": ages.repeat_interleave(num_latents).to(device),
        "gender_id": genders.repeat_interleave(num_latents).to(device),
        "group_id": groups.repeat_interleave(num_latents).to(device),
        "row_labels": [describe(*combo) for combo in FIXED_CONDITIONS],
        "num_latents": num_latents,
    }


@torch.no_grad()
def generate_fixed_grid(
    generator: torch.nn.Module, inputs: dict, **kwargs
) -> torch.Tensor:
    """Genere la planche de suivi. Renvoie un tenseur (N, C, H, W) dans [-1, 1].

    Les arguments supplementaires sont transmis au generateur, ce qui permet de
    passer ``truncation_psi`` a StyleGAN sans que la baseline cGAN, qui ne
    connait pas ce reglage, ait besoin de le supporter.
    """
    was_training = generator.training
    generator.eval()
    images = generator(
        inputs["z"], inputs["age_id"], inputs["gender_id"], inputs["group_id"], **kwargs
    )
    if was_training:
        generator.train()
    return images.float()


def save_labeled_grid(
    images: torch.Tensor,
    row_labels: list[str],
    num_columns: int,
    path: str | Path,
    title: str | None = None,
) -> None:
    """Ecrit la planche sur disque, une legende d'attributs par ligne."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    frames = denormalize_pm1(images)
    num_rows = len(row_labels)

    figure, axes = plt.subplots(
        num_rows,
        num_columns,
        figsize=(num_columns * 1.5 + 3.2, num_rows * 1.5),
        squeeze=False,
    )
    for row in range(num_rows):
        for column in range(num_columns):
            axis = axes[row][column]
            axis.imshow(frames[row * num_columns + column])
            axis.set_xticks([])
            axis.set_yticks([])
            if column == 0:
                axis.set_ylabel(
                    row_labels[row], fontsize=7, rotation=0, ha="right", va="center"
                )

    if title:
        figure.suptitle(title, fontsize=11)
    figure.tight_layout(rect=(0, 0, 1, 0.97 if title else 1))
    figure.savefig(path, dpi=110, bbox_inches="tight")
    plt.close(figure)
