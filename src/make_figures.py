"""Planches de demonstration du controle et de l'interpolation.

Produit les figures qui servent a la fois de preuve visuelle pour le rapport et
de test du module de manipulation : si une seule des operations est cassee, la
planche correspondante le montre immediatement.

Usage :
    python -m src.make_figures --seed 7
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from src.config import (  # noqa: E402
    AGE_LABELS_FR,
    GENDER_LABELS_FR,
    RACE_LABELS_FR,
    describe,
)
from src.studio import FaceStudio  # noqa: E402

LABELS_FR = {**AGE_LABELS_FR, **GENDER_LABELS_FR, **RACE_LABELS_FR}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Planches de demonstration")
    parser.add_argument(
        "--checkpoint", type=str, default="checkpoints/stylegan/v1/step_0078125.pt"
    )
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--psi", type=float, default=0.7)
    parser.add_argument("--out-dir", type=str, default="results/figures")
    return parser.parse_args()


def add_titles(figure, title: str, subtitle: str, height: float) -> float:
    """Titre et sous-titre espaces en pouces, pas en fraction de figure.

    Une position en fraction se traduit par un ecart different selon la hauteur
    de la planche : la meme valeur qui convient a une grille de quatre rangees
    fait chevaucher les deux lignes sur une bande d'une seule. On raisonne donc
    en distance absolue au bord haut, et on renvoie la limite ou les images
    peuvent commencer.
    """
    figure.suptitle(title, fontsize=11, y=1 - 0.18 / height)
    figure.text(
        0.5, 1 - 0.46 / height, subtitle, ha="center", fontsize=8, color="#555555"
    )
    return 1 - 0.66 / height


def save_strip(
    images: list[np.ndarray],
    labels: list[str] | None,
    title: str,
    subtitle: str,
    path: Path,
) -> None:
    columns = len(images)
    height = 1.6 * 128 / 128 + 1.1
    figure, axes = plt.subplots(1, columns, figsize=(1.6 * columns, height))
    for index, (axis, image) in enumerate(zip(np.atleast_1d(axes), images)):
        axis.imshow(image)
        axis.set_xticks([])
        axis.set_yticks([])
        if labels is not None:
            axis.set_xlabel(labels[index], fontsize=8)
    top = add_titles(figure, title, subtitle, height)
    figure.tight_layout(rect=(0, 0, 1, top))
    figure.savefig(path, dpi=150)
    plt.close(figure)
    print("  {}".format(path))


def save_style_mixing(
    studio: FaceStudio,
    condition: tuple[int, int, int],
    coarse_seeds: list[int],
    fine_seeds: list[int],
    cutoff: int,
    psi: float,
    path: Path,
) -> None:
    rows, columns = len(coarse_seeds) + 1, len(fine_seeds) + 1
    height = 1.45 * rows + 0.7
    figure, axes = plt.subplots(rows, columns, figsize=(1.45 * columns, height))

    axes[0, 0].axis("off")
    axes[0, 0].text(
        0.5,
        0.5,
        "apparence \u2192\n\nstructure \u2193",
        ha="center",
        va="center",
        fontsize=9,
    )
    for column, seed in enumerate(fine_seeds, start=1):
        axes[0, column].imshow(studio.generate(condition, seed, psi))
        axes[0, column].set_xticks([])
        axes[0, column].set_yticks([])

    for row, coarse_seed in enumerate(coarse_seeds, start=1):
        axes[row, 0].imshow(studio.generate(condition, coarse_seed, psi))
        axes[row, 0].set_xticks([])
        axes[row, 0].set_yticks([])
        for column, fine_seed in enumerate(fine_seeds, start=1):
            axes[row, column].imshow(
                studio.style_mix(
                    condition, condition, coarse_seed, fine_seed, cutoff, psi
                )
            )
            axes[row, column].set_xticks([])
            axes[row, column].set_yticks([])

    top = add_titles(
        figure,
        "Melange de styles : structure des lignes, apparence des colonnes",
        "les {} premiers etages viennent de la ligne, les {} suivants de la "
        "colonne".format(cutoff, studio.num_ws - cutoff),
        height,
    )
    figure.tight_layout(rect=(0, 0, 1, top))
    figure.savefig(path, dpi=150)
    plt.close(figure)
    print("  {}".format(path))


def save_cutoff_sweep(
    studio: FaceStudio,
    condition_coarse: tuple[int, int, int],
    condition_fine: tuple[int, int, int],
    seed_coarse: int,
    seed_fine: int,
    cutoffs: list[int],
    psi: float,
    path: Path,
) -> None:
    """Le meme couple, coupe a des etages differents.

    Les deux sources recoivent ici des commandes tres eloignees, et c'est
    volontaire. Avec deux commandes identiques la transition existe mais reste
    difficile a lire, la teinte des derniers etages masquant le reste. En
    opposant un jeune homme europeen a une femme agee africaine, on voit sans
    ambiguite le curseur passer d'une identite a l'autre, et surtout a quel
    etage bascule chaque type d'information.
    """
    images = [studio.generate(condition_coarse, seed_coarse, psi)]
    labels = ["structure seule"]
    for cutoff in cutoffs:
        images.append(
            studio.style_mix(
                condition_coarse, condition_fine, seed_coarse, seed_fine, cutoff, psi
            )
        )
        labels.append("coupe {}/{}".format(cutoff, studio.num_ws))
    images.append(studio.generate(condition_fine, seed_fine, psi))
    labels.append("apparence seule")

    save_strip(
        images,
        labels,
        "Effet de l'etage de coupure sur ce qui est transfere",
        "plus la coupure est tardive, plus la source de gauche impose son visage",
        path,
    )


def main() -> None:
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    studio = FaceStudio(args.checkpoint)
    print(
        "StyleGAN2-ADA {} pas, {} px, {} etages de styles, sur {}\n".format(
            studio.bundle.step, studio.res, studio.num_ws, studio.device
        )
    )

    # 1. Controle discret : une image par valeur reellement demandable.
    for axis, base, vocabulary in (
        ("age", (0, 1, 0), AGE_LABELS_FR),
        ("race", (1, 1, 0), RACE_LABELS_FR),
        ("gender", (2, 0, 3), GENDER_LABELS_FR),
    ):
        images, values = studio.attribute_row(args.seed, axis, base, args.psi)
        save_strip(
            images,
            [vocabulary.get(value, value) for value in values],
            "Meme graine, un seul attribut change : {}".format(axis),
            "chaque case est une commande explicite du modele",
            out_dir / "controle_{}.png".format(axis),
        )

    # 2. Interpolation continue : des visages jamais commandes.
    images = studio.age_sweep(
        args.seed, gender=1, race=0, steps=9, truncation_psi=args.psi
    )
    save_strip(
        images,
        ["{:.0%}".format(i / (len(images) - 1)) for i in range(len(images))],
        "Vieillissement continu dans l'espace W",
        "seules les deux extremites correspondent a une commande : 20-29 et 60-69",
        out_dir / "interpolation_age.png",
    )

    images = studio.morph_attribute(
        args.seed, (1, 1, 0), (1, 1, 1), steps=9, truncation_psi=args.psi
    )
    save_strip(
        images,
        ["{:.0%}".format(i / (len(images) - 1)) for i in range(len(images))],
        "Interpolation entre deux origines, personne inchangee",
        "de « {} » vers « {} »".format(
            RACE_LABELS_FR["White"], RACE_LABELS_FR["Black"]
        ),
        out_dir / "interpolation_origine.png",
    )

    # 3. Interpolation d'identite : deux personnes, meme commande.
    images = studio.morph_identity(
        (1, 1, 0), args.seed, args.seed + 100, steps=9, truncation_psi=args.psi
    )
    save_strip(
        images,
        ["{:.0%}".format(i / (len(images) - 1)) for i in range(len(images))],
        "Interpolation entre deux identites, attributs inchanges",
        describe(1, 1, 0),
        out_dir / "interpolation_identite.png",
    )

    # 4. Melange de styles : la preuve que les echelles sont separees.
    save_style_mixing(
        studio,
        condition=(1, 1, 0),
        coarse_seeds=[args.seed, args.seed + 1, args.seed + 2],
        fine_seeds=[args.seed + 10, args.seed + 11, args.seed + 12],
        cutoff=8,
        psi=args.psi,
        path=out_dir / "melange_styles.png",
    )
    save_cutoff_sweep(
        studio,
        condition_coarse=(0, 0, 0),
        condition_fine=(4, 1, 1),
        seed_coarse=args.seed,
        seed_fine=args.seed + 10,
        cutoffs=[2, 5, 8, 11, 14],
        psi=args.psi,
        path=out_dir / "melange_etages.png",
    )

    print("\nPlanches ecrites dans {}".format(out_dir))


if __name__ == "__main__":
    main()
