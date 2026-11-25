"""Verification du module de manipulation.

Comme ``check_cgan`` et ``check_stylegan``, ce script teste des proprietes que le
code doit satisfaire, pas seulement des dimensions de tenseurs. Une erreur
d'indice dans une interpolation produit des images parfaitement valides et
parfaitement fausses : seule une invariance permet de la detecter.

Les proprietes verifiees :

- **Reproductibilite** : une graine redonne exactement la meme image.
- **La graine agit** : deux graines donnent des visages differents. Detecte le
  cas ou le latent serait ignore.
- **Bornes de l'interpolation** : la premiere et la derniere etape d'un morphing
  doivent reproduire exactement les deux extremites demandees. C'est le test qui
  attrape une inversion ou un decalage d'indice.
- **Neutralite du melange** : melanger un visage avec lui-meme doit le laisser
  intact, quel que soit l'etage de coupure.
- **La commande agit** : changer un attribut a graine constante doit changer
  l'image.

Usage :
    python -m src.check_studio
"""

from __future__ import annotations

import argparse

import numpy as np

from src.config import AGE_GROUPS, RACES
from src.studio import FaceStudio


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Verification de FaceStudio")
    parser.add_argument(
        "--checkpoint", type=str, default="checkpoints/stylegan/v1/step_0078125.pt"
    )
    parser.add_argument("--psi", type=float, default=0.7)
    return parser.parse_args()


def report(name: str, passed: bool, detail: str) -> bool:
    print("  [{}] {:<38} {}".format("ok" if passed else "ECHEC", name, detail))
    return passed


def distance(a: np.ndarray, b: np.ndarray) -> float:
    """Ecart moyen par pixel, sur l'echelle 0-255 des images affichees."""
    return float(np.abs(a.astype(np.int16) - b.astype(np.int16)).mean())


def main() -> None:
    args = parse_args()
    studio = FaceStudio(args.checkpoint)
    condition = (1, 1, 0)
    checks: list[bool] = []

    print(
        "StyleGAN2-ADA {} pas, {} px, {} etages, sur {}\n".format(
            studio.bundle.step, studio.res, studio.num_ws, studio.device
        )
    )

    print("Forme et intervalle")
    image = studio.generate(condition, seed=7, truncation_psi=args.psi)
    checks.append(
        report(
            "image uint8 (res, res, 3)",
            image.shape == (studio.res, studio.res, 3) and image.dtype == np.uint8,
            "{} {}".format(image.shape, image.dtype),
        )
    )

    print("\nReproductibilite et effet de la graine")
    again = studio.generate(condition, seed=7, truncation_psi=args.psi)
    checks.append(
        report(
            "meme graine, image identique",
            distance(image, again) == 0.0,
            "ecart {:.4f}".format(distance(image, again)),
        )
    )
    other = studio.generate(condition, seed=8, truncation_psi=args.psi)
    checks.append(
        report(
            "graine differente, visage different",
            distance(image, other) > 3.0,
            "ecart {:.2f} / 255".format(distance(image, other)),
        )
    )

    print("\nEffet de la commande a graine constante")
    aged = studio.generate((4, 1, 0), seed=7, truncation_psi=args.psi)
    checks.append(
        report(
            "changer l'age change l'image",
            distance(image, aged) > 3.0,
            "ecart {:.2f} / 255".format(distance(image, aged)),
        )
    )

    print("\nDeclinaisons")
    ages, values = studio.attribute_row(7, "age", condition, args.psi)
    checks.append(
        report(
            "une image par tranche d'age",
            len(ages) == len(AGE_GROUPS) == len(values),
            "{} images".format(len(ages)),
        )
    )
    origins, _ = studio.attribute_row(7, "race", condition, args.psi)
    checks.append(
        report(
            "une image par origine",
            len(origins) == len(RACES),
            "{} images".format(len(origins)),
        )
    )
    variations = studio.variations(condition, [7, 8, 9, 10], args.psi)
    unique = len({img.tobytes() for img in variations})
    checks.append(
        report(
            "quatre variations toutes distinctes",
            unique == 4,
            "{} images distinctes sur 4".format(unique),
        )
    )
    # Deux mesures separees, et l'ecart entre les deux est instructif. En lot de
    # 1 le resultat doit etre au bit pres celui de generate. En lot de 4 un
    # ecart infime subsiste : cuDNN ne choisit pas le meme algorithme de
    # convolution selon la taille du lot, et en bfloat16 les arrondis diffusent
    # differemment. C'est attendu, invisible a l'oeil, et il faut le documenter
    # plutot que de l'exiger nul.
    alone = studio.variations(condition, [7], args.psi)
    checks.append(
        report(
            "variations en lot de 1 = generate",
            distance(alone[0], image) == 0.0,
            "ecart {:.4f}".format(distance(alone[0], image)),
        )
    )
    checks.append(
        report(
            "variations en lot de 4 = generate",
            distance(variations[0], image) < 1.0,
            "ecart {:.3f} / 255, effet de taille de lot en bf16".format(
                distance(variations[0], image)
            ),
        )
    )

    print("\nBornes de l'interpolation")
    source, target = (0, 1, 0), (4, 1, 0)
    morph = studio.morph_attribute(7, source, target, steps=5, truncation_psi=args.psi)
    start_ref = studio.generate(source, 7, args.psi)
    end_ref = studio.generate(target, 7, args.psi)
    checks.append(
        report(
            "premiere etape = commande de depart",
            distance(morph[0], start_ref) < 1.0,
            "ecart {:.3f} / 255".format(distance(morph[0], start_ref)),
        )
    )
    checks.append(
        report(
            "derniere etape = commande d'arrivee",
            distance(morph[-1], end_ref) < 1.0,
            "ecart {:.3f} / 255".format(distance(morph[-1], end_ref)),
        )
    )
    middle_gap = min(distance(morph[2], start_ref), distance(morph[2], end_ref))
    checks.append(
        report(
            "etape mediane distincte des deux bornes",
            middle_gap > 1.0,
            "ecart minimal {:.2f} / 255".format(middle_gap),
        )
    )

    identity = studio.morph_identity(condition, 7, 107, steps=5, truncation_psi=args.psi)
    checks.append(
        report(
            "morphing d'identite borne a gauche",
            distance(identity[0], image) < 1.0,
            "ecart {:.3f} / 255".format(distance(identity[0], image)),
        )
    )

    print("\nNeutralite du melange de styles")
    worst = 0.0
    for cutoff in (1, studio.num_ws // 2, studio.num_ws - 1):
        mixed = studio.style_mix(condition, condition, 7, 7, cutoff, args.psi)
        worst = max(worst, distance(mixed, image))
    checks.append(
        report(
            "melanger un visage avec lui-meme",
            worst < 1.0,
            "ecart maximal {:.3f} / 255".format(worst),
        )
    )
    hybrid = studio.style_mix(condition, condition, 7, 17, 8, args.psi)
    checks.append(
        report(
            "melanger deux visages change l'image",
            distance(hybrid, image) > 3.0,
            "ecart {:.2f} / 255".format(distance(hybrid, image)),
        )
    )

    print(
        "\n{} verifications sur {} reussies.".format(sum(checks), len(checks))
    )
    if all(checks):
        print("Le module de manipulation est conforme.")
    else:
        raise SystemExit("Au moins une verification a echoue.")


if __name__ == "__main__":
    main()
