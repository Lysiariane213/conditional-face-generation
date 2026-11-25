"""Verification du preprocessing.

Controle trois choses que les statistiques seules ne peuvent pas garantir :

1. la forme, le type et la plage des tenseurs renvoyes par le Dataset ;
2. l'alignement reel entre les images et leurs attributs, via une planche
   organisee par ethnie et par tranche d'age : si l'encodage etait decale, la
   planche serait visiblement incoherente ;
3. l'effet du sampler d'equilibrage sur la distribution des combinaisons.

Usage :
    python -m src.check_data --res 64
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from torchvision.utils import make_grid, save_image

from src.config import (
    AGE_GROUPS,
    DEFAULT_CACHE_DIR,
    NUM_AGE,
    NUM_RACE,
    RACE_LABELS_FR,
    RACES,
)
from src.dataset import FairFaceCached


def check_tensors(dataset: FairFaceCached) -> None:
    sample = dataset[0]
    image = sample["image"]
    labels = torch.stack(
        [sample["age_id"], sample["gender_id"], sample["group_id"]]
    )
    print("\n--- formes et plages ---")
    print("image  : {} {} min={:.3f} max={:.3f}".format(
        tuple(image.shape), image.dtype, image.min().item(), image.max().item()
    ))
    print("labels : {} {} valeurs={}".format(tuple(labels.shape), labels.dtype, labels.tolist()))

    loader = DataLoader(dataset, batch_size=64, shuffle=True, num_workers=0)
    batch = next(iter(loader))
    images = batch["image"]
    batch_labels = torch.stack(
        [batch["age_id"], batch["gender_id"], batch["group_id"]], dim=1
    )
    print(
        "batch  : {} moyenne={:+.3f} ecart-type={:.3f}".format(
            tuple(images.shape), images.mean().item(), images.std().item()
        )
    )
    if images.min() < -1.001 or images.max() > 1.001:
        raise SystemExit("ERREUR : normalisation hors de [-1, 1]")
    for column, num_classes in enumerate((NUM_AGE, 2, NUM_RACE)):
        maximum = int(batch_labels[:, column].max())
        if maximum >= num_classes:
            raise SystemExit(
                "ERREUR : indice {} hors bornes pour l'attribut {}".format(maximum, column)
            )
    print("Normalisation et bornes des labels correctes.")
    print("metadonnees : path='{}', id='{}'".format(sample["path"], sample["id"]))


def attribute_grid(dataset: FairFaceCached, output: Path) -> None:
    """Une ligne par ethnie, une colonne par tranche d'age, genre feminin."""
    labels = dataset.labels
    selected: list[torch.Tensor] = []
    missing: list[str] = []

    for race in range(NUM_RACE):
        for age in range(NUM_AGE):
            matches = np.flatnonzero(
                (labels[:, 0] == age) & (labels[:, 1] == 1) & (labels[:, 2] == race)
            )
            if len(matches) == 0:
                selected.append(torch.zeros(3, dataset.res, dataset.res))
                missing.append("{} / {}".format(RACES[race], AGE_GROUPS[age]))
                continue
            sample = dataset[int(matches[0])]
            selected.append(sample["image"])

    grid = torch.stack(selected).add(1.0).div(2.0).clamp(0.0, 1.0)
    output.parent.mkdir(parents=True, exist_ok=True)
    save_image(make_grid(grid, nrow=NUM_AGE, padding=2), output)

    print("\n--- planche de controle ---")
    print("lignes (haut vers bas)  : {}".format(
        ", ".join(RACE_LABELS_FR[r] for r in RACES)
    ))
    print("colonnes (gauche a droite) : {}".format(", ".join(AGE_GROUPS)))
    if missing:
        print("combinaisons vides : {}".format(", ".join(missing)))
    print("ecrit -> {}".format(output))


def check_sampler(dataset: FairFaceCached) -> None:
    sampler = dataset.make_balanced_sampler(num_samples=20000)
    drawn = np.array(list(sampler))
    labels = dataset.labels[drawn]

    print("\n--- sampler d'equilibrage (20 000 tirages) ---")
    for column, (name, vocabulary) in enumerate(
        (("age", AGE_GROUPS), ("genre", ("Male", "Female")), ("ethnie", RACES))
    ):
        counts = np.bincount(labels[:, column], minlength=len(vocabulary))
        shares = counts / counts.sum() * 100
        detail = ", ".join(
            "{} {:.1f}%".format(v, s) for v, s in zip(vocabulary, shares)
        )
        print("  {:<7}: {}".format(name, detail))
    print("  (une distribution proche de l'uniforme signifie que le sampler corrige bien)")


def check_augmentation(cache_dir: str, res: int) -> None:
    classifier_dataset = FairFaceCached(
        cache_dir=cache_dir, split="train", res=res, profile="classifier",
        normalization="imagenet",
    )
    image = classifier_dataset[0]["image"]
    print("\n--- profil classifieur ---")
    print(
        "image : {} moyenne={:+.3f} ecart-type={:.3f} (normalisation ImageNet)".format(
            tuple(image.shape), image.mean().item(), image.std().item()
        )
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-dir", default=DEFAULT_CACHE_DIR)
    parser.add_argument("--res", type=int, default=64)
    parser.add_argument("--split", default="train")
    parser.add_argument("--out", default="reports/check_attributs.png")
    args = parser.parse_args()

    dataset = FairFaceCached(
        cache_dir=args.cache_dir, split=args.split, res=args.res, flip=False
    )
    print("Dataset '{}' : {} images en {}px".format(args.split, len(dataset), args.res))

    check_tensors(dataset)
    attribute_grid(dataset, Path(args.out))
    check_sampler(dataset)
    check_augmentation(args.cache_dir, args.res)
    print("\nVerification terminee.")


if __name__ == "__main__":
    main()
