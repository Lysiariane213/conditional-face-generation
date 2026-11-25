"""Produit les figures et rapports de la section Données.

Usage :
    python -m src.report_data --res 128

Les figures sont déterministes (graine fixe) et enregistrées en 200 dpi dans
``reports/figures`` afin d'être insérées directement dans le rapport.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from src.config import (
    AGE_GROUPS,
    ALL_FAIRFACE_AGES,
    GENDERS,
    RACES,
    resolve_data_root,
)
from src.dataset import FairFaceDataset, IMAGENET_MEAN, IMAGENET_STD

COLORS = ["#3B82F6", "#F97316", "#10B981", "#8B5CF6", "#EF4444", "#06B6D4", "#64748B"]


def save_figure(fig: plt.Figure, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("figure -> {}".format(path))


def plot_marginals(df: pd.DataFrame, output: Path) -> None:
    specifications = [
        ("age", AGE_GROUPS, "Tranche d'âge"),
        ("gender", GENDERS, "Genre"),
        ("race", RACES, "Groupe démographique FairFace"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(17, 5))
    for axis, (column, order, title) in zip(axes, specifications):
        counts = df[column].value_counts().reindex(order, fill_value=0)
        bars = axis.bar(range(len(order)), counts.values, color=COLORS[: len(order)])
        axis.set_title(title)
        axis.set_ylabel("Nombre d'images")
        axis.set_xticks(range(len(order)))
        axis.set_xticklabels(order, rotation=35, ha="right")
        axis.grid(axis="y", alpha=0.2)
        for bar, count in zip(bars, counts):
            axis.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height(),
                "{:,}\n{:.1f}%".format(count, count / len(df) * 100).replace(",", " "),
                ha="center",
                va="bottom",
                fontsize=8,
            )
    fig.suptitle("Distribution naturelle de FairFace après filtrage (n={:,})".format(len(df)).replace(",", " "))
    fig.tight_layout()
    save_figure(fig, output)


def plot_intersections(df: pd.DataFrame, output: Path) -> None:
    columns = [(gender, age) for gender in GENDERS for age in AGE_GROUPS]
    matrix = np.zeros((len(RACES), len(columns)), dtype=int)
    grouped = df.groupby(["race", "gender", "age"], observed=True).size()
    for row, race in enumerate(RACES):
        for col, (gender, age) in enumerate(columns):
            matrix[row, col] = int(grouped.get((race, gender, age), 0))

    fig, axis = plt.subplots(figsize=(16, 7))
    image = axis.imshow(np.log1p(matrix), cmap="viridis", aspect="auto")
    for row in range(matrix.shape[0]):
        for col in range(matrix.shape[1]):
            color = "white" if np.log1p(matrix[row, col]) < np.log1p(matrix).mean() else "black"
            axis.text(col, row, str(matrix[row, col]), ha="center", va="center", fontsize=7, color=color)
    axis.set_yticks(range(len(RACES)))
    axis.set_yticklabels(RACES)
    axis.set_xticks(range(len(columns)))
    axis.set_xticklabels(
        ["{} | {}".format("H" if gender == "Male" else "F", age) for gender, age in columns],
        rotation=45,
        ha="right",
    )
    axis.set_xlabel("Genre | tranche d'âge")
    axis.set_title("Intersection âge × genre × groupe (couleur en échelle logarithmique)")
    fig.colorbar(image, ax=axis, label="log(1 + nombre d'images)")
    fig.tight_layout()
    save_figure(fig, output)


def balancing_strategies(df: pd.DataFrame, report_dir: Path, figure_path: Path) -> None:
    keys = ["age", "gender", "race"]
    combo_counts = df.groupby(keys, observed=True).size().rename("natural_count")
    cap = int(combo_counts.quantile(0.75))

    natural = combo_counts.astype(float)
    weighted_sampler = pd.Series(len(df) / len(combo_counts), index=combo_counts.index)
    limited_under = combo_counts.clip(upper=cap).astype(float)
    weighted_loss_effective = pd.Series(1.0, index=combo_counts.index)

    strategies = {
        "Naturel": natural,
        "Sampler pondéré": weighted_sampler,
        "Sous-échant. limité": limited_under,
        "Loss pondérée (effet)": weighted_loss_effective,
    }

    rows = []
    for name, counts in strategies.items():
        normalized = counts / counts.sum()
        for (age, gender, race), share in normalized.items():
            rows.append(
                {
                    "strategy": name,
                    "age": age,
                    "gender": gender,
                    "race": race,
                    "effective_share_percent": float(share * 100),
                }
            )
    comparison = pd.DataFrame(rows)
    comparison.to_csv(report_dir / "balancing_distributions.csv", index=False)

    metadata = {
        "recommended": "Sampler pondéré",
        "natural_images_retained": int(len(df)),
        "weighted_sampler_images_retained": int(len(df)),
        "limited_undersampling_cap_per_combination": cap,
        "limited_undersampling_images_retained": int(limited_under.sum()),
        "limited_undersampling_images_discarded": int(len(df) - limited_under.sum()),
        "strategies": {
            "sampler_pondere": {
                "advantage": "Conserve toutes les images et équilibre les 70 combinaisons.",
                "risk": "Répète davantage les sous-groupes très rares.",
            },
            "sous_echantillonnage_limite": {
                "advantage": "Réduit le déséquilibre sans répétition artificielle.",
                "risk": "Supprime des exemples réels des groupes majoritaires.",
            },
            "loss_ponderee": {
                "advantage": "Conserve les données et le flux naturel des batches.",
                "risk": "Les gradients des exemples rares peuvent devenir instables.",
            },
        },
    }
    (report_dir / "balancing_comparison.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    vocabularies = [("age", AGE_GROUPS), ("gender", GENDERS), ("race", RACES)]
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    for axis, (attribute, vocabulary) in zip(axes, vocabularies):
        x = np.arange(len(vocabulary))
        width = 0.19
        for offset, name in enumerate(strategies):
            subset = comparison[comparison["strategy"] == name]
            shares = (
                subset.groupby(attribute)["effective_share_percent"]
                .sum()
                .reindex(vocabulary, fill_value=0)
            )
            axis.bar(x + (offset - 1.5) * width, shares, width, label=name)
        axis.set_title(attribute.capitalize())
        axis.set_ylabel("Part effective (%)")
        axis.set_xticks(x)
        axis.set_xticklabels(vocabulary, rotation=35, ha="right")
        axis.grid(axis="y", alpha=0.2)
    axes[0].legend(fontsize=8)
    fig.suptitle("Comparaison des stratégies d'équilibrage")
    fig.tight_layout()
    save_figure(fig, figure_path)


def plot_cleaning(report_dir: Path, output: Path) -> None:
    train = json.loads((report_dir / "cleaning_report_train.json").read_text(encoding="utf-8"))
    invalid = train["invalid_labels"]
    categories = [
        "Doublons",
        "Chemins absents",
        "Fichiers corrompus",
        "Labels âge invalides",
        "Labels genre invalides",
        "Labels groupe invalides",
    ]
    values = [
        train["duplicate_file_paths_to_remove"],
        train["missing_files"],
        train["corrupted_files"],
        invalid["age"],
        invalid["gender"],
        invalid["group"],
    ]
    excluded = train["excluded_by_project_age_policy"]

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    axes[0].bar(categories, values, color="#10B981")
    axes[0].set_title("Anomalies détectées avant filtrage")
    axes[0].set_ylabel("Nombre de lignes/fichiers")
    axes[0].tick_params(axis="x", rotation=35)
    if sum(values) == 0:
        axes[0].set_ylim(0, 1)
        axes[0].text(
            (len(categories) - 1) / 2,
            0.5,
            "Aucune anomalie détectée",
            ha="center",
            va="center",
            fontsize=15,
            color="#047857",
            weight="bold",
        )
    else:
        for index, value in enumerate(values):
            axes[0].text(index, value, str(value), ha="center", va="bottom")

    # L'ordre du JSON est celui du comptage, donc arbitraire : il plaçait 0-2 après
    # 10-19. Sur un axe d'âge l'ordre chronologique porte du sens, et son absence se
    # lit comme une erreur.
    labels = [label for label in ALL_FAIRFACE_AGES if label in excluded]
    counts = [excluded[label] for label in labels]
    # Les tranches gardées et écartées ne se justifient pas de la même façon : les
    # extrêmes sortent du périmètre demandé, 10-19 est un refus délibéré.
    colors = ["#DC2626" if label == "10-19" else "#F97316" for label in labels]
    bars = axes[1].bar(labels, counts, color=colors)
    axes[1].set_title(
        "Tranches FairFace écartées du projet : {} images sur {}".format(
            sum(counts), train["rows_raw"]
        )
    )
    axes[1].set_ylabel("Nombre d'images")
    axes[1].tick_params(axis="x", rotation=35)
    for bar, value in zip(bars, counts):
        axes[1].text(bar.get_x() + bar.get_width() / 2, value, str(value), ha="center", va="bottom")
    axes[1].text(
        0.98,
        0.95,
        "rouge : exclusion éthique (mineurs)\norange : hors plage d'âge demandée",
        transform=axes[1].transAxes,
        ha="right",
        va="top",
        fontsize=8,
        color="#444444",
    )
    fig.tight_layout()
    save_figure(fig, output)


def plot_annotated_batch(dataset: FairFaceDataset, output: Path, seed: int) -> None:
    generator = np.random.default_rng(seed)
    indices = generator.choice(len(dataset), size=16, replace=False)
    fig, axes = plt.subplots(4, 4, figsize=(12, 13))
    for axis, index in zip(axes.flat, indices):
        sample = dataset[int(index)]
        image = sample["image"].add(1.0).div(2.0).clamp(0, 1)
        axis.imshow(image.permute(1, 2, 0).numpy())
        axis.set_title(
            "{} | {}\n{}\nID {}".format(
                sample["age"], sample["gender"], sample["group"], sample["id"]
            ),
            fontsize=8,
        )
        axis.axis("off")
    fig.suptitle("Batch FairFace 128×128 normalisé dans [-1, 1] puis dénormalisé pour affichage")
    fig.tight_layout()
    save_figure(fig, output)


def plot_augmentations(cache_dir: str, res: int, output: Path) -> None:
    natural = FairFaceDataset(
        cache_dir=cache_dir, split="train", res=res, profile="generative",
        normalization="pm1", flip=False,
    )
    classifier = FairFaceDataset(
        cache_dir=cache_dir, split="train", res=res, profile="classifier",
        normalization="imagenet", flip=False,
    )
    index = 42
    original = natural[index]["image"].add(1).div(2).clamp(0, 1)
    mean = torch.tensor(IMAGENET_MEAN).view(3, 1, 1)
    std = torch.tensor(IMAGENET_STD).view(3, 1, 1)

    fig, axes = plt.subplots(2, 4, figsize=(12, 6))
    axes[0, 0].imshow(original.permute(1, 2, 0).numpy())
    axes[0, 0].set_title("Baseline générative")
    axes[0, 0].axis("off")
    for axis in axes.flat[1:]:
        augmented = classifier[index]["image"] * std + mean
        axis.imshow(augmented.clamp(0, 1).permute(1, 2, 0).numpy())
        axis.set_title("Crop + couleur légers", fontsize=8)
        axis.axis("off")
    fig.suptitle("Augmentation : baseline générative et profil classifieur")
    fig.tight_layout()
    save_figure(fig, output)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--res", type=int, default=128)
    parser.add_argument("--cache-dir", default="data/cache")
    parser.add_argument("--report-dir", default="reports/data")
    parser.add_argument("--figure-dir", default="reports/figures")
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    data_root = resolve_data_root()
    index_path = data_root / "index_train.csv"
    df = pd.read_csv(index_path)
    report_dir = Path(args.report_dir)
    figure_dir = Path(args.figure_dir)
    report_dir.mkdir(parents=True, exist_ok=True)
    figure_dir.mkdir(parents=True, exist_ok=True)

    plot_marginals(df, figure_dir / "01_distributions_classes.png")
    plot_intersections(df, figure_dir / "02_intersections_age_genre_groupe.png")
    balancing_strategies(df, report_dir, figure_dir / "03_comparaison_equilibrage.png")
    plot_cleaning(report_dir, figure_dir / "04_rapport_nettoyage.png")

    dataset = FairFaceDataset(
        cache_dir=args.cache_dir, split="train", res=args.res,
        profile="generative", normalization="pm1", flip=False,
    )
    plot_annotated_batch(dataset, figure_dir / "05_batch_annote_normalise.png", args.seed)
    plot_augmentations(args.cache_dir, args.res, figure_dir / "06_augmentations.png")
    print("\nRapport de donnees termine.")


if __name__ == "__main__":
    main()
