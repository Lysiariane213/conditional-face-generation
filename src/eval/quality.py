"""Inception Score et diversite LPIPS, avec leurs references sur images reelles.

Les deux metriques que le sujet nomme a cote du FID. Chacune est calculee aussi
sur les images reelles, et cette symetrie n'est pas une precaution decorative :
sans elle, ni l'une ni l'autre ne serait interpretable.

**L'Inception Score est mal adapte aux visages, et c'est mesurable.** Il note
deux choses a la fois : la confiance avec laquelle un classifieur ImageNet
reconnait un objet dans l'image, et la variete des categories obtenues sur
l'ensemble. Or ImageNet contient mille categories d'objets, dont aucune n'est
« visage humain ». Toutes nos images, vraies comme fausses, tombent donc dans une
poignee de categories arbitraires, et le score s'ecrase. Le calculer sur FairFace
donne la mesure de cette inadequation : si les vraies photographies obtiennent un
score aussi bas que nos images generees, le score ne mesure pas la qualite. On le
rapporte parce que le sujet le demande, et on le rapporte avec sa reference,
parce que c'est la seule facon de le rapporter honnetement.

**La diversite LPIPS, elle, est informative.** LPIPS compare deux images dans
l'espace des activations d'un reseau, ce qui est bien plus proche du jugement
humain qu'une difference de pixels. En tirant des paires d'images generees sous
la *meme* commande, on mesure si le modele sait produire des personnes
differentes a attributs constants, ou s'il ressort toujours le meme visage.
Une valeur faible signale un effondrement de mode.

La reference est la meme mesure sur des paires de vraies photographies partageant
ces attributs. Elle donne le niveau de diversite qui existe reellement dans la
population, et c'est le bon point de comparaison : depasser ce niveau ne serait
pas une qualite, cela voudrait dire que le modele invente de la variabilite qui
n'existe pas.

Usage :
    python -m src.eval.quality --checkpoints checkpoints/stylegan/v1/step_0078125.pt
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torchmetrics.image.inception import InceptionScore
from torchmetrics.image.lpip import LearnedPerceptualImagePatchSimilarity

from src.config import DEFAULT_CACHE_DIR, NUM_AGE, NUM_GENDER, NUM_RACE
from src.eval.evaluate import to_uint8
from src.eval.generators import GeneratorBundle, load_generator


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Inception Score et LPIPS")
    parser.add_argument("--checkpoints", type=str, nargs="+", required=True)
    parser.add_argument("--cache-dir", type=str, default=DEFAULT_CACHE_DIR)
    parser.add_argument("--split", type=str, default="train")
    parser.add_argument("--res", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-is", type=int, default=10000)
    parser.add_argument(
        "--pairs-per-condition",
        type=int,
        default=32,
        help="paires par combinaison d'attributs pour la diversite LPIPS",
    )
    parser.add_argument("--truncation-psi", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=str, default="results/eval_quality.json")
    return parser.parse_args()


def to_pm1(images_uint8: np.ndarray, device: torch.device) -> torch.Tensor:
    """(N, H, W, C) uint8 -> (N, C, H, W) dans [-1, 1], ce que LPIPS attend."""
    tensor = torch.from_numpy(np.ascontiguousarray(images_uint8)).to(device)
    return tensor.permute(0, 3, 1, 2).float().div(127.5).sub(1.0)


def inception_score_real(
    real_images: np.ndarray,
    num_images: int,
    batch_size: int,
    device: torch.device,
    seed: int,
) -> tuple[float, float]:
    metric = InceptionScore(normalize=False).to(device)
    rng = np.random.default_rng(seed)
    rows = np.sort(rng.choice(len(real_images), size=num_images, replace=False))
    for start in range(0, num_images, batch_size):
        chunk = np.array(real_images[rows[start : start + batch_size]], dtype=np.uint8)
        batch = torch.from_numpy(chunk).permute(0, 3, 1, 2).to(device)
        metric.update(batch)
    mean, std = metric.compute()
    del metric
    torch.cuda.empty_cache()
    return float(mean), float(std)


def inception_score_fake(
    bundle: GeneratorBundle,
    real_labels: np.ndarray,
    num_images: int,
    batch_size: int,
    device: torch.device,
    truncation_psi: float,
    seed: int,
) -> tuple[float, float]:
    metric = InceptionScore(normalize=False).to(device)
    rng = np.random.default_rng(seed)
    torch_generator = torch.Generator(device=device).manual_seed(seed)
    produced = 0
    while produced < num_images:
        count = min(batch_size, num_images - produced)
        rows = rng.integers(0, len(real_labels), size=count)
        labels = torch.from_numpy(real_labels[rows].astype(np.int64)).to(device)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            images = bundle.sample(
                labels[:, 0],
                labels[:, 1],
                labels[:, 2],
                truncation_psi=truncation_psi,
                generator=torch_generator,
            )
        metric.update(to_uint8(images.float()))
        produced += count
    mean, std = metric.compute()
    del metric
    torch.cuda.empty_cache()
    return float(mean), float(std)


def lpips_diversity_fake(
    bundle: GeneratorBundle,
    pairs_per_condition: int,
    batch_size: int,
    device: torch.device,
    truncation_psi: float,
    seed: int,
) -> float:
    metric = LearnedPerceptualImagePatchSimilarity(
        net_type="alex", normalize=False
    ).to(device)
    torch_generator = torch.Generator(device=device).manual_seed(seed)

    conditions = [
        (age, gender, race)
        for age in range(NUM_AGE)
        for gender in range(NUM_GENDER)
        for race in range(NUM_RACE)
    ]
    half = max(batch_size // 2, 1)

    for condition in conditions:
        remaining = pairs_per_condition
        while remaining > 0:
            count = min(half, remaining)
            target = torch.tensor(condition, device=device).repeat(2 * count, 1)
            with torch.autocast(
                "cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"
            ):
                images = bundle.sample(
                    target[:, 0],
                    target[:, 1],
                    target[:, 2],
                    truncation_psi=truncation_psi,
                    generator=torch_generator,
                )
            # Requantifier en uint8 avant de comparer : les images reelles
            # viennent d'un cache uint8, et LPIPS est assez sensible pour que
            # l'ecart de precision se voie sur la troisieme decimale.
            images = to_uint8(images.float()).float().div(127.5).sub(1.0)
            metric.update(images[:count], images[count:])
            remaining -= count

    value = float(metric.compute())
    del metric
    torch.cuda.empty_cache()
    return value


def lpips_diversity_real(
    real_images: np.ndarray,
    real_labels: np.ndarray,
    pairs_per_condition: int,
    batch_size: int,
    device: torch.device,
    seed: int,
) -> tuple[float, int]:
    metric = LearnedPerceptualImagePatchSimilarity(
        net_type="alex", normalize=False
    ).to(device)
    rng = np.random.default_rng(seed)

    # Regroupement par combinaison exacte d'attributs : comparer deux visages de
    # profils differents mesurerait l'ecart entre profils, pas la diversite a
    # l'interieur d'un profil.
    buckets: dict[tuple[int, int, int], list[int]] = {}
    for index, row in enumerate(real_labels):
        buckets.setdefault((int(row[0]), int(row[1]), int(row[2])), []).append(index)

    used = 0
    half = max(batch_size // 2, 1)
    for indices in buckets.values():
        if len(indices) < 2:
            continue
        remaining = pairs_per_condition
        pool = np.asarray(indices)
        while remaining > 0:
            count = min(half, remaining)
            left = rng.choice(pool, size=count)
            right = rng.choice(pool, size=count)
            # Une paire d'images identiques donnerait une distance nulle et
            # tirerait la moyenne vers le bas sans raison.
            collisions = left == right
            if collisions.any():
                right[collisions] = rng.choice(pool, size=int(collisions.sum()))
            keep = left != right
            if not keep.any():
                remaining -= count
                continue
            first = to_pm1(np.array(real_images[np.sort(left[keep])]), device)
            second = to_pm1(np.array(real_images[np.sort(right[keep])]), device)
            metric.update(first, second)
            used += int(keep.sum())
            remaining -= count

    value = float(metric.compute())
    del metric
    torch.cuda.empty_cache()
    return value, used


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    cache = Path(args.cache_dir)
    real_images = np.load(
        cache / "{}_{}.npy".format(args.split, args.res), mmap_mode="r"
    )
    real_labels = np.load(cache / "{}_{}_labels.npy".format(args.split, args.res))

    print("References sur images reelles ({} images)".format(len(real_images)))
    is_real = inception_score_real(
        real_images, args.num_is, args.batch_size, device, args.seed
    )
    print("  Inception Score  {:.3f} +/- {:.3f}".format(*is_real), flush=True)
    lpips_real, pairs_real = lpips_diversity_real(
        real_images,
        real_labels,
        args.pairs_per_condition,
        args.batch_size,
        device,
        args.seed,
    )
    print(
        "  Diversite LPIPS  {:.4f}   ({} paires a attributs identiques)\n".format(
            lpips_real, pairs_real
        ),
        flush=True,
    )

    paths: list[Path] = []
    for pattern in args.checkpoints:
        matches = sorted(Path().glob(pattern)) if "*" in pattern else [Path(pattern)]
        paths.extend(matches)

    results = []
    for path in paths:
        bundle = load_generator(path, device)
        is_fake = inception_score_fake(
            bundle,
            real_labels,
            args.num_is,
            args.batch_size,
            device,
            args.truncation_psi,
            args.seed,
        )
        lpips_fake = lpips_diversity_fake(
            bundle,
            args.pairs_per_condition,
            args.batch_size,
            device,
            args.truncation_psi,
            args.seed,
        )
        results.append(
            {
                "checkpoint": str(path),
                "modele": bundle.kind,
                "pas": bundle.step,
                "inception_score": is_fake[0],
                "inception_score_ecart": is_fake[1],
                "diversite_lpips": lpips_fake,
                "diversite_relative": lpips_fake / lpips_real,
            }
        )
        print(
            "{:<10} pas {:>7} | IS {:.3f} +/- {:.3f} | LPIPS {:.4f} "
            "({:.0%} de la diversite reelle)".format(
                bundle.kind,
                bundle.step,
                is_fake[0],
                is_fake[1],
                lpips_fake,
                lpips_fake / lpips_real,
            ),
            flush=True,
        )
        del bundle
        torch.cuda.empty_cache()

    output = {
        "configuration": vars(args),
        "reel": {
            "inception_score": is_real[0],
            "inception_score_ecart": is_real[1],
            "diversite_lpips": lpips_real,
            "paires": pairs_real,
        },
        "resultats": results,
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(output, indent=2), encoding="utf-8")
    print("\nResultats : {}".format(out_path))


if __name__ == "__main__":
    main()
