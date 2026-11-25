"""FID et precision d'attributs, pour cGAN comme pour StyleGAN.

Trois decisions de protocole determinent si les chiffres veulent dire quelque
chose. Elles sont faciles a rater et chacune biaise le resultat dans un sens
different.

**Les conditions du FID sont tirees de la distribution reelle, pas
uniformement.** Le FID compare deux distributions d'images. Si on genere des
attributs equirepartis alors que le jeu de reference est desequilibre, le FID
mesurera cet ecart de composition demographique en plus de la qualite visuelle,
et penalisera un generateur parfait. On tire donc les conditions en piochant des
lignes d'etiquettes reelles, ce qui aligne les deux distributions sur tout ce
qui n'est pas la qualite d'image.

**Le FID se calcule sans troncature.** La troncature rapproche les latents de
leur moyenne : elle embellit chaque image mais retrecit la distribution, ce que
le FID sanctionne lourdement. La mesurer a psi=0,7 donnerait un mauvais score a
un bon modele. C'est aussi la convention de la litterature, ce qui rend nos
chiffres comparables aux siens.

**La precision d'attributs, elle, se mesure sur les 70 combinaisons en parts
egales.** L'objectif inverse du precedent : on veut savoir si le controle
fonctionne partout, y compris sur les combinaisons rares que la distribution
reelle ne fournirait presque jamais.

Enfin les fausses images sont quantifiees en uint8 avant toute mesure, comme les
vraies qui sortent d'un cache uint8. Comparer des flottants a des entiers
introduirait un ecart mesurable qui n'a rien a voir avec le modele.

Usage :
    python -m src.eval.evaluate --checkpoints checkpoints/stylegan/v1/step_0078125.pt
    python -m src.eval.evaluate --checkpoints checkpoints/stylegan/v1/*.pt --num-fid 10000
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torchmetrics.image.fid import FrechetInceptionDistance

from src.config import (
    AGE_LABELS_FR,
    DEFAULT_CACHE_DIR,
    NUM_AGE,
    NUM_GENDER,
    NUM_RACE,
    RACE_LABELS_FR,
    RACES,
)
from src.dataset import IMAGENET_MEAN, IMAGENET_STD
from src.eval.classifier import AttributeClassifier
from src.eval.generators import GeneratorBundle, load_generator

ATTRIBUTES = ("age", "gender", "race")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluation quantitative")
    parser.add_argument("--checkpoints", type=str, nargs="+", required=True)
    parser.add_argument("--cache-dir", type=str, default=DEFAULT_CACHE_DIR)
    parser.add_argument("--split", type=str, default="train")
    parser.add_argument("--res", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument(
        "--num-fid",
        type=int,
        default=50000,
        help="images generees pour le FID. 50000 est la convention ; 10000 "
        "suffit pour classer des checkpoints entre eux",
    )
    parser.add_argument("--num-per-combo", type=int, default=100)
    parser.add_argument(
        "--num-real",
        type=int,
        default=0,
        help="limite le jeu de reference (0 = tout). Un FID n'est comparable "
        "qu'a un autre FID calcule sur la meme reference",
    )
    parser.add_argument(
        "--truncation-psi",
        type=float,
        default=1.0,
        help="uniquement pour StyleGAN, et laisse a 1.0 pour le FID",
    )
    parser.add_argument(
        "--accuracy-psi",
        type=float,
        default=0.7,
        help="troncature utilisee pour la precision d'attributs, ou elle est "
        "legitime puisqu'on ne mesure pas la diversite",
    )
    parser.add_argument(
        "--classifier",
        type=str,
        default="checkpoints/classifier/attributes.pt",
    )
    parser.add_argument("--skip-fid", action="store_true")
    parser.add_argument("--skip-accuracy", action="store_true")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=str, default="results/evaluation.json")
    return parser.parse_args()


def to_uint8(images: torch.Tensor) -> torch.Tensor:
    """[-1, 1] flottant -> [0, 255] entier, comme les images du cache."""
    return images.add(1.0).mul(127.5).clamp(0, 255).round().to(torch.uint8)


class FidScorer:
    """FID sur plusieurs generateurs sans recalculer les statistiques reelles.

    Faire passer les 64 599 images de reference dans InceptionV3 coute plus cher
    que de generer les fausses. Comme la reference ne change jamais d'un
    checkpoint a l'autre, on la calcule une fois : ``reset_real_features=False``
    demande a torchmetrics de conserver moyenne et covariance reelles quand on
    remet a zero le cote genere.
    """

    def __init__(self, device: torch.device, batch_size: int) -> None:
        self.metric = FrechetInceptionDistance(
            feature=2048, normalize=False, reset_real_features=False
        ).to(device)
        self.device = device
        self.batch_size = batch_size

    def load_reals(self, real_images: np.ndarray) -> None:
        for start in range(0, len(real_images), self.batch_size):
            chunk = np.array(real_images[start : start + self.batch_size], dtype=np.uint8)
            batch = torch.from_numpy(chunk).permute(0, 3, 1, 2).to(self.device)
            self.metric.update(batch, real=True)

    def score(
        self,
        bundle: GeneratorBundle,
        real_labels: np.ndarray,
        num_fake: int,
        truncation_psi: float,
        seed: int,
    ) -> float:
        self.metric.reset()
        rng = np.random.default_rng(seed)
        torch_generator = torch.Generator(device=self.device).manual_seed(seed)
        produced = 0
        while produced < num_fake:
            count = min(self.batch_size, num_fake - produced)
            # Conditions piochees dans les etiquettes reelles : voir l'en-tete.
            rows = rng.integers(0, len(real_labels), size=count)
            labels = torch.from_numpy(real_labels[rows].astype(np.int64)).to(self.device)
            with torch.autocast(
                "cuda", dtype=torch.bfloat16, enabled=self.device.type == "cuda"
            ):
                images = bundle.sample(
                    labels[:, 0],
                    labels[:, 1],
                    labels[:, 2],
                    truncation_psi=truncation_psi,
                    generator=torch_generator,
                )
            self.metric.update(to_uint8(images.float()), real=False)
            produced += count

        return self.metric.compute().item()


def measure_judge_on_real(
    classifier: torch.nn.Module,
    cache_dir: str,
    res: int,
    num_samples: int,
    batch_size: int,
    device: torch.device,
    seed: int,
) -> dict[str, float]:
    """Precision du juge sur des images reelles, tirees comme les generees.

    Le checkpoint du juge contient deja sa precision de validation, mais mesuree
    sur la distribution naturelle du dataset, dominee par les combinaisons
    frequentes. Or on interroge le generateur sur les 70 combinaisons en parts
    egales. Comparer un score uniforme a une reference naturelle surestimerait
    l'echec du generateur, puisque les combinaisons rares sont aussi les plus
    dures a reconnaitre. On rejoue donc la reference avec le meme tirage
    equilibre, et sur le meme nombre d'images.

    C'est cette reference qui rend le score « les trois attributes corrects »
    interpretable : il n'existe aucune raison qu'un juge imparfait sur trois
    attributs les trouve tous les trois simultanement dans 100 % des cas, meme
    sur des photographies authentiques.
    """
    from torch.utils.data import DataLoader

    from src.dataset import FairFaceCached

    dataset = FairFaceCached(
        cache_dir=cache_dir,
        split="val",
        res=res,
        profile="generative",
        normalization="imagenet",
        flip=False,
        return_dict=False,
    )
    torch.manual_seed(seed)
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        sampler=dataset.make_balanced_sampler(num_samples=num_samples),
        num_workers=0,
    )

    correct = {name: 0 for name in ATTRIBUTES}
    exact = 0
    total = 0
    for images, labels in loader:
        images = images.to(device)
        labels = labels.to(device)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            logits = classifier(images)
        predictions = torch.stack(
            [logits[name].float().argmax(dim=1) for name in ATTRIBUTES], dim=1
        )
        matches = predictions == labels
        for index, name in enumerate(ATTRIBUTES):
            correct[name] += matches[:, index].sum().item()
        exact += matches.all(dim=1).sum().item()
        total += images.shape[0]

    return {
        **{name: correct[name] / total for name in ATTRIBUTES},
        "exact": exact / total,
        "total": total,
    }


def compute_attribute_accuracy(
    bundle: GeneratorBundle,
    classifier: torch.nn.Module,
    num_per_combo: int,
    batch_size: int,
    device: torch.device,
    truncation_psi: float,
    seed: int,
) -> dict:
    mean = torch.tensor(IMAGENET_MEAN, device=device).view(1, -1, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=device).view(1, -1, 1, 1)
    torch_generator = torch.Generator(device=device).manual_seed(seed)

    combinations = [
        (age, gender, race)
        for age in range(NUM_AGE)
        for gender in range(NUM_GENDER)
        for race in range(NUM_RACE)
    ]
    requested = torch.tensor(combinations, device=device).repeat_interleave(
        num_per_combo, dim=0
    )

    correct = {name: 0 for name in ATTRIBUTES}
    exact = 0
    per_race = torch.zeros(NUM_RACE, dtype=torch.long)
    per_race_total = torch.zeros(NUM_RACE, dtype=torch.long)
    per_age = torch.zeros(NUM_AGE, dtype=torch.long)
    per_age_total = torch.zeros(NUM_AGE, dtype=torch.long)
    total = 0

    for start in range(0, len(requested), batch_size):
        target = requested[start : start + batch_size]
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            images = bundle.sample(
                target[:, 0],
                target[:, 1],
                target[:, 2],
                truncation_psi=truncation_psi,
                generator=torch_generator,
            )
        # Aller-retour par uint8 : le juge doit voir exactement l'image qu'on
        # publierait, pas un flottant de precision superieure.
        normalized = to_uint8(images.float()).float().div(255.0).sub(mean).div(std)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            logits = classifier(normalized)

        predictions = torch.stack(
            [logits[name].float().argmax(dim=1) for name in ATTRIBUTES], dim=1
        )
        matches = predictions == target
        for index, name in enumerate(ATTRIBUTES):
            correct[name] += matches[:, index].sum().item()
        exact += matches.all(dim=1).sum().item()

        for race in range(NUM_RACE):
            mask = target[:, 2] == race
            per_race[race] += matches[mask, 2].sum().item()
            per_race_total[race] += mask.sum().item()
        for age in range(NUM_AGE):
            mask = target[:, 0] == age
            per_age[age] += matches[mask, 0].sum().item()
            per_age_total[age] += mask.sum().item()
        total += target.shape[0]

    return {
        "total": total,
        **{name: correct[name] / total for name in ATTRIBUTES},
        "exact": exact / total,
        "par_origine": {
            RACES[i]: per_race[i].item() / max(per_race_total[i].item(), 1)
            for i in range(NUM_RACE)
        },
        "par_age": {
            str(i): per_age[i].item() / max(per_age_total[i].item(), 1)
            for i in range(NUM_AGE)
        },
    }


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    cache = Path(args.cache_dir)
    real_images = np.load(
        cache / "{}_{}.npy".format(args.split, args.res), mmap_mode="r"
    )
    real_labels = np.load(cache / "{}_{}_labels.npy".format(args.split, args.res))
    if args.num_real:
        real_images = real_images[: args.num_real]
        real_labels = real_labels[: args.num_real]

    classifier = None
    classifier_reference: dict[str, float] = {}
    if not args.skip_accuracy:
        checkpoint = torch.load(args.classifier, map_location=device, weights_only=True)
        classifier = AttributeClassifier(pretrained=False).to(device)
        classifier.load_state_dict(checkpoint["model"])
        classifier.eval().requires_grad_(False)
        classifier_reference = measure_judge_on_real(
            classifier,
            args.cache_dir,
            args.res,
            args.num_per_combo * NUM_AGE * NUM_GENDER * NUM_RACE,
            args.batch_size,
            device,
            args.seed,
        )
        print(
            "Juge sur images reelles, tirage equilibre identique a celui des "
            "images generees :\n"
            "  age {:.1%} | genre {:.1%} | origine {:.1%} | les trois {:.1%} "
            "({} images)".format(
                classifier_reference["age"],
                classifier_reference["gender"],
                classifier_reference["race"],
                classifier_reference["exact"],
                classifier_reference["total"],
            )
        )
        print("C'est le plafond de la mesure, pas 100 %.\n")

    scorer = None
    if not args.skip_fid:
        print(
            "Reference FID : {} images reelles ({}) | {} images generees "
            "par checkpoint".format(len(real_images), args.split, args.num_fid)
        )
        scorer = FidScorer(device, args.batch_size)
        scorer.load_reals(real_images)
        print("Statistiques reelles calculees une fois pour toutes.\n", flush=True)

    # PowerShell ne developpe pas les jokers pour les commandes externes : on
    # s'en charge ici, sinon "v1/*.pt" arriverait tel quel.
    paths: list[Path] = []
    for pattern in args.checkpoints:
        matches = sorted(Path().glob(pattern)) if "*" in pattern else [Path(pattern)]
        if not matches:
            raise FileNotFoundError("Aucun checkpoint pour '{}'".format(pattern))
        paths.extend(matches)

    results = []
    for path in paths:
        bundle = load_generator(path, device)
        entry: dict = {
            "checkpoint": str(path),
            "modele": bundle.kind,
            "pas": bundle.step,
            "kimg": bundle.kimg,
        }

        if scorer is not None:
            entry["fid"] = scorer.score(
                bundle,
                real_labels,
                args.num_fid,
                args.truncation_psi,
                args.seed,
            )
            print(
                "{:<10} pas {:>7} | FID {:>7.2f}".format(
                    bundle.kind, bundle.step, entry["fid"]
                ),
                flush=True,
            )

        if classifier is not None:
            accuracy = compute_attribute_accuracy(
                bundle,
                classifier,
                args.num_per_combo,
                args.batch_size,
                device,
                args.accuracy_psi if bundle.kind == "stylegan" else 1.0,
                args.seed,
            )
            # Rapporte au plafond du juge : c'est la seule lecture qui a un sens,
            # 100 % etant hors d'atteinte meme pour de vraies photographies.
            accuracy["relatif"] = {
                key: accuracy[key] / classifier_reference[key]
                for key in (*ATTRIBUTES, "exact")
            }
            entry["precision"] = accuracy
            print(
                "{:<10} pas {:>7} | age {:.1%} | genre {:.1%} | origine {:.1%} "
                "| les trois {:.1%} ({} images)".format(
                    bundle.kind,
                    bundle.step,
                    accuracy["age"],
                    accuracy["gender"],
                    accuracy["race"],
                    accuracy["exact"],
                    accuracy["total"],
                ),
                flush=True,
            )
            print(
                "{:<10}           | en part du plafond du juge : age {:.0%} | "
                "genre {:.0%} | origine {:.0%} | les trois {:.0%}".format(
                    "",
                    accuracy["relatif"]["age"],
                    accuracy["relatif"]["gender"],
                    accuracy["relatif"]["race"],
                    accuracy["relatif"]["exact"],
                ),
                flush=True,
            )

        results.append(entry)
        del bundle
        torch.cuda.empty_cache()

    output = {
        "configuration": vars(args),
        "juge_sur_reel": classifier_reference,
        "resultats": results,
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(output, indent=2), encoding="utf-8")

    if len(results) > 1 and not args.skip_fid:
        best = min(results, key=lambda r: r["fid"])
        print(
            "\nMeilleur FID : {} a {} pas ({:.2f})".format(
                best["modele"], best["pas"], best["fid"]
            )
        )

    if results and "precision" in results[-1]:
        detail = results[-1]["precision"]
        print("\nDetail du dernier modele, precision par origine demandee :")
        for race, value in detail["par_origine"].items():
            print("  {:<22} {:>6.1%}".format(RACE_LABELS_FR.get(race, race), value))
        print("\nPrecision par tranche d'age demandee :")
        for index, value in detail["par_age"].items():
            label = AGE_LABELS_FR[list(AGE_LABELS_FR)[int(index)]]
            print("  {:<22} {:>6.1%}".format(label, value))

    print("\nResultats : {}".format(out_path))


if __name__ == "__main__":
    main()
