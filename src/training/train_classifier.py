"""Entrainement du classifieur d'attributs servant de juge.

Deux decisions meritent une justification, parce qu'elles vont a l'encontre de
ce qu'on ferait pour un classifieur ordinaire.

**Echantillonnage equilibre.** Le dataset est desequilibre, et un classifieur
entraine sur cette distribution apprend le desequilibre comme un a priori : il
predira « europeen » par defaut parce que c'est plus souvent juste. Or on va
l'interroger sur les 70 combinaisons d'attributs en proportions egales. Un juge
qui a un a priori penaliserait injustement le generateur sur les combinaisons
rares. On lui donne donc une distribution uniforme, exactement celle sur
laquelle il sera interroge.

**Augmentation forte a l'entrainement, aucune en validation.** Le recadrage et
le jitter de couleur rendent le juge insensible aux petites differences de
cadrage et de teinte entre images reelles et generees. Sans cela, il pourrait
distinguer les deux sur des indices sans rapport avec les attributs. En
validation on retire toute augmentation, sinon la precision mesuree ne
correspondrait a rien de reproductible.

Usage :
    python -m src.training.train_classifier --epochs 10
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader

from src.config import DEFAULT_CACHE_DIR, RACE_LABELS_FR, RACES
from src.dataset import FairFaceCached
from src.eval.classifier import AttributeClassifier

ATTRIBUTES = ("age", "gender", "race")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Classifieur d'attributs FairFace")
    parser.add_argument("--cache-dir", type=str, default=DEFAULT_CACHE_DIR)
    parser.add_argument("--res", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--label-smoothing", type=float, default=0.05)
    parser.add_argument("--no-balanced", dest="balanced", action="store_false")
    parser.add_argument("--no-amp", dest="amp", action="store_false")
    parser.add_argument("--name", type=str, default="attributes")
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args()


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    use_amp: bool,
) -> dict[str, float]:
    model.eval()
    correct = {name: 0 for name in ATTRIBUTES}
    total = 0
    # Matrice de confusion de l'origine : c'est l'attribut le plus difficile,
    # et savoir quelles classes il melange est necessaire pour interpreter les
    # scores du generateur.
    confusion = torch.zeros(len(RACES), len(RACES), dtype=torch.long)

    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            logits = model(images)

        for index, name in enumerate(ATTRIBUTES):
            prediction = logits[name].float().argmax(dim=1)
            correct[name] += (prediction == labels[:, index]).sum().item()
            if name == "race":
                for truth, predicted in zip(labels[:, index].cpu(), prediction.cpu()):
                    confusion[truth, predicted] += 1
        total += images.size(0)

    model.train()
    accuracies = {name: correct[name] / total for name in ATTRIBUTES}
    accuracies["confusion_race"] = confusion.tolist()
    accuracies["total"] = total
    return accuracies


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)
    torch.backends.cudnn.benchmark = True

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = args.amp and device.type == "cuda"

    ckpt_dir = Path("checkpoints/classifier")
    result_dir = Path("results/classifier") / args.name
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    result_dir.mkdir(parents=True, exist_ok=True)

    train_set = FairFaceCached(
        cache_dir=args.cache_dir,
        split="train",
        res=args.res,
        profile="classifier",
        normalization="imagenet",
        return_dict=False,
    )
    val_set = FairFaceCached(
        cache_dir=args.cache_dir,
        split="val",
        res=args.res,
        profile="generative",
        normalization="imagenet",
        flip=False,
        return_dict=False,
    )

    sampler = train_set.make_balanced_sampler() if args.balanced else None
    train_loader = DataLoader(
        train_set,
        batch_size=args.batch_size,
        sampler=sampler,
        shuffle=sampler is None,
        num_workers=args.workers,
        pin_memory=device.type == "cuda",
        drop_last=True,
        persistent_workers=args.workers > 0,
    )
    val_loader = DataLoader(
        val_set,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=device.type == "cuda",
        persistent_workers=args.workers > 0,
    )

    model = AttributeClassifier(pretrained=True).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )
    total_steps = args.epochs * len(train_loader)
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=args.lr, total_steps=total_steps, pct_start=0.25
    )

    print(
        "{} images d'entrainement, {} de validation | lot {} | {} epochs "
        "({} pas) | echantillonnage {}".format(
            len(train_set),
            len(val_set),
            args.batch_size,
            args.epochs,
            total_steps,
            "equilibre" if args.balanced else "naturel",
        )
    )
    print(
        "ResNet-18 pre-entraine ImageNet, {:,} parametres | AMP bfloat16 {}\n".format(
            sum(p.numel() for p in model.parameters()),
            "actif" if use_amp else "inactif",
        )
    )

    best = 0.0
    history: list[dict] = []
    start = time.time()

    for epoch in range(1, args.epochs + 1):
        running = 0.0
        seen = 0
        for images, labels in train_loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                logits = model(images)
                # Les trois pertes sont simplement sommees : les tetes sont
                # independantes et aucune n'est plus importante qu'une autre.
                loss = sum(
                    F.cross_entropy(
                        logits[name],
                        labels[:, index],
                        label_smoothing=args.label_smoothing,
                    )
                    for index, name in enumerate(ATTRIBUTES)
                )
            loss.backward()
            optimizer.step()
            schedule.step()

            running += loss.item() * images.size(0)
            seen += images.size(0)

        metrics = evaluate(model, val_loader, device, use_amp)
        mean_accuracy = sum(metrics[name] for name in ATTRIBUTES) / len(ATTRIBUTES)
        history.append(
            {
                "epoch": epoch,
                "loss": running / seen,
                **{name: metrics[name] for name in ATTRIBUTES},
                "moyenne": mean_accuracy,
            }
        )
        print(
            "epoch {:>3} | perte {:.4f} | age {:.1%} | genre {:.1%} | "
            "origine {:.1%} | moyenne {:.1%} | {:.1f} min".format(
                epoch,
                running / seen,
                metrics["age"],
                metrics["gender"],
                metrics["race"],
                mean_accuracy,
                (time.time() - start) / 60,
            ),
            flush=True,
        )

        if mean_accuracy > best:
            best = mean_accuracy
            torch.save(
                {
                    "epoch": epoch,
                    "args": vars(args),
                    "model": model.state_dict(),
                    "val_accuracy": {name: metrics[name] for name in ATTRIBUTES},
                    "confusion_race": metrics["confusion_race"],
                },
                ckpt_dir / "{}.pt".format(args.name),
            )

    (result_dir / "history.json").write_text(
        json.dumps(history, indent=2), encoding="utf-8"
    )

    final = torch.load(ckpt_dir / "{}.pt".format(args.name), weights_only=True)
    print(
        "\nMeilleur modele : epoch {} | age {:.1%} | genre {:.1%} | origine {:.1%}".format(
            final["epoch"],
            final["val_accuracy"]["age"],
            final["val_accuracy"]["gender"],
            final["val_accuracy"]["race"],
        )
    )
    print(
        "\nCes trois valeurs sont le plafond de la mesure : une precision egale\n"
        "sur des images generees signifie un controle parfait, pas un echec."
    )

    confusion = torch.tensor(final["confusion_race"])
    print("\nPrecision par origine (diagonale de la matrice de confusion) :")
    for index, race in enumerate(RACES):
        support = confusion[index].sum().item()
        accuracy = confusion[index, index].item() / max(support, 1)
        print(
            "  {:<22} {:>6.1%}  ({} images)".format(
                RACE_LABELS_FR.get(race, race), accuracy, support
            )
        )

    print("\nCheckpoint : {}".format(ckpt_dir / "{}.pt".format(args.name)))


if __name__ == "__main__":
    main()
