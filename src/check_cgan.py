"""Test de dimensions du cGAN, a passer avant tout entrainement.

Une erreur de forme decouverte au bout de trois heures d'entrainement coute
trois heures. La meme erreur se voit en deux secondes sur un lot de quatre
images artificielles. Ce script est donc la barriere placee devant
``train_cgan.py`` : tant qu'il ne passe pas, on ne lance rien.

Il verifie six choses :

1. le generateur sort bien (B, 3, res, res) ;
2. sa sortie tient dans [-1, 1], donc la Tanh est en place ;
3. le discriminateur sort bien (B, 1), sans sigmoide finale ;
4. les gradients remontent jusqu'aux deux reseaux ;
5. la condition atteint reellement la sortie, verifie par le gradient des
   tables d'embedding, car un cablage oublie ne produit aucune erreur et se
   traduirait seulement par un conditionnement muet ;
6. un vrai lot du cache traverse le discriminateur, ce qui valide au passage
   l'accord entre la normalisation des donnees et la sortie du generateur.

Usage :
    python -m src.check_cgan --res 128
"""

from __future__ import annotations

import argparse

import torch
from torch import nn

from src.config import DEFAULT_CACHE_DIR, NUM_AGE, NUM_GENDER, NUM_RACE
from src.dataset import FairFaceDataset
from src.models.cgan import Discriminator, Generator

PASS = "  [ok]  "
FAIL = "  [ECHEC] "


def count_parameters(module: nn.Module) -> int:
    return sum(p.numel() for p in module.parameters() if p.requires_grad)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Test de dimensions du cGAN")
    parser.add_argument("--res", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--z-dim", type=int, default=128)
    parser.add_argument("--embed-dim", type=int, default=16)
    parser.add_argument("--cache-dir", type=str, default=DEFAULT_CACHE_DIR)
    parser.add_argument("--spectral", action="store_true")
    parser.add_argument("--device", type=str, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device(
        args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    )
    batch = args.batch_size
    failures: list[str] = []

    print("Peripherique : {}".format(device))
    print(
        "Vocabulaire  : {} tranches d'age, {} genres, {} groupes".format(
            NUM_AGE, NUM_GENDER, NUM_RACE
        )
    )

    generator = Generator(
        z_dim=args.z_dim, embedding_dim=args.embed_dim, res=args.res
    ).to(device)
    discriminator = Discriminator(
        embedding_dim=args.embed_dim, res=args.res, spectral=args.spectral
    ).to(device)

    condition_dim = generator.condition.output_dim
    print(
        "\nGenerator     : {:>11,} parametres | entree {} = {} (bruit) + {} (condition)".format(
            count_parameters(generator), args.z_dim + condition_dim, args.z_dim, condition_dim
        )
    )
    print(
        "Discriminator : {:>11,} parametres | normalisation spectrale : {}".format(
            count_parameters(discriminator), "oui" if args.spectral else "non"
        )
    )

    z = generator.sample_z(batch, device)
    age = torch.randint(0, NUM_AGE, (batch,), device=device)
    gender = torch.randint(0, NUM_GENDER, (batch,), device=device)
    group = torch.randint(0, NUM_RACE, (batch,), device=device)

    print("\n--- 1. Passage avant du generateur ---")
    fake = generator(z, age, gender, group)
    expected = (batch, 3, args.res, args.res)
    if tuple(fake.shape) == expected:
        print("{}forme {}".format(PASS, tuple(fake.shape)))
    else:
        failures.append("forme du generateur")
        print("{}forme {}, attendu {}".format(FAIL, tuple(fake.shape), expected))

    print("\n--- 2. Intervalle de sortie ---")
    low, high = fake.min().item(), fake.max().item()
    if -1.0001 <= low and high <= 1.0001:
        print("{}[{:+.4f}, {:+.4f}] contenu dans [-1, 1]".format(PASS, low, high))
    else:
        failures.append("intervalle de sortie")
        print("{}[{:+.4f}, {:+.4f}] deborde de [-1, 1]".format(FAIL, low, high))

    print("\n--- 3. Passage avant du discriminateur ---")
    logits = discriminator(fake, age, gender, group)
    if tuple(logits.shape) == (batch, 1):
        print("{}forme {}".format(PASS, tuple(logits.shape)))
    else:
        failures.append("forme du discriminateur")
        print("{}forme {}, attendu {}".format(FAIL, tuple(logits.shape), (batch, 1)))
    print(
        "         logits {} : une sigmoide finale les aurait bornes a [0, 1]".format(
            [round(v, 3) for v in logits.detach().flatten().tolist()]
        )
    )

    print("\n--- 4. Retropropagation ---")
    loss = nn.functional.binary_cross_entropy_with_logits(
        logits, torch.ones_like(logits)
    )
    loss.backward()
    g_missing = [n for n, p in generator.named_parameters() if p.grad is None]
    d_missing = [n for n, p in discriminator.named_parameters() if p.grad is None]
    if not g_missing and not d_missing:
        print("{}tous les parametres des deux reseaux ont recu un gradient".format(PASS))
    else:
        failures.append("gradients manquants")
        print("{}sans gradient - G : {} | D : {}".format(FAIL, g_missing, d_missing))

    print("\n--- 5. La condition atteint-elle la sortie ? ---")
    for name, table in (
        ("age", generator.condition.age),
        ("genre", generator.condition.gender),
        ("groupe", generator.condition.group),
    ):
        norm = table.weight.grad.abs().sum().item() if table.weight.grad is not None else 0.0
        if norm > 0:
            print("{}embedding {:<7} : gradient cumule {:.3e}".format(PASS, name, norm))
        else:
            failures.append("condition {} non cablee".format(name))
            print("{}embedding {:<7} : gradient nul, condition ignoree".format(FAIL, name))

    print("\n--- 6. Compatibilite avec un vrai lot du cache ---")
    try:
        dataset = FairFaceDataset(
            cache_dir=args.cache_dir,
            split="train",
            res=args.res,
            profile="generative",
            normalization="pm1",
            flip=True,
            return_dict=False,
        )
        images, labels = zip(*[dataset[i] for i in range(batch)])
        real = torch.stack(images).to(device)
        real_labels = torch.stack(labels).to(device)
        real_logits = discriminator(
            real, real_labels[:, 0], real_labels[:, 1], real_labels[:, 2]
        )
        print(
            "{}lot reel {} dans [{:+.3f}, {:+.3f}] -> logits {}".format(
                PASS,
                tuple(real.shape),
                real.min().item(),
                real.max().item(),
                tuple(real_logits.shape),
            )
        )
        print("         {} images disponibles dans le cache".format(len(dataset)))
    except FileNotFoundError as error:
        print("  [saute] {}".format(error))

    print("\n" + "=" * 62)
    if failures:
        print("ECHEC : {}".format(", ".join(failures)))
        print("Corriger l'architecture avant de lancer train_cgan.py.")
        raise SystemExit(1)
    print("Tous les tests passent. train_cgan.py peut etre lance.")


if __name__ == "__main__":
    main()
