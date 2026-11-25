"""Test de dimensions et de coherence de StyleGAN2-ADA.

StyleGAN2 accumule des details dont aucun n'est optionnel, et la plupart
echouent silencieusement : une erreur de repartition des styles, une matrice
d'augmentation non inversible ou un chemin residuel mal dimensionne ne levent
aucune exception, ils degradent seulement le resultat au bout de plusieurs
heures. Ce script verifie donc les proprietes, pas seulement les formes.

Usage :
    python -m src.check_stylegan --res 128
"""

from __future__ import annotations

import argparse

import torch

from src.config import NUM_AGE, NUM_GENDER, NUM_RACE
from src.models.stylegan import AdaptiveAugment, Discriminator, Generator, channel_plan

PASS = "  [ok]  "
FAIL = "  [ECHEC] "


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Test de StyleGAN2-ADA")
    parser.add_argument("--res", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--z-dim", type=int, default=512)
    parser.add_argument("--device", type=str, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device(
        args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    )
    batch = args.batch_size
    failures: list[str] = []

    generator = Generator(z_dim=args.z_dim, res=args.res).to(device)
    discriminator = Discriminator(res=args.res).to(device)
    augment = AdaptiveAugment(initial_p=0.5).to(device)

    plan = channel_plan(args.res)
    print("Peripherique : {}".format(device))
    print("Canaux par resolution : {}".format(plan))
    print(
        "G {:,} parametres ({:,} synthese + {:,} mapping) | D {:,} parametres".format(
            sum(p.numel() for p in generator.parameters()),
            sum(p.numel() for p in generator.synthesis.parameters()),
            sum(p.numel() for p in generator.mapping.parameters()),
            sum(p.numel() for p in discriminator.parameters()),
        )
    )

    z = generator.sample_z(batch, device)
    age = torch.randint(0, NUM_AGE, (batch,), device=device)
    gender = torch.randint(0, NUM_GENDER, (batch,), device=device)
    group = torch.randint(0, NUM_RACE, (batch,), device=device)

    print("\n--- 1. Repartition des styles ---")
    expected_ws = 2 + 3 * (args.res.bit_length() - 3)
    if generator.num_ws == expected_ws:
        print(
            "{}{} styles : 2 pour l'etage 4x4 puis 3 par etage".format(
                PASS, generator.num_ws
            )
        )
    else:
        failures.append("nombre de styles")
        print("{}{} styles, attendu {}".format(FAIL, generator.num_ws, expected_ws))

    print("\n--- 2. Passage avant du generateur ---")
    images, ws = generator(z, age, gender, group, return_ws=True)
    if tuple(images.shape) == (batch, 3, args.res, args.res):
        print("{}image {} | ws {}".format(PASS, tuple(images.shape), tuple(ws.shape)))
    else:
        failures.append("forme du generateur")
        print("{}image {}".format(FAIL, tuple(images.shape)))

    print("\n--- 3. Statistiques des activations ---")
    # La demodulation doit maintenir une variance proche de 1 dans le reseau.
    # Une derive franche ici est le symptome d'une egalisation mal appliquee.
    std = images.std().item()
    if 0.2 < std < 5.0:
        print("{}ecart-type de sortie {:.3f}, dans la plage attendue".format(PASS, std))
    else:
        failures.append("variance des activations")
        print("{}ecart-type de sortie {:.3f}, derive suspecte".format(FAIL, std))

    print("\n--- 4. Discriminateur et conditionnement par projection ---")
    logits = discriminator(images, age, gender, group)
    if tuple(logits.shape) == (batch, 1):
        print("{}logits {} valeurs {}".format(
            PASS, tuple(logits.shape), [round(v, 3) for v in logits.flatten().tolist()]
        ))
    else:
        failures.append("forme du discriminateur")
        print("{}logits {}".format(FAIL, tuple(logits.shape)))

    # La projection doit rendre le score dependant de la condition : le meme
    # lot d'images juge sous d'autres attributs doit obtenir d'autres scores.
    other_gender = 1 - gender
    logits_other = discriminator(images, age, other_gender, group)
    gap = (logits - logits_other).abs().mean().item()
    if gap > 1e-4:
        print("{}changer le genre deplace le score de {:.4f} en moyenne".format(PASS, gap))
    else:
        failures.append("projection inactive")
        print("{}le score ne depend pas de la condition".format(FAIL))

    print("\n--- 5. Troncature ---")
    generator.mapping.w_avg.normal_(0, 0.1)
    full = generator(z, age, gender, group, truncation_psi=1.0)
    truncated = generator(z, age, gender, group, truncation_psi=0.5)
    if not torch.allclose(full, truncated):
        print("{}psi=0.5 modifie bien la sortie".format(PASS))
    else:
        failures.append("troncature inactive")
        print("{}psi n'a aucun effet".format(FAIL))

    print("\n--- 6. Melange de styles ---")
    torch.manual_seed(0)
    mixed = generator(z, age, gender, group, style_mixing_prob=1.0)
    if tuple(mixed.shape) == (batch, 3, args.res, args.res):
        print("{}forme conservee sous melange de styles".format(PASS))
    else:
        failures.append("melange de styles")
        print("{}forme {}".format(FAIL, tuple(mixed.shape)))

    print("\n--- 7. Augmentation ADA ---")
    augmented = augment(images)
    if augmented.shape == images.shape:
        changed = (augmented - images).abs().mean().item()
        print("{}forme conservee, ecart moyen {:.4f} a p=0.5".format(PASS, changed))
        if changed < 1e-6:
            failures.append("ADA sans effet")
            print("{}l'augmentation ne modifie rien".format(FAIL))
    else:
        failures.append("forme apres ADA")
        print("{}forme {}".format(FAIL, tuple(augmented.shape)))

    # ADA doit rester differentiable : le gradient du generateur passe par elle.
    probe = images.detach().requires_grad_(True)
    augment(probe).sum().backward()
    if probe.grad is not None and torch.isfinite(probe.grad).all():
        print("{}gradient traversant l'augmentation, fini".format(PASS))
    else:
        failures.append("ADA non differentiable")
        print("{}gradient absent ou non fini a travers l'augmentation".format(FAIL))

    print("\n--- 8. Pilote adaptatif de p ---")
    start = float(augment.p)
    augment.accumulate(torch.ones(64, 1, device=device))
    r_high = augment.tune(num_images=10000)
    rose = float(augment.p) > start
    augment.accumulate(-torch.ones(64, 1, device=device))
    r_low = augment.tune(num_images=10000)
    fell = float(augment.p) < start + 0.1
    if rose and fell:
        print(
            "{}r={:+.1f} fait monter p, r={:+.1f} la fait descendre (p={:.3f})".format(
                PASS, r_high, r_low, float(augment.p)
            )
        )
    else:
        failures.append("pilote de p")
        print("{}p ne reagit pas correctement a r".format(FAIL))

    print("\n--- 9. Penalite R1 a travers l'augmentation ---")
    # C'est le chemin le plus fragile de tout l'entrainement : R1 derive deux
    # fois le discriminateur, et la chaine traverse le grid_sample d'ADA, dont
    # PyTorch ne fournit pas la derivee seconde nativement.
    try:
        probe = images.detach().requires_grad_(True)
        probe_logits = discriminator(augment(probe), age, gender, group)
        (gradient,) = torch.autograd.grad(
            probe_logits.sum(), probe, create_graph=True
        )
        r1 = gradient.square().sum(dim=(1, 2, 3)).mean()
        r1.backward()
        print("{}derivee seconde calculee, R1 = {:.4f}".format(PASS, r1.item()))
    except RuntimeError as error:
        failures.append("double derivee R1 a travers ADA")
        print("{}{}".format(FAIL, error))

    print("\n--- 10. Retropropagation complete ---")
    loss = torch.nn.functional.softplus(-discriminator(augment(images), age, gender, group)).mean()
    loss.backward()
    missing = [n for n, p in generator.named_parameters() if p.grad is None]
    if not missing:
        print("{}tous les parametres du generateur ont recu un gradient".format(PASS))
    else:
        failures.append("gradients manquants")
        print("{}sans gradient : {}".format(FAIL, missing[:6]))

    print("\n" + "=" * 62)
    if failures:
        print("ECHEC : {}".format(", ".join(failures)))
        raise SystemExit(1)
    print("Tous les tests passent. train_stylegan.py peut etre lance.")


if __name__ == "__main__":
    main()
