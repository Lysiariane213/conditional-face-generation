"""Entrainement de StyleGAN2-ADA conditionnel.

Quatre mecanismes s'ajoutent a la boucle adversaire de la baseline, et chacun
repond a un probleme identifie.

**Perte logistique non saturante.** ``softplus(-D(x))`` au lieu de l'entropie
croisee binaire. Le gradient ne s'annule pas quand le discriminateur est tres
confiant, ce qui est precisement la situation ou la baseline cessait
d'apprendre.

**Penalite R1, appliquee paresseusement.** Elle penalise un discriminateur dont
la sortie varie brutalement au voisinage des images reelles. Comme elle exige
une derivee seconde, elle n'est calculee qu'une fois toutes les seize etapes,
avec un poids multiplie d'autant : le cout devient negligeable et l'effet reste
le meme. Le facteur gamma suit la regle automatique de StyleGAN2-ADA,
0,0002 * res^2 / lot.

**Regularisation de longueur de chemin.** Elle demande qu'un deplacement donne
dans l'espace w produise un deplacement d'amplitude comparable dans l'image,
quelle que soit la position. C'est ce qui rend l'espace latent regulier, donc
les interpolations lisses et le controle d'attributs previsible. Egalement
paresseuse, une fois sur quatre.

**Augmentation adaptative du discriminateur.** Voir ``augment.py`` : elle
empeche le discriminateur de memoriser un dataset de taille limitee, ce qui est
le facteur limitant a 64 599 images.

Usage :
    python -m src.training.train_stylegan --steps 100          # smoke test
    python -m src.training.train_stylegan --kimg 5000          # run complet
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from torchvision.utils import make_grid

from src.config import DEFAULT_CACHE_DIR
from src.dataset import FairFaceDataset
from src.models.stylegan import AdaptiveAugment, Discriminator, Generator
from src.utils.ema import ExponentialMovingAverage, decay_from_kimg
from src.utils.save_samples import (
    FIXED_CONDITIONS,
    generate_fixed_grid,
    make_fixed_inputs,
    save_labeled_grid,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="StyleGAN2-ADA conditionnel")

    data = parser.add_argument_group("donnees")
    data.add_argument("--cache-dir", type=str, default=DEFAULT_CACHE_DIR)
    data.add_argument("--res", type=int, default=128)
    data.add_argument("--batch-size", type=int, default=32)
    data.add_argument("--workers", type=int, default=4)
    data.add_argument("--no-balanced", dest="balanced", action="store_false")
    data.add_argument(
        "--no-flip",
        dest="flip",
        action="store_false",
        help="ADA applique deja un retournement, mais celui du dataset est gratuit",
    )

    model = parser.add_argument_group("modele")
    model.add_argument("--z-dim", type=int, default=512)
    model.add_argument("--w-dim", type=int, default=512)
    model.add_argument("--channel-base", type=int, default=16384)
    model.add_argument("--channel-max", type=int, default=512)
    model.add_argument("--mapping-layers", type=int, default=8)
    model.add_argument("--embed-dim", type=int, default=64)

    optim = parser.add_argument_group("optimisation")
    optim.add_argument("--kimg", type=int, default=5000, help="milliers d'images vues")
    optim.add_argument("--steps", type=int, default=0, help="0 = utiliser --kimg")
    optim.add_argument("--lr", type=float, default=0.0025)
    optim.add_argument("--beta1", type=float, default=0.0)
    optim.add_argument("--beta2", type=float, default=0.99)
    optim.add_argument(
        "--r1-gamma",
        type=float,
        default=0.0,
        help="0 = regle automatique 0.0002*res^2/lot",
    )
    optim.add_argument("--d-reg-interval", type=int, default=16)
    optim.add_argument(
        "--pl-weight",
        type=float,
        default=0.0,
        help="regularisation de longueur de chemin. Desactivee par defaut : "
        "profilee a 3,4 s contre 0,4 s pour une etape G, elle representait "
        "a elle seule la moitie du temps total. C'est aussi le reglage que "
        "StyleGAN2-ADA retient pour l'entrainement conditionnel sur petit "
        "dataset. Mettre 2.0 pour la reactiver.",
    )
    optim.add_argument("--g-reg-interval", type=int, default=4)
    optim.add_argument("--pl-decay", type=float, default=0.01)
    optim.add_argument("--pl-batch-shrink", type=int, default=2)
    optim.add_argument(
        "--style-mixing",
        type=float,
        default=0.0,
        help="melange de styles a l'entrainement, egalement desactive par la "
        "configuration conditionnelle de reference. Reste utilisable a "
        "l'inference pour les demonstrations.",
    )
    optim.add_argument("--ema-kimg", type=float, default=10.0)
    optim.add_argument("--no-amp", dest="amp", action="store_false")

    ada = parser.add_argument_group("ADA")
    ada.add_argument("--ada-target", type=float, default=0.6)
    ada.add_argument("--ada-kimg", type=float, default=500.0)
    ada.add_argument("--ada-interval", type=int, default=4)
    ada.add_argument("--ada-initial-p", type=float, default=0.0)
    ada.add_argument("--no-ada", dest="ada", action="store_false")

    io = parser.add_argument_group("sorties")
    io.add_argument("--name", type=str, default="stylegan")
    io.add_argument(
        "--resume",
        type=str,
        default=None,
        help="checkpoint a reprendre : restaure les reseaux, la moyenne mobile, "
        "les optimiseurs, la probabilite ADA et la moyenne de longueur de chemin",
    )
    io.add_argument("--seed", type=int, default=0)
    io.add_argument("--log-every", type=int, default=200)
    io.add_argument("--sample-every", type=int, default=2000)
    io.add_argument("--ckpt-every", type=int, default=10000)
    io.add_argument("--num-latents", type=int, default=8)
    io.add_argument("--truncation-psi", type=float, default=0.7)

    return parser.parse_args()


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)
    torch.backends.cudnn.benchmark = True

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = args.amp and device.type == "cuda"

    run_dir = Path("runs/stylegan") / args.name
    ckpt_dir = Path("checkpoints/stylegan") / args.name
    result_dir = Path("results/stylegan") / args.name
    for directory in (run_dir, ckpt_dir, result_dir / "samples"):
        directory.mkdir(parents=True, exist_ok=True)
    (result_dir / "config.json").write_text(
        json.dumps(vars(args), indent=2), encoding="utf-8"
    )

    r1_gamma = args.r1_gamma or 0.0002 * args.res**2 / args.batch_size

    dataset = FairFaceDataset(
        cache_dir=args.cache_dir,
        split="train",
        res=args.res,
        profile="generative",
        normalization="pm1",
        flip=args.flip,
        return_dict=False,
    )
    sampler = dataset.make_balanced_sampler() if args.balanced else None
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        sampler=sampler,
        shuffle=sampler is None,
        num_workers=args.workers,
        pin_memory=device.type == "cuda",
        drop_last=True,
        persistent_workers=args.workers > 0,
    )

    generator = Generator(
        z_dim=args.z_dim,
        w_dim=args.w_dim,
        res=args.res,
        embedding_dim=args.embed_dim,
        mapping_layers=args.mapping_layers,
        channel_base=args.channel_base,
        channel_max=args.channel_max,
    ).to(device)
    discriminator = Discriminator(
        res=args.res,
        embedding_dim=args.embed_dim,
        cmap_dim=args.w_dim,
        channel_base=args.channel_base,
        channel_max=args.channel_max,
    ).to(device)
    augment = AdaptiveAugment(
        target=args.ada_target,
        kimg=args.ada_kimg,
        initial_p=args.ada_initial_p,
    ).to(device)

    ema_decay = decay_from_kimg(args.batch_size, args.ema_kimg)
    ema = ExponentialMovingAverage(generator, ema_decay)

    # Les intervalles paresseux modifient le pas effectif : on corrige les
    # hyperparametres d'Adam pour que le comportement soit identique a une
    # regularisation appliquee a chaque etape.
    def lazy_adam(parameters, interval: int) -> torch.optim.Adam:
        ratio = interval / (interval + 1)
        return torch.optim.Adam(
            parameters,
            lr=args.lr * ratio,
            betas=(args.beta1**ratio, args.beta2**ratio),
            eps=1e-8,
        )

    opt_g = lazy_adam(generator.parameters(), args.g_reg_interval)
    opt_d = lazy_adam(discriminator.parameters(), args.d_reg_interval)

    start_step = 0
    resumed_path_length = 0.0
    if args.resume:
        checkpoint = torch.load(args.resume, map_location=device, weights_only=True)
        generator.load_state_dict(checkpoint["generator"])
        ema.module.load_state_dict(checkpoint["generator_ema"])
        discriminator.load_state_dict(checkpoint["discriminator"])
        opt_g.load_state_dict(checkpoint["opt_g"])
        opt_d.load_state_dict(checkpoint["opt_d"])
        augment.p.fill_(float(checkpoint["ada_p"]))
        resumed_path_length = float(checkpoint.get("path_length_mean", 0.0))
        start_step = int(checkpoint["step"])
        print(
            "Reprise depuis {} : pas {}, ADA p {:.3f}".format(
                args.resume, start_step, float(augment.p)
            )
        )

    fixed = make_fixed_inputs(
        z_dim=args.z_dim,
        num_latents=args.num_latents,
        seed=args.seed,
        device=device,
    )
    writer = SummaryWriter(str(run_dir))
    csv_path = result_dir / "losses.csv"
    appending = args.resume is not None and csv_path.is_file()
    csv_file = csv_path.open("a" if appending else "w", newline="", encoding="utf-8")
    csv_writer = csv.writer(csv_file)
    if not appending:
        csv_writer.writerow(
            [
                "step",
                "kimg",
                "loss_d",
                "loss_g",
                "d_real",
                "d_fake",
                "ada_p",
                "ada_r",
                "diversite",
            ]
        )

    max_steps = args.steps or (args.kimg * 1000 // args.batch_size)
    print(
        "{} images | lot {} | {} pas prevus ({} kimg) | AMP bfloat16 {}".format(
            len(dataset),
            args.batch_size,
            max_steps,
            args.kimg,
            "actif" if use_amp else "inactif",
        )
    )
    print(
        "G {:,} parametres | D {:,} parametres | R1 gamma {:.4f} | EMA decay {:.5f}".format(
            sum(p.numel() for p in generator.parameters()),
            sum(p.numel() for p in discriminator.parameters()),
            r1_gamma,
            ema_decay,
        )
    )
    print(
        "ADA {} | melange de styles {:.0%} | TensorBoard : tensorboard --logdir runs/stylegan\n".format(
            "actif, cible r={}".format(args.ada_target) if args.ada else "inactif",
            args.style_mixing,
        )
    )

    def autocast():
        return torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp)

    def maybe_augment(images: torch.Tensor) -> torch.Tensor:
        return augment(images) if args.ada else images

    def save_grid(step: int) -> None:
        images = generate_fixed_grid(
            ema.module, fixed, truncation_psi=args.truncation_psi
        )
        save_labeled_grid(
            images,
            fixed["row_labels"],
            fixed["num_latents"],
            result_dir / "samples" / "step_{:07d}.png".format(step),
            title="StyleGAN2-ADA - pas {} (psi={})".format(step, args.truncation_psi),
        )
        writer.add_image(
            "echantillons/grille_fixe",
            make_grid(images.add(1).div(2).clamp(0, 1), nrow=fixed["num_latents"]),
            step,
        )

    def save_checkpoint(step: int) -> None:
        torch.save(
            {
                "step": step,
                "args": vars(args),
                "generator": generator.state_dict(),
                "generator_ema": ema.module.state_dict(),
                "discriminator": discriminator.state_dict(),
                "opt_g": opt_g.state_dict(),
                "opt_d": opt_d.state_dict(),
                "ada_p": float(augment.p),
                "path_length_mean": float(path_length_mean),
                "fixed_conditions": FIXED_CONDITIONS,
            },
            ckpt_dir / "step_{:07d}.pt".format(step),
        )

    path_length_mean = torch.full((), resumed_path_length, device=device)
    step = start_step
    ada_r = 0.0
    start = time.time()
    stop = False
    if start_step == 0:
        save_grid(0)

    while not stop:
        for images, labels in loader:
            real = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            age, gender, group = labels[:, 0], labels[:, 1], labels[:, 2]
            batch = real.size(0)

            # --- Discriminateur ---------------------------------------------
            opt_d.zero_grad(set_to_none=True)
            with autocast():
                z = generator.sample_z(batch, device)
                fake = generator(
                    z, age, gender, group, style_mixing_prob=args.style_mixing
                )
                real_logits = discriminator(maybe_augment(real), age, gender, group)
                fake_logits = discriminator(
                    maybe_augment(fake.detach()), age, gender, group
                )
                loss_d = (
                    F.softplus(-real_logits).mean() + F.softplus(fake_logits).mean()
                )
            loss_d.backward()

            if args.ada:
                augment.accumulate(real_logits)

            if step % args.d_reg_interval == 0:
                # Sous autocast comme le reste : en simple precision cette
                # double derivee coutait 2,5 s, soit sept fois une etape D
                # complete. bfloat16 partage l'exposant de fp32, il n'y a donc
                # pas de risque de debordement, et la reduction est accumulee
                # en fp32 pour ne pas perdre la penalite dans l'arrondi.
                real_probe = real.detach().requires_grad_(True)
                with autocast():
                    probe_logits = discriminator(
                        maybe_augment(real_probe), age, gender, group
                    )
                (gradient,) = torch.autograd.grad(
                    probe_logits.sum(), real_probe, create_graph=True
                )
                r1 = gradient.float().square().sum(dim=(1, 2, 3)).mean()
                (r1 * (r1_gamma / 2) * args.d_reg_interval).backward()

            opt_d.step()

            # --- Generateur -------------------------------------------------
            opt_g.zero_grad(set_to_none=True)
            with autocast():
                z = generator.sample_z(batch, device)
                fake = generator(
                    z,
                    age,
                    gender,
                    group,
                    style_mixing_prob=args.style_mixing,
                    update_w_avg=True,
                )
                logits = discriminator(maybe_augment(fake), age, gender, group)
                loss_g = F.softplus(-logits).mean()
            loss_g.backward()

            if args.pl_weight > 0 and step % args.g_reg_interval == 0:
                small = max(batch // args.pl_batch_shrink, 1)
                z = generator.sample_z(small, device)
                with autocast():
                    pl_fake, ws = generator(
                        z,
                        age[:small],
                        gender[:small],
                        group[:small],
                        return_ws=True,
                    )
                # Un deplacement aleatoire de norme unite dans l'image, dont on
                # mesure la sensibilite par rapport a w.
                noise = torch.randn_like(pl_fake) / args.res
                (gradient,) = torch.autograd.grad(
                    (pl_fake * noise).sum(), ws, create_graph=True
                )
                lengths = gradient.float().square().sum(dim=2).mean(dim=1).sqrt()
                path_length_mean = path_length_mean.lerp(
                    lengths.mean().detach(), args.pl_decay
                )
                penalty = (lengths - path_length_mean).square().mean()
                (penalty * args.pl_weight * args.g_reg_interval).backward()

            opt_g.step()

            step += 1
            ema.update(generator, step)

            if args.ada and step % args.ada_interval == 0:
                ada_r = augment.tune(args.batch_size * args.ada_interval)

            if not torch.isfinite(loss_d) or not torch.isfinite(loss_g):
                print(
                    "\nARRET pas {} : perte non finie (D={}, G={}).".format(
                        step, loss_d.item(), loss_g.item()
                    ),
                    flush=True,
                )
                save_checkpoint(step)
                stop = True
                break

            if step % args.log_every == 0:
                with torch.no_grad():
                    d_real = real_logits.float().mean().item()
                    d_fake = fake_logits.float().mean().item()
                    diversity = fake.float().std(dim=0).mean().item()
                kimg = step * args.batch_size / 1000.0
                writer.add_scalar("perte/discriminateur", loss_d.item(), step)
                writer.add_scalar("perte/generateur", loss_g.item(), step)
                writer.add_scalar("logit/reel", d_real, step)
                writer.add_scalar("logit/genere", d_fake, step)
                writer.add_scalar("ada/probabilite", float(augment.p), step)
                writer.add_scalar("ada/statistique_r", ada_r, step)
                writer.add_scalar("diversite/ecart_type_lot", diversity, step)
                csv_writer.writerow(
                    [
                        step,
                        round(kimg, 2),
                        round(loss_d.item(), 5),
                        round(loss_g.item(), 5),
                        round(d_real, 5),
                        round(d_fake, 5),
                        round(float(augment.p), 5),
                        round(ada_r, 5),
                        round(diversity, 5),
                    ]
                )
                csv_file.flush()
                print(
                    "{:>6.0f} kimg | pas {:>7} | D {:.4f} | G {:.4f} | "
                    "logits {:+.2f}/{:+.2f} | ADA p {:.3f} r {:+.2f} | "
                    "diversite {:.3f} | {:.1f} pas/s".format(
                        kimg,
                        step,
                        loss_d.item(),
                        loss_g.item(),
                        d_real,
                        d_fake,
                        float(augment.p),
                        ada_r,
                        diversity,
                        (step - start_step) / (time.time() - start),
                    ),
                    flush=True,
                )

            if step % args.sample_every == 0:
                save_grid(step)
            if step % args.ckpt_every == 0:
                save_checkpoint(step)
            if step >= max_steps:
                stop = True
                break

    save_grid(step)
    save_checkpoint(step)
    csv_file.close()
    writer.close()

    print(
        "\nTermine : {} pas ({:.0f} kimg) en {:.1f} min.".format(
            step, step * args.batch_size / 1000.0, (time.time() - start) / 60
        )
    )
    print("Checkpoints : {}".format(ckpt_dir))
    print("Planches    : {}".format(result_dir / "samples"))


if __name__ == "__main__":
    main()
