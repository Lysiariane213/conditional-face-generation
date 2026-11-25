"""Entrainement de la baseline cGAN conditionnelle.

Un tour comporte deux temps, jamais simultanes. On entraine d'abord le
discriminateur sur un lot reel puis sur un lot genere, le generateur restant
fige. On entraine ensuite le generateur a faire repondre « reelle » au
discriminateur, celui-ci restant fige. Les images generees sont detachees du
graphe pendant le temps du discriminateur, sans quoi sa mise a jour
retropropagerait aussi dans le generateur.

Piege a connaitre : dans un entrainement ordinaire une perte qui descend
signifie que le modele s'ameliore. Ici c'est faux. Les deux pertes oscillent
sans converger, puisque chaque reseau rend la tache de l'autre plus difficile.
Un discriminateur dont la perte tombe vers zero est meme un mauvais signe : il
gagne trop, ses gradients saturent et le generateur n'apprend plus rien. C'est
pourquoi on suit aussi sa precision, et surtout la grille fixe.

Trois ecarts par rapport a la recette minimale, tous justifies :

- le sampler equilibre de la Phase 1 est actif par defaut. Sans lui, les
  combinaisons d'attributs rares ne sont presque jamais vues, et le
  conditionnement echouerait precisement sur elles ;
- une moyenne mobile exponentielle des poids du generateur sert a
  l'echantillonnage. Elle coute une copie du reseau et lisse le bruit
  d'oscillation propre a l'entrainement adversaire ;
- le retournement horizontal est actif, seule augmentation qui laisse la
  distribution des visages invariante.

Usage :
    python -m src.training.train_cgan --steps 50               # smoke test
    python -m src.training.train_cgan --epochs 40              # run complet
    python -m src.training.train_cgan --r1-gamma 0 --name dcgan_strict
"""

from __future__ import annotations

import argparse
import copy
import csv
import json
import time
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from torchvision.utils import make_grid

from src.config import DEFAULT_CACHE_DIR
from src.dataset import FairFaceDataset
from src.models.cgan import Discriminator, Generator
from src.utils.save_samples import (
    FIXED_CONDITIONS,
    generate_fixed_grid,
    make_fixed_inputs,
    save_labeled_grid,
)


class ExponentialMovingAverage:
    """Copie lissee des poids du generateur, utilisee pour echantillonner.

    La decroissance est bridee pendant les premiers pas. Sans ce rodage, une
    decroissance de 0,999 laisse encore 0,999^400 = 67 % de l'initialisation
    aleatoire dans la copie apres 400 pas : les planches de suivi montreraient
    du bruit uniforme alors que le generateur vivant progresse deja, et on
    conclurait a tort a un effondrement.
    """

    def __init__(self, model: nn.Module, decay: float) -> None:
        self.decay = decay
        self.module = copy.deepcopy(model).eval()
        for parameter in self.module.parameters():
            parameter.requires_grad_(False)

    @torch.no_grad()
    def update(self, model: nn.Module, step: int) -> None:
        decay = min(self.decay, (1.0 + step) / (10.0 + step))
        for target, source in zip(self.module.parameters(), model.parameters()):
            target.lerp_(source.detach(), 1.0 - decay)
        # Les statistiques de BatchNorm ne sont pas des parametres appris : on
        # les recopie telles quelles plutot que de les lisser.
        for target, source in zip(self.module.buffers(), model.buffers()):
            target.copy_(source)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Baseline cGAN conditionnelle")

    data = parser.add_argument_group("donnees")
    data.add_argument("--cache-dir", type=str, default=DEFAULT_CACHE_DIR)
    data.add_argument("--res", type=int, default=128)
    data.add_argument("--batch-size", type=int, default=64)
    data.add_argument("--workers", type=int, default=4)
    data.add_argument(
        "--no-balanced",
        dest="balanced",
        action="store_false",
        help="desactive le sampler pondere et echantillonne uniformement",
    )
    data.add_argument("--no-flip", dest="flip", action="store_false")

    model = parser.add_argument_group("modele")
    model.add_argument("--z-dim", type=int, default=128)
    model.add_argument("--embed-dim", type=int, default=16)
    model.add_argument("--g-channels", type=int, default=1024)
    model.add_argument("--d-channels", type=int, default=64)
    model.add_argument(
        "--spectral",
        action="store_true",
        help="active la normalisation spectrale ; mesuree comme nuisible sur "
        "cette pile convolutive non residuelle, voir discriminator.py",
    )
    model.add_argument(
        "--d-pooling",
        type=str,
        default="sum",
        choices=("sum", "mean"),
        help="reduction spatiale du discriminateur ; mean ecrase les logits "
        "quand la normalisation spectrale est active",
    )

    optim = parser.add_argument_group("optimisation")
    optim.add_argument("--epochs", type=int, default=40)
    optim.add_argument("--steps", type=int, default=0, help="0 = illimite (smoke test)")
    optim.add_argument("--lr-g", type=float, default=2e-4)
    optim.add_argument("--lr-d", type=float, default=2e-4)
    optim.add_argument("--beta1", type=float, default=0.5)
    optim.add_argument("--beta2", type=float, default=0.999)
    optim.add_argument("--ema-decay", type=float, default=0.999)
    optim.add_argument(
        "--label-smoothing",
        type=float,
        default=0.0,
        help="cible des reels a 1-valeur, freine un discriminateur trop sur de lui",
    )
    optim.add_argument(
        "--r1-gamma",
        type=float,
        default=10.0,
        help="penalite R1 sur les reels : penalise un discriminateur dont la "
        "sortie varie brutalement autour des vraies images. C'est le "
        "stabilisateur retenu, la normalisation spectrale ayant echoue ici. "
        "Mettre 0 pour obtenir la baseline DCGAN stricte.",
    )
    optim.add_argument("--r1-interval", type=int, default=16)
    optim.add_argument("--no-amp", dest="amp", action="store_false")

    io = parser.add_argument_group("sorties")
    io.add_argument("--name", type=str, default="baseline")
    io.add_argument(
        "--resume",
        type=str,
        default=None,
        help="checkpoint a reprendre : restaure les deux reseaux, la moyenne "
        "mobile, les deux optimiseurs et le compteur de pas",
    )
    io.add_argument("--seed", type=int, default=0)
    io.add_argument("--log-every", type=int, default=50)
    io.add_argument("--sample-every", type=int, default=500)
    io.add_argument("--ckpt-every", type=int, default=2000)
    io.add_argument("--num-latents", type=int, default=8)

    return parser.parse_args()


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)
    torch.backends.cudnn.benchmark = True

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = args.amp and device.type == "cuda"

    run_dir = Path("runs/cgan") / args.name
    ckpt_dir = Path("checkpoints/cgan") / args.name
    result_dir = Path("results/baseline") / args.name
    for directory in (run_dir, ckpt_dir, result_dir / "samples"):
        directory.mkdir(parents=True, exist_ok=True)
    (result_dir / "config.json").write_text(
        json.dumps(vars(args), indent=2), encoding="utf-8"
    )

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
        embedding_dim=args.embed_dim,
        base_channels=args.g_channels,
        res=args.res,
    ).to(device)
    discriminator = Discriminator(
        embedding_dim=args.embed_dim,
        base_channels=args.d_channels,
        res=args.res,
        spectral=args.spectral,
        pooling=args.d_pooling,
    ).to(device)
    ema = ExponentialMovingAverage(generator, args.ema_decay)

    opt_g = torch.optim.Adam(
        generator.parameters(), lr=args.lr_g, betas=(args.beta1, args.beta2)
    )
    opt_d = torch.optim.Adam(
        discriminator.parameters(), lr=args.lr_d, betas=(args.beta1, args.beta2)
    )
    criterion = nn.BCEWithLogitsLoss()

    start_step, start_epoch = 0, 1
    if args.resume:
        checkpoint = torch.load(args.resume, map_location=device, weights_only=True)
        generator.load_state_dict(checkpoint["generator"])
        ema.module.load_state_dict(checkpoint["generator_ema"])
        discriminator.load_state_dict(checkpoint["discriminator"])
        opt_g.load_state_dict(checkpoint["opt_g"])
        opt_d.load_state_dict(checkpoint["opt_d"])
        start_step = int(checkpoint["step"])
        start_epoch = int(checkpoint["epoch"])
        print(
            "Reprise depuis {} : pas {}, epoch {}".format(
                args.resume, start_step, start_epoch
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
    # En reprise on complete le journal existant au lieu de l'ecraser : les
    # courbes du rapport doivent couvrir tout l'entrainement.
    appending = args.resume is not None and csv_path.is_file()
    csv_file = csv_path.open("a" if appending else "w", newline="", encoding="utf-8")
    csv_writer = csv.writer(csv_file)
    if not appending:
        csv_writer.writerow(
            [
                "step",
                "epoch",
                "loss_d",
                "loss_g",
                "d_real",
                "d_fake",
                "acc_real",
                "acc_fake",
                "diversite",
            ]
        )

    steps_per_epoch = len(loader)
    print(
        "{} images | {} lots par epoch | sampler {} | AMP bfloat16 {}".format(
            len(dataset),
            steps_per_epoch,
            "equilibre" if args.balanced else "uniforme",
            "actif" if use_amp else "inactif",
        )
    )
    print(
        "G {:,} parametres | D {:,} parametres | normalisation spectrale {}".format(
            sum(p.numel() for p in generator.parameters()),
            sum(p.numel() for p in discriminator.parameters()),
            "active" if args.spectral else "desactivee",
        )
    )
    print("TensorBoard : tensorboard --logdir runs/cgan\n")

    def autocast():
        return torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp)

    def save_grid(step: int) -> None:
        images = generate_fixed_grid(ema.module, fixed)
        save_labeled_grid(
            images,
            fixed["row_labels"],
            fixed["num_latents"],
            result_dir / "samples" / "step_{:07d}.png".format(step),
            title="cGAN baseline - pas {}".format(step),
        )
        writer.add_image(
            "echantillons/grille_fixe",
            make_grid(
                images.add(1).div(2).clamp(0, 1),
                nrow=fixed["num_latents"],
            ),
            step,
        )

    def save_checkpoint(step: int, epoch: int) -> None:
        torch.save(
            {
                "step": step,
                "epoch": epoch,
                "args": vars(args),
                "generator": generator.state_dict(),
                "generator_ema": ema.module.state_dict(),
                "discriminator": discriminator.state_dict(),
                "opt_g": opt_g.state_dict(),
                "opt_d": opt_d.state_dict(),
                "fixed_conditions": FIXED_CONDITIONS,
            },
            ckpt_dir / "step_{:07d}.pt".format(step),
        )

    step = start_step
    start = time.time()
    stop = False
    if start_step == 0:
        save_grid(0)

    for epoch in range(start_epoch, args.epochs + 1):
        if stop:
            break
        for images, labels in loader:
            real = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            age, gender, group = labels[:, 0], labels[:, 1], labels[:, 2]
            batch = real.size(0)

            # --- Temps 1 : le discriminateur -------------------------------
            opt_d.zero_grad(set_to_none=True)
            with autocast():
                logits_real = discriminator(real, age, gender, group)
                z = generator.sample_z(batch, device)
                fake = generator(z, age, gender, group)
                logits_fake = discriminator(fake.detach(), age, gender, group)

                target_real = torch.full_like(logits_real, 1.0 - args.label_smoothing)
                loss_d = criterion(logits_real, target_real) + criterion(
                    logits_fake, torch.zeros_like(logits_fake)
                )
            loss_d.backward()

            # La penalite R1 exige une derivee seconde : on la calcule en
            # simple precision, hors autocast, et une fois toutes les
            # r1_interval etapes en compensant son poids d'autant.
            if args.r1_gamma > 0 and step % args.r1_interval == 0:
                real_grad = real.detach().requires_grad_(True)
                logits = discriminator(real_grad, age, gender, group)
                (gradient,) = torch.autograd.grad(
                    logits.sum(), real_grad, create_graph=True
                )
                penalty = gradient.pow(2).flatten(1).sum(1).mean()
                (0.5 * args.r1_gamma * args.r1_interval * penalty).backward()

            opt_d.step()

            # --- Temps 2 : le generateur -----------------------------------
            opt_g.zero_grad(set_to_none=True)
            with autocast():
                z = generator.sample_z(batch, device)
                fake = generator(z, age, gender, group)
                logits = discriminator(fake, age, gender, group)
                # Forme non saturante : on maximise le score attribue aux
                # fausses images plutot que de minimiser celui des vraies.
                loss_g = criterion(logits, torch.ones_like(logits))
            loss_g.backward()
            opt_g.step()

            step += 1
            ema.update(generator, step)

            if not torch.isfinite(loss_d) or not torch.isfinite(loss_g):
                print(
                    "\nARRET pas {} : perte non finie (D={}, G={}). "
                    "Reduire les taux d'apprentissage ou activer --r1-gamma 10.".format(
                        step, loss_d.item(), loss_g.item()
                    )
                )
                save_checkpoint(step, epoch)
                stop = True
                break

            if step % args.log_every == 0:
                with torch.no_grad():
                    d_real = logits_real.float().mean().item()
                    d_fake = logits_fake.float().mean().item()
                    acc_real = (logits_real > 0).float().mean().item()
                    acc_fake = (logits_fake < 0).float().mean().item()
                    # Ecart-type pixel a pixel entre les images d'un meme lot.
                    # C'est le detecteur d'effondrement le plus direct : s'il
                    # tend vers zero, le generateur produit la meme image quels
                    # que soient le bruit et la condition. A titre de repere,
                    # un lot reel se situe autour de 0,45.
                    diversity = fake.float().std(dim=0).mean().item()
                writer.add_scalar("perte/discriminateur", loss_d.item(), step)
                writer.add_scalar("perte/generateur", loss_g.item(), step)
                writer.add_scalar("logit/reel", d_real, step)
                writer.add_scalar("logit/genere", d_fake, step)
                writer.add_scalar("precision_d/reel", acc_real, step)
                writer.add_scalar("precision_d/genere", acc_fake, step)
                writer.add_scalar("diversite/ecart_type_lot", diversity, step)
                writer.add_scalar("lr/generateur", opt_g.param_groups[0]["lr"], step)
                csv_writer.writerow(
                    [
                        step,
                        epoch,
                        round(loss_d.item(), 5),
                        round(loss_g.item(), 5),
                        round(d_real, 5),
                        round(d_fake, 5),
                        round(acc_real, 5),
                        round(acc_fake, 5),
                        round(diversity, 5),
                    ]
                )
                csv_file.flush()
                elapsed = time.time() - start
                print(
                    "epoch {:>3} | pas {:>6} | D {:.4f} | G {:.4f} | "
                    "logits {:+.2f}/{:+.2f} | diversite {:.4f} | {:.1f} pas/s".format(
                        epoch,
                        step,
                        loss_d.item(),
                        loss_g.item(),
                        d_real,
                        d_fake,
                        diversity,
                        (step - start_step) / elapsed,
                    ),
                    flush=True,
                )
                if step >= 500 and diversity < 0.02:
                    print(
                        "  ATTENTION effondrement : le lot genere n'a presque "
                        "aucune variance. Verifier que le discriminateur separe "
                        "reellement (logits proches de zero = discriminateur aveugle).",
                        flush=True,
                    )

            if step % args.sample_every == 0:
                save_grid(step)
            if step % args.ckpt_every == 0:
                save_checkpoint(step, epoch)
            if args.steps and step >= args.steps:
                stop = True
                break

    save_grid(step)
    save_checkpoint(step, epoch)
    csv_file.close()
    writer.close()

    print(
        "\nTermine : {} pas en {:.1f} min.".format(step, (time.time() - start) / 60)
    )
    print("Checkpoints : {}".format(ckpt_dir))
    print("Planches    : {}".format(result_dir / "samples"))
    print("Courbes     : {}".format(csv_path))


if __name__ == "__main__":
    main()
