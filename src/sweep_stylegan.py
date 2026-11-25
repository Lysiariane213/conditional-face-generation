"""Balayage taille de lot x largeur du reseau, en images par seconde.

La conclusion du profilage est que le GPU portable plafonne a environ
48 TFLOPS en bfloat16 et que les convolutions de StyleGAN tournent deja a ce
regime : il n'y a plus rien a gagner cote code. Reste a choisir un point de
fonctionnement, et la bonne unite n'est pas le pas par seconde mais l'image par
seconde, seule grandeur qui se traduise en duree d'entrainement.

Usage :
    python -m src.sweep_stylegan
"""

from __future__ import annotations

import argparse
import time

import torch
from torch.nn import functional as F

from src.config import NUM_AGE, NUM_GENDER, NUM_RACE
from src.models.stylegan import AdaptiveAugment, Discriminator, Generator, channel_plan


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Balayage de configurations")
    parser.add_argument("--res", type=int, default=128)
    parser.add_argument("--repeats", type=int, default=8)
    parser.add_argument("--batches", type=int, nargs="+", default=[32, 64])
    parser.add_argument(
        "--channel-bases", type=int, nargs="+", default=[16384, 8192]
    )
    return parser.parse_args()


def time_configuration(
    res: int, batch: int, channel_base: int, repeats: int
) -> tuple[float, float, int]:
    device = torch.device("cuda")
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    generator = Generator(res=res, channel_base=channel_base).to(device)
    discriminator = Discriminator(res=res, channel_base=channel_base).to(device)
    augment = AdaptiveAugment(initial_p=0.3).to(device)
    opt_g = torch.optim.Adam(generator.parameters(), lr=0.0025)
    opt_d = torch.optim.Adam(discriminator.parameters(), lr=0.0025)

    real = torch.randn(batch, 3, res, res, device=device)
    age = torch.randint(0, NUM_AGE, (batch,), device=device)
    gender = torch.randint(0, NUM_GENDER, (batch,), device=device)
    group = torch.randint(0, NUM_RACE, (batch,), device=device)
    parameters = sum(p.numel() for p in generator.parameters()) + sum(
        p.numel() for p in discriminator.parameters()
    )

    def step(with_r1: bool) -> None:
        opt_d.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            fake = generator(generator.sample_z(batch, device), age, gender, group)
            loss = (
                F.softplus(-discriminator(augment(real), age, gender, group)).mean()
                + F.softplus(
                    discriminator(augment(fake.detach()), age, gender, group)
                ).mean()
            )
        loss.backward()
        if with_r1:
            probe = real.detach().requires_grad_(True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = discriminator(augment(probe), age, gender, group)
            (gradient,) = torch.autograd.grad(
                logits.sum(), probe, create_graph=True
            )
            gradient.float().square().sum(dim=(1, 2, 3)).mean().backward()
        opt_d.step()

        opt_g.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            fake = generator(generator.sample_z(batch, device), age, gender, group)
            loss = F.softplus(
                -discriminator(augment(fake), age, gender, group)
            ).mean()
        loss.backward()
        opt_g.step()

    for _ in range(3):
        step(False)
    torch.cuda.synchronize()

    start = time.perf_counter()
    for index in range(repeats):
        step(index % 16 == 0)
    torch.cuda.synchronize()
    elapsed = (time.perf_counter() - start) / repeats

    peak = torch.cuda.max_memory_allocated() / 1024**3
    del generator, discriminator, augment, opt_g, opt_d
    torch.cuda.empty_cache()
    return elapsed * 1000.0, peak, parameters


def main() -> None:
    args = parse_args()
    print("GPU : {}\n".format(torch.cuda.get_device_name(0)))
    print(
        "{:>6}  {:>12}  {:>10}  {:>10}  {:>10}  {:>9}  {:>16}".format(
            "lot", "channel_base", "params", "ms/pas", "img/s", "Go", "1000 kimg"
        )
    )
    print("-" * 88)

    for channel_base in args.channel_bases:
        for batch in args.batches:
            try:
                milliseconds, peak, parameters = time_configuration(
                    args.res, batch, channel_base, args.repeats
                )
            except torch.cuda.OutOfMemoryError:
                print(
                    "{:>6}  {:>12}  {:>10}  {:>10}".format(
                        batch, channel_base, "-", "memoire insuffisante"
                    )
                )
                torch.cuda.empty_cache()
                continue

            images_per_second = batch / (milliseconds / 1000.0)
            hours = 1_000_000 / images_per_second / 3600.0
            print(
                "{:>6}  {:>12}  {:>9.1f}M  {:>10.1f}  {:>10.1f}  {:>9.2f}  {:>13.1f} h".format(
                    batch,
                    channel_base,
                    parameters / 1e6,
                    milliseconds,
                    images_per_second,
                    peak,
                    hours,
                )
            )

    print("\nLargeurs par resolution :")
    for channel_base in args.channel_bases:
        print("  {:>6} -> {}".format(channel_base, channel_plan(args.res, channel_base)))


if __name__ == "__main__":
    main()
