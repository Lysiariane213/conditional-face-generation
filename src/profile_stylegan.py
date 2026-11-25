"""Chronometre chaque composant d'une etape StyleGAN2-ADA.

Sert a repondre a une seule question : ou passe le temps ? Optimiser sans
mesurer conduit a reecrire du code deja rapide. Chaque bloc est synchronise
explicitement, sinon les appels CUDA rendent la main avant la fin du calcul et
tous les chronos sont faux.

Usage :
    python -m src.profile_stylegan --batch-size 32
"""

from __future__ import annotations

import argparse
import time

import torch
from torch.nn import functional as F

from src.config import NUM_AGE, NUM_GENDER, NUM_RACE
from src.models.stylegan import AdaptiveAugment, Discriminator, Generator
from src.models.stylegan.layers import Blur


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Profilage StyleGAN2-ADA")
    parser.add_argument("--res", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--z-dim", type=int, default=512)
    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument("--no-amp", dest="amp", action="store_false")
    return parser.parse_args()


class Timer:
    def __init__(self) -> None:
        self.results: dict[str, float] = {}

    def measure(self, name: str, function, repeats: int) -> None:
        for _ in range(3):
            function()
        torch.cuda.synchronize()
        start = time.perf_counter()
        for _ in range(repeats):
            function()
        torch.cuda.synchronize()
        self.results[name] = (time.perf_counter() - start) / repeats * 1000.0

    def report(self) -> None:
        width = max(len(name) for name in self.results)
        total = self.results.get("etape complete", 0.0)
        print("\n{:<{w}}  {:>10}  {:>8}".format("composant", "ms", "part", w=width))
        print("-" * (width + 22))
        for name, milliseconds in self.results.items():
            share = (
                "{:>7.1f}%".format(100.0 * milliseconds / total) if total else "     -"
            )
            print("{:<{w}}  {:>10.2f}  {}".format(name, milliseconds, share, w=width))


def main() -> None:
    args = parse_args()
    device = torch.device("cuda")
    torch.backends.cudnn.benchmark = True

    generator = Generator(z_dim=args.z_dim, res=args.res).to(device)
    discriminator = Discriminator(res=args.res).to(device)
    augment = AdaptiveAugment(initial_p=0.5).to(device)

    batch = args.batch_size
    real = torch.randn(batch, 3, args.res, args.res, device=device)
    age = torch.randint(0, NUM_AGE, (batch,), device=device)
    gender = torch.randint(0, NUM_GENDER, (batch,), device=device)
    group = torch.randint(0, NUM_RACE, (batch,), device=device)

    def autocast():
        return torch.autocast("cuda", dtype=torch.bfloat16, enabled=args.amp)

    timer = Timer()

    print(
        "lot {} | resolution {} | AMP {}".format(
            batch, args.res, "bfloat16" if args.amp else "fp32"
        )
    )

    # --- Composants isoles -------------------------------------------------

    def g_forward():
        with autocast():
            with torch.no_grad():
                generator(generator.sample_z(batch, device), age, gender, group)

    def d_forward():
        with autocast():
            with torch.no_grad():
                discriminator(real, age, gender, group)

    def ada_forward():
        with autocast():
            with torch.no_grad():
                augment(real)

    def blur_up():
        blur = Blur(up=2).to(device)
        x = torch.randn(batch, 512, 16, 16, device=device)
        with torch.no_grad():
            blur(x)

    def blur_down():
        blur = Blur(down=2).to(device)
        x = torch.randn(batch, 128, 128, 128, device=device)
        with torch.no_grad():
            blur(x)

    timer.measure("G avant (sans gradient)", g_forward, args.repeats)
    timer.measure("D avant (sans gradient)", d_forward, args.repeats)
    timer.measure("ADA avant", ada_forward, args.repeats)
    timer.measure("blur montee 512c 16->32", blur_up, args.repeats)
    timer.measure("blur descente 128c 128->64", blur_down, args.repeats)

    # --- Etapes d'entrainement ---------------------------------------------

    opt_g = torch.optim.Adam(generator.parameters(), lr=0.0025)
    opt_d = torch.optim.Adam(discriminator.parameters(), lr=0.0025)

    def d_step():
        opt_d.zero_grad(set_to_none=True)
        with autocast():
            fake = generator(generator.sample_z(batch, device), age, gender, group)
            loss = (
                F.softplus(-discriminator(augment(real), age, gender, group)).mean()
                + F.softplus(
                    discriminator(augment(fake.detach()), age, gender, group)
                ).mean()
            )
        loss.backward()
        opt_d.step()

    def g_step():
        opt_g.zero_grad(set_to_none=True)
        with autocast():
            fake = generator(generator.sample_z(batch, device), age, gender, group)
            loss = F.softplus(
                -discriminator(augment(fake), age, gender, group)
            ).mean()
        loss.backward()
        opt_g.step()

    def r1_step():
        probe = real.detach().requires_grad_(True)
        with autocast():
            logits = discriminator(augment(probe), age, gender, group)
        (gradient,) = torch.autograd.grad(logits.sum(), probe, create_graph=True)
        gradient.float().square().sum(dim=(1, 2, 3)).mean().backward()
        discriminator.zero_grad(set_to_none=True)

    def pl_step():
        small = max(batch // 2, 1)
        with autocast():
            fake, ws = generator(
                generator.sample_z(small, device),
                age[:small],
                gender[:small],
                group[:small],
                return_ws=True,
            )
        noise = torch.randn_like(fake) / args.res
        (gradient,) = torch.autograd.grad(
            (fake * noise).sum(), ws, create_graph=True
        )
        gradient.float().square().sum(dim=2).mean(dim=1).sqrt().mean().backward()
        generator.zero_grad(set_to_none=True)

    timer.measure("etape D (avant+arriere)", d_step, args.repeats)
    timer.measure("etape G (avant+arriere)", g_step, args.repeats)
    timer.measure("penalite R1", r1_step, args.repeats)
    timer.measure("longueur de chemin", pl_step, args.repeats)

    def full_step():
        d_step()
        g_step()

    timer.measure("etape complete", full_step, args.repeats)
    timer.report()

    # --- Detail par noyau ---------------------------------------------------
    # Les chronos par bloc disent combien, pas pourquoi. Le profileur PyTorch
    # attribue le temps GPU operation par operation, ce qui designe le coupable
    # sans avoir a le deviner.
    from torch.profiler import ProfilerActivity, profile

    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        for _ in range(3):
            g_forward()
    print("\n=== Detail du passage avant du generateur ===")
    print(
        prof.key_averages().table(
            sort_by="cuda_time_total", row_limit=12, max_name_column_width=45
        )
    )

    step_ms = timer.results["etape complete"]
    amortised = (
        step_ms
        + timer.results["penalite R1"] / 16.0
        + timer.results["longueur de chemin"] / 4.0
    )
    print(
        "\nEtape amortie (R1 tous les 16, chemin tous les 4) : {:.1f} ms "
        "-> {:.1f} pas/s".format(amortised, 1000.0 / amortised)
    )
    print(
        "Memoire GPU maximale : {:.2f} Go".format(
            torch.cuda.max_memory_allocated() / 1024**3
        )
    )


if __name__ == "__main__":
    main()
