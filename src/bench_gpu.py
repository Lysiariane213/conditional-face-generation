"""Mesure la capacite reelle du GPU et verifie que bfloat16 est bien actif.

Avant d'optimiser du code, il faut savoir a quoi on a droit. Ce script mesure le
debit atteint sur les convolutions exactes que StyleGAN2 utilise, en simple
precision puis en bfloat16, et controle que l'autocast convertit reellement les
activations. Sans cette reference, impossible de dire si une convolution a 2,2 ms
est le signe d'un code perfectible ou la limite de la machine.
"""

from __future__ import annotations

import time

import torch
from torch.nn import functional as F


def measure(function, repeats: int = 20) -> float:
    for _ in range(5):
        function()
    torch.cuda.synchronize()
    start = time.perf_counter()
    for _ in range(repeats):
        function()
    torch.cuda.synchronize()
    return (time.perf_counter() - start) / repeats * 1000.0


def main() -> None:
    device = torch.device("cuda")
    torch.backends.cudnn.benchmark = True

    print("GPU : {}".format(torch.cuda.get_device_name(0)))
    print("torch {} | TF32 matmul {} | TF32 cudnn {}".format(
        torch.__version__,
        torch.backends.cuda.matmul.allow_tf32,
        torch.backends.cudnn.allow_tf32,
    ))

    print("\n--- Convolution 512->512, noyau 3, lot 32, 32x32 ---")
    x32 = torch.randn(32, 512, 32, 32, device=device)
    weight = torch.randn(512, 512, 3, 3, device=device)
    flops = 2.0 * 32 * 512 * 512 * 9 * 32 * 32

    def fp32():
        with torch.no_grad():
            F.conv2d(x32, weight, padding=1)

    def bf16():
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            F.conv2d(x32, weight, padding=1)

    def bf16_native():
        xb, wb = x32.bfloat16(), weight.bfloat16()
        with torch.no_grad():
            F.conv2d(xb, wb, padding=1)

    for name, function in (
        ("fp32", fp32),
        ("autocast bfloat16", bf16),
        ("bfloat16 natif", bf16_native),
    ):
        milliseconds = measure(function)
        print(
            "{:<20} {:>8.3f} ms  ->  {:>7.1f} TFLOPS".format(
                name, milliseconds, flops / (milliseconds / 1000.0) / 1e12
            )
        )

    print("\n--- Convolution par groupes (filtre passe-bas), 512 canaux ---")
    xg = torch.randn(32, 512, 32, 32, device=device)
    depthwise = torch.randn(512, 1, 4, 4, device=device)
    bytes_moved = 2 * xg.numel() * 4

    def depthwise_fp32():
        with torch.no_grad():
            F.conv2d(xg, depthwise, groups=512, padding=1)

    def depthwise_channels_last():
        xl = xg.to(memory_format=torch.channels_last)
        wl = depthwise.to(memory_format=torch.channels_last)
        with torch.no_grad():
            F.conv2d(xl, wl, groups=512, padding=1)

    for name, function in (
        ("contigu", depthwise_fp32),
        ("channels_last", depthwise_channels_last),
    ):
        milliseconds = measure(function)
        print(
            "{:<20} {:>8.3f} ms  ->  {:>7.1f} Go/s".format(
                name, milliseconds, bytes_moved / (milliseconds / 1000.0) / 1024**3
            )
        )

    print("\n--- Verification de l'autocast dans le generateur ---")
    from src.models.stylegan import Generator

    generator = Generator(res=128).to(device)
    observed: dict[str, str] = {}

    def hook(module, inputs, output):
        if isinstance(output, torch.Tensor):
            observed[module.__class__.__name__] = str(output.dtype)

    handles = [
        module.register_forward_hook(hook)
        for module in generator.modules()
        if module.__class__.__name__ in ("ModulatedConv2d", "EqualizedLinear", "Blur")
    ]
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        generator(
            generator.sample_z(4, device),
            torch.zeros(4, dtype=torch.long, device=device),
            torch.zeros(4, dtype=torch.long, device=device),
            torch.zeros(4, dtype=torch.long, device=device),
        )
    for handle in handles:
        handle.remove()

    for name, dtype in observed.items():
        marker = "ok" if "bfloat16" in dtype else "PROBLEME"
        print("  {:<18} sortie en {:<10} [{}]".format(name, dtype, marker))

    print(
        "\nMemoire GPU maximale : {:.2f} Go".format(
            torch.cuda.max_memory_allocated() / 1024**3
        )
    )


if __name__ == "__main__":
    main()
