"""Courbe de FID au fil de l'entrainement, cGAN contre StyleGAN.

L'abscisse est en milliers d'images vues, pas en pas d'optimisation. Les deux
modeles n'ont pas la meme taille de lot, donc un pas de l'un ne represente pas
le meme volume de donnees qu'un pas de l'autre : les comparer a pas egal
avantagerait arbitrairement celui qui a le plus gros lot.

Usage :
    python -m src.eval.plot_fid --results results/eval_sweep_fid10k.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import torch  # noqa: E402

LABELS = {"stylegan": "StyleGAN2-ADA", "cgan": "Baseline cGAN"}
COLORS = {"stylegan": "#2266cc", "cgan": "#cc5522"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Trace la courbe de FID")
    parser.add_argument("--results", type=str, default="results/eval_sweep_fid10k.json")
    parser.add_argument("--out", type=str, default="results/evaluation/fid_curve.png")
    return parser.parse_args()


def batch_size_of(path: str) -> int:
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    return int(checkpoint["args"]["batch_size"])


def main() -> None:
    args = parse_args()
    payload = json.loads(Path(args.results).read_text(encoding="utf-8"))
    results = [r for r in payload["resultats"] if "fid" in r]

    # Les evaluations anterieures n'enregistraient pas kimg : on le reconstruit
    # en lisant la taille de lot dans un checkpoint de chaque famille.
    batch_cache: dict[str, int] = {}
    for entry in results:
        if "kimg" not in entry:
            if entry["modele"] not in batch_cache:
                batch_cache[entry["modele"]] = batch_size_of(entry["checkpoint"])
            entry["kimg"] = entry["pas"] * batch_cache[entry["modele"]] / 1000.0

    figure, axes = plt.subplots(figsize=(9, 5.5))
    summary: list[str] = []

    for kind in ("cgan", "stylegan"):
        points = sorted(
            [r for r in results if r["modele"] == kind], key=lambda r: r["kimg"]
        )
        if not points:
            continue
        x = [p["kimg"] for p in points]
        y = [p["fid"] for p in points]
        axes.plot(
            x,
            y,
            marker="o",
            markersize=4,
            linewidth=1.8,
            color=COLORS[kind],
            label=LABELS[kind],
        )
        best = min(points, key=lambda p: p["fid"])
        axes.scatter(
            [best["kimg"]],
            [best["fid"]],
            s=140,
            facecolors="none",
            edgecolors=COLORS[kind],
            linewidths=2,
            zorder=5,
        )
        axes.annotate(
            "{:.1f}".format(best["fid"]),
            (best["kimg"], best["fid"]),
            textcoords="offset points",
            xytext=(8, -14),
            color=COLORS[kind],
            fontweight="bold",
        )
        summary.append(
            "{:<14} meilleur FID {:>6.2f} a {:>7.0f} kimg ({} pas)".format(
                LABELS[kind], best["fid"], best["kimg"], best["pas"]
            )
        )

    axes.set_xlabel("Milliers d'images vues (kimg)")
    axes.set_ylabel("FID  (plus bas = meilleur)")
    axes.set_title(
        "FID contre {} images reelles, {} images generees".format(
            "64 599", payload["configuration"]["num_fid"]
        )
    )
    axes.set_yscale("log")
    axes.grid(True, which="both", alpha=0.25, linewidth=0.6)
    axes.legend(frameon=False)
    figure.tight_layout()

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(out_path, dpi=140)
    print("\n".join(summary))
    print("\nFigure : {}".format(out_path))


if __name__ == "__main__":
    main()
