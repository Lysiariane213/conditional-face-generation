"""Chargement uniforme d'un generateur, cGAN ou StyleGAN.

Les deux modeles ont des constructeurs et des signatures differents. Pour que
les metriques restent un seul bout de code, et donc pour que la comparaison soit
reellement equitable, tout passe par la meme interface : on demande des images a
partir de trois tenseurs d'attributs, et le reste est un detail d'implementation.

Le type de modele est deduit des arguments enregistres dans le checkpoint, pas
d'une convention de nommage de fichier : c'est ce qui garantit qu'on evalue bien
l'architecture avec laquelle les poids ont ete entraines.

Les poids charges sont toujours ceux de la **moyenne mobile**, jamais ceux du
generateur vivant. C'est ceux-la qui produisent les images publiees, ce sont
donc ceux-la qu'il faut mesurer.
"""

from __future__ import annotations

from pathlib import Path

import torch
from torch import nn

from src.models.cgan import Generator as CganGenerator
from src.models.stylegan import Generator as StyleGanGenerator


class GeneratorBundle:
    def __init__(
        self,
        model: nn.Module,
        kind: str,
        z_dim: int,
        res: int,
        step: int,
        batch_size: int,
        path: Path,
    ) -> None:
        self.model = model
        self.kind = kind
        self.z_dim = z_dim
        self.res = res
        self.step = step
        self.batch_size = batch_size
        self.path = path

    @property
    def kimg(self) -> float:
        """Milliers d'images vues. Seule abscisse honnete pour comparer deux
        modeles entraines avec des tailles de lot differentes."""
        return self.step * self.batch_size / 1000.0

    @property
    def label(self) -> str:
        return "{} @ {} pas".format(self.kind, self.step)

    @torch.no_grad()
    def sample(
        self,
        age_id: torch.Tensor,
        gender_id: torch.Tensor,
        group_id: torch.Tensor,
        truncation_psi: float = 1.0,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        """Renvoie des images (N, 3, res, res) dans [-1, 1]."""
        device = age_id.device
        z = torch.randn(
            age_id.shape[0], self.z_dim, device=device, generator=generator
        )
        if self.kind == "stylegan":
            return self.model(
                z, age_id, gender_id, group_id, truncation_psi=truncation_psi
            )
        return self.model(z, age_id, gender_id, group_id)


def load_generator(path: str | Path, device: torch.device) -> GeneratorBundle:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(
            f"Checkpoint not found: {path}. Weights are not distributed; "
            "provide the path to a trusted local checkpoint."
        )
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    args = checkpoint["args"]

    if "channel_base" in args:
        kind = "stylegan"
        model = StyleGanGenerator(
            z_dim=args["z_dim"],
            w_dim=args["w_dim"],
            res=args["res"],
            embedding_dim=args["embed_dim"],
            mapping_layers=args["mapping_layers"],
            channel_base=args["channel_base"],
            channel_max=args["channel_max"],
        )
    else:
        kind = "cgan"
        model = CganGenerator(
            z_dim=args["z_dim"],
            embedding_dim=args["embed_dim"],
            base_channels=args["g_channels"],
            res=args["res"],
        )

    model.load_state_dict(checkpoint["generator_ema"])
    model.eval().requires_grad_(False).to(device)

    return GeneratorBundle(
        model=model,
        kind=kind,
        z_dim=args["z_dim"],
        res=args["res"],
        step=int(checkpoint["step"]),
        batch_size=int(args["batch_size"]),
        path=path,
    )
