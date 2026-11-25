"""Augmentation adaptative du discriminateur (ADA).

Le probleme que resout ADA. Avec un dataset limite, le discriminateur finit par
memoriser les images reelles : il les reconnait une par une au lieu d'apprendre
ce qui rend un visage plausible. Ses gradients cessent alors d'etre informatifs
et le generateur regresse. C'est le sur-apprentissage du discriminateur, et
c'est le facteur limitant principal en dessous de quelques centaines de milliers
d'images. Nos 64 599 images sont pleinement dans cette zone.

La solution naive, augmenter le dataset reel, echoue : le generateur apprend
alors a reproduire les augmentations elles-memes, et sort des images retournees
ou decolorees. C'est la fuite des augmentations.

L'idee d'ADA est d'appliquer les augmentations aux **deux** entrees du
discriminateur, reelles comme generees, et de facon **stochastique**. Le
generateur n'a alors aucun interet a imiter une augmentation, puisque celle-ci
est appliquee a sa sortie de toute facon. Karras montre que la fuite est evitee
tant que la probabilite reste sous une valeur critique, ce qui est garanti en
pilotant cette probabilite automatiquement.

Le pilote. On mesure r = E[sign(D(reel))], qui vaut 0 quand le discriminateur
est indecis sur les vraies images et tend vers 1 quand il les reconnait toutes,
signe de memorisation. On vise 0,6 et on deplace la probabilite d'augmentation
dans la direction qui rapproche de cette cible. Aucun reglage manuel n'est donc
necessaire.

Les transformations sont composees en une seule matrice avant d'etre appliquees,
pour ne reechantillonner l'image qu'une fois : enchainer plusieurs
interpolations bilineaires la rendrait floue.
"""

from __future__ import annotations

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

# Direction de luminance dans l'espace RGB, utilisee par le retournement de
# luma et la saturation.
LUMA = torch.tensor([1.0, 1.0, 1.0]) / np.sqrt(3.0)


class _GridSampleForward(torch.autograd.Function):
    """``grid_sample`` doublement derivable par rapport a son entree.

    La penalite R1 derive deux fois le discriminateur par rapport aux images
    reelles. Comme ADA s'applique avant lui, la chaine traverse ``grid_sample``,
    dont PyTorch ne definit pas la derivee seconde : l'appel echoue avec
    « derivative for aten::grid_sampler_2d_backward is not implemented ».

    L'echappatoire tient a une remarque simple : la grille ne depend pas de
    l'image, donc a grille fixee ``grid_sample`` est une application *lineaire*
    de l'entree. Sa derivee seconde par rapport a l'entree est donc l'operateur
    lui-meme, et il suffit de le declarer. C'est le meme contournement que le
    ``grid_sample_gradfix`` du depot officiel de NVIDIA.
    """

    @staticmethod
    def forward(ctx, image: torch.Tensor, grid: torch.Tensor) -> torch.Tensor:
        ctx.save_for_backward(image, grid)
        return F.grid_sample(
            image, grid, mode="bilinear", padding_mode="reflection", align_corners=False
        )

    @staticmethod
    def backward(ctx, grad_output):
        image, grid = ctx.saved_tensors
        return _GridSampleBackward.apply(grad_output, image, grid)


class _GridSampleBackward(torch.autograd.Function):
    @staticmethod
    def forward(ctx, grad_output, image, grid):
        grad_image, grad_grid = torch.ops.aten.grid_sampler_2d_backward(
            grad_output, image, grid, 0, 2, False, [True, True]
        )
        ctx.save_for_backward(grid)
        return grad_image, grad_grid

    @staticmethod
    def backward(ctx, grad2_grad_image, grad2_grad_grid):
        (grid,) = ctx.saved_tensors
        grad2_grad_output = None
        if ctx.needs_input_grad[0]:
            grad2_grad_output = _GridSampleForward.apply(grad2_grad_image, grid)
        return grad2_grad_output, None, None


def _identity(batch: int, size: int, device: torch.device) -> torch.Tensor:
    return torch.eye(size, device=device).unsqueeze(0).repeat(batch, 1, 1)


def _invert_affine(matrix: torch.Tensor) -> torch.Tensor:
    """Inverse analytique d'une matrice affine 2D homogene.

    Evite ``torch.linalg.inv``, qui reveille cuSOLVER trois fois par etape pour
    inverser des blocs 2x2.
    """
    linear = matrix[:, :2, :2]
    translation = matrix[:, :2, 2:3]
    a, b = linear[:, 0, 0], linear[:, 0, 1]
    c, d = linear[:, 1, 0], linear[:, 1, 1]
    # Le retournement horizontal donne un determinant negatif : on ecarte de
    # zero sans jamais toucher au signe.
    determinant = a * d - b * c
    determinant = determinant.abs().clamp(min=1e-6) * torch.where(
        determinant < 0, -1.0, 1.0
    )

    inverse_linear = torch.stack(
        [torch.stack([d, -b], dim=1), torch.stack([-c, a], dim=1)], dim=1
    ) / determinant.view(-1, 1, 1)
    inverse_translation = -inverse_linear @ translation
    return torch.cat([inverse_linear, inverse_translation], dim=2)


def _bernoulli(probability: torch.Tensor, batch: int, device: torch.device) -> torch.Tensor:
    return (torch.rand(batch, device=device) < probability).float()


class AdaptiveAugment(nn.Module):
    def __init__(
        self,
        target: float = 0.6,
        kimg: float = 500.0,
        initial_p: float = 0.0,
        xflip: float = 1.0,
        rotate90: float = 1.0,
        translate_int: float = 1.0,
        scale: float = 1.0,
        rotate: float = 1.0,
        translate_frac: float = 1.0,
        brightness: float = 1.0,
        contrast: float = 1.0,
        luma_flip: float = 1.0,
        hue: float = 1.0,
        saturation: float = 1.0,
        cutout: float = 0.5,
    ) -> None:
        super().__init__()
        self.target = target
        self.kimg = kimg
        self.weights = {
            "xflip": xflip,
            "rotate90": rotate90,
            "translate_int": translate_int,
            "scale": scale,
            "rotate": rotate,
            "translate_frac": translate_frac,
            "brightness": brightness,
            "contrast": contrast,
            "luma_flip": luma_flip,
            "hue": hue,
            "saturation": saturation,
            "cutout": cutout,
        }
        self.register_buffer("p", torch.tensor(float(initial_p)))
        self.register_buffer("sign_sum", torch.zeros(()))
        self.register_buffer("sign_count", torch.zeros(()))

    # --- Pilote adaptatif ---------------------------------------------------

    @torch.no_grad()
    def accumulate(self, real_logits: torch.Tensor) -> None:
        self.sign_sum += real_logits.detach().sign().sum()
        self.sign_count += real_logits.numel()

    @torch.no_grad()
    def tune(self, num_images: int) -> float:
        """Ajuste p et renvoie la statistique r observee."""
        if self.sign_count == 0:
            return 0.0
        r = (self.sign_sum / self.sign_count).item()
        adjustment = np.sign(r - self.target) * num_images / (self.kimg * 1000.0)
        self.p.add_(adjustment).clamp_(0.0, 1.0)
        self.sign_sum.zero_()
        self.sign_count.zero_()
        return r

    # --- Transformations ----------------------------------------------------

    def _geometric_matrix(
        self, batch: int, device: torch.device, probability: float
    ) -> torch.Tensor:
        matrix = _identity(batch, 3, device)

        def compose(update: torch.Tensor) -> None:
            nonlocal matrix
            matrix = update @ matrix

        if self.weights["xflip"] > 0:
            active = _bernoulli(probability * self.weights["xflip"], batch, device)
            sign = 1.0 - 2.0 * active
            update = _identity(batch, 3, device)
            update[:, 0, 0] = sign
            compose(update)

        if self.weights["rotate90"] > 0:
            active = _bernoulli(probability * self.weights["rotate90"], batch, device)
            quarters = torch.randint(0, 4, (batch,), device=device).float() * active
            angle = quarters * (np.pi / 2.0)
            update = _identity(batch, 3, device)
            update[:, 0, 0] = torch.cos(angle)
            update[:, 0, 1] = -torch.sin(angle)
            update[:, 1, 0] = torch.sin(angle)
            update[:, 1, 1] = torch.cos(angle)
            compose(update)

        if self.weights["translate_int"] > 0:
            active = _bernoulli(probability * self.weights["translate_int"], batch, device)
            shift = (torch.rand(batch, 2, device=device) * 2.0 - 1.0) * 0.125 * 2.0
            shift = shift * active.unsqueeze(1)
            update = _identity(batch, 3, device)
            update[:, 0, 2] = shift[:, 0]
            update[:, 1, 2] = shift[:, 1]
            compose(update)

        if self.weights["scale"] > 0:
            active = _bernoulli(probability * self.weights["scale"], batch, device)
            factor = torch.exp(torch.randn(batch, device=device) * 0.2 * np.log(2.0))
            factor = torch.where(active > 0, factor, torch.ones_like(factor))
            update = _identity(batch, 3, device)
            update[:, 0, 0] = factor
            update[:, 1, 1] = factor
            compose(update)

        if self.weights["rotate"] > 0:
            active = _bernoulli(probability * self.weights["rotate"], batch, device)
            angle = (torch.rand(batch, device=device) * 2.0 - 1.0) * np.pi * 0.25 * active
            update = _identity(batch, 3, device)
            update[:, 0, 0] = torch.cos(angle)
            update[:, 0, 1] = -torch.sin(angle)
            update[:, 1, 0] = torch.sin(angle)
            update[:, 1, 1] = torch.cos(angle)
            compose(update)

        if self.weights["translate_frac"] > 0:
            active = _bernoulli(probability * self.weights["translate_frac"], batch, device)
            shift = torch.randn(batch, 2, device=device) * 0.125 * 2.0
            shift = shift * active.unsqueeze(1)
            update = _identity(batch, 3, device)
            update[:, 0, 2] = shift[:, 0]
            update[:, 1, 2] = shift[:, 1]
            compose(update)

        return matrix

    def _color_matrix(
        self, batch: int, device: torch.device, probability: float
    ) -> torch.Tensor:
        matrix = _identity(batch, 4, device)
        luma = LUMA.to(device)

        def compose(update: torch.Tensor) -> None:
            nonlocal matrix
            matrix = update @ matrix

        if self.weights["brightness"] > 0:
            active = _bernoulli(probability * self.weights["brightness"], batch, device)
            offset = torch.randn(batch, device=device) * 0.2 * active
            update = _identity(batch, 4, device)
            update[:, 0, 3] = offset
            update[:, 1, 3] = offset
            update[:, 2, 3] = offset
            compose(update)

        if self.weights["contrast"] > 0:
            active = _bernoulli(probability * self.weights["contrast"], batch, device)
            factor = torch.exp(torch.randn(batch, device=device) * 0.5 * np.log(2.0))
            factor = torch.where(active > 0, factor, torch.ones_like(factor))
            update = _identity(batch, 4, device)
            update[:, 0, 0] = factor
            update[:, 1, 1] = factor
            update[:, 2, 2] = factor
            compose(update)

        if self.weights["luma_flip"] > 0:
            active = _bernoulli(probability * self.weights["luma_flip"], batch, device)
            # Reflexion de Householder autour de l'axe de luminance : inverse
            # les couleurs sans toucher a la luminosite percue.
            householder = torch.eye(4, device=device).unsqueeze(0).repeat(batch, 1, 1)
            outer = torch.outer(luma, luma)
            householder[:, :3, :3] -= 2.0 * outer.unsqueeze(0) * active.view(-1, 1, 1)
            compose(householder)

        if self.weights["hue"] > 0:
            active = _bernoulli(probability * self.weights["hue"], batch, device)
            angle = (torch.rand(batch, device=device) * 2.0 - 1.0) * np.pi * active
            update = _identity(batch, 4, device)
            cos, sin = torch.cos(angle), torch.sin(angle)
            outer = torch.outer(luma, luma).unsqueeze(0)
            cross = torch.tensor(
                [[0.0, -luma[2], luma[1]], [luma[2], 0.0, -luma[0]], [-luma[1], luma[0], 0.0]],
                device=device,
            ).unsqueeze(0)
            eye = torch.eye(3, device=device).unsqueeze(0)
            rotation = (
                outer
                + cos.view(-1, 1, 1) * (eye - outer)
                + sin.view(-1, 1, 1) * cross
            )
            update[:, :3, :3] = rotation
            compose(update)

        if self.weights["saturation"] > 0:
            active = _bernoulli(probability * self.weights["saturation"], batch, device)
            factor = torch.exp(torch.randn(batch, device=device) * 1.0 * np.log(2.0))
            factor = torch.where(active > 0, factor, torch.ones_like(factor))
            outer = torch.outer(luma, luma).unsqueeze(0)
            eye = torch.eye(3, device=device).unsqueeze(0)
            update = _identity(batch, 4, device)
            update[:, :3, :3] = outer + (eye - outer) * factor.view(-1, 1, 1)
            compose(update)

        return matrix

    def _cutout(self, x: torch.Tensor, probability: float) -> torch.Tensor:
        batch, _, height, width = x.shape
        device = x.device
        active = _bernoulli(probability * self.weights["cutout"], batch, device)
        size = 0.5
        center = torch.rand(batch, 2, device=device)
        grid_y = torch.arange(height, device=device).view(1, -1, 1) / height
        grid_x = torch.arange(width, device=device).view(1, 1, -1) / width
        keep_y = (
            (grid_y - center[:, 0].view(-1, 1, 1)).abs() >= size / 2
        )
        keep_x = (
            (grid_x - center[:, 1].view(-1, 1, 1)).abs() >= size / 2
        )
        mask = (keep_y | keep_x).float().unsqueeze(1)
        mask = torch.where(active.view(-1, 1, 1, 1) > 0, mask, torch.ones_like(mask))
        return x * mask

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Une seule lecture de p par appel : chaque transfert d'un scalaire du
        # GPU vers le CPU force une synchronisation, et il y a trois appels par
        # etape d'entrainement.
        probability = float(self.p)
        if probability <= 0.0:
            return x

        batch = x.shape[0]
        device = x.device

        # affine_grid attend la transformation inverse : elle envoie les
        # coordonnees de sortie vers les coordonnees d'entree. Les echantillons
        # non tires ont une matrice identite, la transformation est donc neutre
        # pour eux et il n'y a pas lieu de tester le cas.
        geometry = self._geometric_matrix(batch, device, probability)
        inverse = _invert_affine(geometry.float())
        grid = F.affine_grid(inverse, list(x.shape), align_corners=False)
        x = _GridSampleForward.apply(x, grid.to(x.dtype))

        color = self._color_matrix(batch, device, probability)
        shape = x.shape
        flat = x.reshape(batch, 3, -1)
        flat = color[:, :3, :3].to(x.dtype) @ flat + color[:, :3, 3:4].to(x.dtype)
        x = flat.reshape(shape)

        if self.weights["cutout"] > 0:
            x = self._cutout(x, probability)

        return x
