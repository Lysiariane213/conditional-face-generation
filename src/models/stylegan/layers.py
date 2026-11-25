"""Briques de base de StyleGAN2, en PyTorch pur.

Aucune extension CUDA a compiler : le depot officiel de NVIDIA compile
``bias_act`` et ``upfirdn2d`` a la volee avec la chaine MSVC, ce qui est un
point de fragilite sous Windows sur une puce Blackwell. Tout est donc reecrit
avec des operations standard, au prix d'un surcout de calcul modere.

Trois mecanismes sont indispensables et aucun n'est optionnel :

- **Taux d'apprentissage egalise.** Les poids sont tires dans une normale
  unitaire et remis a l'echelle a chaque passage avant par ``gain/sqrt(fan_in)``,
  au lieu d'etre initialises petits une fois pour toutes. La difference n'est pas
  cosmetique : Adam normalise le pas par l'ecart-type estime du gradient, donc
  une couche dont les poids sont intrinsequement petits avance en pratique plus
  vite qu'une couche a gros poids. En deportant l'echelle dans le passage avant,
  tous les poids vivent a la meme echelle et progressent au meme rythme.

- **Filtrage passe-bas au reechantillonnage.** Doubler la resolution en inserant
  des zeros cree du repliement de spectre, qui se voit sous forme de damier sur
  les visages. Un filtre FIR separable [1, 3, 3, 1] applique juste apres retire
  ces hautes frequences parasites.

- **Demodulation des poids.** La modulation de style multiplie les canaux
  d'entree par le style, ce qui fait deriver la variance des activations d'un
  etage a l'autre. La demodulation renormalise le noyau par sa propre norme,
  restaurant une variance unitaire sans jamais regarder le lot courant. C'est ce
  qui a permis a StyleGAN2 de supprimer l'instance normalization de StyleGAN1,
  et avec elle les artefacts en gouttes d'eau.
"""

from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F

BLUR_KERNEL = (1, 3, 3, 1)


def make_blur_kernel(factors: tuple[int, ...] = BLUR_KERNEL) -> torch.Tensor:
    kernel = torch.tensor(factors, dtype=torch.float32)
    kernel = kernel[:, None] * kernel[None, :]
    return kernel / kernel.sum()


def upfirdn2d(
    x: torch.Tensor,
    kernel: torch.Tensor,
    up: int = 1,
    down: int = 1,
    pad: tuple[int, int] = (0, 0),
) -> torch.Tensor:
    """Sur-echantillonne, filtre, puis sous-echantillonne.

    Le filtre est applique en convolution par groupes, un groupe par canal, et
    la decimation est portee par le pas de la convolution. C'est la difference
    entre un StyleGAN utilisable et un StyleGAN inutilisable : la traduction
    litterale de l'operateur officiel replie les canaux dans la dimension du lot
    pour n'avoir qu'un canal, ce qui produit des tenseurs enormes et une
    convolution que cuDNN ne sait pas paralleliser. Mesure a lot 32, cette
    version-ci occupe environ 5 Go la ou l'autre en demandait 13, et tourne un
    ordre de grandeur plus vite. Le pas de convolution evite en outre de calculer
    des sorties qui seraient jetees par la decimation.
    """
    batch, channels, height, width = x.shape

    if up > 1:
        # Insertion de zeros par ecriture directe dans un tenseur nul. Passer
        # par un remplissage sur une vue a six dimensions demande plusieurs
        # noyaux et se derive mal, ce qui compte ici : ce chemin est traverse
        # deux fois par la regularisation de longueur de chemin.
        upsampled = x.new_zeros(batch, channels, height * up, width * up)
        upsampled[:, :, ::up, ::up] = x
        x = upsampled

    pad0, pad1 = pad
    if pad0 > 0 or pad1 > 0:
        x = F.pad(x, [max(pad0, 0), max(pad1, 0), max(pad0, 0), max(pad1, 0)])
    if pad0 < 0 or pad1 < 0:
        x = x[
            :,
            :,
            max(-pad0, 0) : x.shape[2] - max(-pad1, 0),
            max(-pad0, 0) : x.shape[3] - max(-pad1, 0),
        ]

    weight = kernel.to(x.dtype).flip(0, 1)
    weight = weight.expand(channels, 1, *weight.shape).contiguous()
    return F.conv2d(x, weight, stride=down, groups=channels)


class Blur(nn.Module):
    """Filtre passe-bas, eventuellement combine a un reechantillonnage."""

    def __init__(self, up: int = 1, down: int = 1, gain: float = 1.0) -> None:
        super().__init__()
        self.up = up
        self.down = down
        kernel = make_blur_kernel() * gain
        # Un sur-echantillonnage par insertion de zeros divise l'energie par
        # up^2 : on compense sur le noyau.
        if up > 1:
            kernel = kernel * (up**2)
        self.register_buffer("kernel", kernel)

        size = kernel.shape[0]
        factor = max(up, down)
        excess = size - factor
        if up > 1:
            self.pad = ((excess + 1) // 2 + factor - 1, excess // 2)
        elif down > 1:
            self.pad = ((excess + 1) // 2, excess // 2)
        else:
            self.pad = ((size - 1) // 2, size // 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return upfirdn2d(x, self.kernel, up=self.up, down=self.down, pad=self.pad)


class EqualizedLinear(nn.Module):
    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = True,
        bias_init: float = 0.0,
        lr_multiplier: float = 1.0,
        activation: str | None = None,
    ) -> None:
        super().__init__()
        self.activation = activation
        self.weight = nn.Parameter(
            torch.randn(out_features, in_features) / lr_multiplier
        )
        self.bias = (
            nn.Parameter(torch.full((out_features,), float(bias_init)))
            if bias
            else None
        )
        self.weight_gain = lr_multiplier / math.sqrt(in_features)
        self.bias_gain = lr_multiplier

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        weight = self.weight * self.weight_gain
        bias = self.bias * self.bias_gain if self.bias is not None else None
        x = F.linear(x, weight, bias)
        if self.activation == "lrelu":
            # Le gain sqrt(2) compense la moitie de l'axe des reels annulee
            # par la non-linearite, et maintient une variance unitaire.
            x = F.leaky_relu(x, 0.2) * math.sqrt(2)
        return x


class EqualizedConv2d(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        bias: bool = True,
        down: int = 1,
        activation: bool = False,
    ) -> None:
        super().__init__()
        self.weight = nn.Parameter(
            torch.randn(out_channels, in_channels, kernel_size, kernel_size)
        )
        self.bias = nn.Parameter(torch.zeros(out_channels)) if bias else None
        self.weight_gain = 1.0 / math.sqrt(in_channels * kernel_size**2)
        self.padding = kernel_size // 2
        self.blur = Blur(down=down) if down > 1 else None
        self.down = down
        self.activation = activation

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.blur is not None:
            x = self.blur(x)
        x = F.conv2d(
            x, self.weight * self.weight_gain, self.bias, padding=self.padding
        )
        if self.activation:
            x = F.leaky_relu(x, 0.2) * math.sqrt(2)
        return x


class ModulatedConv2d(nn.Module):
    """Convolution dont les canaux d'entree sont modules par le style.

    Le style produit un facteur par canal d'entree, et la demodulation
    renormalise ensuite pour que la variance de sortie reste unitaire quelle que
    soit l'amplitude du style.

    L'implementation evite de materialiser un noyau par element du lot. La
    formulation directe construit un tenseur de forme
    (lot x canaux_sortie, canaux_entree, k, k) puis appelle une convolution
    groupee : a lot 32 avec 512 canaux, ce seul noyau pese 302 Mo, il est
    reconstruit a chaque couche et a chaque passage, et son gradient double la
    facture. Mesure, cela donnait environ douze secondes par etape.

    On exploite plutot le fait que moduler les canaux d'entree du noyau revient
    exactement a mettre les canaux d'entree de l'activation a la meme echelle,
    puisque convoluer est lineaire :

        conv(x, w * s) = conv(x * s, w)

    Le noyau reste donc unique et partage. La demodulation, elle, se calcule
    analytiquement sans jamais former le noyau module : le facteur de sortie
    vaut l'inverse de la racine de somme_i s_i^2 * somme_jk w_oijk^2, soit un
    simple produit matriciel entre les styles au carre et les normes du noyau.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        style_dim: int,
        demodulate: bool = True,
        up: int = 1,
    ) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.demodulate = demodulate
        self.up = up

        self.weight = nn.Parameter(
            torch.randn(out_channels, in_channels, kernel_size, kernel_size)
        )
        self.weight_gain = 1.0 / math.sqrt(in_channels * kernel_size**2)
        self.affine = EqualizedLinear(style_dim, in_channels, bias_init=1.0)
        self.blur = Blur(up=up) if up > 1 else None
        self.padding = kernel_size // 2

    def forward(self, x: torch.Tensor, style: torch.Tensor) -> torch.Tensor:
        batch = x.shape[0]
        modulation = self.affine(style)
        weight = self.weight * self.weight_gain

        if self.demodulate:
            # (canaux_sortie, canaux_entree) puis (lot, entree) @ (entree, sortie)
            squared_norms = weight.square().sum(dim=(2, 3))
            scale = (
                (modulation.square().float() @ squared_norms.t().float())
                .add(1e-8)
                .rsqrt()
            )

        x = x * modulation.view(batch, -1, 1, 1)
        if self.blur is not None:
            x = self.blur(x)
        x = F.conv2d(x, weight.to(x.dtype), padding=self.padding)
        if self.demodulate:
            x = x * scale.to(x.dtype).view(batch, -1, 1, 1)
        return x


class NoiseInjection(nn.Module):
    """Ajoute un bruit blanc spatial d'amplitude apprise.

    Sans lui, le generateur devrait fabriquer les details stochastiques (grain
    de peau, meches de cheveux) a partir du seul vecteur latent, ce qui gaspille
    sa capacite et produit des textures repetitives.

    Deux regimes, et le choix a des consequences visibles. En ``fixed=False`` le
    bruit est retire au sort a chaque passage : c'est le regime d'entrainement,
    et c'est aussi celui qu'il faut garder pour le FID, puisque cette variabilite
    fait partie de la distribution que le modele est cense reproduire.

    En ``fixed=True`` le bruit est tire une fois puis reutilise. Indispensable des
    qu'on manipule : sans cela, deux appels avec la meme graine ne donnent pas
    exactement la meme image, et surtout les etapes d'une interpolation
    scintillent, chaque image ayant son propre grain.
    """

    def __init__(self) -> None:
        super().__init__()
        self.strength = nn.Parameter(torch.zeros(1))
        self.fixed = False
        self.noise_seed = 0
        # Non persistant : le bruit est un detail d'execution, il n'a pas a
        # entrer dans les checkpoints ni a en sortir.
        self.register_buffer("fixed_noise", None, persistent=False)

    def forward(self, x: torch.Tensor, noise: torch.Tensor | None = None) -> torch.Tensor:
        if noise is None:
            batch, _, height, width = x.shape
            if self.fixed:
                if (
                    self.fixed_noise is None
                    or self.fixed_noise.shape[-2:] != (height, width)
                ):
                    # Tirage sur CPU pour que la meme graine donne le meme grain
                    # d'une machine a l'autre. De forme (1, 1, H, W) : il se
                    # diffuse sur le lot, donc toutes les images d'une meme
                    # interpolation partagent exactement le meme grain.
                    generator = torch.Generator().manual_seed(int(self.noise_seed))
                    self.fixed_noise = torch.randn(
                        1, 1, height, width, generator=generator
                    ).to(x.device)
                noise = self.fixed_noise.to(dtype=x.dtype)
            else:
                noise = torch.randn(
                    batch, 1, height, width, device=x.device, dtype=x.dtype
                )
        return x + self.strength * noise


def set_noise_mode(module: nn.Module, fixed: bool, seed: int = 0) -> int:
    """Bascule toutes les injections de bruit d'un reseau. Renvoie leur nombre.

    Chaque couche recoit une graine distincte tiree d'une graine maitresse : un
    meme bruit repete a toutes les echelles produirait un motif visible.
    """
    layers = [m for m in module.modules() if isinstance(m, NoiseInjection)]
    generator = torch.Generator().manual_seed(int(seed))
    seeds = torch.randint(0, 2**31 - 1, (len(layers),), generator=generator)
    for layer, layer_seed in zip(layers, seeds.tolist()):
        layer.fixed = fixed
        layer.noise_seed = layer_seed
        layer.fixed_noise = None
    return len(layers)


class MinibatchStdDev(nn.Module):
    """Concatene l'ecart-type intra-lot comme canal supplementaire.

    C'est la parade explicite a l'effondrement de mode : si le generateur
    produit des images trop semblables, cet ecart-type chute et le
    discriminateur dispose alors d'un indice trivial pour reconnaitre un faux
    lot. Le generateur est donc contraint de rester divers.
    """

    def __init__(self, group_size: int = 4, num_channels: int = 1) -> None:
        super().__init__()
        self.group_size = group_size
        self.num_channels = num_channels

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, channels, height, width = x.shape
        groups = min(self.group_size, batch)
        while batch % groups:
            groups -= 1

        y = x.view(groups, batch // groups, self.num_channels, -1, height, width)
        y = y - y.mean(dim=0, keepdim=True)
        y = y.square().mean(dim=0)
        y = y.add(1e-8).sqrt()
        y = y.mean(dim=(2, 3, 4))
        y = y.view(-1, self.num_channels, 1, 1)
        y = y.repeat(groups, 1, height, width)
        return torch.cat([x, y], dim=1)
