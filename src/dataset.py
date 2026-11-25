"""Datasets PyTorch FairFace : normalisation et augmentation.

Deux profils d'augmentation, et c'est un choix technique important :

- ``generative`` n'applique qu'un retournement horizontal. En modelisation
  generative, une augmentation modifie la distribution que le modele apprend a
  reproduire : un jitter de couleur apprendrait au modele a generer des images
  jitterees. Le miroir est la seule transformation qui laisse la distribution
  des visages invariante, l'alignement dlib de FairFace etant deja centre.
- ``classifier`` applique en plus recadrage et jitter de couleur. La contrainte
  ne s'applique pas ici : le classifieur d'attributs sert
  a mesurer, pas a generer, et l'invariance a ces perturbations le rend plus
  fiable comme instrument de mesure.

Deux normalisations correspondantes : ``pm1`` (dans [-1, 1]) pour le modele de
diffusion, ``imagenet`` pour le classifieur pre-entraine.
"""

from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset, WeightedRandomSampler
from torchvision.transforms import v2

from src.config import DEFAULT_CACHE_DIR, decode, resolve_data_root

LABEL_COLUMNS = ["age_idx", "gender_idx", "race_idx"]

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def build_transform(profile: str, res: int) -> v2.Transform | None:
    if profile == "generative":
        return None
    if profile == "classifier":
        return v2.Compose(
            [
                v2.RandomHorizontalFlip(p=0.5),
                v2.RandomResizedCrop(
                    res, scale=(0.85, 1.0), ratio=(0.95, 1.05), antialias=True
                ),
                v2.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.15, hue=0.02),
            ]
        )
    raise ValueError("Profil inconnu : {} (attendu generative ou classifier)".format(profile))


def normalize(images: torch.Tensor, mode: str) -> torch.Tensor:
    """uint8 -> float normalise. Accepte (C, H, W) comme (B, C, H, W)."""
    images = images.float().div_(255.0)
    if mode == "pm1":
        return images.mul_(2.0).sub_(1.0)
    if mode == "imagenet":
        mean = torch.tensor(IMAGENET_MEAN, device=images.device).view(-1, 1, 1)
        std = torch.tensor(IMAGENET_STD, device=images.device).view(-1, 1, 1)
        return images.sub_(mean).div_(std)
    raise ValueError("Normalisation inconnue : {} (attendu pm1 ou imagenet)".format(mode))


def denormalize_pm1(batch: torch.Tensor) -> np.ndarray:
    """(B, C, H, W) dans [-1, 1] -> (B, H, W, C) uint8, pour l'affichage."""
    batch = batch.detach().float().add(1.0).mul(127.5).clamp(0, 255)
    return batch.permute(0, 2, 3, 1).round().to(torch.uint8).cpu().numpy()


class FairFaceCached(Dataset):
    """Lit le cache memmap produit par ``src.prepare``."""

    def __init__(
        self,
        cache_dir: str | Path = DEFAULT_CACHE_DIR,
        split: str = "train",
        res: int = 64,
        profile: str = "generative",
        normalization: str = "pm1",
        flip: bool = True,
        return_dict: bool = True,
    ) -> None:
        cache_dir = Path(cache_dir)
        self.images_path = cache_dir / "{}_{}.npy".format(split, res)
        labels_path = cache_dir / "{}_{}_labels.npy".format(split, res)
        paths_path = cache_dir / "{}_{}_paths.npy".format(split, res)
        if (
            not self.images_path.is_file()
            or not labels_path.is_file()
            or not paths_path.is_file()
        ):
            raise FileNotFoundError(
                "Cache absent pour split={} res={}. Lance d'abord :\n"
                "    python -m src.prepare --res {}".format(split, res, res)
            )

        self.labels = np.load(labels_path)
        self.paths = np.load(paths_path)
        self.weights = self._load_optional(cache_dir / "{}_{}_weights.npy".format(split, res))

        # Le memmap est ouvert paresseusement, une fois par worker : sous Windows
        # les workers naissent par spawn, donc le Dataset est pickle, et garder
        # un np.memmap en attribut recopierait tout le cache dans chaque worker.
        self._images: np.ndarray | None = None
        header = np.load(self.images_path, mmap_mode="r")
        if len(header) != len(self.labels):
            raise ValueError(
                "Cache incoherent : {} images pour {} labels".format(len(header), len(self.labels))
            )
        if header.shape[1] != res:
            raise ValueError(
                "Cache en {}px alors que res={} est demande".format(header.shape[1], res)
            )
        del header

        self.res = res
        self.profile = profile
        self.normalization = normalization
        self.flip = flip
        self.return_dict = return_dict
        self.transform = build_transform(profile, res)

    @staticmethod
    def _load_optional(path: Path) -> np.ndarray | None:
        return np.load(path) if path.is_file() else None

    @property
    def images(self) -> np.ndarray:
        if self._images is None:
            self._images = np.load(self.images_path, mmap_mode="r")
        return self._images

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, index: int):
        # Copie explicite : la tranche du memmap est en lecture seule, et une
        # transformation in-place sur un tenseur qui la partage serait un
        # comportement indefini.
        array = np.array(self.images[index], dtype=np.uint8)
        if self.transform is None and self.flip and random.random() < 0.5:
            array = array[:, ::-1]

        image = torch.from_numpy(np.ascontiguousarray(array)).permute(2, 0, 1)
        if self.transform is not None:
            image = self.transform(image)

        image = normalize(image, self.normalization)
        labels = torch.from_numpy(self.labels[index].astype(np.int64))
        if not self.return_dict:
            return image, labels

        age, gender, group = decode(*(int(value) for value in labels))
        relative = str(self.paths[index])
        return {
            "image": image,
            "age_id": labels[0],
            "gender_id": labels[1],
            "group_id": labels[2],
            "path": relative,
            "id": Path(relative).stem,
            "age": age,
            "gender": gender,
            "group": group,
        }

    def make_balanced_sampler(self, num_samples: int | None = None) -> WeightedRandomSampler:
        """Sampler compensant le desequilibre entre combinaisons d'attributs."""
        if self.weights is None:
            raise RuntimeError(
                "Poids absents du cache. Relance src.prepare pour les regenerer."
            )
        return WeightedRandomSampler(
            weights=torch.from_numpy(self.weights.astype(np.float64)),
            num_samples=num_samples or len(self),
            replacement=True,
        )


class FairFaceJPEG(Dataset):
    """Decode les JPEG a la volee, pour une resolution non mise en cache."""

    def __init__(
        self,
        data_root: str | Path | None = None,
        split: str = "train",
        res: int = 64,
        profile: str = "generative",
        normalization: str = "pm1",
        flip: bool = True,
        return_dict: bool = True,
    ) -> None:
        self.data_root = resolve_data_root(data_root)
        index_path = self.data_root / "index_{}.csv".format(split)
        if not index_path.is_file():
            raise FileNotFoundError(
                "Index absent : {}. Lance d'abord : python -m src.prepare --res 0".format(
                    index_path
                )
            )
        df = pd.read_csv(index_path)
        self.files = df["file"].tolist()
        self.labels = df[LABEL_COLUMNS].to_numpy(dtype=np.int64)
        self.res = res
        self.normalization = normalization
        self.flip = flip
        self.return_dict = return_dict
        self.transform = build_transform(profile, res)

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, index: int):
        with Image.open(self.data_root / self.files[index]) as img:
            img = img.convert("RGB")
            if img.size != (self.res, self.res):
                img = img.resize((self.res, self.res), Image.LANCZOS)
            array = np.asarray(img, dtype=np.uint8)

        if self.transform is None:
            if self.flip and random.random() < 0.5:
                array = array[:, ::-1]
            image = torch.from_numpy(np.ascontiguousarray(array)).permute(2, 0, 1)
        else:
            image = torch.from_numpy(np.ascontiguousarray(array)).permute(2, 0, 1)
            image = self.transform(image)

        image = normalize(image, self.normalization)
        labels = torch.from_numpy(self.labels[index])
        if not self.return_dict:
            return image, labels
        age, gender, group = decode(*(int(value) for value in labels))
        relative = str(self.files[index])
        return {
            "image": image,
            "age_id": labels[0],
            "gender_id": labels[1],
            "group_id": labels[2],
            "path": relative,
            "id": Path(relative).stem,
            "age": age,
            "gender": gender,
            "group": group,
        }


def build_dataset(
    split: str = "train",
    res: int = 64,
    profile: str = "generative",
    normalization: str = "pm1",
    flip: bool = True,
    data_root: str | Path | None = None,
    cache_dir: str | Path = DEFAULT_CACHE_DIR,
    prefer_cache: bool = True,
    return_dict: bool = True,
) -> Dataset:
    if prefer_cache:
        try:
            return FairFaceCached(
                cache_dir=cache_dir,
                split=split,
                res=res,
                profile=profile,
                normalization=normalization,
                flip=flip,
                return_dict=return_dict,
            )
        except FileNotFoundError:
            print("[dataset] cache {}px absent pour '{}', repli sur les JPEG".format(res, split))
    return FairFaceJPEG(
        data_root=data_root,
        split=split,
        res=res,
        profile=profile,
        normalization=normalization,
        flip=flip,
        return_dict=return_dict,
    )


# Nom public demandé dans la feuille de route. L'ancien nom reste disponible
# pour expliciter que cette implémentation lit le cache memmap.
FairFaceDataset = FairFaceCached
