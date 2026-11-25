"""Vocabulaire des attributs FairFace, encodage conditionnel et chemins.

Source unique de verite du projet : le preprocessing, le modele generatif, le
classifieur d'attributs, les metriques et l'interface importent tous ces
constantes, afin qu'un indice de classe designe toujours le meme attribut.
"""

from __future__ import annotations

from pathlib import Path

# --- Attributs controles -----------------------------------------------------
# Le sujet demande la plage 18-70 ans. FairFace annote l'age par tranches :
# 0-2, 3-9, 10-19, 20-29, 30-39, 40-49, 50-59, 60-69, more than 70.
#
# La tranche 10-19 est volontairement exclue : elle melange mineurs et majeurs,
# et generer des visages synthetiques de mineurs est un risque que le projet ne
# prend pas. Les tranches enfants et 70+ sortent de la plage demandee.
AGE_GROUPS: tuple[str, ...] = (
    "20-29",
    "30-39",
    "40-49",
    "50-59",
    "60-69",
)

ALL_FAIRFACE_AGES: tuple[str, ...] = (
    "0-2",
    "3-9",
    "10-19",
    "20-29",
    "30-39",
    "40-49",
    "50-59",
    "60-69",
    "more than 70",
)

GENDERS: tuple[str, ...] = (
    "Male",
    "Female",
)

# Libelles bruts du CSV FairFace, conserves tels quels pour le mapping.
RACES: tuple[str, ...] = (
    "White",
    "Black",
    "Latino_Hispanic",
    "East Asian",
    "Southeast Asian",
    "Indian",
    "Middle Eastern",
)

NUM_AGE = len(AGE_GROUPS)
NUM_GENDER = len(GENDERS)
NUM_RACE = len(RACES)

# Indices reserves au token "null" de la classifier-free guidance : chaque table
# d'embedding du modele generatif compte donc NUM_* + 1 entrees.
NULL_AGE = NUM_AGE
NULL_GENDER = NUM_GENDER
NULL_RACE = NUM_RACE
NULL_INDICES: tuple[int, int, int] = (NULL_AGE, NULL_GENDER, NULL_RACE)

# Ordre des colonnes du tenseur de labels renvoye par les Datasets.
ATTRIBUTE_ORDER: tuple[str, ...] = ("age", "gender", "race")
NUM_CLASSES: tuple[int, int, int] = (NUM_AGE, NUM_GENDER, NUM_RACE)

AGE_TO_IDX = {name: i for i, name in enumerate(AGE_GROUPS)}
GENDER_TO_IDX = {name: i for i, name in enumerate(GENDERS)}
RACE_TO_IDX = {name: i for i, name in enumerate(RACES)}

# --- Libelles pour l'interface ----------------------------------------------
AGE_LABELS_FR = {
    "20-29": "20-29 ans",
    "30-39": "30-39 ans",
    "40-49": "40-49 ans",
    "50-59": "50-59 ans",
    "60-69": "60-69 ans",
}

GENDER_LABELS_FR = {
    "Male": "Homme",
    "Female": "Femme",
}

RACE_LABELS_FR = {
    "White": "Europeen",
    "Black": "Africain",
    "Latino_Hispanic": "Latino / Hispanique",
    "East Asian": "Asiatique de l'Est",
    "Southeast Asian": "Asiatique du Sud-Est",
    "Indian": "Indien",
    "Middle Eastern": "Moyen-Orient",
}

# --- Chemins -----------------------------------------------------------------
DEFAULT_CACHE_DIR = "data/cache"
DEFAULT_RUNS_DIR = "runs"

LABEL_FILES = {
    "train": "fairface_label_train.csv",
    "val": "fairface_label_val.csv",
}

# Emplacements plausibles de la racine du dataset, testes dans cet ordre : le zip
# FairFace peut avoir ete extrait a differents endroits selon l'outil utilise.
DATA_ROOT_CANDIDATES: tuple[str, ...] = (
    "data/fairface-img-margin025-trainval",
    "data/fairface",
    "fairface-img-margin025-trainval",
    "data",
    ".",
)

# Emplacements plausibles des CSV de labels, qui ne sont pas dans le zip d'images
# et finissent souvent a cote plutot que dedans.
LABEL_DIR_CANDIDATES: tuple[str, ...] = (
    "data",
    "data/fairface-img-margin025-trainval",
    "data/fairface",
    "fairface-img-margin025-trainval",
    ".",
)


def resolve_data_root(explicit: str | Path | None = None) -> Path:
    """Renvoie la premiere racine candidate contenant un sous-dossier 'train'."""
    candidates: list[Path] = []
    if explicit is not None:
        candidates.append(Path(explicit))
    candidates += [Path(c) for c in DATA_ROOT_CANDIDATES]

    for candidate in candidates:
        if (candidate / "train").is_dir():
            if explicit is not None and candidate != Path(explicit):
                print(
                    "[data] '{}' ne contient pas de dossier 'train', repli sur '{}'".format(
                        explicit, candidate
                    )
                )
            return candidate

    raise FileNotFoundError(
        "Racine FairFace introuvable : aucun de ces dossiers ne contient 'train' :\n"
        + "\n".join("  - {}".format(c.resolve()) for c in candidates)
    )


def resolve_labels(split: str, data_root: Path | None = None) -> Path:
    """Localise le CSV de labels d'un split."""
    filename = LABEL_FILES[split]
    candidates: list[Path] = []
    if data_root is not None:
        candidates += [data_root / filename, data_root.parent / filename]
    candidates += [Path(d) / filename for d in LABEL_DIR_CANDIDATES]

    for candidate in candidates:
        if candidate.is_file():
            return candidate

    raise FileNotFoundError(
        "CSV de labels '{}' introuvable. Cherche dans :\n".format(filename)
        + "\n".join("  - {}".format(c.resolve()) for c in candidates)
    )


def encode(age: str, gender: str, race: str) -> tuple[int, int, int]:
    """Convertit des libelles FairFace bruts en triplet d'indices."""
    return AGE_TO_IDX[age], GENDER_TO_IDX[gender], RACE_TO_IDX[race]


def decode(age_idx: int, gender_idx: int, race_idx: int) -> tuple[str, str, str]:
    """Inverse de :func:`encode`, en tolerant les indices null."""
    age = AGE_GROUPS[age_idx] if age_idx < NUM_AGE else "null"
    gender = GENDERS[gender_idx] if gender_idx < NUM_GENDER else "null"
    race = RACES[race_idx] if race_idx < NUM_RACE else "null"
    return age, gender, race


def describe(age_idx: int, gender_idx: int, race_idx: int) -> str:
    """Description lisible d'un triplet, pour les planches et l'interface."""
    age, gender, race = decode(age_idx, gender_idx, race_idx)
    return "{} / {} / {}".format(
        GENDER_LABELS_FR.get(gender, gender),
        AGE_LABELS_FR.get(age, age),
        RACE_LABELS_FR.get(race, race),
    )
