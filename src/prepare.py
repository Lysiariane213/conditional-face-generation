"""Preprocessing FairFace : extraction d'attributs, verification, mise en cache.

Trois etapes, dans cet ordre :

1. **Extraction d'attributs** : lecture des CSV FairFace, filtrage de la plage
   d'age visee, encodage des trois attributs en indices et calcul des poids
   d'equilibrage. Le resultat est un index
   ``index_{split}.csv`` qui devient la seule reference du dataset.
2. **Verification d'integrite** : chaque image annotee est ouverte et decodee.
   Les fichiers absents ou corrompus sont comptes et exclus, jamais ignores
   silencieusement.
3. **Mise en cache** : les images redimensionnees sont ecrites dans un unique
   memmap uint8. Sous Windows, relire et decoder 87 000 petits JPEG a chaque
   epoque coute plus cher que le calcul GPU lui-meme ; le cache supprime ce
   goulot d'etranglement.

Exemples :
    python -m src.prepare --res 64
    python -m src.prepare --res 128 --workers 12
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm

from src.config import (
    ALL_FAIRFACE_AGES,
    AGE_GROUPS,
    AGE_TO_IDX,
    DEFAULT_CACHE_DIR,
    GENDER_TO_IDX,
    GENDERS,
    RACE_TO_IDX,
    RACES,
    resolve_data_root,
    resolve_labels,
)

INDEX_COLUMNS = [
    "file",
    "age",
    "gender",
    "race",
    "age_idx",
    "gender_idx",
    "race_idx",
    "sample_weight",
]


# --- Traçabilite et audit avant nettoyage ------------------------------------
def sha256(path: Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def write_raw_manifest(data_root: Path, report_dir: Path) -> None:
    """Prouve quels fichiers raw ont servi, sans les modifier ni les dupliquer."""
    data_dir = data_root.parent
    raw_files = [
        data_dir / "fairface-img-margin025-trainval.zip",
        resolve_labels("train", data_root),
        resolve_labels("val", data_root),
    ]
    manifest = {
        "policy": (
            "Les JPEG extraits et les CSV/ZIP raw ne sont jamais modifies. "
            "Tous les artefacts derives sont ecrits dans data/cache ou reports/data."
        ),
        "dataset_root": data_root.resolve().name,
        "image_counts": {
            split: sum(1 for _ in (data_root / split).glob("*.jpg"))
            for split in ("train", "val")
            if (data_root / split).is_dir()
        },
        "raw_files": {
            path.name: {
                "exists": path.is_file(),
                "size_bytes": path.stat().st_size if path.is_file() else None,
                "sha256": sha256(path) if path.is_file() else None,
            }
            for path in raw_files
        },
    }
    report_dir.mkdir(parents=True, exist_ok=True)
    (report_dir / "raw_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )


def _verify_image(relative: str) -> tuple[str, str | None]:
    """Renvoie le chemin et une erreur éventuelle après décodage complet."""
    root: Path = _WORKER["root"]
    try:
        with Image.open(root / relative) as image:
            image.verify()
        with Image.open(root / relative) as image:
            image.convert("RGB").load()
        return relative, None
    except Exception as error:
        return relative, "{}: {}".format(type(error).__name__, error)


def audit_raw(
    data_root: Path,
    split: str,
    df: pd.DataFrame,
    workers: int,
    report_dir: Path,
) -> tuple[dict, set[str]]:
    """Produit le rapport demandé avant tout filtrage ou déduplication."""
    required = {"file", "age", "gender", "race"}
    missing_columns = required - set(df.columns)
    if missing_columns:
        raise ValueError(
            "Colonnes manquantes : {}".format(sorted(missing_columns))
        )

    exact_duplicates = df.duplicated(keep=False)
    duplicate_paths = df.duplicated(subset=["file"], keep=False)
    invalid_age = ~df["age"].isin(ALL_FAIRFACE_AGES)
    invalid_gender = ~df["gender"].isin(GENDERS)
    invalid_race = ~df["race"].isin(RACES)
    wrong_split = ~df["file"].astype(str).str.replace("\\", "/", regex=False).str.startswith(
        split + "/"
    )
    exists = df["file"].map(lambda relative: (data_root / str(relative)).is_file())

    paths_to_verify = (
        df.loc[exists & ~wrong_split, "file"].astype(str).drop_duplicates().tolist()
    )
    corrupted: dict[str, str] = {}
    with ProcessPoolExecutor(
        max_workers=workers, initializer=_init_worker, initargs=(str(data_root), 0)
    ) as pool:
        results = pool.map(_verify_image, paths_to_verify, chunksize=128)
        for relative, error in tqdm(
            results, total=len(paths_to_verify), desc="audit {}".format(split)
        ):
            if error is not None:
                corrupted[relative] = error

    report = {
        "split": split,
        "rows_raw": int(len(df)),
        "exact_duplicate_rows_involved": int(exact_duplicates.sum()),
        "exact_duplicate_rows_to_remove": int(df.duplicated().sum()),
        "duplicate_file_paths_involved": int(duplicate_paths.sum()),
        "duplicate_file_paths_to_remove": int(df.duplicated(subset=["file"]).sum()),
        "invalid_labels": {
            "age": int(invalid_age.sum()),
            "gender": int(invalid_gender.sum()),
            "group": int(invalid_race.sum()),
        },
        "wrong_split_paths": int(wrong_split.sum()),
        "missing_files": int((~exists).sum()),
        "corrupted_files": len(corrupted),
        "corrupted_details": corrupted,
        "excluded_by_project_age_policy": {
            str(label): int(count)
            for label, count in df.loc[
                df["age"].isin(ALL_FAIRFACE_AGES) & ~df["age"].isin(AGE_GROUPS), "age"
            ].value_counts().items()
        },
        "action": (
            "Aucun fichier raw n'est supprime. L'index derive exclut les doublons, "
            "chemins absents/invalides, images corrompues, labels invalides et "
            "tranches hors politique 20-69."
        ),
    }
    report_dir.mkdir(parents=True, exist_ok=True)
    output = report_dir / "cleaning_report_{}.json".format(split)
    output.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print("[{}] rapport de nettoyage AVANT filtrage -> {}".format(split, output))
    return report, set(corrupted)


# --- Extraction d'attributs --------------------------------------------------
def build_index(
    data_root: Path,
    split: str,
    raw_df: pd.DataFrame,
    corrupted: set[str],
) -> pd.DataFrame:
    labels_path = resolve_labels(split, data_root)
    print("[{}] labels : {}".format(split, labels_path))
    total = len(raw_df)
    df = raw_df.drop_duplicates(subset=["file"], keep="first").copy()
    df = df[
        df["age"].isin(AGE_GROUPS)
        & df["gender"].isin(GENDERS)
        & df["race"].isin(RACES)
    ]
    after_filter = len(df)

    # La colonne 'file' vaut deja 'train/1.jpg' : elle est relative a data_root.
    exists = df["file"].map(lambda rel: (data_root / rel).is_file())
    n_absent = int((~exists).sum())
    valid_split = df["file"].astype(str).str.replace("\\", "/", regex=False).str.startswith(
        split + "/"
    )
    not_corrupted = ~df["file"].astype(str).isin(corrupted)
    df = df[exists & valid_split & not_corrupted].copy()

    df["age_idx"] = df["age"].map(AGE_TO_IDX).astype(np.int64)
    df["gender_idx"] = df["gender"].map(GENDER_TO_IDX).astype(np.int64)
    df["race_idx"] = df["race"].map(RACE_TO_IDX).astype(np.int64)

    # Poids d'equilibrage par combinaison (age, genre, ethnie), de moyenne 1.
    # Ils permettent un WeightedRandomSampler qui compense le desequilibre du
    # dataset au lieu de le reproduire dans le modele.
    combo = df.groupby(["age_idx", "gender_idx", "race_idx"])["file"].transform("size")
    n_combos = df.groupby(["age_idx", "gender_idx", "race_idx"]).ngroups
    df["sample_weight"] = (len(df) / (n_combos * combo)).astype(np.float32)

    df = df.reset_index(drop=True)

    print(
        "[{}] {} lignes -> {} apres filtrage de la plage d'age -> {} images presentes".format(
            split, total, after_filter, len(df)
        )
    )
    if n_absent:
        print(
            "[{}] AVERTISSEMENT : {} images annotees sont absentes du disque."
            " L'extraction du zip est incomplete.".format(split, n_absent)
        )
    return df[INDEX_COLUMNS]


def compute_stats(df: pd.DataFrame) -> dict:
    combos = df.groupby(["gender", "race", "age"]).size().sort_values()
    return {
        "n_images": int(len(df)),
        "age": df["age"].value_counts().to_dict(),
        "gender": df["gender"].value_counts().to_dict(),
        "race": df["race"].value_counts().to_dict(),
        "n_combinations_occupied": int(len(combos)),
        "n_combinations_possible": len(AGE_GROUPS) * len(GENDERS) * len(RACES),
        "rarest_combination": {
            "attributes": list(combos.index[0]),
            "count": int(combos.iloc[0]),
        },
        "most_common_combination": {
            "attributes": list(combos.index[-1]),
            "count": int(combos.iloc[-1]),
        },
        "imbalance_ratio": float(combos.iloc[-1] / max(1, combos.iloc[0])),
    }


def print_stats(stats: dict, split: str) -> None:
    print("\n[{}] repartition des attributs ({} images)".format(split, stats["n_images"]))
    for attribute in ("age", "gender", "race"):
        print("  {} :".format(attribute))
        for name, count in stats[attribute].items():
            share = count / stats["n_images"] * 100
            print("    {:<20} {:>7}  ({:>4.1f} %)".format(name, count, share))

    print(
        "  combinaisons : {} occupees sur {}".format(
            stats["n_combinations_occupied"], stats["n_combinations_possible"]
        )
    )
    rarest = stats["rarest_combination"]
    common = stats["most_common_combination"]
    print("    plus rare     : {} -> {} images".format(rarest["attributes"], rarest["count"]))
    print("    plus courante : {} -> {} images".format(common["attributes"], common["count"]))
    print("    facteur de desequilibre : x{:.0f}".format(stats["imbalance_ratio"]))


# --- Mise en cache parallelisee ----------------------------------------------
_WORKER: dict = {}


def _init_worker(root: str, res: int) -> None:
    _WORKER["root"] = Path(root)
    _WORKER["res"] = res


def _load_image(item: tuple[int, str]) -> tuple[int, np.ndarray | None]:
    """Decode et redimensionne une image dans un worker. None si illisible."""
    index, relative = item
    root: Path = _WORKER["root"]
    res: int = _WORKER["res"]
    try:
        with Image.open(root / relative) as img:
            img = img.convert("RGB")
            if img.size != (res, res):
                img = img.resize((res, res), Image.LANCZOS)
            return index, np.asarray(img, dtype=np.uint8)
    except Exception:
        return index, None


def build_cache(
    data_root: Path,
    cache_dir: Path,
    split: str,
    df: pd.DataFrame,
    res: int,
    workers: int,
) -> list[int]:
    cache_dir.mkdir(parents=True, exist_ok=True)
    images_path = cache_dir / "{}_{}.npy".format(split, res)

    files = df["file"].tolist()
    n = len(files)
    print(
        "\n[{}] cache {}x{} : {} images, {:.2f} Go, {} workers -> {}".format(
            split, res, res, n, n * res * res * 3 / 1024**3, workers, images_path
        )
    )

    images = np.lib.format.open_memmap(
        images_path, mode="w+", dtype=np.uint8, shape=(n, res, res, 3)
    )
    corrupted: list[int] = []

    # Le decodage JPEG est le facteur limitant et libere le GIL trop rarement
    # pour des threads : on parallelise sur des processus.
    with ProcessPoolExecutor(
        max_workers=workers, initializer=_init_worker, initargs=(str(data_root), res)
    ) as pool:
        results = pool.map(_load_image, enumerate(files), chunksize=64)
        for index, array in tqdm(results, total=n, desc="{} {}px".format(split, res)):
            if array is None:
                corrupted.append(index)
                continue
            images[index] = array

    images.flush()
    del images

    labels = df[["age_idx", "gender_idx", "race_idx"]].to_numpy(dtype=np.int64)
    np.save(cache_dir / "{}_{}_labels.npy".format(split, res), labels)
    np.save(
        cache_dir / "{}_{}_paths.npy".format(split, res),
        df["file"].astype(str).to_numpy(dtype=str),
    )
    np.save(
        cache_dir / "{}_{}_weights.npy".format(split, res),
        df["sample_weight"].to_numpy(dtype=np.float32),
    )

    if corrupted:
        (cache_dir / "corrupted_{}_{}.json".format(split, res)).write_text(
            json.dumps([files[i] for i in corrupted], indent=2), encoding="utf-8"
        )
        images_path.unlink(missing_ok=True)
        raise RuntimeError(
            "{} images sont devenues illisibles entre l'audit et le cache. "
            "Le cache incomplet a ete supprime.".format(len(corrupted))
        )
    else:
        print("[{}] integrite verifiee : les {} images decodent correctement.".format(split, n))
    return corrupted


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", default=None, help="detecte automatiquement si omis")
    parser.add_argument("--cache-dir", default=DEFAULT_CACHE_DIR)
    parser.add_argument("--res", type=int, default=64, help="resolution du cache (0 = index seul)")
    parser.add_argument("--splits", nargs="+", default=["train", "val"])
    parser.add_argument("--workers", type=int, default=min(8, (os.cpu_count() or 4)))
    parser.add_argument("--no-index", action="store_true", help="reutiliser l'index existant")
    args = parser.parse_args()

    try:
        data_root = resolve_data_root(args.data_root)
    except FileNotFoundError as error:
        raise SystemExit(str(error))

    cache_dir = Path(args.cache_dir)
    report_dir = Path("reports/data")
    print("Racine du dataset : {}".format(data_root.resolve()))
    write_raw_manifest(data_root, report_dir)
    print("Manifeste raw -> {}".format(report_dir / "raw_manifest.json"))

    for split in args.splits:
        if not (data_root / split).is_dir():
            print(
                "[{}] dossier '{}' absent, split ignore (le val sert de reference"
                " au FID).".format(split, data_root / split)
            )
            continue

        labels_path = resolve_labels(split, data_root)
        raw_df = pd.read_csv(labels_path)
        _, corrupted = audit_raw(data_root, split, raw_df, args.workers, report_dir)

        index_path = data_root / "index_{}.csv".format(split)
        if args.no_index and index_path.is_file():
            df = pd.read_csv(index_path)
            print("[{}] index reutilise : {} ({} lignes)".format(split, index_path, len(df)))
        else:
            df = build_index(data_root, split, raw_df, corrupted)
            df.to_csv(index_path, index=False)
            print("[{}] index ecrit -> {}".format(split, index_path))

        stats = compute_stats(df)
        print_stats(stats, split)
        cache_dir.mkdir(parents=True, exist_ok=True)
        (cache_dir / "stats_{}.json".format(split)).write_text(
            json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        intersections = (
            df.groupby(["age", "gender", "race"], observed=True)
            .size()
            .rename("count")
            .reset_index()
        )
        intersections["share_percent"] = intersections["count"] / len(df) * 100.0
        intersections.to_csv(
            report_dir / "intersections_{}.csv".format(split), index=False
        )

        if args.res > 0:
            build_cache(data_root, cache_dir, split, df, args.res, args.workers)

    print("\nPreprocessing termine.")


if __name__ == "__main__":
    main()
