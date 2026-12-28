"""Modulo 3 - Passo 4: testi, split train/val/test e Dataset PyTorch per CLIP.

Uso (dalla radice del repository, dopo il download del passo 3):
    uv run python -m src.asset_pipeline.dataset            # crea o rilegge splits.json
    uv run python -m src.asset_pipeline.dataset --refresh  # rigenera lo split
"""
import argparse
import json
import random
import re
import sys
from collections.abc import Callable

import torch
from PIL import Image
from torch.utils.data import Dataset

from src.asset_pipeline import config
from src.asset_pipeline.download import load_catalog, thumbnail_path

SPLIT_NAMES = ("train", "val", "test")

# Parole finali del nome che distinguono solo varianti dello stesso asset
VARIANT_QUALIFIERS = {"small", "medium", "large", "tall", "green"}


# --- Testi ------------------------------------------------------------------

def clean_name(name: str) -> str:
    """"CheeseBox_01" -> "cheese box": separa le parole e toglie il numero finale."""
    spaced = re.sub(r"(?<=[a-z])(?=[A-Z])", " ", name.replace("_", " ")).strip()
    without_number = re.sub(r"(\s+\d+)+$", "", spaced)
    return " ".join(without_number.split()).lower()


def clean_description(description: str) -> str:
    """Toglie il testo commerciale ripetuto, che non distingue un asset dall'altro."""
    text = description.replace("\u2011", "-")  # trattino non separabile
    removals = (
        r"[^.]*\bfree to use\b[^.]*\.?",                     # frase sulla licenza
        r"^\s*free\b",                                       # "Free" iniziale
        r"\(\s*cc0\s*\)",
        r"\b(?:4|8|16)k\b",                                  # risoluzione texture
        r"\b(?:photoreal(?:istic)?|photoscanned)\b",
        r"\b(?:3d\s+)?models?\b(?:\s+of\b)?",                # "model", "3D model of"
        r"\b(?:ideal|perfect|great|suited|suitable)\s+(?:for|as)\b[^.]*",  # usi consigliati
    )
    for pattern in removals:
        text = re.sub(pattern, " ", text, flags=re.IGNORECASE)

    # Ripulisce la punteggiatura rimasta orfana dopo le rimozioni
    text = " ".join(text.split())
    text = re.sub(r"\s+([,;:.])", r"\1", text)
    text = re.sub(r"\.{2,}", ".", text)
    text = re.sub(r",\s*[-–—]", ",", text)
    text = re.sub(r"[\s,;:\-–—]+(?=\.|$)", "", text)
    return re.sub(r"^[\s,;:.\-–—]+", "", text)


def build_texts(info: dict) -> list[str]:
    """Testi alternativi di un asset, senza vuoti ne' doppioni.

    Il primo e' quello usato quando la scelta non e' casuale: la descrizione,
    oppure nome + tag se la descrizione manca.
    """
    name = clean_name(info["name"])
    tags = ", ".join(info["tags"])
    article = "an" if name.startswith(("a", "e", "i", "o")) else "a"
    candidates = [
        clean_description(info["description"]),
        f"{name}, {tags}" if tags else "",
        name,
        f"a 3D model of {article} {name}",
    ]
    return list(dict.fromkeys(text for text in candidates if text))


# --- Split ------------------------------------------------------------------

def group_key(name: str) -> str:
    """Chiave comune alle varianti: "Wooden Table 02" e "WoodenTable_01" coincidono."""
    words = clean_name(name).split()
    while len(words) > 1 and words[-1] in VARIANT_QUALIFIERS:
        words.pop()
    # Senza spazi e senza plurale ("rockingchair", "screwdrivers")
    return "".join(words).removesuffix("s")


def group_assets(catalog: dict[str, dict]) -> dict[str, list[str]]:
    """Mappa chiave di gruppo -> ID degli asset che la condividono."""
    groups: dict[str, list[str]] = {}
    for asset_id, info in catalog.items():
        groups.setdefault(group_key(info["name"]), []).append(asset_id)
    return groups


def make_splits(catalog: dict[str, dict]) -> dict[str, list[str]]:
    """Split riproducibile per gruppi: le varianti non si separano mai.

    I gruppi, mescolati con seed fisso, riempiono prima val, poi test; il resto
    va in train. Le quote possono sforare di pochi asset, per tenere i gruppi interi.
    """
    groups = group_assets(catalog)
    keys = sorted(groups)
    random.Random(config.SPLIT_SEED).shuffle(keys)

    n_val = round(len(catalog) * config.VAL_FRACTION)
    n_test = round(len(catalog) * config.TEST_FRACTION)
    splits: dict[str, list[str]] = {name: [] for name in SPLIT_NAMES}
    for key in keys:
        if len(splits["val"]) < n_val:
            target = "val"
        elif len(splits["test"]) < n_test:
            target = "test"
        else:
            target = "train"
        splits[target].extend(groups[key])
    return {name: sorted(ids) for name, ids in splits.items()}


def check_splits(splits: dict[str, list[str]], catalog: dict[str, dict]) -> None:
    """Errore se lo split non copre il catalogo o se un gruppo e' diviso (leakage)."""
    assigned = sorted(asset_id for name in SPLIT_NAMES for asset_id in splits[name])
    if assigned != sorted(catalog):
        raise ValueError(
            f"{config.SPLITS_PATH} non corrisponde al catalogo: rigeneralo con --refresh")

    split_of = {asset_id: name for name in SPLIT_NAMES for asset_id in splits[name]}
    for key, asset_ids in group_assets(catalog).items():
        if len({split_of[asset_id] for asset_id in asset_ids}) > 1:
            raise ValueError(
                f"Leakage: il gruppo '{key}' e' in piu' split. Rigenera con --refresh")


def load_splits(catalog: dict[str, dict],
                refresh: bool = False) -> dict[str, list[str]]:
    """Legge splits.json; lo crea se manca o se refresh=True."""
    if config.SPLITS_PATH.exists() and not refresh:
        data = json.loads(config.SPLITS_PATH.read_text(encoding="utf-8"))
        splits = {name: data[name] for name in SPLIT_NAMES}
        check_splits(splits, catalog)
        return splits

    splits = make_splits(catalog)
    check_splits(splits, catalog)
    config.SPLITS_PATH.parent.mkdir(parents=True, exist_ok=True)
    config.SPLITS_PATH.write_text(
        json.dumps({"seed": config.SPLIT_SEED, **splits}, indent=2), encoding="utf-8")
    return splits


# --- Dataset ----------------------------------------------------------------

class AssetDataset(Dataset):
    """Coppie (miniatura preprocessata, testo). Il testo e' tokenizzato nel training.

    random_text=True: a ogni accesso (quindi a ogni epoca) un testo a caso.
    random_text=False: sempre il primo, per validazione e test ripetibili.
    """

    def __init__(self, catalog: dict[str, dict], asset_ids: list[str],
                 preprocess: Callable[[Image.Image], torch.Tensor],
                 *, random_text: bool) -> None:
        missing = [i for i in asset_ids if not thumbnail_path(i).exists()]
        if missing:
            raise FileNotFoundError(
                f"{len(missing)} miniature mancanti (es. {missing[0]}): "
                "esegui src.asset_pipeline.download")
        self.asset_ids = list(asset_ids)
        self.texts = [build_texts(catalog[asset_id]) for asset_id in self.asset_ids]
        self.preprocess = preprocess
        self.random_text = random_text

    def __len__(self) -> int:
        return len(self.asset_ids)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, str]:
        with Image.open(thumbnail_path(self.asset_ids[index])) as image:
            pixels = self.preprocess(image.convert("RGB"))
        texts = self.texts[index]
        text = random.choice(texts) if self.random_text else texts[0]
        return pixels, text


# --- Controllo manuale ------------------------------------------------------

def main() -> int:
    parser = argparse.ArgumentParser(description="Crea e controlla lo split del dataset.")
    parser.add_argument("--refresh", action="store_true",
                        help="rigenera splits.json anche se esiste")
    args = parser.parse_args()

    catalog = load_catalog()
    splits = load_splits(catalog, refresh=args.refresh)

    print(f"Split salvato in {config.SPLITS_PATH}")
    for name in SPLIT_NAMES:
        share = len(splits[name]) / len(catalog)
        print(f"  {name:<5} {len(splits[name]):>4} asset ({share:.1%})")

    print("\nGruppi di varianti (controlla che abbiano senso):")
    for key, asset_ids in sorted(group_assets(catalog).items()):
        if len(asset_ids) > 1:
            print(f"  {key}: {', '.join(asset_ids)}")

    print("\nTesti di 5 asset del train:")
    for asset_id in random.Random(config.SPLIT_SEED).sample(splits["train"], 5):
        print(f"\n[{asset_id}]")
        for text in build_texts(catalog[asset_id]):
            print(f"  - {text}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
