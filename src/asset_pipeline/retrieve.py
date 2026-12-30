"""Modulo 3 - Passi 6 e 7: indice di embedding CLIP e ricerca.

Se esiste config.WEIGHTS_PATH (passo 7) usa i pesi fine-tuned, altrimenti
quelli zero-shot.

Uso (dalla radice del repository, dopo il download del passo 3):
    uv run python -m src.asset_pipeline.retrieve                  # crea l'indice se serve
    uv run python -m src.asset_pipeline.retrieve --refresh        # lo ricrea comunque
    uv run python -m src.asset_pipeline.retrieve "wooden chair"   # cerca nel catalogo
"""
import argparse
import hashlib
import sys
from collections.abc import Callable, Sequence
from functools import lru_cache
from pathlib import Path

import open_clip
import torch
import torch.nn.functional as F
from PIL import Image

from src.asset_pipeline import config
from src.asset_pipeline.download import load_catalog, thumbnail_path

# --- Modello ed embedding ---------------------------------------------------

def active_weights() -> Path | None:
    """Pesi fine-tuned attivi, None se si usa il modello zero-shot."""
    return config.WEIGHTS_PATH if config.WEIGHTS_PATH.exists() else None


def weights_tag() -> str:
    """Identifica i pesi attivi: cambia a ogni nuovo fine-tuning.

    Salvato in index.pt, impedisce di usare embedding calcolati con altri pesi.
    """
    path = active_weights()
    if path is None:
        return "zeroshot"
    return "finetuned-" + hashlib.sha256(path.read_bytes()).hexdigest()[:12]


def load_weights(model: torch.nn.Module, path: Path) -> None:
    """Sovrascrive nel modello i soli parametri addestrati al passo 7."""
    data = torch.load(path, map_location="cpu", weights_only=True)
    if (data["model_name"], data["pretrained"]) != (config.CLIP_MODEL_NAME,
                                                    config.CLIP_PRETRAINED):
        raise ValueError(f"{path.name} e' stato addestrato su un altro modello")
    unexpected = model.load_state_dict(data["state"], strict=False).unexpected_keys
    if unexpected:
        raise ValueError(f"{path.name}: parametri sconosciuti {unexpected}")


def load_clip(device: str, weights: Path | None = None,
              ) -> tuple[torch.nn.Module, Callable, Callable]:
    """(modello, preprocess, tokenizer). Senza weights il modello e' zero-shot.

    Il modello e' gia' in modalita' eval e sul device richiesto.
    Il primo avvio scarica i pesi da internet; poi usa la cache locale.
    """
    model, _, preprocess = open_clip.create_model_and_transforms(
        config.CLIP_MODEL_NAME, pretrained=config.CLIP_PRETRAINED)
    if weights is not None:
        load_weights(model, weights)
    tokenizer = open_clip.get_tokenizer(config.CLIP_MODEL_NAME)
    return model.to(device).eval(), preprocess, tokenizer


@torch.no_grad()
def encode_images(model: torch.nn.Module, preprocess: Callable,
                  paths: Sequence[Path], device: str) -> torch.Tensor:
    """Embedding normalizzati (N x D, float32, su CPU), nell'ordine di paths.

    Il modello deve essere in modalita' eval.
    """
    if not paths:
        raise ValueError("nessuna immagine da codificare")
    batches = []
    for start in range(0, len(paths), config.EMBED_BATCH_SIZE):
        pixels = []
        for path in paths[start:start + config.EMBED_BATCH_SIZE]:
            with Image.open(path) as image:
                pixels.append(preprocess(image.convert("RGB")))
        features = model.encode_image(torch.stack(pixels).to(device))
        batches.append(F.normalize(features.float(), dim=-1).cpu())
    return torch.cat(batches)


@torch.no_grad()
def encode_texts(model: torch.nn.Module, tokenizer: Callable,
                 texts: Sequence[str], device: str) -> torch.Tensor:
    """Come encode_images, per i testi. Oltre 77 token il testo viene troncato."""
    if not texts:
        raise ValueError("nessun testo da codificare")
    batches = []
    for start in range(0, len(texts), config.EMBED_BATCH_SIZE):
        tokens = tokenizer(list(texts[start:start + config.EMBED_BATCH_SIZE]))
        features = model.encode_text(tokens.to(device))
        batches.append(F.normalize(features.float(), dim=-1).cpu())
    return torch.cat(batches)


def rank(queries: torch.Tensor, gallery: torch.Tensor, ids: Sequence[str],
         k: int) -> list[list[tuple[str, float]]]:
    """Per ogni query i migliori k (ID, similarita' coseno), dal piu' simile.

    queries e gallery devono essere gia' normalizzati.
    """
    top = (queries @ gallery.T).topk(min(k, len(ids)), dim=1)
    return [[(ids[i], score) for i, score in zip(indices, scores)]
            for indices, scores in zip(top.indices.tolist(), top.values.tolist())]


# --- Indice -----------------------------------------------------------------

def _check_overwrite() -> None:
    """Un indice fine-tuned non va sostituito con uno zero-shot."""
    if active_weights() is not None or not config.INDEX_PATH.exists():
        return
    data = torch.load(config.INDEX_PATH, map_location="cpu", weights_only=True)
    if str(data.get("tag")).startswith("finetuned"):
        raise FileExistsError(
            f"{config.INDEX_PATH} e' fine-tuned: cancellalo a mano "
            "se vuoi davvero sostituirlo")


def build_index(catalog: dict[str, dict]) -> int:
    """Codifica tutte le miniature e salva index.pt. Restituisce quanti asset."""
    _check_overwrite()   # prima del lavoro lento
    ids = sorted(catalog)
    paths = [thumbnail_path(asset_id) for asset_id in ids]
    missing = [path.name for path in paths if not path.exists()]
    if missing:
        raise FileNotFoundError(
            f"{len(missing)} miniature mancanti (es. {missing[0]}): "
            "esegui src.asset_pipeline.download")

    device = config.get_device()
    print(f"Indicizzo {len(ids)} miniature (device: {device})...")
    tag = weights_tag()
    model, preprocess, _ = load_clip(device, active_weights())
    embeddings = encode_images(model, preprocess, paths, device)

    config.INDEX_PATH.parent.mkdir(parents=True, exist_ok=True)
    tmp = config.INDEX_PATH.with_name(config.INDEX_PATH.name + ".tmp")
    torch.save({"model_name": config.CLIP_MODEL_NAME,
                "pretrained": config.CLIP_PRETRAINED,
                "tag": tag,
                "ids": ids,
                "embeddings": embeddings}, tmp)
    tmp.replace(config.INDEX_PATH)   # mai un indice a meta' con il nome finale
    return len(ids)


def load_index(catalog: dict[str, dict]) -> tuple[list[str], torch.Tensor]:
    """(ID, embedding) da index.pt.

    Errore se manca o se non corrisponde a modello, pesi o catalogo attuali.
    """
    if not config.INDEX_PATH.exists():
        raise FileNotFoundError(
            f"Indice mancante: {config.INDEX_PATH} (esegui src.asset_pipeline.retrieve)")

    data = torch.load(config.INDEX_PATH, map_location="cpu", weights_only=True)
    expected = (config.CLIP_MODEL_NAME, config.CLIP_PRETRAINED,
                weights_tag(), sorted(catalog))
    found = (data["model_name"], data["pretrained"], data.get("tag"), data["ids"])
    if found != expected or len(data["embeddings"]) != len(data["ids"]):
        raise ValueError(
            "Indice non aggiornato: esegui src.asset_pipeline.retrieve --refresh")
    return data["ids"], data["embeddings"]


# --- Ricerca ----------------------------------------------------------------

@lru_cache(maxsize=1)
def _runtime() -> tuple[torch.nn.Module, Callable, list[str], torch.Tensor]:
    """Modello e indice, caricati una sola volta (su INFERENCE_DEVICE)."""
    ids, gallery = load_index(load_catalog())   # prima l'indice: fallisce subito
    model, _, tokenizer = load_clip(config.INFERENCE_DEVICE, active_weights())
    return model, tokenizer, ids, gallery


def search(description: str, k: int = 5) -> list[tuple[str, float]]:
    """I k asset piu' simili alla descrizione (in inglese): [(ID, score), ...]."""
    if not description.strip():
        raise ValueError("descrizione vuota")
    if k < 1:
        raise ValueError("k deve essere almeno 1")
    model, tokenizer, ids, gallery = _runtime()
    query = encode_texts(model, tokenizer, [description], config.INFERENCE_DEVICE)
    return rank(query, gallery, ids, k)[0]


def search_local_triposr(description: str, min_score: float = 0.85) -> tuple[Path, float] | None:
    """Cerca un .glb gia' presente in assets_cache/triposr/ per similarita' CLIP sul nome."""
    if not description.strip() or not config.GENERATED_GLB_DIR.is_dir():
        return None
    files = sorted(config.GENERATED_GLB_DIR.glob("*.glb"))
    if not files:
        return None
    labels = [f.stem.rsplit("_", 1)[0].replace("_", " ") for f in files]
    model, tokenizer, _, _ = _runtime()
    q_emb = encode_texts(model, tokenizer, [description], config.INFERENCE_DEVICE)
    c_emb = encode_texts(model, tokenizer, labels, config.INFERENCE_DEVICE)
    scores = (q_emb @ c_emb.T).squeeze(0)
    best_idx = int(torch.argmax(scores).item())
    best_score = float(scores[best_idx].item())
    if best_score >= min_score:
        return files[best_idx], best_score
    return None


# --- Controllo manuale ------------------------------------------------------

def main() -> int:
    parser = argparse.ArgumentParser(description="Indice CLIP e ricerca nel catalogo.")
    parser.add_argument("query", nargs="?", help="descrizione in inglese da cercare")
    parser.add_argument("--refresh", action="store_true",
                        help="ricrea index.pt anche se e' valido")
    args = parser.parse_args()

    catalog = load_catalog()
    rebuild = args.refresh
    if not rebuild:
        try:
            load_index(catalog)
        except (FileNotFoundError, ValueError) as exc:
            print(exc)
            rebuild = True
    if rebuild:
        try:
            count = build_index(catalog)
        except FileExistsError as exc:
            print(exc)
            return 1
        print(f"Indice salvato: {config.INDEX_PATH} ({count} asset)")
    elif args.query is None:
        print(f"Indice gia' aggiornato: {config.INDEX_PATH}")

    if args.query is not None:
        print(f"\nRisultati per {args.query!r}:")
        for position, (asset_id, score) in enumerate(search(args.query), start=1):
            print(f"  {position}. {score:.4f}  {asset_id}  ({catalog[asset_id]['name']})")
    return 0


if __name__ == "__main__":
    sys.exit(main())