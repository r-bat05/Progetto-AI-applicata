"""Modulo 3 - Passo 11: cache dei risultati di resolve_asset.

Un file JSON per descrizione in assets_cache/results/<chiave>.json. La chiave dipende
dal testo normalizzato e dalla versione (modello CLIP, pesi, soglia, FORCE_GENERATE):
cambiando uno di questi, le vecchie voci non vengono piu' trovate.
Non importa torch ne' retrieve: una risposta dalla cache e' immediata.

Non si lancia direttamente. Si usa da resolve_asset (dalla radice del repository):
    uv run python -m src.asset_pipeline.api "wooden desk"
"""
import hashlib
import logging
import re

from src.asset_pipeline import config
from src.asset_pipeline.generate_common import _write_atomic, normalize_description
from src.contracts import AssetResult

log = logging.getLogger(__name__)

RESULTS_DIR = config.CACHE_DIR / "results"
_SLUG_CHARS = 40


def _version() -> str:
    """Stringa che identifica modello, pesi, soglia e oggetti forzati in uso."""
    forced = sorted(normalize_description(text) for text in config.FORCE_GENERATE)
    return "|".join([config.CLIP_MODEL_NAME, config.CLIP_PRETRAINED,
                     str(config.THRESHOLD_WEIGHTS_TAG), str(config.THRESHOLD),
                     ",".join(forced)])


def make_key(description: str) -> str:
    """Chiave <slug>_<sha1[:10]> di (descrizione normalizzata + versione).

    ValueError se la descrizione e' vuota o troppo lunga.
    """
    normalized = normalize_description(description)
    digest = hashlib.sha1(f"{normalized}\n{_version()}".encode("utf-8")).hexdigest()[:10]
    slug = re.sub(r"[^a-z0-9]+", "_", normalized).strip("_")[:_SLUG_CHARS].strip("_")
    return f"{slug or 'object'}_{digest}"


def get(key: str) -> AssetResult | None:
    """Risultato salvato, oppure None (assente, illeggibile, mock o .glb sparito)."""
    path = RESULTS_DIR / f"{key}.json"
    try:
        result = AssetResult.model_validate_json(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None
    except Exception as exc:  # noqa: BLE001 - una voce rovinata e' solo un miss
        log.warning("voce di cache non valida %s: %s", path.name, exc)
        return None
    if result.source == "mock" or not (config.REPO_ROOT / result.mesh_path).is_file():
        return None
    return result


def put(key: str, result: AssetResult) -> None:
    """Salva il risultato. Il mock non si salva mai; un errore di scrittura non si propaga."""
    if result.source == "mock":
        return
    try:
        _write_atomic(RESULTS_DIR / f"{key}.json",
                      result.model_dump_json(indent=2).encode("utf-8"))
    except OSError as exc:
        log.warning("cache non scritta (%s): %s", key, exc)