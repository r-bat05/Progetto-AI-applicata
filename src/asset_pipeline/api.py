"""Modulo 3 (Asset pipeline) - resolve_asset: solo orchestrazione.

cache -> ricerca CLIP -> Poly Haven oppure TripoSR; se qualcosa fallisce, cubo di
prova (source="mock") senza eccezioni. Il mock non finisce mai in cache.
I moduli pesanti (torch, open_clip) si importano solo dopo il controllo della cache.

Uso (dalla radice del repository):
    uv run python -m src.asset_pipeline.api "wooden desk" "a wool rug"
"""
import json
import logging
import sys
from functools import lru_cache
from pathlib import Path

from src.asset_pipeline import cache, config
from src.asset_pipeline.generate_common import is_forced_generate, normalize_description
from src.contracts import AssetResult

log = logging.getLogger(__name__)


def _relative_posix(path) -> str:
    """Percorso relativo alla radice con "/" (assoluto solo se fuori dal repository)."""
    result = Path(path)
    if result.is_absolute():
        try:
            result = result.resolve().relative_to(config.REPO_ROOT)
        except ValueError:
            pass
    return result.as_posix()


@lru_cache(maxsize=1)
def _warn_if_threshold_stale() -> None:
    """Avvisa (una volta) se i pesi attivi non sono quelli con cui e' stata calcolata la soglia."""
    from src.asset_pipeline import retrieve

    tag = retrieve.weights_tag()
    if tag != config.THRESHOLD_WEIGHTS_TAG:
        log.warning("soglia calcolata per i pesi %s, attivi %s: rifai evaluate --threshold",
                    config.THRESHOLD_WEIGHTS_TAG, tag)


def resolve_asset(description: str) -> AssetResult:
    """description: descrizione dell'oggetto, in inglese."""
    score = 0.0
    try:
        text = normalize_description(description)
        key = cache.make_key(text)
        hit = cache.get(key)
        if hit is not None:
            return hit.model_copy(update={"metadata": {**hit.metadata, "cache": "hit"}})

        if config.THRESHOLD is None:
            raise ValueError("THRESHOLD non impostata in config.py")
        from src.asset_pipeline import convert, generate, retrieve

        _warn_if_threshold_stale()
        asset_id, score = retrieve.search(text, k=1)[0]
        score = float(score)
        forced = is_forced_generate(text)
        if score >= config.THRESHOLD and not forced:
            source = "polyhaven_clip"
            mesh_path = _relative_posix(convert.from_polyhaven(asset_id))
            cache_status = "miss"
        else:
            local_hit = retrieve.search_local_triposr(text)
            if local_hit is not None:
                local_path, local_score = local_hit
                source = "triposr"
                mesh_path = _relative_posix(local_path)
                score = local_score
                cache_status = "semantic_hit"
            else:
                source = "triposr"
                mesh_path = _relative_posix(generate.from_text(text))
                cache_status = "miss"
        if not (config.REPO_ROOT / mesh_path).is_file():
            raise FileNotFoundError(f"il .glb non esiste: {mesh_path}")

        result = AssetResult(
            mesh_path=mesh_path, source=source, similarity_score=score,
            metadata={"query": description, "normalized_query": text,
                      "nearest_id": asset_id, "forced_generate": forced,
                      "cache": cache_status})
        cache.put(key, result)
        return result
    except Exception as exc:  # noqa: BLE001 - il contratto: mai eccezioni, al massimo il mock
        log.exception("resolve_asset fallita")
        return AssetResult(
            mesh_path=config.MOCK_MESH_PATH, source="mock", similarity_score=0.0,
            metadata={"query": str(description),
                      "error": f"{type(exc).__name__}: {exc}",
                      "catalog_score": float(score)})


def main() -> int:
    """Risolve le descrizioni date e stampa il risultato in JSON."""
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(message)s")
    if len(sys.argv) < 2:
        print('uso: python -m src.asset_pipeline.api "descrizione" [...]')
        return 1
    for text in sys.argv[1:]:
        print(json.dumps(resolve_asset(text).model_dump(), indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())