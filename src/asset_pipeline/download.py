"""Modulo 3 - Passo 3: catalogo e miniature dei modelli 3D di Poly Haven.

Uso (dalla radice del repository):
    uv run python -m src.asset_pipeline.download            # scarica solo cio' che manca
    uv run python -m src.asset_pipeline.download --refresh  # riscarica anche il catalogo

Powered by Poly Haven (https://polyhaven.com).
"""
import argparse
import io
import json
import sys
import time
from pathlib import Path

import requests
from PIL import Image

from src.asset_pipeline import config


def new_session() -> requests.Session:
    """Sessione HTTP con lo User-Agent richiesto da Poly Haven."""
    session = requests.Session()
    session.headers["User-Agent"] = config.USER_AGENT
    return session


def http_get(session: requests.Session, url: str,
             params: dict | None = None) -> requests.Response:
    """GET con timeout. Ritenta errori di rete, 429 e 5xx con attesa crescente."""
    for attempt in range(1, config.HTTP_ATTEMPTS + 1):
        try:
            response = session.get(url, params=params, timeout=config.HTTP_TIMEOUT_S)
            response.raise_for_status()
            return response
        except requests.RequestException as exc:
            status = getattr(exc.response, "status_code", None)
            # Gli altri 4xx (es. 404) non si risolvono riprovando
            permanent = status is not None and 400 <= status < 500 and status != 429
            if permanent or attempt == config.HTTP_ATTEMPTS:
                raise
            time.sleep(2 ** attempt)


def _write_atomic(path: Path, data: bytes) -> None:
    """Scrive un file temporaneo e poi lo rinomina.

    Cosi' un download interrotto non lascia mai un file a meta' con il nome
    finale, che al lancio successivo verrebbe saltato come gia' scaricato.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes(data)
    tmp.replace(path)


def download_catalog(session: requests.Session, refresh: bool = False) -> None:
    """Salva in catalog.json la risposta completa di /assets?type=models.

    Se il file esiste non viene riscaricato: il dataset resta lo stesso
    anche se nel frattempo Poly Haven pubblica nuovi modelli.
    """
    if config.CATALOG_PATH.exists() and not refresh:
        print(f"Catalogo gia' presente: {config.CATALOG_PATH}")
        return

    response = http_get(session, f"{config.POLYHAVEN_API_URL}/assets",
                        params={"type": "models"})
    catalog = response.json()
    if not isinstance(catalog, dict) or not catalog:
        raise RuntimeError("Poly Haven ha restituito un catalogo vuoto o non valido")

    text = json.dumps(catalog, ensure_ascii=False, indent=2, sort_keys=True)
    _write_atomic(config.CATALOG_PATH, text.encode("utf-8"))
    print(f"Catalogo salvato: {config.CATALOG_PATH}")


def load_catalog() -> dict[str, dict]:
    """Legge catalog.json e restituisce solo i campi usati dal modulo.

    Ordine fisso per ID (serve allo split riproducibile del passo 4).
    dimensions: [x, y, z] in millimetri, None se assente.
    """
    raw = json.loads(config.CATALOG_PATH.read_text(encoding="utf-8"))
    return {
        asset_id: {
            "name": info.get("name") or asset_id,
            "description": info.get("description") or "",
            "tags": info.get("tags") or [],
            "category": info.get("category") or "",
            "dimensions": info.get("dimensions"),
            "thumbnail_url": info.get("thumbnail_url"),
        }
        for asset_id, info in sorted(raw.items())
    }


def thumbnail_path(asset_id: str) -> Path:
    """Percorso locale della miniatura di un asset."""
    return config.THUMBNAILS_DIR / f"{asset_id}.png"


def _to_rgb_on_white(content: bytes) -> Image.Image:
    """Decodifica l'immagine e compone le zone trasparenti su sfondo bianco.

    Un semplice convert("RGB") le renderebbe di un colore arbitrario
    (di solito nero), falsando gli embedding CLIP.
    """
    with Image.open(io.BytesIO(content)) as image:
        rgba = image.convert("RGBA")
    white = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
    return Image.alpha_composite(white, rgba).convert("RGB")


def download_thumbnails(session: requests.Session,
                        catalog: dict[str, dict]) -> list[str]:
    """Scarica le miniature mancanti. Restituisce gli ID non riusciti."""
    failed: list[str] = []
    total = len(catalog)
    for index, (asset_id, info) in enumerate(catalog.items(), start=1):
        path = thumbnail_path(asset_id)
        if not path.exists():
            try:
                if not info["thumbnail_url"]:
                    raise ValueError("thumbnail_url assente")
                response = http_get(session, info["thumbnail_url"])
                buffer = io.BytesIO()
                _to_rgb_on_white(response.content).save(buffer, format="PNG")
                _write_atomic(path, buffer.getvalue())
            # OSError copre anche le immagini illeggibili di Pillow
            except (requests.RequestException, OSError, ValueError) as exc:
                print(f"  ERRORE {asset_id}: {exc}")
                failed.append(asset_id)
        if index % 50 == 0 or index == total:
            print(f"  miniature: {index}/{total}")
    return failed


def _print_summary(catalog: dict[str, dict]) -> None:
    """Numeri per il controllo del "Fatto quando" del passo 3."""
    with_thumbnail = sum(thumbnail_path(asset_id).exists() for asset_id in catalog)
    without_description = sum(not info["description"] for info in catalog.values())
    without_dimensions = sum(not info["dimensions"] for info in catalog.values())

    print(f"\nModelli nel catalogo: {len(catalog)}")
    print(f"Con miniatura:        {with_thumbnail}")
    print(f"Senza descrizione:    {without_description}")
    print(f"Senza dimensions:     {without_dimensions}")

    sample_id = next((asset_id for asset_id, info in catalog.items()
                      if info["dimensions"]), next(iter(catalog)))
    print(f"\nEsempio da controllare a mano ({sample_id}, dimensions in mm):")
    print(json.dumps(catalog[sample_id], indent=2))


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Scarica catalogo e miniature dei modelli di Poly Haven.")
    parser.add_argument("--refresh", action="store_true",
                        help="riscarica catalog.json anche se esiste")
    args = parser.parse_args()

    with new_session() as session:
        download_catalog(session, refresh=args.refresh)
        catalog = load_catalog()
        failed = download_thumbnails(session, catalog)

    _print_summary(catalog)
    if failed:
        print(f"\n{len(failed)} miniature mancanti: rilancia lo stesso comando.")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
