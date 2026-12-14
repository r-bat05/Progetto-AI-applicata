"""Modulo 3 - Passo 9: da un asset di Poly Haven a un .glb pronto per Blender.

Il .glb impacchetta il glTF originale (mesh, normali, materiali e texture restano
identici) e aggiunge solo due nodi: la radice "<id>_root", nell'origine, e il
figlio "<id>_offset", che porta il centro della base sull'origine.
trimesh serve a misurare il modello e a ricontrollare il risultato.

Uso (dalla radice del repository):
    uv run python -m src.asset_pipeline.convert ArmChair_01
    uv run python -m src.asset_pipeline.convert --search "wooden desk" "desk lamp"
    uv run python -m src.asset_pipeline.convert --force ArmChair_01   # riconverte

Powered by Poly Haven (https://polyhaven.com).
"""
import argparse
import hashlib
import io
import json
import re
import struct
import sys
from pathlib import Path, PurePosixPath
from urllib.parse import unquote

import requests
import trimesh

from src.asset_pipeline import config
from src.asset_pipeline.download import (_write_atomic, http_get, load_catalog,
                                         new_session)

_ASSET_ID = re.compile(r"[A-Za-z0-9_-]+")
_IMAGE_MIME = {".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".png": "image/png"}
_PIVOT_TOLERANCE_M = 1e-3


# --- Download ---------------------------------------------------------------

def _safe_join(folder: Path, relative: str) -> Path:
    """folder / relative, rifiutando tutto cio' che potrebbe uscire da folder."""
    parts = PurePosixPath(relative).parts
    if (not parts or relative.startswith("/") or "\\" in relative
            or ":" in relative or ".." in parts):
        raise ValueError(f"percorso non sicuro: {relative!r}")
    return folder.joinpath(*parts)


def _download_file(session: requests.Session, entry: dict, path: Path) -> None:
    """Scarica un file, a meno che non ci sia gia' con l'MD5 giusto."""
    if path.exists() and hashlib.md5(path.read_bytes()).hexdigest() == entry["md5"]:
        return
    content = http_get(session, entry["url"]).content
    if hashlib.md5(content).hexdigest() != entry["md5"]:
        raise ValueError(f"MD5 errato per {path.name}: riprova")
    _write_atomic(path, content)


def download_gltf(session: requests.Session, asset_id: str) -> Path:
    """Scarica il .gltf e tutti i file di "include". Restituisce il .gltf."""
    files = http_get(session, f"{config.POLYHAVEN_API_URL}/files/{asset_id}").json()
    try:
        entry = files["gltf"][config.MODEL_RESOLUTION]["gltf"]
    except (KeyError, TypeError):
        raise ValueError(
            f"{asset_id}: glTF {config.MODEL_RESOLUTION} non disponibile") from None

    folder = config.MODELS_DIR / asset_id / config.MODEL_RESOLUTION
    for relative, included in entry.get("include", {}).items():
        _download_file(session, included, _safe_join(folder, relative))
    gltf_path = folder / f"{asset_id}_{config.MODEL_RESOLUTION}.gltf"
    _download_file(session, entry, gltf_path)
    return gltf_path


# --- Conversione ------------------------------------------------------------

def _bounds(source: Path | io.BytesIO, **kwargs):
    """[[min x, y, z], [max x, y, z]] in metri, con le trasformazioni dei nodi."""
    scene = trimesh.load(source, force="scene", **kwargs)
    if scene.bounds is None:
        raise ValueError("il modello non contiene geometria")
    return scene.bounds


def _pack_glb(gltf_path: Path, asset_id: str, translation: list[float]) -> bytes:
    """Unisce .gltf, .bin e texture in un solo .glb e aggiunge i nodi del pivot."""
    gltf = json.loads(gltf_path.read_text(encoding="utf-8"))
    blob = bytearray()

    def append(data: bytes) -> int:
        blob.extend(bytes(-len(blob) % 4))   # ogni blocco parte a multipli di 4
        offset = len(blob)
        blob.extend(data)
        return offset

    def read(uri: str) -> bytes:
        return _safe_join(gltf_path.parent, unquote(uri)).read_bytes()

    # Tutti i buffer diventano l'unico buffer binario del .glb
    starts = []
    for buffer in gltf["buffers"]:
        data = read(buffer["uri"])
        if len(data) < buffer["byteLength"]:
            raise ValueError(f"{buffer['uri']}: file troncato")
        starts.append(append(data[:buffer["byteLength"]]))
    views = gltf["bufferViews"]
    for view in views:
        view["byteOffset"] = starts[view["buffer"]] + view.get("byteOffset", 0)
        view["buffer"] = 0

    # Le texture esterne vengono incorporate
    for image in gltf.get("images", []):
        if "uri" not in image:
            continue   # e' gia' in un bufferView
        uri = image.pop("uri")
        mime = _IMAGE_MIME.get(PurePosixPath(uri).suffix.lower())
        if mime is None:
            raise ValueError(f"formato texture non supportato: {uri}")
        data = read(uri)
        image["mimeType"] = mime
        image["bufferView"] = len(views)
        views.append({"buffer": 0, "byteOffset": append(data), "byteLength": len(data)})
    blob.extend(bytes(-len(blob) % 4))
    gltf["buffers"] = [{"byteLength": len(blob)}]

    # Pivot: le radici originali diventano figlie di offset, figlio di root
    scene = gltf["scenes"][gltf.get("scene", 0)]
    nodes = gltf["nodes"]
    offset_index = len(nodes)
    nodes.append({"name": f"{asset_id}_offset", "translation": translation,
                  "children": scene["nodes"]})
    nodes.append({"name": f"{asset_id}_root", "children": [offset_index]})
    gltf["scenes"] = [{**scene, "nodes": [offset_index + 1]}]
    gltf["scene"] = 0

    text = json.dumps(gltf, separators=(",", ":")).encode("utf-8")
    text += b" " * (-len(text) % 4)
    total = 12 + 8 + len(text) + 8 + len(blob)
    return b"".join((struct.pack("<4sII", b"glTF", 2, total),
                     struct.pack("<I4s", len(text), b"JSON"), text,
                     struct.pack("<I4s", len(blob), b"BIN\x00"), bytes(blob)))


def _check_pivot(data: bytes) -> None:
    """Riapre il .glb in memoria: la base deve essere a Y=0 e centrata su X e Z."""
    low, high = _bounds(io.BytesIO(data), file_type="glb")
    error = max(abs(low[1]), abs(low[0] + high[0]) / 2, abs(low[2] + high[2]) / 2)
    if error > _PIVOT_TOLERANCE_M:
        raise ValueError(f"pivot non normalizzato (errore {error:.4f} m)")


def glb_path(asset_id: str) -> Path:
    """Dove sta (o stara') il .glb di un asset."""
    return config.POLYHAVEN_GLB_DIR / f"{asset_id}_{config.MODEL_RESOLUTION}.glb"


def from_polyhaven(asset_id: str, force: bool = False) -> Path:
    """.glb dell'asset, relativo alla radice del repository.

    Se esiste gia' non usa la rete (salvo force). In caso di problemi solleva
    un'eccezione: il fallback sul mock e' compito di resolve_asset.
    """
    if not _ASSET_ID.fullmatch(asset_id):
        raise ValueError(f"ID asset non valido: {asset_id!r}")
    path = glb_path(asset_id)
    if force or not path.exists():
        with new_session() as session:
            gltf_path = download_gltf(session, asset_id)
        low, high = _bounds(gltf_path)
        pivot = (-(low[0] + high[0]) / 2, -low[1], -(low[2] + high[2]) / 2)
        data = _pack_glb(gltf_path, asset_id, [float(value) for value in pivot])
        _check_pivot(data)   # prima di salvare: in cache solo file corretti
        _write_atomic(path, data)
    return path.relative_to(config.REPO_ROOT)


# --- Controllo manuale ------------------------------------------------------

def _print_report(path: Path, expected_mm: list[float] | None) -> None:
    """Percorso, dimensioni misurate e confronto con quelle del catalogo."""
    low, high = _bounds(config.REPO_ROOT / path)
    width, height, depth = (float(value) for value in high - low)
    print(f"  file: {path.as_posix()}")
    print(f"  glb (m):      larghezza {width:.3f}, altezza {height:.3f}, "
          f"profondita' {depth:.3f}")
    if not expected_mm:
        return
    # Confronto sui valori ordinati: non dipende dall'ordine degli assi
    expected = sorted(value / 1000 for value in expected_mm)
    matches = all(abs(real - ref) <= max(0.1 * ref, 0.02)
                  for real, ref in zip(sorted((width, height, depth)), expected))
    print(f"  catalogo (m): {', '.join(f'{value:.3f}' for value in expected)} "
          f"-> {'OK' if matches else 'DA CONTROLLARE'}")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Scarica modelli di Poly Haven e li converte in .glb.")
    parser.add_argument("ids", nargs="*", help="ID degli asset (es. ArmChair_01)")
    parser.add_argument("--search", nargs="+", metavar="DESCRIZIONE",
                        help="converte il primo risultato CLIP di ogni descrizione")
    parser.add_argument("--force", action="store_true",
                        help="riconverte anche se il .glb esiste")
    args = parser.parse_args()
    if not args.ids and not args.search:
        parser.error("indica almeno un ID oppure --search")

    asset_ids = list(args.ids)
    if args.search:
        from src.asset_pipeline.retrieve import search   # torch solo se serve
        for query in args.search:
            asset_id, score = search(query, k=1)[0]
            print(f"{query!r} -> {asset_id} (score {score:.4f})")
            asset_ids.append(asset_id)

    catalog = load_catalog() if config.CATALOG_PATH.exists() else {}
    failed = []
    for asset_id in dict.fromkeys(asset_ids):   # senza duplicati, ordine invariato
        print(f"\n{asset_id}")
        try:
            cached = glb_path(asset_id).exists() and not args.force
            path = from_polyhaven(asset_id, force=args.force)
            print("  origine: " + ("cache (nessun download)" if cached else "convertito ora"))
            _print_report(path, catalog.get(asset_id, {}).get("dimensions"))
        except Exception as exc:   # un asset difettoso non ferma gli altri
            print(f"  ERRORE: {exc}")
            failed.append(asset_id)
    if failed:
        print(f"\nNon riusciti: {', '.join(failed)}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())