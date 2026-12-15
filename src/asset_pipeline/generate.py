"""Modulo 3 - Passo 10: generazione di asset con TripoSR (testo -> immagine -> mesh -> .glb).

Il file ha due anime:
- CPU (ambiente uv, Windows): chiavi, percorsi, scala e pivot della mesh, selftest,
  lettura della cache. Non importa nulla di pesante.
- GPU (Colab T4 o PC NVIDIA): SD-Turbo -> rembg -> TripoSR. I moduli pesanti
  (torch, diffusers, rembg, tsr) si importano solo dentro le funzioni.

Output finale:  assets_cache/triposr/<chiave>.glb
Intermedi:      data/asset_pipeline/generated/<chiave>/

Uso (dalla radice del repository):
    uv run python -m src.asset_pipeline.generate --dry-run "a wooden desk lamp" "The Bean Bag"
"""
import argparse
import hashlib
import os
import re
import sys
import tempfile
from pathlib import Path

from src.asset_pipeline import config

MAX_DESCRIPTION_CHARS = 200
_SLUG_CHARS = 40


# --- 1. Chiavi, percorsi, prompt

def normalize_description(text: str) -> str:
    """Descrizione normalizzata: minuscola, spazi ripuliti.

    ValueError se e' vuota o supera MAX_DESCRIPTION_CHARS.
    """
    if not isinstance(text, str):
        raise ValueError("la descrizione deve essere una stringa")
    normalized = " ".join(text.lower().split())
    if not normalized:
        raise ValueError("descrizione vuota")
    if len(normalized) > MAX_DESCRIPTION_CHARS:
        raise ValueError(f"descrizione troppo lunga ({len(normalized)} caratteri, "
                         f"massimo {MAX_DESCRIPTION_CHARS})")
    return normalized


def _strip_article(text: str) -> str:
    """Toglie l'articolo iniziale ("a ", "an ", "the "): evita "a single a desk"."""
    return re.sub(r"^(?:a|an|the)\s+", "", text)


def make_key(description: str) -> str:
    """Chiave stabile: <slug>_<sha1[:8]> della descrizione normalizzata."""
    normalized = normalize_description(description)
    digest = hashlib.sha1(normalized.encode("utf-8")).hexdigest()
    slug = re.sub(r"[^a-z0-9]+", "_", normalized).strip("_")[:_SLUG_CHARS].strip("_")
    return f"{slug or 'object'}_{digest[:8]}"


def generated_path(description: str) -> Path:
    """Percorso assoluto del .glb pronto (esiste solo dopo la generazione)."""
    return config.GENERATED_GLB_DIR / f"{make_key(description)}.glb"


def work_dir(description: str) -> Path:
    """Cartella assoluta dei file intermedi (image.png, mesh_raw.ply, meta.json)."""
    return config.GENERATED_WORK_DIR / make_key(description)


def build_prompt(description: str) -> str:
    """Prompt per il generatore di immagini, dalla descrizione senza articolo."""
    subject = _strip_article(normalize_description(description))
    return config.GEN_PROMPT_TEMPLATE.format(description=subject)


def seed_from_key(key: str) -> int:
    """Seed deterministico: gli 8 caratteri hex finali della chiave (lo sha1)."""
    return int(key[-8:], 16)


def _relative(path: Path) -> Path:
    """Percorso relativo alla radice del repository (come vuole contracts.py)."""
    return Path(path).resolve().relative_to(config.REPO_ROOT)


def _write_atomic(path: Path, data: bytes) -> None:
    """Scrive in un file temporaneo nella stessa cartella e poi lo rinomina.

    Mai un file a meta' con il nome finale. Crea le cartelle mancanti.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=path.name + ".", suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
        os.replace(tmp_name, path)
    except BaseException:
        Path(tmp_name).unlink(missing_ok=True)
        raise


# --- 2. Dimensioni tipiche


# --- 3. Normalizzazione della mesh (solo CPU)


# --- 4. Backend GPU: SD-Turbo, rembg, TripoSR


# --- 5. API: from_text, generate_batch


# --- 6. Strumenti: selftest, filter-missing


# --- 7. CLI

def _print_dry_run(text: str) -> None:
    """Stampa tutto cio' che la descrizione determina, senza generare nulla."""
    key = make_key(text)
    print(f"descrizione : {normalize_description(text)!a}")
    print(f"chiave      : {key}")
    print(f"prompt      : {build_prompt(text)!a}")
    print(f"seed        : {seed_from_key(key)}")
    print(f"glb         : {_relative(generated_path(text)).as_posix()}")
    print(f"lavoro      : {_relative(work_dir(text)).as_posix()}")
    print()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Generazione di asset 3D con TripoSR (passo 10).")
    parser.add_argument("descrizioni", nargs="*", help="descrizioni in inglese")
    parser.add_argument("--dry-run", action="store_true",
                        help="stampa chiave, prompt, seed e percorsi senza generare nulla")
    args = parser.parse_args(argv)

    if not args.dry_run:
        parser.error("per ora e' disponibile solo --dry-run")
    if not args.descrizioni:
        parser.error("indica almeno una descrizione")

    status = 0
    for text in args.descrizioni:
        try:
            _print_dry_run(text)
        except ValueError as exc:
            print(f"ERRORE {text[:40]!a}: {exc}\n")
            status = 1
    return status


if __name__ == "__main__":
    sys.exit(main())
