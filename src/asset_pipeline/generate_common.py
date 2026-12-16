"""Modulo 3 - Passo 10: funzioni condivise dai moduli generate*.

Descrizione normalizzata, chiave, percorsi, prompt, seed, scrittura atomica e
dimensioni tipiche. Solo libreria standard e config: nessun modulo pesante.

Non si lancia direttamente. Per vedere cosa produce (dalla radice del repository):
    uv run python -m src.asset_pipeline.generate --dry-run "a wooden desk lamp"
"""
import hashlib
import os
import re
import tempfile
from pathlib import Path

from src.asset_pipeline import config


MAX_DESCRIPTION_CHARS = 200
_SLUG_CHARS = 40


# --- Chiavi, percorsi, prompt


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


def _display_path(path: Path) -> Path:
    """Relativo alla radice se il file e' nel repository, altrimenti assoluto."""
    resolved = Path(path).resolve()
    try:
        return resolved.relative_to(config.REPO_ROOT)
    except ValueError:
        return resolved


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


# --- Dimensioni tipiche


def size_for(description: str) -> tuple[str, float]:
    """Misura obiettivo (modo, metri) dalla tabella config.TYPICAL_SIZE_M.

    Cerca ogni parola chiave (anche al plurale: +s / +es) come parola intera nella
    descrizione normalizzata; vince la chiave piu' lunga ("side table" batte "table").
    Nessuna corrispondenza -> config.DEFAULT_SIZE_M.
    """
    normalized = normalize_description(description)
    for key in sorted(config.TYPICAL_SIZE_M, key=len, reverse=True):
        if re.search(rf"\b{re.escape(key)}(?:s|es)?\b", normalized):
            return config.TYPICAL_SIZE_M[key]
    return config.DEFAULT_SIZE_M
