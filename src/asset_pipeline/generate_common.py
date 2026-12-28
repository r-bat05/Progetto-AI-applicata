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


# Articolo iniziale (anche ripetuto, anche se e' l'unica parola): "a the bean bag" -> "bean bag"
_LEADING_ARTICLES = re.compile(r"^(?:(?:a|an|the)(?:\s+|$))+")
_EDGE_CHARS = " .,;:!?"


def normalize_description(text: str) -> str:
    """Descrizione normalizzata: minuscola, spazi ripuliti, senza articolo iniziale.

    Toglie anche la punteggiatura a inizio e fine ("Bean bag." == "bean bag") e gli
    articoli "a/an/the" iniziali, cosi' "a bean bag" e "the bean bag" hanno la stessa
    chiave (e lo stesso seed). Il testo normalizzato e' quello da usare ovunque: chiave
    di cache, ricerca CLIP e prompt.

    ValueError se e' vuota (anche dopo aver tolto articoli e punteggiatura) o supera
    MAX_DESCRIPTION_CHARS.
    """
    if not isinstance(text, str):
        raise ValueError("la descrizione deve essere una stringa")
    normalized = " ".join(text.lower().split()).strip(_EDGE_CHARS)
    normalized = _LEADING_ARTICLES.sub("", normalized).strip(_EDGE_CHARS)
    if not normalized:
        raise ValueError("descrizione vuota")
    if len(normalized) > MAX_DESCRIPTION_CHARS:
        raise ValueError(f"descrizione troppo lunga ({len(normalized)} caratteri, "
                         f"massimo {MAX_DESCRIPTION_CHARS})")
    return normalized


def _strip_article(text: str) -> str:
    """Toglie gli articoli iniziali ("a ", "an ", "the "): evita "a single a desk"."""
    return _LEADING_ARTICLES.sub("", text)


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

# Preposizioni che chiudono il sostantivo principale: "a book on a table" parla di un
# libro, non di un tavolo. Parole intere; niente trattini attorno ("built-in" non taglia).
_PREPOSITIONS = ("on", "upon", "atop", "with", "without", "in", "inside", "near", "beside",
                 "by", "for", "at", "above", "over", "under", "beneath", "below", "behind",
                 "against", "from", "between", "around", "next to", "close to")
_PREPOSITION_RE = re.compile(
    r"(?<![\w-])(?:"
    + "|".join(p.replace(" ", r"\s+") for p in sorted(_PREPOSITIONS, key=len, reverse=True))
    + r")(?![\w-])")


def _head_phrase(normalized: str) -> str:
    """Parte della descrizione prima della prima preposizione (tutta se non c'e').

    Se la descrizione inizia con una preposizione si usa il testo intero.
    """
    match = _PREPOSITION_RE.search(normalized)
    if match and match.start() > 0:
        head = normalized[:match.start()].strip()
        if head:
            return head
    return normalized


def _main_noun_key(description: str, keys) -> str | None:
    """Parola chiave (tra keys) del sostantivo principale della descrizione, o None.

    1) Si guarda solo la parte prima della prima preposizione ("a book on a table" ->
       "a book").
    2) Si cercano le parole chiave (anche al plurale: +s / +es) come parole intere.
       Vince quella che finisce piu' a destra: in inglese il sostantivo principale e'
       l'ultimo ("table lamp" e' una lampada). A parita' di fine vince la chiave piu'
       lunga ("side table" batte "table", "desk lamp" batte "lamp").
    """
    head = _head_phrase(normalize_description(description))
    best_key = None
    best_rank = (-1, -1)
    for key in keys:
        for match in re.finditer(rf"\b{re.escape(key)}(?:s|es)?\b", head):
            rank = (match.end(), len(key))
            if rank > best_rank:
                best_key, best_rank = key, rank
    return best_key


def size_for(description: str) -> tuple[str, float]:
    """Misura obiettivo (modo, metri) dalla tabella config.TYPICAL_SIZE_M.

    Sostantivo principale come in _main_noun_key. Nessuna corrispondenza ->
    config.DEFAULT_SIZE_M.
    """
    key = _main_noun_key(description, config.TYPICAL_SIZE_M)
    return config.DEFAULT_SIZE_M if key is None else config.TYPICAL_SIZE_M[key]


def flat_slab_for(description: str) -> tuple[float, float, float] | None:
    """(lunghezza, spessore, larghezza) in metri se il sostantivo principale e' un oggetto
    piatto di config.FLAT_OBJECTS_M (tappeto), altrimenti None.

    "a rug under the table" e' piatto; "a table with a rug" no (il principale e' table).
    """
    key = _main_noun_key(description, config.TYPICAL_SIZE_M)
    return config.FLAT_OBJECTS_M.get(key) if key is not None else None


# --- Oggetti forzati su TripoSR


def is_forced_generate(description: str) -> bool:
    """True se la descrizione e' in config.FORCE_GENERATE (confronto sul testo normalizzato).

    Questi oggetti vanno a TripoSR anche se lo score CLIP supera la soglia, perche' il
    primo risultato del catalogo e' sbagliato. Lo usano --filter-missing e resolve_asset.
    """
    forced = {normalize_description(text) for text in config.FORCE_GENERATE}
    return normalize_description(description) in forced
