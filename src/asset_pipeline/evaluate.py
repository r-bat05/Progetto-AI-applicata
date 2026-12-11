"""Modulo 3 - Passo 5: query di valutazione scritte a mano.

Questo file raccoglie la parte di valutazione del modulo. Il passo 6 aggiungera'
Recall@K e il passo 8 la soglia di confidenza; qui c'e' solo il caricamento
e il controllo di eval_queries.json.

Uso (dalla radice del repository, dopo il download del passo 3):
    uv run python -m src.asset_pipeline.evaluate            # controlla il file
    uv run python -m src.asset_pipeline.evaluate --review   # + pagina HTML con le miniature
"""
import argparse
import hashlib
import html
import json
import os
import re
import sys
from collections import Counter
from dataclasses import dataclass

from src.asset_pipeline import config
from src.asset_pipeline.dataset import clean_name
from src.asset_pipeline.download import load_catalog, thumbnail_path

EVAL_SPLITS = ("val", "test")   # val: per le scelte; test: solo per i numeri finali
ABSENT_SCENARIO = "absent"      # query su oggetti che il catalogo non contiene
ENTRY_KEYS = {"split", "scenario", "query", "relevant_ids"}

# Dimensioni richieste dalla scaletta (passo 5)
PRESENT_RANGE = (50, 100)
ABSENT_RANGE = (30, 40)


@dataclass(frozen=True)
class EvalQuery:
    query: str
    split: str
    scenario: str
    relevant_ids: tuple[str, ...]

    @property
    def is_absent(self) -> bool:
        """True se nessun asset del catalogo e' corretto (serve per la soglia)."""
        return not self.relevant_ids


# --- Caricamento e controllo ------------------------------------------------

def _normalize(text: str) -> str:
    """Minuscolo, solo lettere e cifre separate da uno spazio (per i confronti)."""
    return " ".join(re.findall(r"[a-z0-9]+", text.lower()))


def catalog_fingerprint(catalog: dict[str, dict]) -> str:
    """Impronta dell'insieme degli ID: cambia se il catalogo cambia."""
    return hashlib.sha256("\n".join(sorted(catalog)).encode("utf-8")).hexdigest()[:16]


def validate_eval_queries(raw: object, catalog: dict[str, dict]) -> list[str]:
    """Elenco di tutti i problemi trovati (vuoto se il file e' corretto)."""
    if not isinstance(raw, list):
        return ["il file deve contenere una lista di query"]

    errors: list[str] = []
    seen: dict[str, int] = {}
    # Un nome condiviso da piu' asset ("rock", "wooden table") indica una categoria,
    # non un asset: usarlo in una query non equivale a copiare il nome di uno solo
    name_counts = Counter(_normalize(clean_name(info["name"])) for info in catalog.values())
    for position, entry in enumerate(raw, start=1):
        label = f"query #{position}"
        if not isinstance(entry, dict) or set(entry) != ENTRY_KEYS:
            errors.append(f"{label}: servono esattamente i campi {sorted(ENTRY_KEYS)}")
            continue

        query, ids = entry["query"], entry["relevant_ids"]
        if not isinstance(query, str) or not query.strip():
            errors.append(f"{label}: testo vuoto")
            continue
        label = f"query #{position} ({query!r})"

        if entry["split"] not in EVAL_SPLITS:
            errors.append(f"{label}: split '{entry['split']}' non valido {EVAL_SPLITS}")
        if not isinstance(entry["scenario"], str) or not entry["scenario"]:
            errors.append(f"{label}: scenario mancante")

        key = _normalize(query)
        if key in seen:
            errors.append(f"{label}: duplicata della query #{seen[key]}")
        seen[key] = position

        if not isinstance(ids, list) or not all(isinstance(i, str) for i in ids):
            errors.append(f"{label}: relevant_ids deve essere una lista di stringhe")
            continue
        if len(set(ids)) != len(ids):
            errors.append(f"{label}: ID ripetuti in relevant_ids")
        unknown = [i for i in ids if i not in catalog]
        if unknown:
            errors.append(f"{label}: ID non presenti nel catalogo: {unknown}")

        if bool(ids) == (entry["scenario"] == ABSENT_SCENARIO):
            errors.append(f"{label}: scenario '{ABSENT_SCENARIO}' se e solo se "
                          "relevant_ids e' vuoto")

        # Regola della scaletta: le query non copiano i nomi degli asset
        padded_query = f" {key} "
        for asset_id in ids:
            if asset_id in catalog:
                name = _normalize(clean_name(catalog[asset_id]["name"]))
                if name_counts[name] == 1 and f" {name} " in padded_query:
                    errors.append(f"{label}: contiene il nome dell'asset '{asset_id}'")

    present = sum(1 for e in raw if isinstance(e, dict) and e.get("relevant_ids"))
    absent = sum(1 for e in raw if isinstance(e, dict) and e.get("relevant_ids") == [])
    for label, count, (low, high) in (("con risposta", present, PRESENT_RANGE),
                                      ("assenti", absent, ABSENT_RANGE)):
        if not low <= count <= high:
            errors.append(f"query {label}: {count}, attese tra {low} e {high}")
    for split in EVAL_SPLITS:
        for label, wanted_absent in (("con risposta", False), ("assenti", True)):
            n = sum(1 for e in raw if isinstance(e, dict) and e.get("split") == split
                    and (e.get("relevant_ids") == []) == wanted_absent)
            if n == 0:
                errors.append(f"split '{split}': nessuna query {label}")
    return errors


def load_eval_queries(catalog: dict[str, dict],
                      split: str | None = None) -> list[EvalQuery]:
    """Legge eval_queries.json, lo controlla e restituisce le query (di uno split).

    Solleva ValueError con tutti i problemi trovati, per non far girare
    baseline e training su un file sbagliato.
    """
    if split is not None and split not in EVAL_SPLITS:
        raise ValueError(f"split deve essere uno tra {EVAL_SPLITS}, non '{split}'")

    raw = json.loads(config.EVAL_QUERIES_PATH.read_text(encoding="utf-8"))
    errors = validate_eval_queries(raw, catalog)
    if errors:
        raise ValueError(f"{config.EVAL_QUERIES_PATH.name}: {len(errors)} problemi\n  - "
                         + "\n  - ".join(errors))

    queries = [EvalQuery(e["query"], e["split"], e["scenario"], tuple(e["relevant_ids"]))
               for e in raw]
    return [q for q in queries if split is None or q.split == split]


# --- Controllo visivo ---------------------------------------------------------

_REVIEW_CSS = """
body{font-family:system-ui,sans-serif;margin:24px;background:#f4f4f4;color:#222}
h2{margin-top:36px}.q{background:#fff;border-radius:8px;padding:12px 16px;margin:12px 0}
.q.absent{background:#fff4f4}.meta{color:#666;font-size:13px}
.assets{display:flex;flex-wrap:wrap;gap:10px;margin-top:8px}
figure{margin:0;width:150px;font-size:12px;word-break:break-all}
img{width:150px;height:150px;object-fit:contain;background:#fff;border:1px solid #ddd}
"""


def build_review_html(queries: list[EvalQuery], catalog: dict[str, dict]) -> str:
    """Pagina con ogni query e le miniature degli asset marcati come corretti."""
    out_dir = config.EVAL_REVIEW_PATH.parent
    parts = [f"<!doctype html><meta charset='utf-8'><title>Query di valutazione</title>"
             f"<style>{_REVIEW_CSS}</style><h1>Query di valutazione</h1>"
             "<p>Per ogni query: le miniature sono gli asset marcati come corretti. "
             "Controlla che siano giusti e che non ne manchi nessuno.</p>"]
    for split in EVAL_SPLITS:
        parts.append(f"<h2>{split}</h2>")
        for q in (q for q in queries if q.split == split):
            css = "q absent" if q.is_absent else "q"
            parts.append(f"<div class='{css}'><b>{html.escape(q.query)}</b> "
                         f"<span class='meta'>[{html.escape(q.scenario)}]</span>")
            if q.is_absent:
                parts.append("<div class='meta'>ASSENTE: nessun asset corretto</div>")
            else:
                parts.append("<div class='assets'>")
                for asset_id in q.relevant_ids:
                    src = os.path.relpath(thumbnail_path(asset_id), out_dir).replace(os.sep, "/")
                    name = html.escape(catalog[asset_id]["name"])
                    parts.append(f"<figure><img src='{html.escape(src)}' loading='lazy'>"
                                 f"<figcaption>{html.escape(asset_id)}<br>{name}"
                                 "</figcaption></figure>")
                parts.append("</div>")
            parts.append("</div>")
    return "\n".join(parts)


# --- Controllo manuale --------------------------------------------------------

def main() -> int:
    parser = argparse.ArgumentParser(description="Controlla eval_queries.json.")
    parser.add_argument("--review", action="store_true",
                        help="crea la pagina HTML con le miniature per il controllo a occhio")
    args = parser.parse_args()

    catalog = load_catalog()
    try:
        queries = load_eval_queries(catalog)
    except ValueError as exc:
        print(exc)
        return 1

    fingerprint = catalog_fingerprint(catalog)
    if fingerprint != config.EVAL_CATALOG_FINGERPRINT:
        print(f"ATTENZIONE: catalogo diverso da quello usato per scrivere le query "
              f"({fingerprint} invece di {config.EVAL_CATALOG_FINGERPRINT}): "
              "controlla le query e aggiorna config.EVAL_CATALOG_FINGERPRINT.\n")

    print(f"File valido: {config.EVAL_QUERIES_PATH} ({len(queries)} query)")
    print(f"\n{'split':<6}{'con risposta':>14}{'assenti':>9}{'media corretti':>16}")
    for split in EVAL_SPLITS:
        subset = [q for q in queries if q.split == split]
        present = [q for q in subset if not q.is_absent]
        mean_ids = sum(len(q.relevant_ids) for q in present) / len(present)
        print(f"{split:<6}{len(present):>14}{len(subset) - len(present):>9}{mean_ids:>16.1f}")

    scenarios = Counter(q.scenario for q in queries if not q.is_absent)
    print("\nScenari: " + ", ".join(f"{name} {n}" for name, n in sorted(scenarios.items())))

    missing = sum(not thumbnail_path(i).exists() for q in queries for i in q.relevant_ids)
    if missing:
        print(f"\nAttenzione: {missing} miniature mancanti, esegui src.asset_pipeline.download")

    if args.review:
        config.EVAL_REVIEW_PATH.parent.mkdir(parents=True, exist_ok=True)
        config.EVAL_REVIEW_PATH.write_text(build_review_html(queries, catalog),
                                           encoding="utf-8")
        print(f"\nPagina di controllo: {config.EVAL_REVIEW_PATH}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
