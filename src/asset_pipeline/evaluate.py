"""Modulo 3 - Passi 5, 6 e 8: query di valutazione, Recall@K e soglia.

Uso (dalla radice del repository, dopo il download del passo 3):
    uv run python -m src.asset_pipeline.evaluate             # controlla il file di query
    uv run python -m src.asset_pipeline.evaluate --review    # + pagina HTML con le miniature
    uv run python -m src.asset_pipeline.evaluate --baseline  # + Recall@K di CLIP zero-shot
    uv run python -m src.asset_pipeline.evaluate --threshold # + soglia di confidenza

Recall@K: quota di testi per cui almeno un asset corretto e' tra i primi K.
La ricerca avviene sempre in tutto il catalogo, come in resolve_asset.

Soglia: una query e' "accettata" (si usa Poly Haven) se lo score del primo
risultato e' >= soglia. Si sceglie su val massimizzando la balanced accuracy tra
query con risposta e query assenti; test serve solo a misurare l'errore.
"""
import argparse
import hashlib
import html
import json
import math
import os
import re
import sys
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

import torch

from src.asset_pipeline import config
from src.asset_pipeline.dataset import (build_texts, clean_name, group_assets, group_key, load_splits)
from src.asset_pipeline.download import load_catalog, thumbnail_path
from src.asset_pipeline.retrieve import (active_weights, encode_images, encode_texts,
                                         load_clip, rank, search, weights_tag)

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


# --- Recall@K ---------------------------------------------------------------

# Un caso di prova: (testo cercato, ID considerati corretti)
Case = tuple[str, tuple[str, ...]]

EVAL_SOURCES = ("assets", "groups", "queries") # tipi di testo da valutare: asset, gruppi di asset, query scritte a mano


def recall_at_k(rankings: Sequence[Sequence[str]],
                relevant: Sequence[Sequence[str]], k: int) -> float:
    """Quota di ricerche con almeno un ID corretto nei primi k."""
    if not rankings or len(rankings) != len(relevant):
        raise ValueError("servono una classifica e una lista di ID per ogni caso")
    hits = sum(not set(ranking[:k]).isdisjoint(wanted)
               for ranking, wanted in zip(rankings, relevant))
    return hits / len(rankings)


def build_cases(catalog: dict[str, dict], asset_ids: list[str],
                queries: list[EvalQuery]) -> dict[str, list[Case]]:
    """Casi di uno split.

    assets: il testo di ogni asset deve ritrovare la sua miniatura.
    groups: stessi testi, ma vale anche una variante (Barrel_01, Barrel_02...).
    queries: le query scritte a mano, senza quelle assenti.
    """
    groups = group_assets(catalog)
    texts = [(build_texts(catalog[i])[0], i) for i in asset_ids]
    return {
        "assets": [(text, (i,)) for text, i in texts],
        "groups": [(text, tuple(groups[group_key(catalog[i]["name"])]))
                   for text, i in texts],
        "queries": [(q.query, q.relevant_ids) for q in queries if not q.is_absent],
    }


def evaluate_model(model: torch.nn.Module, preprocess: Callable, tokenizer: Callable,
                   device: str, catalog: dict[str, dict],
                   splits: tuple[str, ...] = EVAL_SPLITS) -> tuple[dict, dict]:
    """(metriche, dettagli) per split e tipo di testo. Il modello deve essere in eval.

    Gli embedding delle miniature si calcolano qui, con il modello ricevuto:
    index.pt non viene letto ne' modificato, quindi i numeri sono sempre coerenti
    con i pesi valutati. Il passo 7 riusa questa funzione con splits=("val",).
    """
    asset_splits = load_splits(catalog)
    ids = sorted(catalog)
    gallery = encode_images(model, preprocess, [thumbnail_path(i) for i in ids], device)

    metrics: dict = {}
    details: dict = {}
    for split in splits:
        queries = load_eval_queries(catalog, split)
        cases = build_cases(catalog, asset_splits[split], queries)
        metrics[split], details[split] = {}, {}
        for source in EVAL_SOURCES:
            texts = [text for text, _ in cases[source]]
            relevant = [wanted for _, wanted in cases[source]]
            results = rank(encode_texts(model, tokenizer, texts, device),
                           gallery, ids, max(config.RECALL_KS))
            rankings = [[asset_id for asset_id, _ in result] for result in results]
            metrics[split][source] = {"n": len(texts)} | {
                f"recall@{k}": recall_at_k(rankings, relevant, k)
                for k in config.RECALL_KS}
            details[split][source] = [
                {"text": text, "relevant_ids": list(wanted), "top": result}
                for text, wanted, result in zip(texts, relevant, results)]

        # Query assenti: niente Recall, si salvano gli score per la soglia (passo 8)
        absent = [q.query for q in queries if q.is_absent]
        results = rank(encode_texts(model, tokenizer, absent, device),
                       gallery, ids, max(config.RECALL_KS))
        details[split]["absent"] = [
            {"text": text, "relevant_ids": [], "top": result}
            for text, result in zip(absent, results)]
    return metrics, details


def run_evaluation(catalog: dict[str, dict], weights: Path | None,
                   out_path: Path) -> dict:
    """Valuta CLIP (weights=None: zero-shot) e salva numeri e classifiche."""
    device = config.get_device()
    label = "zero-shot" if weights is None else weights.name
    print(f"\nValutazione {label} (device: {device})...")
    model, preprocess, tokenizer = load_clip(device, weights)
    metrics, details = evaluate_model(model, preprocess, tokenizer, device, catalog)

    report = {
        "model_name": config.CLIP_MODEL_NAME,
        "pretrained": config.CLIP_PRETRAINED,
        "weights": None if weights is None else str(weights),
        "catalog_fingerprint": catalog_fingerprint(catalog),
        "gallery_size": len(catalog),
        "split_seed": config.SPLIT_SEED,
        "metrics": metrics,
        "details": details,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False),
                        encoding="utf-8")
    return metrics


def format_metrics(metrics: dict) -> str:
    """Tabella leggibile delle metriche di evaluate_model."""
    header = f"{'split':<6}{'testi':<10}{'n':>5}" + "".join(
        f"{f'R@{k}':>8}" for k in config.RECALL_KS)
    rows = [header]
    for split, by_source in metrics.items():
        for source, values in by_source.items():
            rows.append(f"{split:<6}{source:<10}{values['n']:>5}" + "".join(
                f"{values[f'recall@{k}']:>8.1%}" for k in config.RECALL_KS))
    return "\n".join(rows)


# --- Soglia di confidenza (passo 8) ------------------------------------------

@dataclass(frozen=True)
class ScoredQuery:
    query: str
    present: bool    # il catalogo contiene un asset corretto
    score: float     # similarita' del primo risultato
    top_id: str
    correct: bool    # il primo risultato e' tra quelli corretti


def score_queries(queries: list[EvalQuery]) -> list[ScoredQuery]:
    """Primo risultato di ogni query, con lo stesso percorso di resolve_asset.

    search() usa index.pt, i pesi attivi e INFERENCE_DEVICE: la soglia e' quindi
    calibrata esattamente sugli score che vedra' in esecuzione.
    """
    scored = []
    for q in queries:
        top_id, score = search(q.query, k=1)[0]
        scored.append(ScoredQuery(q.query, not q.is_absent, score, top_id,
                                  top_id in q.relevant_ids))
    return scored


def _scores(scored: list[ScoredQuery], present: bool) -> list[float]:
    values = [s.score for s in scored if s.present == present]
    if not values:
        raise ValueError("servono query sia con risposta sia assenti")
    return values


def threshold_metrics(scored: list[ScoredQuery], threshold: float) -> dict:
    """Errori della regola "score >= threshold" (quella di resolve_asset)."""
    present, absent = _scores(scored, True), _scores(scored, False)
    accepted = [s for s in scored if s.present and s.score >= threshold]
    false_accepts = sum(score >= threshold for score in absent)
    false_rejects = len(present) - len(accepted)
    present_accepted = len(accepted) / len(present)
    absent_rejected = 1 - false_accepts / len(absent)
    return {
        "n_present": len(present),
        "n_absent": len(absent),
        "present_accepted": present_accepted,
        "absent_rejected": absent_rejected,
        "balanced_accuracy": (present_accepted + absent_rejected) / 2,
        "false_accepts": false_accepts,
        "false_rejects": false_rejects,
        "error_rate": (false_accepts + false_rejects) / len(scored),
        "top1_correct_when_accepted": (
            sum(s.correct for s in accepted) / len(accepted) if accepted else None),
    }


def choose_threshold(scored: list[ScoredQuery]) -> float:
    """Soglia con la balanced accuracy piu' alta.

    Si provano i punti medi tra score consecutivi. A parita' vince l'intervallo
    piu' largo (piu' margine su query nuove), poi la soglia piu' alta.
    """
    values = sorted({s.score for s in scored})
    if len(values) < 2:
        raise ValueError("servono almeno due score diversi")
    candidates = []
    for low, high in zip(values, values[1:]):
        threshold = round((low + high) / 2, 6)
        accuracy = threshold_metrics(scored, threshold)["balanced_accuracy"]
        # round: due accuratezze uguali non devono differire per l'aritmetica float
        candidates.append((round(accuracy, 9), high - low, threshold))
    return max(candidates)[2]


def roc_auc(scored: list[ScoredQuery]) -> float:
    """Probabilita' che una query presente abbia score maggiore di una assente.

    Misura la separazione senza scegliere una soglia: 1 perfetta, 0.5 casuale.
    """
    present, absent = _scores(scored, True), _scores(scored, False)
    wins = sum((p > a) + 0.5 * (p == a) for p in present for a in absent)
    return wins / (len(present) * len(absent))


def build_threshold_svg(by_split: dict[str, list[ScoredQuery]], threshold: float) -> str:
    """Istogrammi degli score (presenti e assenti) per split, con la soglia.

    Le altezze sono percentuali del proprio gruppo, perche' i due gruppi hanno
    numerosita' diverse. Assi uguali in tutti i riquadri.
    """
    step = 0.01
    every = [s.score for scored in by_split.values() for s in scored] + [threshold]
    first = math.floor(min(every) / step)
    n_bins = math.floor(max(every) / step) + 1 - first
    width, panel_h, left, plot_w, plot_h, top = 760, 240, 60, 680, 160, 45
    bar_w = plot_w / n_bins
    colors = {True: "#1f77b4", False: "#d62728"}

    histograms = {}
    for split, scored in by_split.items():
        for present in colors:
            values = _scores(scored, present)
            counts = Counter(math.floor(v / step) - first for v in values)
            histograms[split, present] = {b: n / len(values) for b, n in counts.items()}
    peak = max(max(h.values()) for h in histograms.values())

    def x(value: float) -> float:
        return left + (value / step - first) * bar_w

    height = panel_h * len(by_split)
    parts = [f"<svg xmlns='http://www.w3.org/2000/svg' width='{width}' height='{height}' "
             f"viewBox='0 0 {width} {height}' font-family='sans-serif' font-size='12'>",
             f"<rect width='{width}' height='{height}' fill='white'/>"]
    for number, split in enumerate(by_split):
        y0 = number * panel_h + top
        base = y0 + plot_h
        parts.append(f"<text x='{left}' y='{y0 - 22}' font-size='14' font-weight='bold'>"
                     f"{split}</text>")
        for present, color in colors.items():
            for b, share in histograms[split, present].items():
                bar_h = share / peak * plot_h
                parts.append(f"<rect x='{left + b * bar_w:.1f}' y='{base - bar_h:.1f}' "
                             f"width='{bar_w:.1f}' height='{bar_h:.1f}' fill='{color}' "
                             "fill-opacity='0.55'/>")
        parts.append(f"<path d='M{left},{y0}V{base}H{left + plot_w}' fill='none' "
                     "stroke='black'/>")
        parts.append(f"<text x='{left - 6}' y='{y0 + 4}' text-anchor='end'>{peak:.0%}</text>"
                     f"<text x='{left - 6}' y='{base + 4}' text-anchor='end'>0%</text>")
        for tick in range(first, first + n_bins + 1):
            if tick % 5 == 0:
                parts.append(f"<text x='{x(tick * step):.1f}' y='{base + 16}' "
                             f"text-anchor='middle'>{tick * step:.2f}</text>")
        parts.append(f"<line x1='{x(threshold):.1f}' x2='{x(threshold):.1f}' y1='{y0 - 8}' "
                     f"y2='{base}' stroke='black' stroke-width='2' stroke-dasharray='5,4'/>"
                     f"<text x='{x(threshold):.1f}' y='{y0 - 12}' text-anchor='middle'>"
                     f"soglia {threshold:.4f}</text>")
        parts.append(f"<text x='{width - 20}' y='{y0 - 24}' text-anchor='end'>"
                     f"<tspan fill='{colors[True]}'>&#9632; con risposta</tspan>  "
                     f"<tspan fill='{colors[False]}'>&#9632; assenti</tspan></text>")
        parts.append(f"<text x='{left + plot_w / 2}' y='{base + 32}' text-anchor='middle'>"
                     "score CLIP del primo risultato</text>")
    parts.append("</svg>")
    return "\n".join(parts)


def run_threshold(catalog: dict[str, dict]) -> dict:
    """Sceglie la soglia su val, la misura su test, salva numeri e grafico."""
    if active_weights() is None:   # la soglia dello zero-shot sarebbe sbagliata
        raise FileNotFoundError(
            f"Pesi fine-tuned mancanti: copia {config.WEIGHTS_PATH.name} in "
            f"{config.DATA_DIR}")
    by_split = {split: score_queries(load_eval_queries(catalog, split))
                for split in EVAL_SPLITS}
    threshold = choose_threshold(by_split["val"])

    report = {
        "weights_tag": weights_tag(),
        "catalog_fingerprint": catalog_fingerprint(catalog),
        "threshold": threshold,
        "metrics": {split: threshold_metrics(scored, threshold)
                              | {"auc": roc_auc(scored)}
                    for split, scored in by_split.items()},
        "details": {split: [vars(s) for s in scored]
                    for split, scored in by_split.items()},
    }
    config.THRESHOLD_METRICS_PATH.parent.mkdir(parents=True, exist_ok=True)
    config.THRESHOLD_METRICS_PATH.write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    config.THRESHOLD_PLOT_PATH.write_text(build_threshold_svg(by_split, threshold),
                                          encoding="utf-8")
    return report


def format_threshold(report: dict) -> str:
    """Riepilogo leggibile: metriche, errori di test e righe per config.py."""
    threshold, tag = report["threshold"], report["weights_tag"]
    rows = [f"\nSoglia scelta su val: {threshold}  (pesi {tag})",
            f"{'split':<6}{'presenti ok':>13}{'assenti ok':>12}{'bal. acc.':>11}"
            f"{'errore':>9}{'AUC':>7}{'top1 ok se accettata':>23}"]
    for split, m in report["metrics"].items():
        top1 = m["top1_correct_when_accepted"]
        rows.append(f"{split:<6}{m['present_accepted']:>13.1%}{m['absent_rejected']:>12.1%}"
                    f"{m['balanced_accuracy']:>11.1%}{m['error_rate']:>9.1%}{m['auc']:>7.3f}"
                    f"{'-' if top1 is None else f'{top1:.1%}':>23}")

    rows.append("\nErrori su test:")
    for s in report["details"]["test"]:
        if (s["score"] >= threshold) != s["present"]:
            kind = "rifiutata ma presente" if s["present"] else "accettata ma assente"
            rows.append(f"  {kind:<22} {s['score']:.4f}  {s['query']!r} -> {s['top_id']}")

    if (config.THRESHOLD, config.THRESHOLD_WEIGHTS_TAG) == (threshold, tag):
        rows.append("\nconfig.py e' gia' aggiornato.")
    else:
        rows.append("\nCopia in config.py, al posto delle righe attuali:\n"
                    f"THRESHOLD: float | None = {threshold}\n"
                    f'THRESHOLD_WEIGHTS_TAG: str | None = "{tag}"')
    return "\n".join(rows)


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
    parser = argparse.ArgumentParser(
        description="Controlla eval_queries.json e misura il retrieval.")
    parser.add_argument("--review", action="store_true",
                        help="crea la pagina HTML con le miniature per il controllo a occhio")
    parser.add_argument("--baseline", action="store_true",
                        help="calcola e salva Recall@K di CLIP zero-shot")
    parser.add_argument("--finetuned", nargs="?", type=Path, const=config.WEIGHTS_PATH,
                    help="calcola e salva Recall@K dei pesi fine-tuned "
                            "(default: quelli attivi)")
    parser.add_argument("--threshold", action="store_true",
                        help="sceglie la soglia su val e misura l'errore su test")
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

    if args.baseline:
        print(format_metrics(run_evaluation(catalog, None, config.BASELINE_METRICS_PATH)))
        print(f"\nBaseline salvata in {config.BASELINE_METRICS_PATH}")

    if args.finetuned:
        if not args.finetuned.exists():
            print(f"\nPesi mancanti: {args.finetuned} (esegui src.asset_pipeline.train)")
            return 1
        print(format_metrics(run_evaluation(catalog, args.finetuned,
                                            config.FINETUNED_METRICS_PATH)))
        print(f"\nMetriche salvate in {config.FINETUNED_METRICS_PATH}")

    if args.threshold:
        try:
            report = run_threshold(catalog)
        except (FileNotFoundError, ValueError) as exc:
            print(exc)
            return 1
        print(format_threshold(report))
        print(f"\nNumeri: {config.THRESHOLD_METRICS_PATH}\n"
              f"Grafico: {config.THRESHOLD_PLOT_PATH}")
    return 0


if __name__ == "__main__":
    sys.exit(main())