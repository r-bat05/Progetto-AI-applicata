"""Modulo 3 - Passo 12a, sezione core: le 30 descrizioni e la cache.

Passata 1: resolve_asset per ogni descrizione, con i controlli F1-F10 sul risultato.
Passata 2: stessa chiamata, deve arrivare dalla cache (K1-K3). Poi chiavi (K4, K5),
determinismo e assenza di moduli pesanti in un processo pulito (K6), nessun mock in
assets_cache/results (K7).

Non si lancia direttamente. Si usa da step12_run (dalla radice del repository):
    uv run python -m src.asset_pipeline.checks.step12_run --sections core
"""
import json
import logging
import time
from unittest.mock import patch

from src.asset_pipeline import cache, config
from src.asset_pipeline.api import resolve_asset
from src.asset_pipeline.checks.step12_common import (HEAVY_MODULES, HIT_MAX_S, INTENTS, SOURCES,
                                              check_result, format_table, run_py, stats,
                                              write_colab_needed)

SECTION = "core"

# Processo pulito: stessa chiamata della passata 1, e quali moduli pesanti sono stati importati
_COLD_CODE = """
import json, sys
from src.asset_pipeline.api import resolve_asset
result = resolve_asset(sys.argv[1])
heavy = [name for name in sys.argv[2:] if name in sys.modules]
print(json.dumps({"mesh_path": result.mesh_path, "source": result.source,
                  "score": result.similarity_score, "cache": result.metadata.get("cache"),
                  "heavy": heavy}))
"""


class _DropTracebacks(logging.Filter):
    """Toglie i traceback dal log di api: il test riporta gia' il motivo di ogni mock."""

    def filter(self, record: logging.LogRecord) -> bool:
        return record.exc_info is None


def _first_pass(report, descriptions, allow_mock):
    """Prima chiamata per ogni descrizione. Restituisce (righe del report, risultati, Colab)."""
    rows, results, colab_needed = [], [], []
    for index, (raw, normalized, intent) in enumerate(descriptions, start=1):
        start = time.perf_counter()
        result = resolve_asset(raw)
        elapsed = time.perf_counter() - start
        errors, warnings, measures = check_result(result, raw, allow_mock=allow_mock,
                                                  intent=intent)
        is_mock = result.source == "mock"
        error_text = str(result.metadata.get("error", ""))
        if is_mock and error_text.startswith("RuntimeError"):   # F2b: serve Colab
            colab_needed.append(normalized)

        row = {"description": raw, "normalized": normalized, "intent": intent,
               "source": result.source, "score": round(float(result.similarity_score), 6),
               "mesh_path": result.mesh_path,
               "nearest_id": result.metadata.get("nearest_id", ""),
               "cache_first": "mock" if is_mock else result.metadata.get("cache", "n/d"),
               "t_first_s": round(elapsed, 3), "extents_m": measures.get("extents_m"),
               "errors": errors, "warnings": warnings}
        rows.append(row)
        results.append(result)

        name = f"{index:02d} {raw}"
        if errors:
            for message in errors:
                report.fail(SECTION, name, message)
        elif not is_mock:   # con --allow-mock il mock resta solo un avviso, non conta come ok
            report.ok(SECTION, name, f"{row['source']} {row['score']:.4f} {row['mesh_path']} "
                                     f"[{row['cache_first']}] {elapsed:.2f}s")
        for message in warnings:
            report.warn(SECTION, name, message)
    return rows, results, colab_needed


def _second_pass(report, rows, results):
    """K1-K3: la seconda chiamata arriva dalla cache, identica alla prima. Restituisce le latenze."""
    latencies, hits = [], 0
    for index, (row, first) in enumerate(zip(rows, results), start=1):
        if first.source == "mock":
            continue
        start = time.perf_counter()
        again = resolve_asset(row["description"])
        elapsed = time.perf_counter() - start
        latencies.append(elapsed)
        name = f"{index:02d} {row['description']}"

        problems = []
        if again.metadata.get("cache") == "hit":
            hits += 1
        else:
            problems.append(f"K1 seconda chiamata non dalla cache (cache={again.metadata.get('cache')!r}, "
                            f"fonte {again.source})")
        if (again.mesh_path, again.source, again.similarity_score) != (
                first.mesh_path, first.source, first.similarity_score):
            problems.append(f"K2 risultato diverso: {first.mesh_path} {first.similarity_score} "
                            f"-> {again.mesh_path} {again.similarity_score}")
        for message in problems:
            report.fail(SECTION, name, message)
        if not problems:
            report.ok(SECTION, name, f"K1 K2 hit identico ({elapsed * 1000:.1f} ms)")
        if elapsed > HIT_MAX_S:
            report.warn(SECTION, name, f"K3 hit lento: {elapsed:.3f} s > {HIT_MAX_S} s")
    return latencies, hits


def _key_checks(report, descriptions, rows):
    """K4, K4b, K5: varianti dello stesso testo, chiave sensibile a soglia e FORCE_GENERATE."""
    bad = []
    for raw, _, _ in descriptions:
        base = cache.make_key(raw)
        for variant in (f"a {raw}", f"The {raw}.", raw.upper(), f"  {raw}  "):
            if cache.make_key(variant) != base:
                bad.append(f"{variant!r} != {raw!r}")
    if bad:
        report.fail(SECTION, "K4", f"{len(bad)} varianti con chiave diversa: {'; '.join(bad[:5])}")
    else:
        report.ok(SECTION, "K4", f"{len(descriptions)} descrizioni, 4 varianti ciascuna: stessa chiave")

    first = next((row for row in rows if row["source"] != "mock"), None)
    if first is None:
        report.skip(SECTION, "K4b", "nessun risultato non mock")
    else:
        variant = "A " + first["description"].title() + "."
        again = resolve_asset(variant)
        if again.metadata.get("cache") == "hit" and again.mesh_path == first["mesh_path"]:
            report.ok(SECTION, "K4b", f"{variant!r} -> hit con lo stesso .glb")
        else:
            report.fail(SECTION, "K4b", f"{variant!r}: cache={again.metadata.get('cache')!r}, "
                                        f"{again.mesh_path} invece di {first['mesh_path']}")

    sample = descriptions[0][0]
    base = cache.make_key(sample)
    with patch.object(config, "THRESHOLD", (config.THRESHOLD or 0.0) + 0.05):
        key_threshold = cache.make_key(sample)
    with patch.object(config, "FORCE_GENERATE", (*config.FORCE_GENERATE, "step12 extra object")):
        key_forced = cache.make_key(sample)
    if key_threshold != base and key_forced != base:
        report.ok(SECTION, "K5", "la chiave cambia con la soglia e con FORCE_GENERATE")
    else:
        report.fail(SECTION, "K5", f"chiave invariata: soglia={key_threshold == base}, "
                                   f"FORCE_GENERATE={key_forced == base}")
    return first


def _cold_process_check(report, first_row, first_result):
    """K6: processo pulito, stesso risultato dalla cache, nessun modulo pesante importato."""
    if first_row is None:
        report.skip(SECTION, "K6", "nessun risultato non mock")
        return
    try:
        data = run_py(_COLD_CODE, first_row["description"], *HEAVY_MODULES)
    except Exception as exc:  # noqa: BLE001
        report.fail(SECTION, "K6", f"{type(exc).__name__}: {exc}")
        return
    problems = []
    if data["cache"] != "hit":
        problems.append(f"cache={data['cache']!r} invece di 'hit'")
    if (data["mesh_path"], data["source"], data["score"]) != (
            first_result.mesh_path, first_result.source, first_result.similarity_score):
        problems.append(f"risultato diverso dal processo principale: {data}")
    if data["heavy"]:
        problems.append(f"moduli pesanti importati: {data['heavy']}")
    if problems:
        report.fail(SECTION, "K6", "; ".join(problems))
    else:
        report.ok(SECTION, "K6", f"{first_row['description']!r}: hit identico, nessun modulo pesante")


def _results_dir_check(report):
    """K7: nessun mock in assets_cache/results."""
    mocks, unreadable, total = [], [], 0
    for path in sorted(cache.RESULTS_DIR.glob("*.json")):
        total += 1
        try:
            source = json.loads(path.read_text(encoding="utf-8")).get("source")
        except (OSError, ValueError, AttributeError):
            unreadable.append(path.name)
            continue
        if source == "mock":
            mocks.append(path.name)
    if mocks:
        report.fail(SECTION, "K7", f"mock in cache: {', '.join(mocks)}")
    else:
        report.ok(SECTION, "K7", f"{total} voci in results/, nessun mock")
    if unreadable:
        report.warn(SECTION, "K7", f"voci illeggibili: {', '.join(unreadable)}")


def _print_tables(rows, coverage):
    """Tabella a terminale: una riga per descrizione e matrice di copertura."""
    table = [[f"{i:02d}", row["description"][:34], row["intent"], row["source"],
              f"{row['score']:.4f}", row["cache_first"], f"{row['t_first_s']:.2f}",
              "x".join(f"{v:.2f}" for v in row["extents_m"]) if row["extents_m"] else "-"]
             for i, row in enumerate(rows, start=1)]
    print()
    print(format_table(["#", "descrizione", "intento", "fonte", "score", "cache", "t(s)",
                        "estensioni m"], table))
    print()
    print("Copertura (intento dichiarato -> fonte reale)")
    print(format_table(["intento", *SOURCES],
                       [[intent, *(str(counts[source]) for source in SOURCES)]
                        for intent, counts in coverage.items()]))
    print()


def run(report, args, ctx) -> dict:
    """Esegue la sezione core. Restituisce il dizionario del report JSON ("core")."""
    descriptions = ctx["descriptions"]
    report.info("core_note", "t_first_s della prima voce include il caricamento di CLIP")

    api_log = logging.getLogger("src.asset_pipeline.api")
    noise_filter = _DropTracebacks()
    api_log.addFilter(noise_filter)
    try:
        rows, results, colab_needed = _first_pass(report, descriptions, args.allow_mock)
    finally:
        api_log.removeFilter(noise_filter)
    write_colab_needed(colab_needed)
    if colab_needed:
        report.warn(SECTION, "F2b", f"{len(colab_needed)} descrizioni da generare su Colab: "
                                    "vedi data/asset_pipeline/step12_colab_needed.txt")

    latencies, hits = _second_pass(report, rows, results)
    first_row = _key_checks(report, descriptions, rows)
    first_result = next((r for r in results if r.source != "mock"), None)
    _cold_process_check(report, first_row, first_result)
    _results_dir_check(report)

    by_source = {source: sum(1 for row in rows if row["source"] == source)
                 for source in SOURCES}
    coverage = {intent: {source: sum(1 for row in rows
                                     if row["intent"] == intent and row["source"] == source)
                         for source in SOURCES}
                for intent in INTENTS if any(row["intent"] == intent for row in rows)}
    latency = stats(latencies)
    report.ok(SECTION, "K3", f"latenza hit: mediana {latency['median'] * 1000:.1f} ms, "
                             f"p95 {latency['p95'] * 1000:.1f} ms, max {latency['max'] * 1000:.1f} ms")
    _print_tables(rows, coverage)
    return {"results": rows, "by_source": by_source, "coverage": coverage,
            "cache": {"hits": hits, "latency_s": latency}, "colab_needed": colab_needed}
