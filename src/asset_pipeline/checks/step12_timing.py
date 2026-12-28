"""Modulo 3 - Passo 12a, sezione timing: tempi di ricerca, conversione, download e generazione.

T1 avvio a freddo e ricerca a regime (processo pulito), T2 conversione da cache,
T3 download a freddo in una cartella temporanea (--cold-download N), T4 generazione
dai meta.json di Colab, T4b lastra procedurale in locale.
Non scrive in assets_cache/ ne' in data/asset_pipeline/models/.

Non si lancia direttamente. Si usa da step12_run (dalla radice del repository):
    uv run python -m src.asset_pipeline.checks.step12_run --sections timing
"""
import json
import tempfile
import time
from pathlib import Path
from unittest.mock import patch

import requests

from src.asset_pipeline import config
from src.asset_pipeline.helper_generate.generate_mesh import build_flat_glb
from src.asset_pipeline.checks.step12_common import run_py, stats

SECTION = "timing"
_META_KEYS = ("t_image_s", "t_rembg_s", "t_triposr_s", "t_normalize_s", "vram_peak_gb")
_FLAT_SAMPLE = "wool rug"

# Processo pulito: import di retrieve, prima ricerca (indice + CLIP), poi tutte le query
_SEARCH_CODE = """
import json, sys, time
queries = sys.argv[1:]
start = time.perf_counter()
from src.asset_pipeline import retrieve
imported = time.perf_counter()
retrieve.search(queries[0], k=1)
first = time.perf_counter()
warm = []
for query in queries:
    before = time.perf_counter()
    retrieve.search(query, k=1)
    warm.append(time.perf_counter() - before)
print(json.dumps({"import_s": imported - start, "first_search_s": first - imported,
                  "warm_s": warm}))
"""


def _cached_asset_ids() -> list[str]:
    """ID degli asset di Poly Haven che hanno gia' il .glb in cache."""
    suffix = f"_{config.MODEL_RESOLUTION}.glb"
    return sorted(path.name[:-len(suffix)]
                  for path in config.POLYHAVEN_GLB_DIR.glob(f"*{suffix}"))


def _search_times(report, ctx, out: dict) -> None:
    """T1."""
    data = run_py(_SEARCH_CODE, *(normalized for _, normalized, _ in ctx["descriptions"]))
    cold = {"import": round(data["import_s"], 3),
            "first_search": round(data["first_search_s"], 3)}
    cold["total"] = round(data["import_s"] + data["first_search_s"], 3)
    warm = stats(data["warm_s"])
    out["cold_start_s"], out["search_warm_s"] = cold, warm
    report.ok(SECTION, "T1", f"a freddo {cold['total']:.2f} s (import {cold['import']:.2f} + "
                             f"prima ricerca {cold['first_search']:.2f}); a regime, {warm['n']} "
                             f"query: mediana {warm['median'] * 1000:.1f} ms, "
                             f"p95 {warm['p95'] * 1000:.1f} ms, max {warm['max'] * 1000:.1f} ms")


def _cached_conversions(report, convert, asset_ids: list[str], out: dict) -> None:
    """T2."""
    if not asset_ids:
        report.skip(SECTION, "T2", "nessun .glb di Poly Haven in cache")
        return
    times = []
    for asset_id in asset_ids:
        start = time.perf_counter()
        convert.from_polyhaven(asset_id)
        times.append(time.perf_counter() - start)
    result = stats(times)
    out["convert_cached_s"] = result
    report.ok(SECTION, "T2", f"{result['n']} asset da cache: mediana "
                             f"{result['median'] * 1000:.2f} ms, max {result['max'] * 1000:.2f} ms")


def _cold_downloads(report, convert, asset_ids: list[str], count: int, out: dict) -> None:
    """T3. Un errore di rete e' uno SKIP e ferma la prova (evita altre attese)."""
    if count == 0 or not asset_ids:
        report.skip(SECTION, "T3", "--cold-download 0" if count == 0 else "nessun asset noto")
        return
    for asset_id in asset_ids[:count]:
        # dentro il repository: convert restituisce percorsi relativi alla radice
        with tempfile.TemporaryDirectory(prefix="s12_", dir=config.DATA_DIR) as tmp, \
                patch.object(config, "POLYHAVEN_GLB_DIR", Path(tmp) / "glb"), \
                patch.object(config, "MODELS_DIR", Path(tmp) / "models"):
            start = time.perf_counter()
            try:
                convert.from_polyhaven(asset_id)
            except requests.RequestException as exc:
                report.skip(SECTION, "T3", f"rete non disponibile: {type(exc).__name__}")
                return
            elapsed = time.perf_counter() - start
            downloaded = sum(path.stat().st_size
                             for path in config.MODELS_DIR.rglob("*") if path.is_file())
            glb_size = convert.glb_path(asset_id).stat().st_size
        out["download_cold"].append({"asset_id": asset_id, "seconds": round(elapsed, 3),
                                     "downloaded_bytes": downloaded, "glb_bytes": glb_size})
    detail = ", ".join(f"{row['asset_id']} {row['seconds']:.1f} s "
                       f"({row['downloaded_bytes'] / 1024 ** 2:.1f} MB)"
                       for row in out["download_cold"])
    report.ok(SECTION, "T3", f"download + conversione: {detail}")


def _generation_times(report, out: dict) -> None:
    """T4: nessuna rigenerazione, si leggono i meta.json scritti su Colab."""
    values: dict[str, list[float]] = {key: [] for key in _META_KEYS}
    count, unreadable = 0, []
    for path in sorted(config.GENERATED_WORK_DIR.glob("*/meta.json")):
        try:
            meta = json.loads(path.read_text(encoding="utf-8"))
            found = {key: float(meta[key]) for key in _META_KEYS if key in meta}
        except (OSError, ValueError, TypeError):
            unreadable.append(path.parent.name)
            continue
        count += 1
        for key, value in found.items():
            values[key].append(value)
    if unreadable:
        report.warn(SECTION, "T4", f"meta.json illeggibili: {', '.join(unreadable)}")
    if not count:
        report.skip(SECTION, "T4", "nessun meta.json in data/asset_pipeline/generated/")
        return

    summary = {key: {"n": len(found), "mean": round(sum(found) / len(found), 3),
                     "max": round(max(found), 3)}
               for key, found in values.items() if found}
    out["generation_meta"] = {"source": "meta.json (run Colab T4)", "n_files": count, **summary}
    detail = ", ".join(f"{key} {row['mean']:.2f} (max {row['max']:.2f})"
                       for key, row in summary.items())
    report.ok(SECTION, "T4", f"{count} meta.json, medie: {detail}")


def _flat_slab_time(report, out: dict) -> None:
    """T4b: la lastra procedurale si genera anche senza GPU."""
    with tempfile.TemporaryDirectory(prefix="s12_", dir=config.DATA_DIR) as tmp:
        start = time.perf_counter()
        build_flat_glb(_FLAT_SAMPLE, Path(tmp) / "slab.glb")
        elapsed = time.perf_counter() - start
    out["flat_slab_s"] = round(elapsed, 4)
    report.ok(SECTION, "T4b", f"lastra procedurale '{_FLAT_SAMPLE}': {elapsed * 1000:.1f} ms")


def run(report, args, ctx) -> dict:
    """Esegue la sezione timing. Restituisce il dizionario del report JSON ("timing")."""
    from src.asset_pipeline import convert   # import locale, come nelle altre sezioni

    out: dict = {"cold_start_s": {}, "search_warm_s": {}, "convert_cached_s": {},
                 "download_cold": [], "generation_meta": {}, "flat_slab_s": 0.0}
    asset_ids = _cached_asset_ids()
    steps = (("T1", lambda: _search_times(report, ctx, out)),
             ("T2", lambda: _cached_conversions(report, convert, asset_ids, out)),
             ("T3", lambda: _cold_downloads(report, convert, asset_ids,
                                            args.cold_download, out)),
             ("T4", lambda: _generation_times(report, out)),
             ("T4b", lambda: _flat_slab_time(report, out)))
    for name, step in steps:
        try:
            step()
        except Exception as exc:  # noqa: BLE001 - una misura rotta non ferma le altre
            report.fail(SECTION, name, f"{type(exc).__name__}: {exc}")
    return out
