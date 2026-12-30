## `src/asset_pipeline/__init__.py`
```py
# main per asset pipeline
```

## `src/asset_pipeline/api.py`
```py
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
        else:
            source = "triposr"
            mesh_path = _relative_posix(generate.from_text(text))
        if not (config.REPO_ROOT / mesh_path).is_file():
            raise FileNotFoundError(f"il .glb non esiste: {mesh_path}")

        result = AssetResult(
            mesh_path=mesh_path, source=source, similarity_score=score,
            metadata={"query": description, "normalized_query": text,
                      "nearest_id": asset_id, "forced_generate": forced,
                      "cache": "miss"})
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
```

## `src/asset_pipeline/cache.py`
```py
"""Modulo 3 - Passo 11: cache dei risultati di resolve_asset.

Un file JSON per descrizione in assets_cache/results/<chiave>.json. La chiave dipende
dal testo normalizzato e dalla versione (modello CLIP, pesi, soglia, FORCE_GENERATE):
cambiando uno di questi, le vecchie voci non vengono piu' trovate.
Non importa torch ne' retrieve: una risposta dalla cache e' immediata.

Non si lancia direttamente. Si usa da resolve_asset (dalla radice del repository):
    uv run python -m src.asset_pipeline.api "wooden desk"
"""
import hashlib
import logging
import re

from src.asset_pipeline import config
from src.asset_pipeline.generate_common import _write_atomic, normalize_description
from src.contracts import AssetResult

log = logging.getLogger(__name__)

RESULTS_DIR = config.CACHE_DIR / "results"
_SLUG_CHARS = 40


def _version() -> str:
    """Stringa che identifica modello, pesi, soglia e oggetti forzati in uso."""
    forced = sorted(normalize_description(text) for text in config.FORCE_GENERATE)
    return "|".join([config.CLIP_MODEL_NAME, config.CLIP_PRETRAINED,
                     str(config.THRESHOLD_WEIGHTS_TAG), str(config.THRESHOLD),
                     ",".join(forced)])


def make_key(description: str) -> str:
    """Chiave <slug>_<sha1[:10]> di (descrizione normalizzata + versione).

    ValueError se la descrizione e' vuota o troppo lunga.
    """
    normalized = normalize_description(description)
    digest = hashlib.sha1(f"{normalized}\n{_version()}".encode("utf-8")).hexdigest()[:10]
    slug = re.sub(r"[^a-z0-9]+", "_", normalized).strip("_")[:_SLUG_CHARS].strip("_")
    return f"{slug or 'object'}_{digest}"


def get(key: str) -> AssetResult | None:
    """Risultato salvato, oppure None (assente, illeggibile, mock o .glb sparito)."""
    path = RESULTS_DIR / f"{key}.json"
    try:
        result = AssetResult.model_validate_json(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None
    except Exception as exc:  # noqa: BLE001 - una voce rovinata e' solo un miss
        log.warning("voce di cache non valida %s: %s", path.name, exc)
        return None
    if result.source == "mock" or not (config.REPO_ROOT / result.mesh_path).is_file():
        return None
    return result


def put(key: str, result: AssetResult) -> None:
    """Salva il risultato. Il mock non si salva mai; un errore di scrittura non si propaga."""
    if result.source == "mock":
        return
    try:
        _write_atomic(RESULTS_DIR / f"{key}.json",
                      result.model_dump_json(indent=2).encode("utf-8"))
    except OSError as exc:
        log.warning("cache non scritta (%s): %s", key, exc)
```

## `src/asset_pipeline/checks/__init__.py`
```py

```

## `src/asset_pipeline/checks/step12_common.py`
```py
"""Modulo 3 - Passo 12a: funzioni condivise dal test delle 30 descrizioni.

Costanti, lettura della lista, controllo di un risultato (check_result), raccolta degli
esiti, sottoprocessi e scrittura del report. Non importa torch: lo fa solo env_info().

Non si lancia direttamente. Si usa da step12_run (dalla radice del repository):
    uv run python -m src.asset_pipeline.checks.step12_run
"""
import json
import math
import os
import subprocess
import sys
from pathlib import Path, PurePosixPath

import numpy as np
import trimesh

from src.asset_pipeline import config
from src.asset_pipeline.generate_common import (MAX_DESCRIPTION_CHARS, _write_atomic,
                                                flat_slab_for, normalize_description)
from src.contracts import AssetResult

DESCRIPTIONS_PATH = Path(__file__).resolve().parent / "test_descriptions.txt"
EXPECTED_COUNT = 30
REPORT_PATH = config.DATA_DIR / "step12_report.json"
COLAB_NEEDED_PATH = config.DATA_DIR / "step12_colab_needed.txt"
HEAVY_MODULES = ("torch", "open_clip", "diffusers", "rembg", "tsr")
INTENTS = ("catalog", "generated", "forced", "flat", "any")
SOURCES = ("polyhaven_clip", "triposr", "mock")
PLAUSIBLE_LONGEST_M = (0.01, 4.0)     # avviso
PIVOT_TOLERANCE_M = 1e-3              # errore
MIN_EXTENT_M = 1e-6                   # errore
HIT_MAX_S = 0.5                       # avviso
OFFLINE_WAIT_WARN_S = 10.0            # avviso


# --- Lista delle descrizioni


def load_descriptions(path: Path = DESCRIPTIONS_PATH,
                      expected_count: int | None = EXPECTED_COUNT
                      ) -> list[tuple[str, str, str]]:
    """[(testo grezzo, testo normalizzato, intento), ...] dal file `descrizione | intento`.

    Righe vuote e commenti (#) ignorati. ValueError, con tutti i problemi trovati, se:
    il numero di voci non e' expected_count (se indicato), un intento non e' ammesso, una
    descrizione e' vuota o troppo lunga (MAX_DESCRIPTION_CHARS), due descrizioni coincidono
    dopo la normalizzazione.
    """
    problems: list[str] = []
    entries: list[tuple[str, str, str]] = []
    seen: dict[str, int] = {}
    text = Path(path).read_text(encoding="utf-8-sig")
    for number, line in enumerate(text.splitlines(), start=1):
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        raw, separator, intent = stripped.rpartition("|")
        if not separator:
            problems.append(f"riga {number}: manca '| intento'")
            continue
        raw, intent = raw.strip(), intent.strip().lower()
        if intent not in INTENTS:
            problems.append(f"riga {number}: intento {intent!r} non ammesso {INTENTS}")
        try:
            normalized = normalize_description(raw)
        except ValueError as exc:
            problems.append(f"riga {number}: {exc} (massimo {MAX_DESCRIPTION_CHARS} caratteri)")
            continue
        if normalized in seen:
            problems.append(f"riga {number}: {normalized!r} e' uguale alla riga {seen[normalized]} "
                            "dopo la normalizzazione")
        else:
            seen[normalized] = number
        entries.append((raw, normalized, intent))
    if expected_count is not None and len(entries) != expected_count:
        problems.append(f"{len(entries)} descrizioni invece di {expected_count}")
    if problems:
        raise ValueError("\n".join(problems))
    return entries


# --- Controllo di un risultato


def _check_routing(result: AssetResult, description: str, intent: str,
                   errors: list[str], warnings: list[str]) -> None:
    """F9 (routing coerente con soglia e metadata) e F10 (intento dichiarato)."""
    metadata = result.metadata
    score = float(result.similarity_score)
    threshold = config.THRESHOLD
    forced = metadata.get("forced_generate")

    missing = [key for key in ("normalized_query", "nearest_id", "forced_generate", "cache")
               if key not in metadata]
    if missing:
        warnings.append(f"F9 metadata mancanti: {', '.join(missing)}")

    if threshold is not None and math.isfinite(score):
        if result.source == "polyhaven_clip":
            if score < threshold:
                errors.append(f"F9 polyhaven_clip con score {score:.4f} sotto la soglia {threshold}")
            if forced is True:
                errors.append("F9 polyhaven_clip ma forced_generate e' vero")
        elif score >= threshold and forced is not True:
            errors.append(f"F9 triposr con score {score:.4f} >= soglia {threshold} "
                          "senza forced_generate")

    if "normalized_query" in metadata:
        try:
            expected = normalize_description(description)
        except ValueError as exc:
            errors.append(f"F9 descrizione non normalizzabile: {exc}")
        else:
            if metadata["normalized_query"] != expected:
                errors.append(f"F9 normalized_query {metadata['normalized_query']!r} "
                              f"invece di {expected!r}")

    # F10: l'intento e' solo informativo, un'incongruenza e' un avviso
    try:
        normalized = normalize_description(description)
    except ValueError:
        return
    if intent == "catalog" and result.source != "polyhaven_clip":
        warnings.append(f"F10 intento catalog ma fonte {result.source}")
    elif intent == "generated" and result.source != "triposr":
        warnings.append(f"F10 intento generated ma fonte {result.source}")
    elif intent == "forced" and not (result.source == "triposr" and forced is True):
        warnings.append(f"F10 intento forced ma fonte {result.source}, forced_generate={forced}")
    elif intent == "flat" and not (result.source == "triposr"
                                   and flat_slab_for(normalized) is not None):
        warnings.append(f"F10 intento flat ma fonte {result.source} "
                        f"(lastra procedurale: {flat_slab_for(normalized) is not None})")


def _check_glb(result: AssetResult, errors: list[str], warnings: list[str],
               measures: dict) -> None:
    """F3 (percorso), F4 (file), F5 (trimesh), F6 (pivot), F7 (dimensioni)."""
    path_text = result.mesh_path
    posix = PurePosixPath(path_text)
    if (not path_text or posix.is_absolute() or ":" in path_text or "\\" in path_text
            or ".." in posix.parts or not path_text.endswith(".glb")):
        errors.append(f"F3 mesh_path non valido (relativo, con '/', senza '..', .glb): "
                      f"{path_text!r}")
        return

    file_path = config.REPO_ROOT / path_text
    try:
        size = file_path.stat().st_size
        with file_path.open("rb") as handle:
            magic = handle.read(4)
    except OSError:
        errors.append(f"F4 il file non esiste o non si legge: {path_text}")
        return
    if size <= 0 or magic != b"glTF":
        errors.append(f"F4 non e' un .glb valido ({size} byte, intestazione {magic!r}): "
                      f"{path_text}")
        return

    try:
        scene = trimesh.load(file_path, force="scene")
        bounds = np.asarray(scene.bounds, dtype=float)
        n_geometries = len(scene.geometry)
    except Exception as exc:  # noqa: BLE001 - qualunque errore di lettura e' un errore del test
        errors.append(f"F5 trimesh non apre il .glb: {type(exc).__name__}: {exc}")
        return
    if n_geometries == 0 or bounds.shape != (2, 3) or not np.isfinite(bounds).all():
        errors.append(f"F5 scena vuota o con bounds non finiti ({n_geometries} geometrie)")
        return

    (min_x, min_y, min_z), (max_x, _, max_z) = bounds
    centre_x, centre_z = (min_x + max_x) / 2, (min_z + max_z) / 2
    extents = bounds[1] - bounds[0]
    measures["bounds"] = bounds.round(4).tolist()
    measures["extents_m"] = extents.round(4).tolist()

    tolerance = PIVOT_TOLERANCE_M
    if abs(min_y) > tolerance or abs(centre_x) > tolerance or abs(centre_z) > tolerance:
        errors.append(f"F6 pivot errato: min Y {min_y:.4f}, centro X {centre_x:.4f}, "
                      f"centro Z {centre_z:.4f} (tolleranza {tolerance} m)")

    if (extents <= MIN_EXTENT_M).any():
        errors.append(f"F7 estensione nulla: {extents.round(6).tolist()}")
    else:
        longest = float(extents.max())
        low, high = PLAUSIBLE_LONGEST_M
        if not low <= longest <= high:
            warnings.append(f"F7 lato lungo {longest:.3f} m fuori da {low}-{high} m")


def check_result(result, description: str, *, allow_mock: bool = False,
                 intent: str = "any") -> tuple[list[str], list[str], dict]:
    """Controlla un AssetResult: (errori, avvisi, misure). Controlli F1-F10 del report.

    allow_mock: il mock e' un avviso (non un errore) e i controlli sul file si fanno
    comunque (serve a verificare il cubo di prova). intent: solo informativo (F10).
    """
    errors: list[str] = []
    warnings: list[str] = []
    measures: dict = {}

    try:   # F1
        result = AssetResult.model_validate(result.model_dump())
    except Exception as exc:  # noqa: BLE001
        return [f"F1 AssetResult non valido: {type(exc).__name__}"], warnings, measures

    is_mock = result.source == "mock"
    score = float(result.similarity_score)
    measures.update(source=result.source, score=score, mesh_path=result.mesh_path,
                    nearest_id=result.metadata.get("nearest_id", ""),
                    cache=result.metadata.get("cache", ""))

    if is_mock:   # F2
        reason = str(result.metadata.get("error", "motivo non indicato"))
        (warnings if allow_mock else errors).append(f"F2 mock restituito: {reason}")

    if not math.isfinite(score):   # F8
        errors.append(f"F8 score non finito: {score}")
    elif is_mock and score != 0.0:
        errors.append(f"F8 il mock deve avere score 0.0, trovato {score}")
    elif not is_mock and not -1.0 - 1e-6 <= score <= 1.0 + 1e-6:
        errors.append(f"F8 score fuori da [-1, 1]: {score}")

    if not is_mock:
        _check_routing(result, description, intent, errors, warnings)
    _check_glb(result, errors, warnings, measures)
    return errors, warnings, measures


# --- Raccolta degli esiti


def _ascii(text) -> str:
    """Testo ASCII puro (la console PowerShell cp1252 non digerisce frecce o emoji)."""
    return str(text).encode("ascii", "replace").decode("ascii")


def format_table(headers: list[str], rows: list[list]) -> str:
    """Tabella ASCII allineata a sinistra."""
    cells = [[_ascii(cell) for cell in row] for row in rows]
    heads = [_ascii(head) for head in headers]
    widths = [max([len(heads[i])] + [len(row[i]) for row in cells]) for i in range(len(heads))]

    def line(values: list[str]) -> str:
        return "  ".join(value.ljust(width) for value, width in zip(values, widths)).rstrip()

    return "\n".join([line(heads), line(["-" * width for width in widths]),
                      *(line(row) for row in cells)])


class Report:
    """Raccoglie gli esiti, stampa una riga per voce e conta ok, avvisi, errori."""

    def __init__(self) -> None:
        self.entries: list[dict] = []
        self.info_data: dict = {}

    def _add(self, level: str, section: str, name: str, detail: str) -> None:
        self.entries.append({"level": level, "section": section, "name": name,
                             "detail": str(detail)})
        suffix = f" - {detail}" if detail else ""
        print(_ascii(f"[{level:<4}] {section:<8} {name}{suffix}"))

    def ok(self, section: str, name: str, detail: str = "") -> None:
        self._add("OK", section, name, detail)

    def warn(self, section: str, name: str, detail: str = "") -> None:
        self._add("AVV", section, name, detail)

    def fail(self, section: str, name: str, detail: str = "") -> None:
        self._add("ERR", section, name, detail)

    def skip(self, section: str, name: str, detail: str = "") -> None:
        self._add("SKIP", section, name, detail)

    def info(self, key: str, value) -> None:
        self.info_data[key] = value

    def _count(self, level: str) -> int:
        return sum(1 for entry in self.entries if entry["level"] == level)

    @property
    def n_ok(self) -> int:
        return self._count("OK")

    @property
    def n_warnings(self) -> int:
        return self._count("AVV")

    @property
    def n_errors(self) -> int:
        return self._count("ERR")

    @property
    def n_skipped(self) -> int:
        return self._count("SKIP")

    def section_entries(self, section: str) -> list[dict]:
        return [entry for entry in self.entries if entry["section"] == section]

    def summary(self) -> dict:
        return {"ok": self.n_ok, "warnings": self.n_warnings, "errors": self.n_errors,
                "skipped": self.n_skipped}

    def final_line(self) -> str:
        return f"Totale: {self.n_ok} ok, {self.n_errors} errori, {self.n_warnings} avvisi"


# --- Statistiche, ambiente, sottoprocessi, scrittura


def stats(values) -> dict:
    """n, mediana, 95o percentile e massimo (secondi)."""
    array = np.asarray(list(values), dtype=float)
    if array.size == 0:
        return {"n": 0, "median": 0.0, "p95": 0.0, "max": 0.0}
    return {"n": int(array.size), "median": round(float(np.median(array)), 4),
            "p95": round(float(np.percentile(array, 95)), 4),
            "max": round(float(array.max()), 4)}


def env_info(n_descriptions: int) -> dict:
    """Ambiente per il report (importa torch e retrieve: solo qui, mai in check_result)."""
    cuda, device, tag = False, "n/d", "n/d"
    try:
        import torch
        cuda = bool(torch.cuda.is_available())
    except Exception:  # noqa: BLE001 - torch assente o rotto: cuda resta falso
        pass
    try:
        device = config.get_device()
    except Exception:  # noqa: BLE001
        pass
    try:
        from src.asset_pipeline import retrieve
        tag = retrieve.weights_tag()
    except Exception:  # noqa: BLE001
        pass
    return {"python": sys.version.split()[0], "cuda": cuda, "device": device,
            "threshold": config.THRESHOLD, "weights_tag": tag,
            "n_descriptions": n_descriptions}


def run_py(code: str, *args: str, timeout: int = 600) -> dict:
    """Esegue `python -c code args` in un processo pulito dalla radice del repository.

    L'ultima riga non vuota di stdout deve essere un JSON, che viene restituito.
    RuntimeError (con la coda di stderr) se il processo fallisce o non stampa un JSON.
    """
    environment = {**os.environ, "PYTHONIOENCODING": "utf-8"}
    process = subprocess.run([sys.executable, "-c", code, *args], cwd=config.REPO_ROOT,
                             capture_output=True, text=True, encoding="utf-8",
                             errors="replace", timeout=timeout, env=environment)
    if process.returncode != 0:
        raise RuntimeError(f"sottoprocesso fallito (codice {process.returncode}): "
                           f"{process.stderr.strip()[-600:]}")
    lines = [line for line in process.stdout.splitlines() if line.strip()]
    if not lines:
        raise RuntimeError("il sottoprocesso non ha stampato nulla")
    try:
        return json.loads(lines[-1])
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"ultima riga non JSON: {lines[-1][:200]!r}") from exc


def git_commit() -> str:
    """Hash breve del commit attuale, \"n/d\" se git non risponde."""
    try:
        process = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=config.REPO_ROOT,
                                 capture_output=True, text=True, timeout=15)
    except (OSError, subprocess.SubprocessError):
        return "n/d"
    return process.stdout.strip() if process.returncode == 0 and process.stdout.strip() else "n/d"


def write_report(report: dict, path: Path) -> None:
    """Scrive il report JSON in modo atomico (crea le cartelle mancanti)."""
    data = json.dumps(report, indent=2, ensure_ascii=False, default=str)
    _write_atomic(Path(path), data.encode("utf-8"))


def write_colab_needed(descriptions: list[str]) -> None:
    """Scrive l'elenco per Colab (una descrizione per riga); senza voci rimuove il file."""
    if descriptions:
        body = "# Descrizioni da generare su Colab (step12_run, sezione core)\n"
        body += "\n".join(descriptions) + "\n"
        _write_atomic(COLAB_NEEDED_PATH, body.encode("utf-8"))
    else:
        COLAB_NEEDED_PATH.unlink(missing_ok=True)
```

## `src/asset_pipeline/checks/step12_core.py`
```py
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
```

## `src/asset_pipeline/checks/step12_failures.py`
```py
"""Modulo 3 - Passo 12a, sezione failures: fallimenti simulati (X1-X8).

resolve_asset non deve mai sollevare eccezioni: ogni guasto diventa il mock, che non va
mai in cache. Le descrizioni sono sempre nuove, le patch sempre temporanee e non si
scrive in assets_cache/.

Non si lancia direttamente. Si usa da step12_run (dalla radice del repository):
    uv run python -m src.asset_pipeline.checks.step12_run --sections failures
"""
import logging
import math
import re
import tempfile
from pathlib import Path
from unittest.mock import patch
from uuid import uuid4

import requests

from src.asset_pipeline import cache, config
from src.asset_pipeline.api import resolve_asset
from src.asset_pipeline.checks.step12_common import OFFLINE_WAIT_WARN_S, check_result

SECTION = "failures"
_ERROR_SHAPE = re.compile(r"^\w+: ")          # "TipoEccezione: messaggio"
_INVALID_INPUTS = ("", "   ", None, 123, "a" * 300)
_UNUSUAL_INPUTS = ("riga1\nriga2", "\U0001FA91", "caff\u00e8 table")   # strani ma validi
_NO_EFFECT = "step12 nessun effetto"


def _probe() -> str:
    """Descrizione mai vista: non puo' essere in cache."""
    return f"step12 probe {uuid4().hex[:8]} chair"


def _snapshot_results() -> dict:
    """{nome: contenuto} delle voci di cache, per verificare che non cambino."""
    return {path.name: path.read_bytes() for path in cache.RESULTS_DIR.glob("*.json")}


def _verify_mock(shared: dict, description, error_start: str,
                 catalog_score: float | None = None) -> list[str]:
    """Chiama resolve_asset e controlla il mock. I problemi comuni (X6-X8) vanno in shared."""
    result = resolve_asset(description)
    if result.source != "mock" or result.similarity_score != 0.0:
        return [f"atteso mock con score 0.0, ottenuto {result.source} {result.similarity_score}"]

    problems = []
    error = result.metadata.get("error")
    found = result.metadata.get("catalog_score")
    label = ascii(description)[:40]
    if not str(error).startswith(error_start):
        problems.append(f"errore {error!a} invece di {error_start!r}...")
    if catalog_score is not None and not (isinstance(found, float)
                                          and math.isclose(found, catalog_score)):
        problems.append(f"catalog_score {found!r} invece di {catalog_score}")

    if not (isinstance(error, str) and _ERROR_SHAPE.match(error) and isinstance(found, float)
            and isinstance(result.metadata.get("query"), str)):   # X8
        shared["X8"].append(f"{label}: metadata {sorted(result.metadata)}")
    errors, _, _ = check_result(result, str(description), allow_mock=True)   # X7
    shared["X7"].extend(f"{label}: {message}" for message in errors)
    try:   # X6: si guarda il file, perche' cache.get scarta comunque i mock
        entry = cache.RESULTS_DIR / f"{cache.make_key(description)}.json"
    except ValueError:
        return problems
    if entry.exists():
        shared["X6"].append(f"{label}: salvato in {entry.name}")
    return problems


def _record(report, outcomes: list, scenario_id: str, problems: list[str], detail: str) -> None:
    if problems:
        text = "; ".join(problems[:5])
        report.fail(SECTION, scenario_id, text)
        outcomes.append({"id": scenario_id, "result": "errore", "detail": text})
    else:
        report.ok(SECTION, scenario_id, detail)
        outcomes.append({"id": scenario_id, "result": "ok", "detail": detail})


def _scenario(report, outcomes: list, scenario_id: str, action) -> None:
    """action() -> (problemi, dettaglio). Un'eccezione uscita da action e' un errore."""
    try:
        problems, detail = action()
    except Exception as exc:  # noqa: BLE001 - e' proprio cio' che il test cerca
        problems, detail = [f"eccezione non gestita: {type(exc).__name__}: {exc}"], ""
    _record(report, outcomes, scenario_id, problems, detail)


def run(report, args, ctx) -> list[dict]:
    """Esegue la sezione failures. Restituisce gli esiti per il report JSON ("failures")."""
    # import locali: retrieve carica torch, serve solo quando la sezione gira davvero
    from src.asset_pipeline import convert, download, generate, retrieve

    outcomes: list[dict] = []
    shared: dict[str, list[str]] = {"X6": [], "X7": [], "X8": []}
    offline = {"attempts": 0, "waits": []}

    def search_returns(asset_id: str, score: float):
        return patch.object(retrieve, "search", return_value=[(asset_id, score)])

    def x1():
        with patch.object(retrieve, "search", side_effect=RuntimeError("rete assente")):
            problems = _verify_mock(shared, _probe(), "RuntimeError: rete assente")
        return problems, "ricerca fallita -> mock"

    def x2():
        waits: list[float] = []
        # cartella dentro il repository: convert restituisce percorsi relativi alla radice
        with tempfile.TemporaryDirectory(prefix="s12_", dir=config.DATA_DIR) as tmp, \
                search_returns("ArmChair_01", 0.90), \
                patch.object(config, "POLYHAVEN_GLB_DIR", Path(tmp) / "glb"), \
                patch.object(config, "MODELS_DIR", Path(tmp) / "models"), \
                patch.object(requests.Session, "get",
                             side_effect=requests.ConnectionError("rete assente")) as get, \
                patch.object(download.time, "sleep", side_effect=waits.append):
            problems = _verify_mock(shared, _probe(), "ConnectionError", 0.90)
        offline.update(attempts=get.call_count, waits=waits)
        if get.call_count != config.HTTP_ATTEMPTS:
            problems.append(f"{get.call_count} tentativi invece di {config.HTTP_ATTEMPTS}")
        return problems, (f"rete assente -> mock dopo {get.call_count} tentativi, "
                          f"{sum(waits):.1f} s di attesa simulata")

    def x3():
        with search_returns("fake_id", 0.10), \
                patch.object(generate, "from_text",
                             side_effect=RuntimeError("GPU CUDA mancante")):
            problems = _verify_mock(shared, _probe(), "RuntimeError: GPU", 0.10)
        return problems, "GPU assente (simulata) -> mock"

    def x3b():
        with search_returns("fake_id", 0.10):
            problems = _verify_mock(shared, _probe(), "RuntimeError", 0.10)
        return problems, "GPU assente (reale) -> mock"

    def x4():
        missing = config.DATA_DIR / f"step12_missing_{uuid4().hex[:8]}.pt"
        retrieve._runtime.cache_clear()
        try:
            with patch.object(config, "INDEX_PATH", missing):
                problems = _verify_mock(shared, _probe(), "FileNotFoundError")
        finally:
            retrieve._runtime.cache_clear()
        return problems, "indice mancante -> mock"

    def x5():
        problems: list[str] = []
        for value in _INVALID_INPUTS:
            problems += [f"{ascii(value)[:30]}: {p}"
                         for p in _verify_mock(shared, value, "ValueError")]
        # CLIP vero, ma senza download ne' generazione: nessun file scritto
        with patch.object(convert, "from_polyhaven", side_effect=RuntimeError(_NO_EFFECT)), \
                patch.object(generate, "from_text", side_effect=RuntimeError(_NO_EFFECT)):
            for value in _UNUSUAL_INPUTS:
                problems += [f"{ascii(value)[:30]}: {p}" for p in
                             _verify_mock(shared, value, f"RuntimeError: {_NO_EFFECT}")]
        total = len(_INVALID_INPUTS) + len(_UNUSUAL_INPUTS)
        return problems, f"{total} input anomali, nessuna eccezione"

    def x5b():
        ghost = Path("assets_cache/polyhaven/step12_non_esiste.glb")
        with search_returns("fake_id", 0.90), \
                patch.object(convert, "from_polyhaven", return_value=ghost):
            problems = _verify_mock(shared, _probe(), "FileNotFoundError", 0.90)
        return problems, ".glb dichiarato ma assente -> mock"

    before = _snapshot_results()
    previous_level = logging.root.manager.disable
    logging.disable(logging.CRITICAL)   # i traceback dei mock sono attesi
    try:
        _scenario(report, outcomes, "X1", x1)
        _scenario(report, outcomes, "X2", x2)
        wait_s = round(float(sum(offline["waits"])), 1)
        report.info("offline_wait_simulated_s", wait_s)
        if "timing" in ctx:
            ctx["timing"]["offline_wait_simulated_s"] = wait_s
        if wait_s > OFFLINE_WAIT_WARN_S:
            report.warn(SECTION, "X2", f"a rete assente il mock arriva dopo almeno {wait_s} s "
                                       f"({len(offline['waits'])} pause): limite noto")
        _scenario(report, outcomes, "X3", x3)

        import torch   # gia' caricato da retrieve
        if torch.cuda.is_available():
            report.skip(SECTION, "X3b", "GPU CUDA presente")
            outcomes.append({"id": "X3b", "result": "skip", "detail": "GPU CUDA presente"})
        else:
            _scenario(report, outcomes, "X3b", x3b)

        _scenario(report, outcomes, "X4", x4)
        _scenario(report, outcomes, "X5", x5)
        _scenario(report, outcomes, "X5b", x5b)
    finally:
        logging.disable(previous_level)

    after = _snapshot_results()
    changed = sorted(name for name in before.keys() | after.keys()
                     if before.get(name) != after.get(name))
    if changed:
        shared["X6"].append(f"results/ modificata: {', '.join(changed[:5])}")
    _record(report, outcomes, "X6", shared["X6"], f"nessun mock in cache, {len(after)} voci invariate")
    _record(report, outcomes, "X7", shared["X7"], "mock apribile, base a Y=0 e centrato")
    _record(report, outcomes, "X8", shared["X8"], "metadata del mock corretti")
    return outcomes
```

## `src/asset_pipeline/checks/step12_integration.py`
```py
"""Modulo 3 - Passo 12b: integrazione scrivania + lampada con il Modulo 1 (Blender).

resolve_asset -> apply_plan -> render_scene, poi i controlli I1-I8 del report sul grafo
aggiornato e sul .glb esportato. Non modifica nulla del Modulo 1. Nel branch del Modulo 3
serve la sovrapposizione temporanea di src/blender_engine (report passo 12, par. 3):
senza, il test esce con SKIP.

Codici di uscita: 0 tutto ok, 1 almeno un errore, 2 prerequisito mancante.
Scrive data/asset_pipeline/step12_integration_report.json.

Uso (dalla radice del repository):
    uv run python -m src.asset_pipeline.checks.step12_integration
"""
import json
import logging
import struct
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import trimesh

from src.asset_pipeline import config
from src.asset_pipeline.api import resolve_asset
from src.asset_pipeline.checks.step12_common import (PIVOT_TOLERANCE_M, Report, check_result,
                                              git_commit, load_descriptions, write_report)
from src.contracts import Action, SceneActionPlan, SceneGraph, SpatialRelation

DESK_ID, DESK_TEXT = "desk_01", "wooden desk"
LAMP_ID, LAMP_TEXT = "lamp_01", "vintage brass desk lamp"
OBJECTS = ((DESK_ID, DESK_TEXT), (LAMP_ID, LAMP_TEXT))

TAG = "desk_lamp"
OUTPUT_DIR = config.DATA_DIR / "step12_integration"
REPORT_PATH = config.DATA_DIR / "step12_integration_report.json"
BLENDER_ENGINE_DIR = config.REPO_ROOT / "src" / "blender_engine"

MIN_PNG_BYTES = 10 * 1024
SIZE_TOLERANCE_REL = 0.03      # I3: 3% ...
SIZE_TOLERANCE_ABS_M = 0.005   # ... + 5 mm
ON_TOP_TOLERANCE_M = 0.02      # I5
MAX_GAP_M = 0.05               # I8
OLD_NORMALIZED_SIZE_M = 1.0    # I3d: lato lungo imposto dal vecchio Modulo 1

EXIT_OK, EXIT_ERRORS, EXIT_PREREQUISITE = 0, 1, 2


# --- Prerequisiti (se mancano: SKIP)


def _check_environment(report: Report, payload: dict) -> bool:
    """P1 Modulo A presente, P2 Blender presente, P3 cartella corrente = radice."""
    ready = True
    missing = [name for name in ("engine.py", "worker.py")
               if not (BLENDER_ENGINE_DIR / name).is_file()]
    if missing:
        ready = False
        report.skip("prereq", "P1", f"Modulo A assente (manca {', '.join(missing)}): applica la "
                                    "sovrapposizione di src/blender_engine (report, par. 3)")
        report.skip("prereq", "P2", "Blender non verificabile senza engine.py")
    else:
        report.ok("prereq", "P1", "Modulo A presente (engine.py, worker.py)")
        from src.blender_engine.engine import BLENDER_BIN   # esiste solo con il Modulo A vero

        payload["blender_bin"] = BLENDER_BIN
        if Path(BLENDER_BIN).is_file():
            report.ok("prereq", "P2", f"Blender: {BLENDER_BIN}")
        else:
            ready = False
            report.skip("prereq", "P2", f"Blender non trovato: {BLENDER_BIN} - imposta "
                                        '$env:BLENDER_PATH = "<percorso blender.exe>"')

    # render_scene del Modulo 1 usa la cartella corrente come radice dei mesh_path relativi
    if Path.cwd().resolve() == config.REPO_ROOT:
        report.ok("prereq", "P3", "cartella corrente = radice del repository")
    else:
        ready = False
        report.skip("prereq", "P3", f"lancia il test dalla radice: {config.REPO_ROOT}")
    return ready


def _resolve_assets(report: Report, payload: dict) -> dict | None:
    """P4: i due asset non sono mock e passano check_result.

    Restituisce {id: (AssetResult, misure)}, None se uno dei due non e' utilizzabile.
    """
    try:
        intents = {normalized: intent for _, normalized, intent in load_descriptions()}
    except (OSError, ValueError) as exc:
        intents = {}
        report.warn("prereq", "lista", f"test_descriptions.txt non leggibile, intento 'any': {exc}")

    assets, usable = {}, True
    for object_id, text in OBJECTS:
        result = resolve_asset(text)
        errors, warnings, measures = check_result(result, text, intent=intents.get(text, "any"))
        for message in errors:
            report.skip("prereq", "P4", f"{text}: {message}")
        for message in warnings:
            report.warn("prereq", "P4", f"{text}: {message}")
        if errors:
            usable = False
        else:
            report.ok("prereq", "P4", f"{text}: {result.source} {result.mesh_path}")
        assets[object_id] = (result, measures)
        payload["assets"][object_id] = {"description": text, **measures}
    return assets if usable else None


# --- Scena e render


def _build_inputs() -> tuple[SceneGraph, SceneActionPlan]:
    """Grafo vuoto e piano: scrivania, poi lampada appoggiata sopra."""
    graph = SceneGraph(scene_id="step12_desk_lamp", lighting_preset="morning_sun",
                       camera_position=(2.5, -3.0, 1.6), camera_target=(0.0, 0.0, 0.5),
                       camera_focal_mm=35.0)
    plan = SceneActionPlan(actions=[
        Action(op="add_object", object_id=DESK_ID, description=DESK_TEXT),
        Action(op="add_object", object_id=LAMP_ID, description=LAMP_TEXT,
               relations=[SpatialRelation(relation="on_top_of", target_id=DESK_ID)],
               material_preset=None),
    ])
    return graph, plan


def _check_plan(report: Report, graph: SceneGraph, assets: dict) -> bool:
    """apply_plan ha usato i due asset e ha tenuto la relazione on_top_of.

    False solo se manca un oggetto (in quel caso il render non ha senso).
    """
    objects = {obj.id: obj for obj in graph.objects}
    problems = []
    for object_id, (result, _) in assets.items():
        if object_id not in objects:
            problems.append(f"{object_id} assente dal grafo")
        elif objects[object_id].mesh_path != result.mesh_path:
            problems.append(f"{object_id}: mesh_path {objects[object_id].mesh_path!r} invece di "
                            f"{result.mesh_path!r}")
    lamp = objects.get(LAMP_ID)
    if lamp is not None and not any(rel.relation == "on_top_of" and rel.target_id == DESK_ID
                                    for rel in lamp.spatial_relations):
        problems.append(f"{LAMP_ID} senza la relazione on_top_of {DESK_ID}")

    if problems:
        report.fail("integr", "piano", "; ".join(problems))
    else:
        report.ok("integr", "piano", "apply_plan: mesh_path uguali ai due AssetResult, "
                                     f"{LAMP_ID} on_top_of {DESK_ID}")
    return all(object_id in objects for object_id in assets)


def _check_meshes_exist(report: Report, graph: SceneGraph) -> None:
    """I6 (prima del render): senza il file il worker mette un cubo segnaposto in silenzio."""
    missing = [f"{obj.id}: {obj.mesh_path}" for obj in graph.objects
               if not obj.mesh_path or not (config.REPO_ROOT / obj.mesh_path).is_file()]
    if missing:
        report.fail("integr", "I6", f".glb mancanti prima del render: {', '.join(missing)}")
    else:
        report.ok("integr", "I6", "i due .glb esistono prima del render")


def _render(report: Report, render_scene, graph: SceneGraph, payload: dict) -> tuple | None:
    """(grafo aggiornato, png, glb) oppure None, con il motivo gia' registrato.

    Prima cancella l'output della prova precedente: Blender puo' uscire con codice 0 anche
    se worker.py fallisce, e i file vecchi farebbero passare i controlli.
    """
    try:
        for suffix in (".png", ".glb", "_updated.json", "_input.json"):
            (OUTPUT_DIR / f"{TAG}{suffix}").unlink(missing_ok=True)
    except OSError as exc:
        report.fail("integr", "render", f"output precedente non cancellabile ({exc}): "
                                        "chiudi il file e rilancia")
        return None

    output, problem = None, ""
    start = time.perf_counter()
    try:
        output = render_scene(graph, OUTPUT_DIR, TAG)
    except subprocess.CalledProcessError as exc:
        problem = f"Blender terminato con codice {exc.returncode}: vedi il suo output sopra"
    except FileNotFoundError as exc:
        problem = (f"file mancante ({exc.filename}): worker.py e' fallito, vedi l'output di "
                   "Blender sopra")
    except Exception as exc:  # noqa: BLE001 - errore del Modulo 1: va riportato, non propagato
        problem = f"{type(exc).__name__}: {exc}"
    elapsed = time.perf_counter() - start
    payload["render_time_s"] = round(elapsed, 2)

    if problem:
        report.fail("integr", "render", f"{problem} (dopo {elapsed:.1f} s)")
    else:
        report.ok("integr", "render", f"render_scene completato in {elapsed:.1f} s")
    return output


# --- Lettura del .glb esportato (file Y-up: Blender x, y, z = file x, -z, y)


def _node_bounds(scene: trimesh.Scene, object_id: str) -> np.ndarray | None:
    """[[min], [max]] nel mondo, coordinate del file, della geometria di un oggetto.

    Il nome si cerca anche nei nodi genitori: per le mesh con piu' materiali trimesh crea
    nodi figli con un altro nome ("desk_01" -> "desk_2"). None se non si trova nulla.
    """
    parents = scene.graph.transforms.parents
    boxes = []
    for node, box in scene.bounds_corners.items():
        name, visited = node, set()
        while name is not None and name not in visited:
            if str(name).startswith(object_id):
                boxes.append(box)
                break
            visited.add(name)
            name = parents.get(name)
    if not boxes:
        return None
    corners = np.vstack(boxes)
    return np.array([corners.min(axis=0), corners.max(axis=0)])


def _exported_bounds(report: Report, glb: Path) -> dict:
    """{id: bounds oppure None} letti dal .glb esportato da Blender."""
    try:
        scene = trimesh.load(glb, force="scene")
        return {object_id: _node_bounds(scene, object_id) for object_id, _ in OBJECTS}
    except Exception as exc:  # noqa: BLE001 - file assente o illeggibile
        report.warn("integr", "glb", f"{glb.name} non leggibile: {type(exc).__name__}: {exc}")
        return {object_id: None for object_id, _ in OBJECTS}


def _material_names(glb: Path, object_id: str) -> list[str] | None:
    """Nomi dei materiali dell'oggetto nel JSON del .glb; None se non si possono leggere."""
    try:
        data = glb.read_bytes()
        magic = data[:4]
        length, kind = struct.unpack_from("<I4s", data, 12)   # primo blocco del .glb: JSON
        if magic != b"glTF" or kind != b"JSON":
            return None
        gltf = json.loads(data[20:20 + length])
        names = []
        for node in gltf.get("nodes", []):
            if "mesh" in node and str(node.get("name", "")).startswith(object_id):
                for primitive in gltf["meshes"][node["mesh"]]["primitives"]:
                    names.append(gltf["materials"][primitive["material"]]["name"])
    except (OSError, ValueError, KeyError, IndexError, TypeError, struct.error):
        return None
    return names or None


# --- Controlli I1-I5, I7, I8


def _check_outputs(report: Report, png: Path, glb: Path) -> None:
    """I1: render, scena esportata e grafo aggiornato."""
    updated = png.with_name(f"{TAG}_updated.json")
    problems = [f"manca {path.name}" for path in (png, glb, updated) if not path.is_file()]
    if png.is_file() and png.stat().st_size <= MIN_PNG_BYTES:
        problems.append(f"{png.name} pesa {png.stat().st_size} byte (atteso > {MIN_PNG_BYTES})")
    if problems:
        report.fail("integr", "I1", "; ".join(problems))
    else:
        report.ok("integr", "I1", f"{png.name} ({png.stat().st_size // 1024} KB), {glb.name}, "
                                  f"{updated.name}")


def _within(actual: float, expected: float) -> bool:
    return abs(actual - expected) <= SIZE_TOLERANCE_REL * abs(expected) + SIZE_TOLERANCE_ABS_M


def _fmt(values) -> str:
    return "x".join(f"{value:.3f}" for value in values)


def _check_sizes(report: Report, objects: dict, assets: dict, exported: dict,
                 payload: dict) -> None:
    """I2 bbox_size presente, I3 misure reali conservate, I3d diagnosi del riscalamento a 1 m."""
    compared = {}
    for object_id, (_, measures) in assets.items():
        obj = objects.get(object_id)
        if obj is None or obj.bbox_size is None:
            report.fail("integr", "I2", f"{object_id}: bbox_size mancante")
            report.skip("integr", "I3", f"{object_id}: non confrontabile senza bbox_size")
            continue
        report.ok("integr", "I2", f"{object_id}: bbox_size {_fmt(obj.bbox_size)}")
        ex, ey, ez = measures["extents_m"]   # file Y-up: Blender Z = file Y, Blender Y = file Z
        expected = (ex * obj.scale, ez * obj.scale, ey * obj.scale)
        compared[object_id] = (obj.bbox_size, expected)
        payload["measurements"][object_id] = {
            "bbox_size": list(obj.bbox_size), "expected": [round(v, 4) for v in expected],
            "position": list(obj.position)}

    rescaled = len(compared) == len(assets) and all(
        _within(max(actual), OLD_NORMALIZED_SIZE_M)
        and not _within(max(expected), OLD_NORMALIZED_SIZE_M)
        for actual, expected in compared.values())

    for object_id, (actual, expected) in compared.items():
        detail = f"{object_id}: Blender {_fmt(actual)} m, attese {_fmt(expected)} m"
        if all(_within(a, e) for a, e in zip(actual, expected)):
            report.ok("integr", "I3", detail)
            continue
        box = exported.get(object_id)
        if box is not None:   # aiuta a capire se e' sbagliata la geometria o solo bbox_size
            dx, dy, dz = box[1] - box[0]
            detail += f", geometria esportata {_fmt((dx, dz, dy))} m"
        if rescaled:
            detail += " - I3d: il Modulo 1 riscala a 1 m, correzione non applicata"
        report.fail("integr", "I3", detail)


def _check_heights(report: Report, objects: dict) -> None:
    """I4: la lampada e' piu' bassa della scrivania."""
    desk, lamp = objects.get(DESK_ID), objects.get(LAMP_ID)
    if desk is None or lamp is None or desk.bbox_size is None or lamp.bbox_size is None:
        report.skip("integr", "I4", "non verificabile senza le due bbox_size")
        return
    detail = f"lampada {lamp.bbox_size[2]:.3f} m, scrivania {desk.bbox_size[2]:.3f} m"
    if lamp.bbox_size[2] < desk.bbox_size[2]:
        report.ok("integr", "I4", detail)
    else:
        report.warn("integr", "I4", f"la lampada non e' piu' bassa: {detail}")


def _check_placement(report: Report, exported: dict) -> None:
    """I5 lampada sopra la scrivania, I8 distanza tra base e sommita' (geometria esportata)."""
    desk, lamp = exported.get(DESK_ID), exported.get(LAMP_ID)
    if desk is None or lamp is None:
        missing = [object_id for object_id, _ in OBJECTS if exported.get(object_id) is None]
        report.warn("integr", "I5", f"NON VERIFICABILE: nodi non trovati ({', '.join(missing)})")
        report.skip("integr", "I8", "NON VERIFICABILE: stesso motivo di I5")
        return

    gap = float(lamp[0][1] - desk[1][1])                     # Y del file = altezza
    centre_x = float(lamp[0][0] + lamp[1][0]) / 2
    centre_z = float(lamp[0][2] + lamp[1][2]) / 2
    inside = bool(desk[0][0] <= centre_x <= desk[1][0] and desk[0][2] <= centre_z <= desk[1][2])
    detail = (f"base lampada - sommita' scrivania = {gap * 100:+.1f} cm, centro della lampada "
              f"{'dentro' if inside else 'FUORI da'} l'impronta")
    if abs(gap) <= ON_TOP_TOLERANCE_M and inside:
        report.ok("integr", "I5", detail)
    else:
        report.fail("integr", "I5", detail)

    # sotto lo zero si tollera solo il rumore numerico (1 mm)
    if -PIVOT_TOLERANCE_M <= gap <= MAX_GAP_M:
        report.ok("integr", "I8", f"base a {gap * 100:+.1f} cm dalla sommita' della scrivania")
    else:
        problem = "compenetrazione" if gap < 0 else "lampada sospesa"
        report.warn("integr", "I8", f"{problem}: {gap * 100:+.1f} cm (atteso 0-5 cm)")


def _check_lamp_colors(report: Report, glb: Path) -> None:
    """I7: il materiale base del worker non ha coperto i colori per vertice della lampada."""
    names = _material_names(glb, LAMP_ID)
    if names is None:
        report.warn("integr", "I7", "NON VERIFICABILE: materiale della lampada non leggibile")
    elif any(name.split(".")[0] == f"Mat_{LAMP_ID}" for name in names):
        report.warn("integr", "I7", "colori per vertice sovrascritti (punto 2 di cose_da_sistemare)")
    else:
        report.ok("integr", "I7", f"materiale lampada: {', '.join(names)}")


# --- Orchestrazione


def _run(report: Report, payload: dict) -> bool:
    """Esegue il test. False se manca un prerequisito."""
    if not _check_environment(report, payload):
        return False
    assets = _resolve_assets(report, payload)
    if assets is None:
        return False

    from src.blender_engine.api import apply_plan, render_scene   # solo dopo P1

    graph, plan = _build_inputs()
    new_graph = apply_plan(graph, plan, resolve_asset)
    if not _check_plan(report, new_graph, assets):
        return True
    _check_meshes_exist(report, new_graph)

    output = _render(report, render_scene, new_graph, payload)
    if output is None:
        report.skip("integr", "I1-I5", "non eseguiti: render fallito")
        report.skip("integr", "I7-I8", "non eseguiti: render fallito")
        return True

    updated_graph, png, glb = output
    payload["graph"] = updated_graph.model_dump(mode="json")
    payload["png"] = str(png)
    objects = {obj.id: obj for obj in updated_graph.objects}
    exported = _exported_bounds(report, glb)

    _check_outputs(report, png, glb)
    _check_sizes(report, objects, assets, exported, payload)
    _check_heights(report, objects)
    _check_placement(report, exported)
    _check_lamp_colors(report, glb)
    return True


def main() -> int:
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(message)s")
    report = Report()
    payload: dict = {"generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                     "git_commit": git_commit(), "blender_bin": None, "assets": {},
                     "measurements": {}, "render_time_s": None, "png": None, "graph": None}
    print(f"Passo 12b - commit {payload['git_commit']}")

    # niente traceback di api nel terminale: il motivo di un mock e' gia' negli esiti
    api_log = logging.getLogger("src.asset_pipeline.api")

    def no_traceback(record: logging.LogRecord) -> bool:
        return record.exc_info is None

    api_log.addFilter(no_traceback)
    try:
        ready = _run(report, payload)
    except Exception as exc:  # noqa: BLE001 - es. errore in apply_plan del Modulo 1
        ready = True
        report.fail("integr", "eccezione", f"{type(exc).__name__}: {exc}")
    finally:
        api_log.removeFilter(no_traceback)

    if not ready:
        exit_code = EXIT_PREREQUISITE
        print("SKIP: prerequisito mancante, integrazione non eseguita")
    else:
        exit_code = EXIT_ERRORS if report.n_errors else EXIT_OK

    payload.update(checks=report.entries, summary=report.summary(), exit_code=exit_code)
    try:
        write_report(payload, REPORT_PATH)
        print(f"Report JSON: {REPORT_PATH}")
    except OSError as exc:
        print(f"Report JSON non scritto: {exc}")
    if payload["png"] and Path(payload["png"]).is_file():
        print(f"Controlla a occhio il render: {payload['png']}")
    print(f"Integrazione: {report.n_ok} ok, {report.n_errors} errori, "
          f"{report.n_warnings} avvisi")
    return exit_code


if __name__ == "__main__":
    sys.exit(main())
```

## `src/asset_pipeline/checks/step12_run.py`
```py
"""Modulo 3 - Passo 12a: test del Modulo 3 su 30 descrizioni.

Sezioni (sempre in quest'ordine): core (30 file + cache), timing (tempi), failures
(fallimenti simulati). Ogni sezione e' un modulo step12_<nome>.py con una funzione
run(report, args, ctx); se il modulo non c'e' ancora la sezione e' saltata (SKIP).
Scrive data/asset_pipeline/step12_report.json. Codice di uscita 0 se non ci sono errori.

Uso (dalla radice del repository):
    uv run python -m src.asset_pipeline.checks.step12_run
    uv run python -m src.asset_pipeline.checks.step12_run --sections core
    uv run python -m src.asset_pipeline.checks.step12_run --allow-mock --cold-download 0
"""
import argparse
import importlib
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path

from src.asset_pipeline.checks.step12_common import (DESCRIPTIONS_PATH, EXPECTED_COUNT, REPORT_PATH,
                                              Report, env_info, git_commit, load_descriptions,
                                              write_report)

SECTION_ORDER = ("core", "timing", "failures")
log = logging.getLogger(__name__)


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Passo 12a: test del Modulo 3 (30 descrizioni).")
    parser.add_argument("--descriptions", type=Path, default=None, metavar="FILE",
                        help=f"lista `descrizione | intento` (default {DESCRIPTIONS_PATH.name})")
    parser.add_argument("--sections", nargs="+", choices=SECTION_ORDER,
                        default=list(SECTION_ORDER), help="sezioni da eseguire (default: tutte)")
    parser.add_argument("--allow-mock", action="store_true",
                        help="un mock tra le descrizioni diventa un avviso invece di un errore")
    parser.add_argument("--cold-download", type=int, default=2, metavar="N",
                        help="asset Poly Haven da scaricare a freddo nel timing (0 = salta)")
    parser.add_argument("--report", type=Path, default=REPORT_PATH, metavar="PATH",
                        help="report JSON (default data/asset_pipeline/step12_report.json)")
    args = parser.parse_args(argv)
    if args.cold_download < 0:
        parser.error("--cold-download non puo' essere negativo")
    return args


def _load_section(name: str):
    """Modulo step12_<name>, oppure None se non esiste ancora."""
    module_name = f"src.asset_pipeline.checks.step12_{name}"
    try:
        return importlib.import_module(module_name)
    except ModuleNotFoundError as exc:
        if exc.name == module_name:
            return None
        raise


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(message)s")

    custom = args.descriptions is not None
    path = args.descriptions if custom else DESCRIPTIONS_PATH
    try:
        descriptions = load_descriptions(path, expected_count=None if custom else EXPECTED_COUNT)
    except (OSError, ValueError) as exc:
        print(f"Lista delle descrizioni non valida ({path}):\n{exc}")
        return 1

    report = Report()
    ctx: dict = {"descriptions": descriptions}
    payload: dict = {"generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                     "git_commit": git_commit(),
                     "env": env_info(len(descriptions))}
    print(f"Passo 12a - commit {payload['git_commit']}, {len(descriptions)} descrizioni, "
          f"cuda={payload['env']['cuda']}, soglia={payload['env']['threshold']}")

    for name in SECTION_ORDER:
        if name not in args.sections:
            continue
        module = _load_section(name)
        if module is None:
            report.skip(name, "-", f"modulo step12_{name}.py non ancora presente")
            continue
        try:
            payload[name] = module.run(report, args, ctx)
            ctx[name] = payload[name]
        except Exception as exc:  # noqa: BLE001 - una sezione rotta non ferma le altre
            log.exception("sezione %s fallita", name)
            report.fail(name, "eccezione", f"{type(exc).__name__}: {exc}")

    payload["info"] = report.info_data
    payload["summary"] = report.summary()
    try:
        write_report(payload, args.report)
        print(f"Report JSON: {args.report}")
    except OSError as exc:
        print(f"Report JSON non scritto: {exc}")
    print(report.final_line())
    return 0 if report.n_errors == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
```

## `src/asset_pipeline/checks/step12_timing.py`
```py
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
```

## `src/asset_pipeline/config.py`
```py
"""Modulo 3 - Configurazione: percorsi, modello CLIP, soglia e device.

Importare questo file e' leggero: torch viene caricato solo da get_device().
"""
import os
from pathlib import Path

# Percorsi interni (assoluti: non dipendono dalla cartella di lancio)
REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = REPO_ROOT / "data" / "asset_pipeline"   # catalogo, miniature, pesi, indice
CACHE_DIR = REPO_ROOT / "assets_cache"             # .glb pronti

CATALOG_PATH = DATA_DIR / "catalog.json" #file del catalogo da cui prende il dataset di training
THUMBNAILS_DIR = DATA_DIR / "thumbnails"

# Split del dataset (passo 4): 70% va in train
SPLITS_PATH = DATA_DIR / "splits.json" #file che contiene il dataset splittato 
SPLIT_SEED = 42 #split random
VAL_FRACTION = 0.15 #15% dei dati come eval durante il training
TEST_FRACTION = 0.15 #15% dei dati come testing a fine addestramento

# Query di valutazione scritte a mano
EVAL_QUERIES_PATH = Path(__file__).resolve().parent / "inputs" / "eval_queries.json"
EVAL_REVIEW_PATH = DATA_DIR / "eval_review.html"   # pagina per il controllo a occhio
EVAL_CATALOG_FINGERPRINT = "4364a7a1a857eb52"      # catalogo (522 modelli) usato per le query

# API di Poly Haven: richiede uno User-Agent che identifichi il progetto
POLYHAVEN_API_URL = "https://api.polyhaven.com"
USER_AGENT = "ProgettoC4/0.1 (+https://github.com/r-bat05/Progetto-AI-applicata)"
HTTP_TIMEOUT_S = 30
HTTP_ATTEMPTS = 5

# mesh_path del cubo di prova: relativo alla radice, con "/" (vedi contracts.py)
MOCK_MESH_PATH = "mocks/dummy_asset.glb"

# Modello CLIP (open_clip)
CLIP_MODEL_NAME = "ViT-B-32"
CLIP_PRETRAINED = "laion2b_s34b_b79k"

# Indice e valutazione (passo 6)
INDEX_PATH = DATA_DIR / "index.pt"                          # embedding delle miniature
BASELINE_METRICS_PATH = DATA_DIR / "baseline_metrics.json"
EMBED_BATCH_SIZE = 64                                       # immagini o testi per volta
RECALL_KS = (1, 5)

# Fine-tuning (passo 7)
WEIGHTS_PATH = DATA_DIR / "clip_finetuned.pt"   # pesi attivi: se esiste, viene usato
CHECKPOINTS_DIR = DATA_DIR / "checkpoints"      # una cartella per ogni run
FINETUNED_METRICS_PATH = DATA_DIR / "finetuned_metrics.json"
TRAIN_EPOCHS = 20
TRAIN_BATCH_SIZE = 32
TRAIN_LR = 1e-5
TRAIN_WEIGHT_DECAY = 0.01
TRAIN_SEED = 42

# Soglia di confidenza (passo 8): score CLIP minimo per usare Poly Haven invece
# di TripoSR. I due valori li stampa "evaluate --threshold" e valgono solo per i
# pesi indicati dal tag: dopo un nuovo fine-tuning vanno ricalcolati.
THRESHOLD: float | None = 0.253958
THRESHOLD_WEIGHTS_TAG: str | None = "finetuned-5dadb02918aa"
THRESHOLD_METRICS_PATH = DATA_DIR / "threshold_metrics.json"
THRESHOLD_PLOT_PATH = DATA_DIR / "threshold.svg"   # grafico per la relazione


# Risultati per il Membro 4 e la relazione (passo 13): su Git, a differenza di data/
METRICS_EXPORT_PATH = Path(__file__).resolve().parent / "metrics" / "metrics.json"
THRESHOLD_PLOT_EXPORT_PATH = Path(__file__).resolve().parent / "metrics" / "threshold.svg"

# In esecuzione CLIP gira su CPU: la GPU resta a Ollama e Blender
INFERENCE_DEVICE = "cpu"

# Dal catalogo al .glb (passo 9)
MODEL_RESOLUTION = "1k"                        # risoluzione delle texture glTF
MODELS_DIR = DATA_DIR / "models"               # glTF originali scaricati
POLYHAVEN_GLB_DIR = CACHE_DIR / "polyhaven"    # .glb pronti

# Generazione con TripoSR (passo 10)
THIRD_PARTY_DIR = REPO_ROOT / "third_party"                    # repo clonate a mano (non su Git)
TRIPOSR_DIR = Path(os.environ.get("TRIPOSR_DIR", THIRD_PARTY_DIR / "TripoSR"))
GENERATED_GLB_DIR = CACHE_DIR / "triposr"                      # .glb pronti
GENERATED_WORK_DIR = DATA_DIR / "generated"                    # intermedi: image.png, mesh_raw.ply, meta.json
SCENE_OBJECTS_PATH = Path(__file__).resolve().parent / "inputs" / "scene_objects.txt"
MISSING_OBJECTS_PATH = Path(__file__).resolve().parent / "inputs" / "missing_objects.txt"

# Descrizioni che vanno SEMPRE a TripoSR, anche se lo score CLIP supera la soglia: il primo
# risultato del catalogo e' sbagliato (controllato a mano con --filter-missing). Testo come
# nelle scene; il confronto avviene sul testo normalizzato. La soglia (passo 8) non cambia.
FORCE_GENERATE: tuple[str, ...] = (
    "vintage brass desk lamp",   # -> brass_vase_02 (0.2686)
    "wool rug",                  # -> coast_land_rocks_02 (0.2691): nel catalogo non ci sono tappeti
    "computer monitor",          # -> classic_laptop (0.2546): nel catalogo non ci sono monitor
)

# Oggetti piatti: TripoSR parte da una vista frontale e ricostruisce un tappeto come un muro
# verticale (wool rug: 2 m di altezza). Si costruiscono quindi come lastra procedurale, senza
# GPU: nome -> (lunghezza X, spessore Y, larghezza Z) in metri. Il nome e' una chiave di
# TYPICAL_SIZE_M; vale se e' il sostantivo principale della descrizione.
FLAT_OBJECTS_M: dict[str, tuple[float, float, float]] = {
    "rug": (2.0, 0.015, 1.4),
    "carpet": (2.0, 0.015, 1.4),
}
FLAT_DEFAULT_COLOR = (190, 172, 145)             # beige, se la descrizione non nomina un colore
FLAT_COLORS: dict[str, tuple[int, int, int]] = {  # parola nella descrizione -> RGB
    "red": (150, 40, 40), "blue": (50, 80, 150), "green": (60, 120, 70),
    "grey": (140, 140, 140), "gray": (140, 140, 140), "black": (40, 40, 40),
    "white": (235, 235, 230), "brown": (110, 75, 50), "beige": (200, 182, 150),
    "cream": (230, 220, 190), "yellow": (210, 180, 60), "pink": (210, 140, 160),
    "orange": (200, 110, 40), "purple": (110, 60, 130),
}

# Testo -> immagine (SD-Turbo)
SD_MODEL_ID = "stabilityai/sd-turbo"
SD_IMAGE_SIZE = 512
SD_STEPS = 1
SD_GUIDANCE = 0.0
GEN_PROMPT_TEMPLATE = "a single {description}, full object, centered, front view, eye level, plain white background"

# Rimozione dello sfondo (rembg): modello fissato, il predefinito cambia tra versioni
REMBG_MODEL_ID = "u2net"

# Immagine -> mesh (TripoSR)
TRIPOSR_MODEL_ID = "stabilityai/TripoSR"
TRIPOSR_CHUNK_SIZE = 8192
TRIPOSR_MC_RESOLUTION = 256
TRIPOSR_FOREGROUND_RATIO = 0.85
TRIPOSR_YAW_DEG = 180.0          # fronte ruotato di 180 gradi (controllo in Blender su school_backpack)

# Pulizia, pivot e scala della mesh
MESH_MIN_COMPONENT_RATIO = 0.01  # frammenti sotto l'1% delle facce del pezzo principale vengono tolti
GEN_PIVOT_TOLERANCE_M = 1e-3
GEN_SIZE_TOLERANCE = 0.01
DEFAULT_SIZE_M: tuple[str, float] = ("height", 0.5)

# Dimensioni tipiche: parola chiave -> (misura, metri). "height" = altezza (asse Y),
# "longest" = lato piu' lungo (per oggetti piatti o larghi).
TYPICAL_SIZE_M: dict[str, tuple[str, float]] = {
    **{key: ("height", meters) for key, meters in {
        "desk lamp": 0.45, "floor lamp": 1.5, "lamp": 0.45,
        "chair": 0.9, "armchair": 0.85, "office chair": 1.0, "stool": 0.45,
        "sofa": 0.85, "couch": 0.85, "bed": 0.55,
        "desk": 0.75, "table": 0.75, "side table": 0.5, "coffee table": 0.45,
        "bookshelf": 1.8, "shelf": 1.2, "shelves": 1.2, "wardrobe": 2.0,
        "cabinet": 0.9, "drawer": 0.8, "bean bag": 0.7, "backpack": 0.45,
        "plant": 0.6, "vase": 0.35, "mug": 0.10, "cup": 0.10, "bottle": 0.28,
        "monitor": 0.4, "laptop": 0.25, "books": 0.25, "book": 0.25,
        "trash can": 0.5, "basket": 0.4, "candle": 0.12,
    }.items()},
    **{key: ("longest", meters) for key, meters in {
        "rug": 2.0, "carpet": 2.0, "painting": 0.8, "picture frame": 0.3,
        "poster": 0.7, "clock": 0.3, "mirror": 0.8, "keyboard": 0.45,
        "pillow": 0.45, "cushion": 0.45,
    }.items()},
}


def get_device() -> str:
    """Device per training e indicizzazione: cuda, altrimenti mps, altrimenti cpu."""
    import torch  # import locale: e' lento e allo stub non serve

    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"
```

## `src/asset_pipeline/convert.py`
```py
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
```

## `src/asset_pipeline/dataset.py`
```py
"""Modulo 3 - Passo 4: testi, split train/val/test e Dataset PyTorch per CLIP.

Uso (dalla radice del repository, dopo il download del passo 3):
    uv run python -m src.asset_pipeline.dataset            # crea o rilegge splits.json
    uv run python -m src.asset_pipeline.dataset --refresh  # rigenera lo split
"""
import argparse
import json
import random
import re
import sys
from collections.abc import Callable

import torch
from PIL import Image
from torch.utils.data import Dataset

from src.asset_pipeline import config
from src.asset_pipeline.download import load_catalog, thumbnail_path

SPLIT_NAMES = ("train", "val", "test")

# Parole finali del nome che distinguono solo varianti dello stesso asset
VARIANT_QUALIFIERS = {"small", "medium", "large", "tall", "green"}


# --- Testi ------------------------------------------------------------------

def clean_name(name: str) -> str:
    """"CheeseBox_01" -> "cheese box": separa le parole e toglie il numero finale."""
    spaced = re.sub(r"(?<=[a-z])(?=[A-Z])", " ", name.replace("_", " ")).strip()
    without_number = re.sub(r"(\s+\d+)+$", "", spaced)
    return " ".join(without_number.split()).lower()


def clean_description(description: str) -> str:
    """Toglie il testo commerciale ripetuto, che non distingue un asset dall'altro."""
    text = description.replace("\u2011", "-")  # trattino non separabile
    removals = (
        r"[^.]*\bfree to use\b[^.]*\.?",                     # frase sulla licenza
        r"^\s*free\b",                                       # "Free" iniziale
        r"\(\s*cc0\s*\)",
        r"\b(?:4|8|16)k\b",                                  # risoluzione texture
        r"\b(?:photoreal(?:istic)?|photoscanned)\b",
        r"\b(?:3d\s+)?models?\b(?:\s+of\b)?",                # "model", "3D model of"
        r"\b(?:ideal|perfect|great|suited|suitable)\s+(?:for|as)\b[^.]*",  # usi consigliati
    )
    for pattern in removals:
        text = re.sub(pattern, " ", text, flags=re.IGNORECASE)

    # Ripulisce la punteggiatura rimasta orfana dopo le rimozioni
    text = " ".join(text.split())
    text = re.sub(r"\s+([,;:.])", r"\1", text)
    text = re.sub(r"\.{2,}", ".", text)
    text = re.sub(r",\s*[-–—]", ",", text)
    text = re.sub(r"[\s,;:\-–—]+(?=\.|$)", "", text)
    return re.sub(r"^[\s,;:.\-–—]+", "", text)


def build_texts(info: dict) -> list[str]:
    """Testi alternativi di un asset, senza vuoti ne' doppioni.

    Il primo e' quello usato quando la scelta non e' casuale: la descrizione,
    oppure nome + tag se la descrizione manca.
    """
    name = clean_name(info["name"])
    tags = ", ".join(info["tags"])
    article = "an" if name.startswith(("a", "e", "i", "o")) else "a"
    candidates = [
        clean_description(info["description"]),
        f"{name}, {tags}" if tags else "",
        name,
        f"a 3D model of {article} {name}",
    ]
    return list(dict.fromkeys(text for text in candidates if text))


# --- Split ------------------------------------------------------------------

def group_key(name: str) -> str:
    """Chiave comune alle varianti: "Wooden Table 02" e "WoodenTable_01" coincidono."""
    words = clean_name(name).split()
    while len(words) > 1 and words[-1] in VARIANT_QUALIFIERS:
        words.pop()
    # Senza spazi e senza plurale ("rockingchair", "screwdrivers")
    return "".join(words).removesuffix("s")


def group_assets(catalog: dict[str, dict]) -> dict[str, list[str]]:
    """Mappa chiave di gruppo -> ID degli asset che la condividono."""
    groups: dict[str, list[str]] = {}
    for asset_id, info in catalog.items():
        groups.setdefault(group_key(info["name"]), []).append(asset_id)
    return groups


def make_splits(catalog: dict[str, dict]) -> dict[str, list[str]]:
    """Split riproducibile per gruppi: le varianti non si separano mai.

    I gruppi, mescolati con seed fisso, riempiono prima val, poi test; il resto
    va in train. Le quote possono sforare di pochi asset, per tenere i gruppi interi.
    """
    groups = group_assets(catalog)
    keys = sorted(groups)
    random.Random(config.SPLIT_SEED).shuffle(keys)

    n_val = round(len(catalog) * config.VAL_FRACTION)
    n_test = round(len(catalog) * config.TEST_FRACTION)
    splits: dict[str, list[str]] = {name: [] for name in SPLIT_NAMES}
    for key in keys:
        if len(splits["val"]) < n_val:
            target = "val"
        elif len(splits["test"]) < n_test:
            target = "test"
        else:
            target = "train"
        splits[target].extend(groups[key])
    return {name: sorted(ids) for name, ids in splits.items()}


def check_splits(splits: dict[str, list[str]], catalog: dict[str, dict]) -> None:
    """Errore se lo split non copre il catalogo o se un gruppo e' diviso (leakage)."""
    assigned = sorted(asset_id for name in SPLIT_NAMES for asset_id in splits[name])
    if assigned != sorted(catalog):
        raise ValueError(
            f"{config.SPLITS_PATH} non corrisponde al catalogo: rigeneralo con --refresh")

    split_of = {asset_id: name for name in SPLIT_NAMES for asset_id in splits[name]}
    for key, asset_ids in group_assets(catalog).items():
        if len({split_of[asset_id] for asset_id in asset_ids}) > 1:
            raise ValueError(
                f"Leakage: il gruppo '{key}' e' in piu' split. Rigenera con --refresh")


def load_splits(catalog: dict[str, dict],
                refresh: bool = False) -> dict[str, list[str]]:
    """Legge splits.json; lo crea se manca o se refresh=True."""
    if config.SPLITS_PATH.exists() and not refresh:
        data = json.loads(config.SPLITS_PATH.read_text(encoding="utf-8"))
        splits = {name: data[name] for name in SPLIT_NAMES}
        check_splits(splits, catalog)
        return splits

    splits = make_splits(catalog)
    check_splits(splits, catalog)
    config.SPLITS_PATH.parent.mkdir(parents=True, exist_ok=True)
    config.SPLITS_PATH.write_text(
        json.dumps({"seed": config.SPLIT_SEED, **splits}, indent=2), encoding="utf-8")
    return splits


# --- Dataset ----------------------------------------------------------------

class AssetDataset(Dataset):
    """Coppie (miniatura preprocessata, testo). Il testo e' tokenizzato nel training.

    random_text=True: a ogni accesso (quindi a ogni epoca) un testo a caso.
    random_text=False: sempre il primo, per validazione e test ripetibili.
    """

    def __init__(self, catalog: dict[str, dict], asset_ids: list[str],
                 preprocess: Callable[[Image.Image], torch.Tensor],
                 *, random_text: bool) -> None:
        missing = [i for i in asset_ids if not thumbnail_path(i).exists()]
        if missing:
            raise FileNotFoundError(
                f"{len(missing)} miniature mancanti (es. {missing[0]}): "
                "esegui src.asset_pipeline.download")
        self.asset_ids = list(asset_ids)
        self.texts = [build_texts(catalog[asset_id]) for asset_id in self.asset_ids]
        self.preprocess = preprocess
        self.random_text = random_text

    def __len__(self) -> int:
        return len(self.asset_ids)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, str]:
        with Image.open(thumbnail_path(self.asset_ids[index])) as image:
            pixels = self.preprocess(image.convert("RGB"))
        texts = self.texts[index]
        text = random.choice(texts) if self.random_text else texts[0]
        return pixels, text


# --- Controllo manuale ------------------------------------------------------

def main() -> int:
    parser = argparse.ArgumentParser(description="Crea e controlla lo split del dataset.")
    parser.add_argument("--refresh", action="store_true",
                        help="rigenera splits.json anche se esiste")
    args = parser.parse_args()

    catalog = load_catalog()
    splits = load_splits(catalog, refresh=args.refresh)

    print(f"Split salvato in {config.SPLITS_PATH}")
    for name in SPLIT_NAMES:
        share = len(splits[name]) / len(catalog)
        print(f"  {name:<5} {len(splits[name]):>4} asset ({share:.1%})")

    print("\nGruppi di varianti (controlla che abbiano senso):")
    for key, asset_ids in sorted(group_assets(catalog).items()):
        if len(asset_ids) > 1:
            print(f"  {key}: {', '.join(asset_ids)}")

    print("\nTesti di 5 asset del train:")
    for asset_id in random.Random(config.SPLIT_SEED).sample(splits["train"], 5):
        print(f"\n[{asset_id}]")
        for text in build_texts(catalog[asset_id]):
            print(f"  - {text}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
```

## `src/asset_pipeline/docs/cose_da_sistemare_altri_moduli.md`
````md
# Cose da sistemare negli altri moduli

## Membro 1 (Modulo A, Blender): `load_and_normalize_glb` ridimensiona ogni modello a 1 m

**Dove:** branch `feat/modulo-a-blender` (verificato sul commit `e139889`), file `src/blender_engine/worker.py`, funzione `load_and_normalize_glb`.

### Il problema

La funzione porta il lato più lungo di ogni modello importato a `1 m × scale`, qualunque sia la dimensione reale. Una scrivania e una lampada risultano quindi entrambe grandi 1 m e le misure del Modulo 3 vanno perse.

I `.glb` del Modulo C (Poly Haven in `assets_cache/polyhaven/`, TripoSR in `assets_cache/triposr/`) sono già in metri, Y-up nel file, con base a Y=0, origine al centro della base e fronte verso +Z (in Blender, dopo l'import, il fronte è su -Y). L'altezza è già quella reale (Poly Haven) o tipica (TripoSR, per esempio lampada 0,45 m, sedia 0,9 m). **Non vanno ridimensionati.**

Conseguenza sul significato di `scale` (campo di `SceneObject`, `Field(1.0, gt=0)`): dopo la correzione è un **moltiplicatore della dimensione reale** (`1.0` = misura originale, `2.0` = doppia). Coincide con l'uso già presente in `apply_plan` (`transform_object` con `scale_factor` moltiplica `obj.scale`). Non serve cambiare `contracts.py`.

### La modifica (obbligatoria, in un solo punto)

In `load_and_normalize_glb`, **elimina** queste righe (dal commento fino alla parentesi che chiude l'`if`):

```python
    # Normalizza la dimensione massima a 1.0 m * scale_factor e mette il pivot alla base (bottom-center)
    min_v, max_v = get_world_bbox(obj)
    size = max_v - min_v
    max_dim = max(size.x, size.y, size.z)
    if max_dim > 1e-6:
        norm_factor = scale_factor / max_dim
        obj.scale = (
            obj.scale.x * norm_factor,
            obj.scale.y * norm_factor,
            obj.scale.z * norm_factor,
        )
```

e **mettici al loro posto**:

```python
    # Il .glb del Modulo C e' gia' in metri: si applica solo il moltiplicatore richiesto
    # (scale = 1.0 -> dimensioni reali dell'oggetto) e poi si ricentra il pivot alla base.
    obj.scale = tuple(v * scale_factor for v in obj.scale)
```

**Non toccare** le righe che seguono (`min_v, max_v = get_world_bbox(obj)`, il calcolo di `cx`, `cy`, `bz`, lo spostamento di `obj.location`, `transform_apply`): ricentrano il pivot al centro della base dopo la conversione Y-up/Z-up dell'import, e servono ancora. Il risultato per i `.glb` già normalizzati è uno spostamento nullo, per gli altri (per esempio un `.glb` scaricato altrove) il pivot resta corretto.

Il resto del file non cambia. Aggiorna solo il commento nel blocco `RESOCONTO RIASSUNTIVO` in fondo a `worker.py`, che descrive ancora la normalizzazione a 1 m.

### Come verificare (due controlli)

**1. Controllo rapido, senza il Modulo 3.** Da radice del repository:

```
uv run python -m src.blender_engine.test_local
```

Nell'elenco finale `plant_01` è l'unico oggetto che usa un `.glb` (`mocks/dummy_asset.glb`, cubo di 0,3 m); `desk_01` e `lamp_01` partono senza `mesh_path` e sono segnaposto.

| Oggetto | `bbox_size` prima | `bbox_size` dopo la correzione |
|---|---|---|
| `plant_01` (cubo 0,3 m) | `[1.0, 1.0, 1.0]` | `[0.3, 0.3, 0.3]` |
| `desk_01` (segnaposto) | `[1.6, 0.8, 0.75]` | invariato |
| `lamp_01` (segnaposto) | `[0.25, 0.25, 0.4]` | invariato |

**2. Controllo con asset reali** (dopo il passo 12b del Modulo 3). Le dimensioni di `bbox_size` devono coincidere con quelle del file `.glb` dell'asset, tenendo conto dell'asse: file `(x, y, z)` Y-up diventa Blender `(x, z, y)`, cioè `bbox_size = (ex, ez, ey) × scale`. Le dimensioni del file si leggono con:

```
uv run python -c "import trimesh; print(trimesh.load('assets_cache/triposr/<chiave>.glb', force='scene').extents.round(3))"
```

Esempio atteso: una lampada TripoSR alta 0,45 m deve avere `bbox_size[2]` ≈ 0,45 con `scale = 1.0`.

### Effetti collaterali da conoscere

- Se il `.glb` non contiene mesh, la funzione crea un cubo da 1 m e lo restituisce senza applicare `scale_factor`. Resta com'è (caso di errore), ma si noti che non è in metri reali.
- Se `mesh_path` non esiste su disco, `import_or_create_object` mette un cubo segnaposto in silenzio (scrivania 1,6×0,8×0,75, lampada 0,25×0,25×0,4, altro 0,5³). È un fallback del Modulo 1 e non va confuso con un asset reale.
- Dopo la correzione gli oggetti hanno altezze diverse tra loro: le relazioni `on_top_of`, `left_of` ecc. usano già le bbox reali (`get_world_bbox`) e non richiedono modifiche.

### Secondo punto da verificare: colori dei `.glb` di TripoSR

I `.glb` di TripoSR non hanno texture né materiale: hanno solo **colori per vertice**. In `assign_material`, se `material_preset` è `None` e la mesh non ha materiali (`len(obj.data.materials) == 0`), il worker assegna un materiale base (ottone se la descrizione contiene "lamp" o "brass", legno se "desk", "table" o "wood", grigio altrimenti). In quel caso i colori per vertice non vengono usati e l'oggetto appare uniforme.

Cosa controllare (dipende da come l'importer glTF di Blender gestisce una mesh con colori e senza materiale):

1. Importa a mano un `.glb` di TripoSR (per esempio `assets_cache/triposr/vintage_brass_desk_lamp_*.glb`) e stampa `len(obj.data.materials)` e `[a.name for a in obj.data.color_attributes]`.
2. Se `materials == 0` e `color_attributes` non è vuoto, in `assign_material` la mesh viene sovrascritta. Correzione suggerita, prima del ramo "materiale base": se la mesh ha un attributo colore, crea un materiale che lo usa.

```python
def create_vertex_color_material(name: str, attribute_name: str):
    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    nodes, links = mat.node_tree.nodes, mat.node_tree.links
    bsdf = nodes.get("Principled BSDF")
    color_node = nodes.new("ShaderNodeVertexColor")   # nodo "Color Attribute"
    color_node.layer_name = attribute_name
    links.new(color_node.outputs["Color"], bsdf.inputs["Base Color"])
    bsdf.inputs["Roughness"].default_value = 0.6
    return mat
```

e in `assign_material`, subito prima di `desc = spec.get(...)`:

```python
    if len(obj.data.color_attributes) > 0:
        attribute = obj.data.color_attributes[0].name
        obj.data.materials.append(create_vertex_color_material(f"Mat_{spec['id']}_vc", attribute))
        return
```

3. Controllo finale: nel **render** (`.png`), non solo nel viewport, la lampada deve mostrare i suoi colori. I colori di TripoSR risultano già spenti di loro, quindi non aspettarsi tinte vivaci.

Se `materials` è già > 0 dopo l'import, non c'è nulla da cambiare.

### Terzo punto, da verificare: `rotation_deg`

Dopo l'import e `parent_clear`, `import_or_create_object` imposta `obj.rotation_euler`. Se l'oggetto importato è in modalità di rotazione `QUATERNION` (accade con gli oggetti creati dall'importer glTF), l'assegnazione non ha effetto visibile e `rotation_deg` viene ignorato. Controllo: aggiungi `rotation_deg=(0, 0, 90)` a un oggetto con `.glb` e confronta `bbox_size`: con una rotazione di 90° attorno a Z, `x` e `y` devono scambiarsi. Se non si scambiano, imposta `obj.rotation_mode = "XYZ"` subito prima di assegnare `rotation_euler`.

---

## Membro 2 (Modulo B, voce e LLM): stub in `src/voice_agent/api.py`

`uv run python main.py "sposta la lampada a sinistra"` dà `ValidationError` perché lo stub del Modulo 2 (`src/voice_agent/api.py`) usa ancora il vecchio formato di `contracts.py`. Lo stesso file è così anche su `main`. Su una copia temporanea, con questa correzione, funziona:

```python
from ..contracts import Action, SceneActionPlan, SceneGraph, SpatialRelation, VLMFeedback
```

```python
        Action(op="move_relative", object_id="lamp_01",
               relations=[SpatialRelation(relation="left_of", target_id="desk_01")])])
```

Nel branch `feature/moduloB` lo stub è già stato sostituito.
````

## `src/asset_pipeline/docs/modulo3_scaletta.md`
````md
# Modulo 3 (C): retrieval con CLIP e generazione con TripoSR

Guida operativa per scrivere il codice in `src/asset_pipeline/`.

## 0. Obiettivo e regole

Il modulo riceve una descrizione **in inglese** e restituisce un `.glb` pronto per Blender.

```python
# src/asset_pipeline/api.py  (funzione semplice, senza self)
from src.contracts import AssetResult

def resolve_asset(description: str) -> AssetResult: ...
```

Flusso:

```
descrizione -> cache? -> ricerca CLIP -> score >= soglia? -> Poly Haven -> .glb
                                             | no
                                             v
                                   immagine -> TripoSR -> .glb
        (se qualcosa fallisce -> cubo mock, senza eccezioni)
```

Regole da `contracts.py`:

| Campo | Regola |
|---|---|
| `mesh_path` | relativo alla radice del repository, con `/` |
| `source` | `polyhaven_clip`, `triposr` oppure `mock` |
| `similarity_score` | miglior score nel catalogo, anche se usi TripoSR (`0.0` per il mock) |
| `.glb` | metri, Y-up nel file, fronte verso +Z, origine al centro della base |

Non modificare `contracts.py`, `interfaces.py` o le cartelle degli altri.

## 1. Struttura

```
src/asset_pipeline/
├── __init__.py
├── api.py          # resolve_asset(): solo orchestrazione
├── config.py       # percorsi, modello, soglia, device
├── download.py     # catalogo, miniature, modelli
├── dataset.py      # testi, split, Dataset PyTorch
├── train.py        # fine-tuning
├── evaluate.py     # Recall@K, metriche, soglia
├── retrieve.py     # indice di embedding e ricerca
├── convert.py      # export e normalizzazione .glb
├── generate.py     # testo -> immagine -> TripoSR: API e CLI
├── generate_common.py    # chiavi, percorsi, prompt, dimensioni
├── generate_mesh.py      # orientamento, pulizia, scala, pivot, export
├── generate_gpu.py       # SD-Turbo, rembg, TripoSR, pipeline
├── generate_selftest.py  # controlli senza GPU
└── cache.py
data/asset_pipeline/    # catalogo, miniature, pesi, indice (non su Git)
assets_cache/           # .glb pronti (non su Git)
```

## 2. Passi

### Passo 1: setup (giorno 1)

- [ ] `uv add torch open_clip_torch pillow numpy requests trimesh` (avvisa il gruppo: `pyproject.toml` è condiviso).
- [ ] Aggiungi `data/` e `assets_cache/` a `.gitignore`.
- [ ] In `config.py` scegli il device: `cuda`, altrimenti `mps`, altrimenti `cpu`.
- [ ] Crea `mocks/dummy_asset.glb`, se non c'è già:

```python
import trimesh
box = trimesh.creation.box(extents=(0.3, 0.3, 0.3))
box.apply_translation((0, 0.15, 0))   # base a Y=0
box.export("mocks/dummy_asset.glb")
```

### Passo 2: stub di `resolve_asset` (giorno 1)

Serve subito agli altri per integrare.

```python
def resolve_asset(description: str) -> AssetResult:
    return AssetResult(mesh_path="mocks/dummy_asset.glb",
                       source="mock", similarity_score=0.0)
```

- [ ] Fai il commit: il `main.py` del gruppo può già chiamarlo.

### Passo 3: download del catalogo (`download.py`)

- [ ] `GET https://api.polyhaven.com/assets?type=models` con un `User-Agent` tuo (es. `ProgettoC4/0.1`).
- [ ] Salva la risposta in `catalog.json`, così l'esperimento è riproducibile.
- [ ] Per ogni asset salva `name`, `description`, `tags`, `category`, `dimensions`, `thumbnail_url`.
- [ ] Scarica le miniature e convertile in RGB (se trasparenti, su sfondo bianco).
- [ ] Salta i file già scaricati, usa timeout e qualche tentativo ripetuto.
- [ ] Cita Poly Haven nel README.

**Fatto quando:** hai circa 520 modelli, ognuno con miniatura e testo. Controlla a mano una risposta: l'unità di `dimensions` dovrebbe essere il millimetro.

### Passo 4: dataset e split (`dataset.py`)

- [ ] Crea più testi per asset: nome; nome + tag; descrizione; "a 3D model of a {name}".
- [ ] Togli dalle descrizioni le parole ripetitive ("Free", "8K", "model of"): non aiutano a distinguere.
- [ ] Split 70/15/15 con seed fisso, salvato in `splits.json`.
- [ ] Tieni le varianti (`chair_01`, `chair_02`) nello **stesso** split, per evitare leakage.
- [ ] A ogni epoca scegli a caso uno dei testi dell'asset.

### Passo 5: query di valutazione (prima del training)

- [ ] Scrivi 50-100 query a mano in `eval_queries.json`, senza copiare i nomi.

```json
{"query": "small round wooden side table", "relevant_ids": ["..."]}
```

- [ ] Ammetti più risposte corrette per query.
- [ ] Prepara anche 30-40 oggetti **assenti** dal catalogo (servono per la soglia).
- [ ] Dividi queste query in due gruppi: validazione (per le scelte) e test (solo per i numeri finali).

### Passo 6: baseline zero-shot (`retrieve.py`, `evaluate.py`)

```python
import open_clip, torch
model, _, preprocess = open_clip.create_model_and_transforms(
    "ViT-B-32", pretrained="laion2b_s34b_b79k")
tokenizer = open_clip.get_tokenizer("ViT-B-32")
model.eval()

with torch.no_grad():
    img = model.encode_image(batch_images)
    img = img / img.norm(dim=-1, keepdim=True)
    txt = model.encode_text(tokenizer([query]))
    txt = txt / txt.norm(dim=-1, keepdim=True)
scores = (txt @ img.T).squeeze(0)
```

- [ ] Salva `index.pt`: ID, embedding delle miniature, nome del modello.
- [ ] Calcola Recall@1 e Recall@5 sugli asset di test e sulle query a mano.
- [ ] Per Recall@K conta un successo se **almeno uno** dei `relevant_ids` è nei primi K.

**Fatto quando:** i numeri della baseline sono salvati su file.

Il modello è CLIP ViT-B/32, con i pesi `laion2b_s34b_b79k`, caricato tramite la libreria `open_clip` (`config.CLIP_MODEL_NAME` e `config.CLIP_PRETRAINED`).

**Architettura**: CLIP ha due encoder, uno per le immagini (un Vision Transformer, ViT-B/32) e uno per il testo (un Transformer). Hanno addestramento contrastivo, quindi mettono immagini e testi nello stesso spazio di embedding.
**Origine dei pesi**: CLIP è stato introdotto da OpenAI. I pesi `laion2b_s34b_b79k` sono una versione open-source (OpenCLIP) addestrata dal progetto LAION su circa 2 miliardi di coppie immagine-testo.
**Cosa fa nel passo 6**: non "descrive" né "riconosce" le immagini. Ogni miniatura e ogni testo diventano un vettore normalizzato, e lo score è la similarità coseno tra il vettore del testo e quello della miniatura. Il Recall@K conta quante query hanno un asset corretto tra i primi K risultati.

Non è Claude né un modello di Ollama: è un modello separato, che gira in locale sulla CPU (`INFERENCE_DEVICE = "cpu"`).

### Passo 7: fine-tuning (`train.py`)

- [ ] Congela tutto, poi sblocca `model.visual.proj`, `model.text_projection` e `model.logit_scale`.
- [ ] Usa la InfoNCE simmetrica:

```python
logits = model.logit_scale.exp() * img @ txt.T   # img, txt normalizzati
labels = torch.arange(len(img), device=logits.device)
loss = (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels)) / 2
```

- [ ] Punto di partenza: AdamW, learning rate `1e-5`, batch 32-64, 10-20 epoche. Sono valori da regolare in validazione.
- [ ] Salva un checkpoint a ogni epoca (su Drive se usi Colab).
- [ ] Tieni il modello con il miglior Recall@5 di validazione.
- [ ] Registra le curve di loss (train e validazione).
- [ ] Facoltativo: prova a sbloccare anche l'ultimo blocco dei due encoder e confronta.
- [ ] **Ricrea `index.pt`** con i nuovi pesi.

Se non migliora, riporta il risultato e analizza gli errori: è un esito valido.

**Cosa è stato fatto nel passo 7**

Si parte da CLIP ViT-B/32 zero-shot (`laion2b_s34b_b79k`) e si addestrano solo `visual.proj`, `text_projection` e `logit_scale` (655.361 parametri), sui 366 asset di train. La loss è la InfoNCE simmetrica; le varianti dello stesso oggetto presenti nel batch non vengono usate come negativi l'una dell'altra. Parametri: AdamW, learning rate `1e-5`, weight decay 0,01 (solo sulle matrici), batch 32, 20 epoche, seed 42, su CPU. A ogni epoca ogni asset usa uno dei suoi testi, scelto a caso.

L'epoca migliore è scelta solo sulla validazione, con la media del Recall@5 tra le query scritte a mano e i gruppi di varianti: vince l'**epoca 8**. La loss di validazione scende da 0,193 a 0,141 in 20 epoche, ma dopo l'epoca 8 il Recall@5 sulle query cala da 92% a 88%. I nuovi pesi sono salvati in `clip_finetuned.pt` e `index.pt` è stato ricreato su 522 asset.

| Split | Testi | n | Baseline R@1 / R@5 | Fine-tuned R@1 / R@5 |
|---|---|---|---|---|
| val | assets | 78 | 71,8 / 92,3 | 73,1 / 96,2 |
| val | groups | 78 | 75,6 / 93,6 | 76,9 / 97,4 |
| val | queries | 50 | 78,0 / 92,0 | 78,0 / 92,0 |
| test | assets | 78 | 56,4 / 85,9 | 61,5 / 85,9 |
| test | groups | 78 | 60,3 / 89,7 | 70,5 / 89,7 |
| test | queries | 50 | 78,0 / 90,0 | 84,0 / 90,0 |

Sul test il Recall@1 migliora (assets +5,1, groups +10,3, queries +6,0 punti), mentre il Recall@5 resta invariato.

**Limiti:** in validazione il guadagno è piccolo (3 asset in più nel Recall@5 dei gruppi) e nullo sulle query scritte a mano. Non sono stati provati altri learning rate né lo sblocco dell'ultimo blocco (`--last-block`). Le query cercano in tutto il catalogo, quindi alcune risposte corrette sono asset visti in training.

**File:** `train.py` (nuovo); aggiornati `retrieve.py` (caricamento dei pesi fine-tuned), `evaluate.py` (`--finetuned`) e `config.py`. 

#### File non su github, per non rifare il training
clip_finetuned.pt e catalog.json $\rightarrow$ da mettere in data\asset_pipeline\

Ancora meglio allegare cartella data/asset_pipeline



### Passo 8: soglia di confidenza (`evaluate.py`)

- [ ] Con il modello finale calcola lo score top-1 per query presenti e assenti (gruppo di validazione).
- [ ] Scegli la soglia che separa meglio i due gruppi, per esempio massimizzando la balanced accuracy.
- [ ] Salvala in `config.py` e misura l'errore sul gruppo di test.

Le due distribuzioni si sovrapporranno: mostra il grafico nella relazione.

**Cosa è stato fatto nel passo 8**

Si usa CLIP fine-tuned (epoca 8) e si prende lo score top-1 di ogni query scritta a mano, calcolato con `retrieve.search`, lo stesso percorso di `resolve_asset` (`index.pt`, CPU). Ogni split contiene 50 query con almeno un asset corretto e 20 query di oggetti assenti dal catalogo. La regola è: se lo score è maggiore o uguale alla soglia si usa Poly Haven, altrimenti TripoSR.

La soglia è scelta solo sulla validazione, massimizzando la balanced accuracy tra query presenti e assenti. I candidati sono i punti medi tra score consecutivi; a parità vince l'intervallo più largo, poi la soglia più alta. La soglia scelta è **0,2540** (0,253958) e il test serve solo a misurare l'errore.

| Split | Presenti accettate | Assenti rifiutate | Balanced acc. | Errore | AUC | Top-1 corretto tra le accettate |
|---|---|---|---|---|---|---|
| val | 92,0 | 100,0 | 96,0 | 5,7 | 0,970 | 82,6 |
| test | 90,0 | 95,0 | 92,5 | 8,6 | 0,983 | 82,2 |

Sul test la balanced accuracy è 92,5%, con 1 oggetto assente accettato per errore ("wall-mounted dry erase whiteboard" → `projector_screen`, 0,2596) e 5 query presenti rifiutate. La distribuzione degli score dei due gruppi è mostrata in `threshold.svg`.
 
**Limiti:** ogni split ha solo 20 query assenti, quindi un singolo errore sposta quella percentuale di 5 punti. La soglia è calibrata su query descrittive e va ricontrollata con le descrizioni prodotte dal Modulo 2. Vale solo per i pesi con cui è stata calcolata: dopo un nuovo fine-tuning va rifatta. La soglia dice se nel catalogo c'è qualcosa di simile, non se il primo risultato è quello giusto: tra le query presenti accettate il 17,4% (val) e il 17,8% (test) punta a un asset sbagliato. Cinque dei sei errori sul test sono a meno di 0,014 dalla soglia.

**File:** aggiornati `evaluate.py` (`--threshold`) e `config.py` (`THRESHOLD`, `THRESHOLD_WEIGHTS_TAG`). I numeri e il grafico sono salvati in `threshold_metrics.json` e `threshold.svg`, in `data\asset_pipeline\` (non su Git).

### Passo 9: dal catalogo al `.glb` (`convert.py`)

- [ ] `GET /files/{id}`, scegli glTF a risoluzione `1k`.
- [ ] Scarica il `.gltf` **e tutti i file elencati in `include`**, rispettando i percorsi relativi (rifiuta percorsi assoluti o con `..`).
- [ ] Carica con `trimesh` ed esporta in `.glb`.
- [ ] Normalizza il pivot:

```python
scene = trimesh.load(gltf_path, force="scene")
(min_x, min_y, min_z), (max_x, _, max_z) = scene.bounds
scene.apply_translation((-(min_x + max_x) / 2, -min_y, -(min_z + max_z) / 2))
scene.export(out_path)
```

- [ ] Apri 5-10 risultati in Blender: scala, orientamento, texture, origine. Se `trimesh` perde i materiali, converti con Blender in background.

**Cosa è stato fatto nel passo 9**

`convert.from_polyhaven(asset_id)` chiede a `/files/{id}` il glTF a 1k, scarica il `.gltf` e tutti i file di `include` in `data/asset_pipeline/models/` (con controllo MD5; percorsi assoluti o con `..` rifiutati) e salva il `.glb` in `assets_cache/polyhaven/<id>_1k.glb`, restituendo il percorso relativo. Se il `.glb` esiste già non usa la rete.

A differenza della traccia, trimesh non riesporta il modello: serve solo a misurarlo e controllarlo. Il `.glb` è il glTF originale impacchettato in un unico file, quindi materiali, normali e texture restano identici. Per il pivot si aggiungono due nodi: `<id>_root` nell'origine e `<id>_offset`, che porta il centro della base sull'origine. Prima di salvare, il file viene riaperto per verificare che la base sia a Y=0 e centrata in X e Z.

**Limiti:** l'orientamento del fronte non viene corretto (dipende dal modello originale); un asset con più oggetti viene centrato come gruppo. Le dimensioni del glTF possono differire da quelle del catalogo: in `desk_lamp_arm_01` la larghezza è 0,202 m contro 0,408 m, e il file non contiene scheletri, animazioni o trasformazioni che lo spieghino. Il collegamento a `resolve_asset` arriva al passo 11.

**File:** `convert.py` (nuovo); aggiornato `config.py`.


### Passo 10: generazione (`generate.py`)

Sviluppa questa parte in un notebook Colab o in un ambiente separato: le dipendenze di TripoSR possono entrare in conflitto con le altre.

- [ ] Testo -> immagine (es. SD-Turbo): `a single {description}, full object, centered, three-quarter view, plain white background`.
- [ ] Rimuovi lo sfondo.
- [ ] Libera la memoria del generatore di immagini prima di caricare TripoSR (circa 6 GB di VRAM).
- [ ] Esegui `python run.py immagine.png --output-dir output/` (controlla con `--help` le opzioni per `.glb` e texture).
- [ ] Correggi l'orientamento (Y-up, fronte +Z), verificandolo in Blender.
- [ ] **Scala la mesh**: crea una tabella di altezze tipiche in metri (`lamp: 0.45`, `chair: 0.9`, ...), con un valore di default.
- [ ] Applica la stessa normalizzazione del pivot del passo 9.
- [ ] Pre-genera gli oggetti mancanti delle 30 scene e copiali in `assets_cache/`.

**Da decidere:** se sul PC della demo non c'è GPU, la generazione dal vivo non è garantita. Prepara la cache in anticipo.

**Cosa è stato fatto nel passo 10**

`generate.from_text(description)` genera un `.glb` in `assets_cache/triposr/<chiave>.glb` con la catena SD-Turbo (immagine 512×512, 1 passo) → rembg (`u2net`) → TripoSR (marching cubes a risoluzione 256, colori per vertice). La mesh grezza viene poi normalizzata: pulizia dei frammenti staccati, orientamento da Z-up a Y-up con correzione del fronte (`TRIPOSR_YAW_DEG = 180`), scala dalla tabella delle altezze tipiche (`TYPICAL_SIZE_M`), pivot con la base a Y=0 e centrata in X e Z. Il `.glb` viene riaperto e controllato prima di essere salvato. La descrizione viene normalizzata prima di calcolare chiave e seed (minuscole, senza articolo iniziale né punteggiatura finale): `bean bag`, `a bean bag` e `The Bean Bag.` danno lo stesso `.glb`. Per la scala conta il sostantivo principale: si guarda la parte prima della prima preposizione e vince l'ultima parola della tabella (`a book on a table` → libro, `a table lamp` → lampada). Se è già in cache, `from_text` risponde senza importare torch; se serve generare senza GPU o senza dipendenze, solleva `RuntimeError` (il mock è compito di `resolve_asset`, passo 11). Il codice è diviso in `generate.py` (API e riga di comando) e quattro moduli di supporto; `--filter-missing` produce la lista degli oggetti sotto soglia, generati in batch su Colab (T4) e copiati in locale con uno zip.

Sono stati generati 11 oggetti con TripoSR (3 di prova, i 5 sotto soglia e i 3 forzati). Per oggetto servono in media circa 6,2 s: immagine 0,78 s, rimozione sfondo 1,52 s, TripoSR 3,53 s (massimo 4,21 s), normalizzazione 0,35 s, esclusi i caricamenti dei modelli. Il picco di VRAM è 4,15 GB.

Sui 14 oggetti di `scene_objects.txt`, `--filter-missing` ne manda 6 a Poly Haven e 8 a TripoSR (`missing_objects.txt`): 5 sotto soglia e 3 forzati con `config.FORCE_GENERATE`.

Controllo in Blender su 3 asset (tazza, zaino, pianta): base a Y=0, origine al centro e altezza da tabella corrette in tutti e tre. Il fronte dello zaino risultava ruotato di 180°, da cui la correzione dello yaw (i `.glb` sono stati ricalcolati dalle mesh grezze). I colori per vertice sono visibili ma spenti. La tazza ha un'inclinazione nella mesh e fori sul retro; nella pianta il vaso è collassato in un sottovaso basso. Sui 3 oggetti forzati: la lampada non ha difetti evidenti; il monitor ha lo schermo staccato dal supporto; il tappeto è stato ricostruito come un angolo verticale alto 2 m (estensioni 1,79 × 2,00 × 1,63 m), da cui la lastra procedurale descritta nei limiti.

**Limiti:** il lato non visibile è ricostruito a stima (fori e superfici rumorose, soprattutto su oggetti con interni come le tazze); i colori sono per vertice, non texture, e risultano spenti; l'orientamento del fronte dipende dall'immagine generata e lo yaw è un valore unico per tutti gli oggetti; la scala viene dalla tabella delle altezze tipiche, con default 0,5 m per gli oggetti non elencati; senza GPU la generazione dal vivo non è garantita e la cache va preparata in anticipo; proporzioni interne errate (vasi, parti sottili) non sono correggibili da codice; con descrizioni brevi la soglia lascia passare anche asset sbagliati: su 9 oggetti accettati, "vintage brass desk lamp" punta a `brass_vase_02` (0,2686), "wool rug" a `coast_land_rocks_02` (0,2691) e "computer monitor" a `classic_laptop` (0,2546, a 0,0006 dalla soglia), e tra i nomi del catalogo non compaiono tappeti né monitor. Questi tre sono in `config.FORCE_GENERATE` e vanno sempre a TripoSR; la soglia (passo 8) non è cambiata. La lista è fatta a mano: va ricontrollata, guardando l'asset più vicino nella tabella di `--filter-missing`, sulle descrizioni del benchmark. TripoSR parte da una vista frontale e ricostruisce i tappeti come muri verticali, quindi `rug` e `carpet` (`config.FLAT_OBJECTS_M`) si costruiscono come lastra procedurale di 2,0 × 1,4 × 0,015 m, senza GPU, con il colore preso dalla descrizione (beige se non ce n'è); il monitor, con schermo e supporto staccati, e in generale gli oggetti con parti sottili separate restano un limite non correggibile da codice.

**File:** `generate.py`, `generate_common.py`, `generate_mesh.py`, `generate_gpu.py`, `generate_selftest.py` (nuovi); aggiornati `config.py` (anche `FORCE_GENERATE` e `FLAT_OBJECTS_M`), `.gitignore`, `scene_objects.txt`, `missing_objects.txt`, `prove_terminale.bat`.

### Passo 11: cache e versione finale di `resolve_asset`

```python
def resolve_asset(description: str) -> AssetResult:
    score = 0.0
    try:
        key = cache.make_key(description)   # testo normalizzato + versione modello/soglia
        if hit := cache.get(key):
            return hit
        asset_id, score = retrieve.search(description)[0]
        if score >= config.THRESHOLD:
            path, source = convert.from_polyhaven(asset_id), "polyhaven_clip"
        else:
            path, source = generate.from_text(description), "triposr"
        result = AssetResult(mesh_path=path.as_posix(), source=source,
                             similarity_score=float(score),
                             metadata={"query": description, "nearest_id": asset_id})
        cache.put(key, result)
        return result
    except Exception as exc:
        logging.exception("resolve_asset fallita")
        return AssetResult(mesh_path="mocks/dummy_asset.glb", source="mock",
                           similarity_score=0.0,
                           metadata={"error": str(exc), "catalog_score": float(score)})
```

- I percorsi restituiti da `convert` e `generate` devono essere **relativi**.
- Non salvare mai il mock in cache.
- Normalizza la descrizione con `generate_common.normalize_description` e usa il testo normalizzato per cache, `retrieve.search` e generazione: `--filter-missing` decide su quel testo (senza articolo, come le query con cui è stata calibrata la soglia). Con il testo grezzo le due decisioni possono differire e un oggetto pre-generato non verrebbe trovato.
- `generate.from_text` non richiede la GPU per gli oggetti piatti (`generate_common.flat_slab_for(description)` non è `None`): li costruisce in locale.
- Se `generate_common.is_forced_generate(description)` è vero, vai a TripoSR anche se `score >= config.THRESHOLD` (stessa regola di `--filter-missing`). Anche in quel caso `similarity_score` resta il miglior score del catalogo.
- Carica modello e indice una sola volta. In esecuzione usa la CPU per CLIP, lasciando la GPU a Ollama e Blender.

### Passo 12: test

- [x] Script con 30 descrizioni: ogni file esiste, si riapre con `trimesh`, ha la base a Y=0.
- [x] Seconda chiamata uguale: arriva dalla cache.
- [x] Rete assente o GPU assente: restituisce il mock senza crash.
- [x] Misura i tempi di ricerca, download e generazione.
- [x] Integra con il Modulo 1 usando una scrivania e una lampada.

**Cosa è stato fatto nel passo 12**

**12a (`step12_run`):** 81 ok, 0 errori, 1 avviso. Delle 30 descrizioni, 14 vanno a Poly Haven, 16 a TripoSR (compreso il tappeto, costruito come lastra) e nessuna al mock. Le seconde chiamate arrivano tutte dalla cache (mediana 0,2 ms). I fallimenti simulati e la GPU realmente assente restituiscono il mock senza eccezioni.

Tempi su CPU: avvio a freddo della ricerca 6,26 s, a regime 30,7 ms di mediana (p95 35,6 ms). Il download a freddo di due asset ha richiesto circa 1 s ciascuno. Generazione su T4 (19 `meta.json`): circa 5,9 s per oggetto, picco di VRAM 4,15 GB. L'avviso riguarda la rete assente: per un asset non in cache il mock arriva dopo almeno 30 s di tentativi.

**12b (`step12_integration`):** 17 ok, 0 errori, con Blender 5.3.1 e il Modulo A del commit `85e70f7`, sovrapposto temporaneamente e non unito al branch. Le misure reali sono conservate (scrivania 2,000 × 0,947 × 0,787 m, lampada 0,305 × 0,302 × 0,450 m), la lampada poggia sul piano (scarto 0,0 cm) e mantiene i suoi colori. Render di 15,2 s, controllato a occhio.

**Limiti:** il test verifica file e pivot, non la forma. Il frigorifero generato è inutilizzabile (0,01 × 0,50 × 0,03 m); tostapane, skateboard e bidone hanno dimensioni sospette, non corrette. "wooden desk" restituisce una scrivania di metallo (`metal_office_desk`): lo score misura la somiglianza, non garantisce materiale o oggetto corretti. La rotazione degli asset importati in Blender non è stata provata.

### Passo 13: risultati per il Membro 4 e consegna

- [x] Esporta `metrics.json` (concorda il formato):

```json
{
  "baseline":  {"recall@1": null, "recall@5": null},
  "finetuned": {"recall@1": null, "recall@5": null},
  "loss_curve": [{"epoch": 1, "train": null, "val": null}],
  "threshold": null,
  "examples": [{"query": "", "baseline_top1": "", "finetuned_top1": ""}]
}
```

- [x] Scrivi nel README i comandi `uv run` per download, training e valutazione, e come ottenere i pesi.
- [x] Prepara la tua parte della relazione: dati, split, parametri, risultati, errori, limiti.

**Cosa è stato fatto nel passo 13**

`export_metrics.py` controlla la coerenza dei risultati, scrive `metrics.json` (Recall sulle query di test, curva di loss, soglia, 3 esempi, dettagli) e copia `threshold.svg`. Il README documenta i comandi; pesi, catalogo e `.glb` di TripoSR sono nella Release `modulo3-v1`. La relazione è in `relazione_modulo3.md`. Il formato di `metrics.json` è da confermare con il Membro 4.

## 3. Calendario

| Giorni | Passi | Traguardo |
|---|---|---|
| 1-2 | 1, 2 | stub utilizzabile dal gruppo |
| 3-7 | 3-6, 9 | baseline e primi `.glb` reali |
| 8-14 | 7, 8, 10, 11 | pipeline completa |
| 15-21 | 12, correzioni | supporto al benchmark |
| 22-28 | 13 | consegna e orale |

## 4. Domande per l'orale

- Come funziona CLIP e cosa fa la loss InfoNCE?
- Perché congelare quasi tutto il modello?
- Come hai evitato il leakage tra train e test?
- Come hai scelto la soglia, e quando sbaglia?
- Cosa fa TripoSR e quali sono i suoi limiti (per esempio sul lato non visibile)?

## 5. Come lavorare con Codex

Chiedi **un file alla volta**, allegando `contracts.py` e il passo corrispondente. Esegui e capisci il codice prima di passare al successivo. I frammenti di questa guida sono una traccia non ancora testata.
````

## `src/asset_pipeline/docs/relazione_modulo3.md`
```md
# Modulo 3: recupero e generazione degli asset 3D

Data una descrizione in inglese, il modulo restituisce un `.glb` pronto per Blender (in metri, origine al centro della base). CLIP confronta la descrizione con il catalogo di Poly Haven: se lo score raggiunge la soglia si scarica il modello, altrimenti lo si genera con TripoSR. Gli errori producono un cubo di prova, senza eccezioni, e i risultati validi restano in cache.

## Dati e split

Il catalogo contiene 522 modelli di Poly Haven (CC0), con miniatura, nome, tag e descrizione. Ogni asset ha più testi (descrizione ripulita, nome con tag, nome, "a 3D model of a {name}"). Lo split 366/78/78 (train, validazione, test, seed 42) tiene le varianti dello stesso oggetto nella stessa parte, per evitare leakage.

Abbiamo generato 140 query: validazione e test ne hanno ciascuno 50 con almeno un asset corretto e 20 su oggetti assenti dal catalogo.

## Modello e addestramento

Usiamo CLIP ViT-B/32 (OpenCLIP, pesi `laion2b_s34b_b79k`): lo score è la similarità coseno tra testo e miniatura, cercata su tutti i 522 asset. Il fine-tuning addestra solo le proiezioni di immagine e testo e `logit_scale` (655.361 parametri), con InfoNCE simmetrica in cui le varianti presenti nel batch non fanno da negativi. Parametri: AdamW, learning rate 1e-5, weight decay 0,01 sulle matrici, batch 32, 20 epoche, CPU, un testo casuale per asset a ogni epoca. L'epoca è scelta solo sulla validazione (Recall@5 medio di query e gruppi di varianti, poi Recall@1): la **8**.

![Loss di train e validazione](../metrics/loss_curve.svg)

La loss di validazione scende da 0,193 a 0,141; quella di train è rumorosa perché il testo cambia a ogni epoca. Dopo l'epoca 8 il Recall@5 sulle query cala da 92% a 88% anche se la loss continua a scendere: per questo la scelta si basa sul recall.

## Risultati del retrieval

Recall@1 / Recall@5 in percentuale. *Asset*: la descrizione deve ritrovare il proprio modello; *gruppi*: vale qualsiasi variante; *query*: frasi scritte a mano.

| Split | Testi (n) | Zero-shot | Fine-tuned |
|---|---|---|---|
| val | asset (78) | 71,8 / 92,3 | 73,1 / 96,2 |
| val | gruppi (78) | 75,6 / 93,6 | 76,9 / 97,4 |
| val | query (50) | 78,0 / 92,0 | 78,0 / 92,0 |
| test | asset (78) | 56,4 / 85,9 | 61,5 / 85,9 |
| test | gruppi (78) | 60,3 / 89,7 | 70,5 / 89,7 |
| test | query (50) | 78,0 / 90,0 | **84,0** / 90,0 |

Sul test migliora il Recall@1, non il Recall@5. Con il test esatto di McNemar sul primo risultato, il guadagno è significativo sui gruppi (9 casi guadagnati, 1 perso, p = 0,02), ma non sugli asset (5 e 1, p = 0,22) né sulle query (3 e 0, p = 0,25).

| Query migliorata | Zero-shot | Fine-tuned |
|---|---|---|
| tall seat for a pub counter | `painted_wooden_stool` | `metal_stool_03` |
| rusty metal hospital cot without a mattress | `rusted_hacksaw` | `old_bed_frame` |
| old iron light for a city sidewalk | `security_light` | `street_lamp_02` |

## Soglia di confidenza

La soglia massimizza la balanced accuracy tra query presenti e assenti di validazione: **0,2540**. Il test serve solo a misurare l'errore.

| Split | Presenti accettate | Assenti rifiutate | Balanced acc. | AUC |
|---|---|---|---|---|
| val | 92% | 100% | 96,0% | 0,970 |
| test | 90% | 95% | 92,5% | 0,983 |

![Distribuzione degli score e soglia](../metrics/threshold.svg)

Sul test viene accettato un oggetto assente (lavagna bianca, abbinata a `projector_screen`) e vengono rifiutate 5 query presenti, tutte con il primo risultato corretto. La soglia dice se esiste qualcosa di simile, non se è l'oggetto giusto: circa il 18% delle query accettate punta a un asset sbagliato (per esempio un barile per un estintore).

## Dal catalogo al `.glb` e generazione

I modelli di Poly Haven sono glTF 1k impacchettati senza riesportare la geometria, così restano materiali e texture; due nodi aggiuntivi portano il pivot al centro della base. Per gli assenti: SD-Turbo (un passo, sfondo bianco, vista frontale), rimozione dello sfondo (rembg), TripoSR (risoluzione 256, colori per vertice). La mesh viene pulita, orientata, scalata con una tabella di altezze tipiche e controllata.

TripoSR ricostruiva il tappeto come una parete di 2 m: tappeti e moquette sono quindi lastre procedurali. Inoltre tre oggetti della scena di prova che superavano la soglia con un asset sbagliato (lampada, tappeto, monitor) sono forzati a TripoSR con una lista manuale.

## Test e tempi

Su 30 descrizioni, 14 usano Poly Haven, 16 TripoSR (tappeto incluso) e nessuna il cubo di prova: 81 controlli superati, 0 errori, 1 avviso. L'integrazione con il Modulo 1 in Blender 5.3.1 (scrivania e lampada) supera 17 controlli: misure conservate e lampada appoggiata sul piano.

La ricerca su CPU richiede 6,3 s al primo avvio e poi 31 ms (mediana); la cache risponde in 0,2 ms; un download richiede circa 1 s. Su GPU T4 la generazione richiede circa 5,9 s per oggetto, con un picco di 4,15 GB di VRAM.

## Limiti

- **Valutazione:** poche query (un errore vale 2 punti sulle presenti, 5 sulle assenti); non abbiamo provato altri learning rate né lo sblocco dell'ultimo blocco; la ricerca include gli asset di train.
- **Catalogo:** il fronte dei modelli non viene corretto e le dimensioni possono differire da quelle dichiarate. "wooden desk" restituisce una scrivania di metallo.
- **TripoSR:** il lato nascosto è stimato, i colori sono spenti e le parti sottili possono rompersi. Il frigorifero generato è inutilizzabile; tostapane, skateboard e bidone hanno dimensioni sospette. I test verificano file e pivot, non la forma.
- **Uso:** senza GPU servono oggetti già in cache; senza rete un asset non scaricato diventa il cubo dopo almeno 30 s. La soglia vale solo per i pesi con cui è stata calcolata.
```

## `src/asset_pipeline/docs/report_passo10.md`
````md
# Report operativo - Passo 10: generazione con TripoSR (`generate.py`)

Uso: allegarlo nelle chat di esecuzione. Un blocco (A-D) per chat; dentro un blocco, un punto alla volta.

## 0. Regole di esecuzione (ogni chat)

- Se il link della repo non e' nel messaggio: chiederlo e non eseguire nulla.
- Repo: https://github.com/r-bat05/Progetto-AI-applicata, branch `modulo_3__asset_pipeline`. Se non accessibile: fermarsi e segnalarlo.
- Prima di scrivere codice: chiedere "mandare struttura cartelle del progetto con ls -r, in modo da scriverlo perfettamente." (se non allegato nella chat). Poi chiedere i file aggiornati.
- Consegna: file intero se le modifiche sono sostanziali, altrimenti spezzoni con posizione precisa (dopo quale riga/funzione). Stessi nomi dei file esistenti.
- Stile del repo: docstring di modulo in italiano con "Uso (dalla radice del repository)", `from src.asset_pipeline import config`, import assoluti, `uv run python -m src.asset_pipeline.<modulo>`, apostrofo come `e'` nelle stringhe (console Windows), nessun carattere non ASCII nei `print`.
- Per OGNI punto: oltre al codice completo, consegnare la **soluzione temporanea** indicata, cosi' se la chat si interrompe il punto e' gia' utilizzabile.
- Non modificare: `src/contracts.py`, `src/interfaces.py`, `src/llm_client.py`, `pyproject.toml`, `convert.py`, cartelle degli altri moduli.
- I moduli `generate*.py` NON devono importare: `contracts`, `api`, `retrieve`, `download`, `convert`, `torch`, `diffusers`, `rembg`, `tsr` a livello di modulo (solo dentro le funzioni). Top-level ammessi: stdlib, `numpy`, `trimesh`, `config` e gli altri `generate_*`. Gli helper non importano mai `generate.py`.

## 1. Stato di partenza (da `ls -r`)

- Windows, PowerShell, Python 3.11 (pycache `cpython-311`), uv.
- Radice: `C:\Users\ricca\Desktop\Progetto-AI-applicata`.
- `src/asset_pipeline/`: `__init__.py` (25 B), `api.py` (stub), `config.py`, `convert.py`, `dataset.py`, `download.py`, `evaluate.py`, `eval_queries.json`, `retrieve.py`, `train.py`, `modulo3_scaletta.md`, `prove_terminale.bat`, `cose_da_sistemare_altri_moduli.md`.
- **Non esistono ancora**: `src/asset_pipeline/generate.py`, `assets_cache/triposr/`, `third_party/`, `data/asset_pipeline/generated/`.
- `assets_cache/polyhaven/`: 9 `.glb` (ArmChair_01, ceramic_vase_02, desk_lamp_arm_01, gallinera_chair, metal_office_desk, painted_wooden_shelves, potted_plant_01, Sofa_01, wall_clock).
- `data/asset_pipeline/`: `checkpoints/`, `models/`, `thumbnails/`, `baseline_metrics.json`, `catalog.json`, `clip_finetuned.pt`, `eval_review.html`, `finetuned_metrics.json`, `index.pt`, `splits.json`, `threshold.svg`, `threshold_metrics.json`.
- `mocks/dummy_asset.glb` presente.
- `.gitignore` contiene gia' `/data/` e `/assets_cache/`.
- `config.py` ha gia': `REPO_ROOT`, `DATA_DIR`, `CACHE_DIR`, `THRESHOLD = 0.253958`, `THRESHOLD_WEIGHTS_TAG`, `MOCK_MESH_PATH`, `POLYHAVEN_GLB_DIR`, `get_device()`. Oggi importa solo `pathlib`.
- Funzioni esistenti da usare: `retrieve.search(query, k=1) -> [(asset_id, score)]`.

## 2. Decisioni gia' prese (non rimetterle in discussione)

- Due ambienti: generazione GPU su Colab T4 (o WSL/PC NVIDIA con venv separato); tutto il resto nell'ambiente uv. TripoSR NON si installa in uv (pin `trimesh==4.0.5`, `Pillow==10.1.0`, `transformers==4.35.0`; `torchmcubes` da compilare).
- TripoSR usato via API Python (`tsr.system.TSR`), non via `run.py`.
- `generate.py` (API e CLI) piu' quattro helper `generate_*.py`, con import pesanti lazy (sezione 3).
- Prompt con "front view" (non "three-quarter view"): configurabile in `config.py`.
- Output finale: `assets_cache/triposr/<chiave>.glb`; intermedi in `data/asset_pipeline/generated/<chiave>/`.
- `assets_cache/` resta in `.gitignore`: gli asset pre-generati si condividono con zip su Drive.
- `from_text` sollevera' eccezioni: il fallback sul mock e' del passo 11 (`resolve_asset`).
- Senza GPU: `from_text` serve solo dalla cache; la cache va preparata in anticipo (pre-generazione, P13).

## 3. Layout dei moduli `generate*.py`

| File | Contenuto | Dipende da |
|---|---|---|
| `generate.py` | `generate_batch`, `from_text`, CLI | tutti gli helper |
| `generate_common.py` | chiavi, percorsi, prompt, seed, scrittura atomica, `size_for` | solo `config` |
| `generate_mesh.py` | orientamento, pulizia, scala, pivot, controllo, export (solo CPU) | common |
| `generate_gpu.py` | SD-Turbo, rembg, TripoSR, pipeline a due fasi | common, mesh |
| `generate_selftest.py` | selftest | common, mesh |

Corrispondenza con le sezioni citate in P1-P12: 1 e 2 -> `generate_common.py`; 3 -> `generate_mesh.py`; 4 -> `generate_gpu.py`; 5 e 7 -> `generate.py`; 6 -> `generate_selftest.py`.

Regole: gli helper non importano mai `generate.py` (import circolare); le librerie pesanti si importano solo dentro le funzioni; `from_text` e `generated_path` restano importabili da `generate`.

## 4. Blocchi di consegna

| Blocco | Punti | Risultato |
|---|---|---|
| A | P1-P3 | config pronto, chiavi/prompt/tabella dimensioni, `--dry-run` |
| B | P4-P7 | normalizzazione mesh completa + `--selftest` + `--from-mesh` (tutto provabile senza GPU) |
| C | P8-P12 | catena GPU completa + API `from_text` / `generate_batch` |
| D | P13-P15 | pre-generazione su Colab, controllo Blender, documentazione |

---

## BLOCCO A

### P1 - `config.py` e `.gitignore`

**Da fare**
- `config.py`: aggiungere `import os` accanto a `from pathlib import Path`.
- Aggiungere in fondo (prima di `get_device`) la sezione `# Generazione con TripoSR (passo 10)` con:
  - `THIRD_PARTY_DIR = REPO_ROOT / "third_party"`
  - `TRIPOSR_DIR = Path(os.environ.get("TRIPOSR_DIR", THIRD_PARTY_DIR / "TripoSR"))`
  - `GENERATED_GLB_DIR = CACHE_DIR / "triposr"`
  - `GENERATED_WORK_DIR = DATA_DIR / "generated"`
  - `SCENE_OBJECTS_PATH = Path(__file__).resolve().parent / "scene_objects.txt"` (input: descrizioni delle scene)
  - `MISSING_OBJECTS_PATH = Path(__file__).resolve().parent / "missing_objects.txt"` (output del filtro)
  - `SD_MODEL_ID = "stabilityai/sd-turbo"`, `SD_IMAGE_SIZE = 512`, `SD_STEPS = 1`, `SD_GUIDANCE = 0.0`
  - `GEN_PROMPT_TEMPLATE = "a single {description}, full object, centered, front view, plain white background"`
  - `TRIPOSR_MODEL_ID = "stabilityai/TripoSR"`, `TRIPOSR_CHUNK_SIZE = 8192`, `TRIPOSR_MC_RESOLUTION = 256`, `TRIPOSR_FOREGROUND_RATIO = 0.85`
  - `TRIPOSR_YAW_DEG = 0.0` (correzione del fronte dopo il controllo in Blender)
  - `MESH_MIN_COMPONENT_RATIO = 0.01`
  - `GEN_PIVOT_TOLERANCE_M = 1e-3`, `GEN_SIZE_TOLERANCE = 0.01`
  - `DEFAULT_SIZE_M = ("height", 0.5)`
  - `TYPICAL_SIZE_M: dict[str, tuple[str, float]]` (vedi P3)
- `.gitignore`: aggiungere in fondo `/third_party/`.

**Soluzione temporanea da consegnare**: lo spezzone completo di `config.py` (con `import os` e posizione) + la riga di `.gitignore`.

**Test utente**
```
uv run python -c "from src.asset_pipeline import config; print(config.GENERATED_GLB_DIR, config.TRIPOSR_DIR)"
```

### P2 - Chiavi, percorsi, prompt (sezione 1 di `generate.py`)

**Da fare**
- `normalize_description(text) -> str`: strip, lowercase, spazi multipli -> uno; `ValueError` se vuota o > 200 caratteri.
- `_strip_article(text) -> str`: toglie "a ", "an ", "the " iniziali (evita "a single a wooden desk").
- `make_key(description) -> str`: `<slug>_<sha1[:8]>`; slug = normalizzata con `[^a-z0-9]+` -> `_`, tagliata a 40 caratteri; sha1 sulla descrizione normalizzata.
- `generated_path(description) -> Path`: `config.GENERATED_GLB_DIR / f"{key}.glb"` (assoluto).
- `work_dir(description) -> Path`: `config.GENERATED_WORK_DIR / key`.
- `build_prompt(description) -> str`: `config.GEN_PROMPT_TEMPLATE.format(description=...)` sulla descrizione senza articolo.
- `seed_from_key(key) -> int`: dai primi 8 caratteri hex dello sha1 (deterministico).
- `_relative(path) -> Path`: `path.relative_to(config.REPO_ROOT)`.
- `_write_atomic(path, data: bytes)`: file temporaneo nella stessa cartella + `os.replace`; crea le cartelle (non importare da `download`).

**Soluzione temporanea da consegnare**: `generate.py` **intero** con docstring, import, sezione 1 e un `main()` con solo `--dry-run` (stampa chiave, prompt, seed, percorso `.glb`, percorso lavoro).

**Test utente**
```
uv run python -m src.asset_pipeline.generate --dry-run "a wooden desk lamp" "The Bean Bag"
```
Stesso input due volte -> stessa chiave.

### P3 - Tabella dimensioni tipiche (sezione 2 + `TYPICAL_SIZE_M`)

**Da fare**
- `TYPICAL_SIZE_M` in `config.py`: `parola chiave -> ("height" | "longest", metri)`. Valori di partenza:
  - height: `desk lamp` 0.45, `floor lamp` 1.5, `lamp` 0.45, `chair` 0.9, `armchair` 0.85, `office chair` 1.0, `stool` 0.45, `sofa` 0.85, `couch` 0.85, `bed` 0.55, `desk` 0.75, `table` 0.75, `side table` 0.5, `coffee table` 0.45, `bookshelf` 1.8, `shelf` 1.2, `shelves` 1.2, `wardrobe` 2.0, `cabinet` 0.9, `drawer` 0.8, `bean bag` 0.7, `plant` 0.6, `vase` 0.35, `mug` 0.10, `cup` 0.10, `bottle` 0.28, `monitor` 0.4, `laptop` 0.25, `books` 0.25, `book` 0.25, `trash can` 0.5, `basket` 0.4, `candle` 0.12
  - longest: `rug` 2.0, `carpet` 2.0, `painting` 0.8, `picture frame` 0.3, `poster` 0.7, `clock` 0.3, `mirror` 0.8, `keyboard` 0.45, `pillow` 0.45, `cushion` 0.45
- `size_for(description) -> tuple[str, float]` in `generate.py`: regex `\b<chiave>(?:s|es)?\b` sulla descrizione normalizzata; vince la chiave piu' lunga (ordinare per lunghezza decrescente); nessuna corrispondenza -> `config.DEFAULT_SIZE_M`.
- Estendere `--dry-run` per stampare anche `(modo, metri)`.

**Soluzione temporanea da consegnare**: spezzone `config.py` (tabella) + sezione 2 di `generate.py` + `--dry-run` aggiornato (file intero).

**Test utente**
```
uv run python -m src.asset_pipeline.generate --dry-run "floor lamp" "a side table" "a wool rug" "a strange gadget"
```
Attesi: `floor lamp` 1.5 height, `side table` 0.5 height (non `table`), `rug` 2.0 longest, `gadget` default 0.5 height.

---

## BLOCCO B

### P4 - Orientamento (sezione 3, `_orient`)

**Da fare**
- `_orient(mesh) -> trimesh.Trimesh`: applica a una copia la matrice 4x4 TripoSR (Z-up) -> glTF (Y-up), (x, y, z) -> (-y, z, -x):
  ```
  [[ 0, -1,  0, 0],
   [ 0,  0,  1, 0],
   [-1,  0,  0, 0],
   [ 0,  0,  0, 1]]
  ```
  (equivale a `to_gradio_3d_orientation` di TripoSR: rot. -90 gradi su X, poi +90 gradi su Y).
- Poi rotazione di `config.TRIPOSR_YAW_DEG` gradi attorno a Y (`trimesh.transformations.rotation_matrix`), saltata se 0.
- Non modificare l'oggetto in ingresso.

**Soluzione temporanea da consegnare**: sezione 3a di `generate.py` + CLI minimo `--orient-only MESH OUT.glb` (carica una mesh grezza, orienta, esporta senza scala/pivot) per vedere l'orientamento in Blender.

**Test utente**: `uv run python -m src.asset_pipeline.generate --orient-only mesh_grezza.ply prova_orient.glb` e import in Blender (dopo aver generato una mesh su Colab; fino ad allora basta il selftest di P7).

### P5 - Pulizia e scala (sezione 3, `_clean`, `_scale_to_target`)

**Da fare**
- `_clean(mesh)`: `mesh.split(only_watertight=False)`; tiene i componenti con facce >= `config.MESH_MIN_COMPONENT_RATIO` x facce del componente piu' grande; `trimesh.util.concatenate`; `remove_unreferenced_vertices()`; mantiene i colori per vertice; `ValueError` se non resta geometria.
- `_scale_to_target(mesh, description) -> (mesh, (modo, metri))`: dopo l'orientamento, altezza = estensione Y, "longest" = estensione massima; fattore = metri / misura; `ValueError` se misura < 1e-6; scala uniforme.

**Soluzione temporanea da consegnare**: sezioni 3b di `generate.py` (spezzoni con posizione, subito dopo `_orient`).

**Test utente**: coperto dal selftest di P7.

### P6 - Pivot, export e controllo (sezione 3, `normalize_mesh`, `_check_glb`)

**Da fare**
- `_pivot(mesh)`: traslazione `(-(min_x+max_x)/2, -min_y, -(min_z+max_z)/2)` (stessa formula di `convert.py`).
- `normalize_mesh(mesh, description, out_path) -> dict`: ordine fisso `_clean -> _orient -> _scale_to_target -> _pivot -> export`. Export `.glb` in memoria (`file_type="glb"`), `_check_glb(data, expected)`, poi `_write_atomic`. Restituisce `{"size_mode", "size_m", "extents_m", "faces"}`.
- `_check_glb`: riapre con `trimesh.load(io.BytesIO(data), file_type="glb", force="scene")`; errore se base Y != 0 o centro X/Z != 0 oltre `config.GEN_PIVOT_TOLERANCE_M`, o se la misura obiettivo differisce oltre `config.GEN_SIZE_TOLERANCE`. Nulla viene salvato se il controllo fallisce.
- `from_raw_mesh(mesh_path, description, out_path=None) -> Path`: carica `.ply/.obj/.glb` con `trimesh.load(force="mesh")`, chiama `normalize_mesh`; `out_path` default `generated_path(description)`; restituisce il percorso relativo.

**Soluzione temporanea da consegnare**: sezione 3c di `generate.py` (spezzoni con posizione) + CLI `--from-mesh MESH "descrizione"` (usa `from_raw_mesh`, stampa percorso e dimensioni).

**Test utente**: `uv run python -m src.asset_pipeline.generate --from-mesh mesh_grezza.ply "a bean bag"`.

### P7 - Selftest senza GPU (sezione 6, `selftest`)

**Da fare**
- `selftest() -> bool`: costruisce una mesh sintetica nel sistema di TripoSR (Z-up), asimmetrica: parallelepipedo con estensioni distinte in x, y, z, traslato fuori dall'origine, piu' un frammento minuscolo staccato (deve essere eliminato).
- Controlli stampati uno per uno con `OK/ERRORE`: estensione Y dopo l'orientamento = estensione Z grezza; altezza finale = metri della tabella; base a Y=0; centro X/Z = 0; frammento rimosso; `.glb` riaperto = valori attesi; secondo run con `--force` identico; `size_for` su 4 descrizioni di P3.
- Exit code 1 se un controllo fallisce.
- CLI: `--selftest`.

**Soluzione temporanea da consegnare**: `generate.py` **intero** a fine blocco B (sezioni 1, 2, 3, 6 + CLI con `--dry-run`, `--orient-only`, `--from-mesh`, `--selftest`).

**Test utente**: `uv run python -m src.asset_pipeline.generate --selftest` -> tutti OK; file di prova in cartella temporanea, non in `assets_cache/`.

---

## BLOCCO C

### P8 - Testo -> immagine con SD-Turbo (sezione 4)

**Da fare**
- `_require_cuda()`: `RuntimeError` con messaggio chiaro se `torch.cuda.is_available()` e' False ("TripoSR richiede una GPU CUDA: pre-genera con --file su Colab").
- `_load_sd()`: `diffusers.AutoPipelineForText2Image.from_pretrained(config.SD_MODEL_ID, torch_dtype=torch.float16, variant="fp16").to("cuda")`.
- `_text_to_images(descriptions) -> dict[str, PIL.Image]`: per ogni descrizione `pipe(prompt, num_inference_steps=config.SD_STEPS, guidance_scale=config.SD_GUIDANCE, height/width=config.SD_IMAGE_SIZE, generator=torch.Generator("cuda").manual_seed(seed))`; salva `work_dir/image.png`.
- Un'immagine fallita non ferma le altre (errore registrato per descrizione).

**Soluzione temporanea da consegnare**: sezione 4a di `generate.py` + CLI `--image-only "descrizione"` (salva solo `image.png`, utile per giudicare il prompt su Colab).

**Test utente (Colab)**: `!python -m src.asset_pipeline.generate --image-only "a bean bag"` e controllo a occhio di `data/asset_pipeline/generated/<chiave>/image.png`.

### P9 - Rimozione sfondo (sezione 4)

**Da fare**
- `_add_tsr_path()`: aggiunge `config.TRIPOSR_DIR` a `sys.path` (una volta); `RuntimeError` se la cartella o `tsr/` non esiste ("clona TripoSR in third_party/TripoSR").
- `_preprocess(image, rembg_session) -> PIL.Image`: `tsr.utils.remove_background(image, session)`, `tsr.utils.resize_foreground(image, config.TRIPOSR_FOREGROUND_RATIO)`, composizione su grigio 0.5 (stessa formula di `run.py`: `rgb*alpha + (1-alpha)*0.5`); salva `work_dir/input.png`.
- `rembg.new_session()` creata una volta per batch.

**Soluzione temporanea da consegnare**: sezione 4b + CLI `--image-only` esteso: dopo `image.png` salva anche `input.png`.

**Test utente (Colab)**: `input.png` con oggetto centrato su sfondo grigio.

### P10 - Liberare la memoria (sezione 4)

**Da fare**
- `_free_gpu(*names)`: `gc.collect()` + `torch.cuda.empty_cache()` (+ `torch.cuda.ipc_collect()`), i riferimenti ai modelli vengono azzerati dal chiamante con `del`.
- Struttura del batch a fasi: fase 1 tutte le immagini (SD caricato una volta), `del pipe` + `_free_gpu`; fase 2 TripoSR caricato una volta per tutti gli oggetti.
- Dopo `torch.cuda.OutOfMemoryError` su un oggetto: `_free_gpu`, errore registrato, si passa al successivo.
- Log a console della VRAM usata (`torch.cuda.memory_allocated`) prima/dopo ogni fase.

**Soluzione temporanea da consegnare**: `_free_gpu` + scheletro di `generate_batch` con le due fasi (fase 2 ancora con segnaposto `NotImplementedError` fino a P11), file intero.

### P11 - TripoSR (sezione 4)

**Da fare**
- `_load_triposr()`: `TSR.from_pretrained(config.TRIPOSR_MODEL_ID, config_name="config.yaml", weight_name="model.ckpt")`, `model.renderer.set_chunk_size(config.TRIPOSR_CHUNK_SIZE)`, `.to("cuda")`.
- `_image_to_mesh(model, image) -> trimesh.Trimesh`: `with torch.no_grad(): scene_codes = model([image], device="cuda")`; `model.extract_mesh(scene_codes, True, resolution=config.TRIPOSR_MC_RESOLUTION)[0]` (colori per vertice).
- Salva la mesh grezza in `work_dir/mesh_raw.ply`.
- `meta.json` in `work_dir`: descrizione, prompt, seed, modo/metri, durate (`t_image_s`, `t_triposr_s`, `t_normalize_s`), facce, estensioni finali. Contenuto:

```json
{
  "description": "a bean bag",
  "prompt": "a single bean bag, full object, centered, front view, plain white background",
  "seed": 3326541042,
  "t_image_s": 1.289,
  "t_rembg_s": 1.929,
  "t_triposr_s": 3.932,
  "vram_peak_gb": 4.145,
  "raw_faces": 150563,
  "size_mode": "height",
  "size_m": 0.7,
  "extents_m": [
    0.722828,
    0.7,
    0.429636
  ],
  "faces": 150563,
  "t_normalize_s": 0.337
}
==> data/asset_pipeline/generated/a_ceramic_mug_02e1f73b/meta.json <==
{
  "description": "a ceramic mug",
  "prompt": "a single ceramic mug, full object, centered, front view, plain white background",
  "seed": 48363323,
  "t_image_s": 0.261,
  "t_rembg_s": 1.463,
  "t_triposr_s": 3.25,
  "vram_peak_gb": 4.147,
  "raw_faces": 211512,
  "size_mode": "height",
  "size_m": 0.1,
  "extents_m": [
    0.093486,
    0.1,
    0.093606
  ],
  "faces": 211112,
  "t_normalize_s": 0.472
}
==> data/asset_pipeline/generated/a_rubber_plant_in_a_pot_8b7cd762/meta.json <==
{
  "description": "a rubber plant in a pot",
  "prompt": "a single rubber plant in a pot, full object, centered, front view, plain white background",
  "seed": 2340214626,
  "t_image_s": 0.264,
  "t_rembg_s": 1.335,
  "t_triposr_s": 4.395,
  "vram_peak_gb": 4.148,
  "raw_faces": 239632,
  "size_mode": "height",
  "size_m": 0.6,
  "extents_m": [
    0.562794,
    0.6,
    0.528519
  ],
  "faces": 237517,
  "t_normalize_s": 0.508
}
```


**Soluzione temporanea da consegnare**: sezione 4c di `generate.py` + CLI `--raw-only "descrizione"` (SD -> rembg -> TripoSR -> `mesh_raw.ply`, senza normalizzazione), per scaricare da Colab le mesh grezze e provarle in locale con `--from-mesh`.

**Test utente (Colab)**: `mesh_raw.ply` scaricabile, `meta.json` con i tempi.

### P12 - API: `from_text` e `generate_batch` (sezione 5)

**Da fare**
- `generate_batch(descriptions, force=False) -> dict[str, Path | Exception]`: chiave = descrizione normalizzata; salta quelle gia' in cache (salvo `force`); fasi P10; per ogni oggetto: `_preprocess` -> `_image_to_mesh` -> `normalize_mesh` -> `.glb` in `config.GENERATED_GLB_DIR`; errori per oggetto raccolti, non propagati; restituisce percorsi relativi.
- `from_text(description, force=False) -> Path` (relativo alla radice, come `convert.from_polyhaven`):
  1. `normalize_description` (errore se vuota);
  2. se `generated_path` esiste e non `force` -> restituisce il percorso relativo senza importare torch;
  3. altrimenti `_require_cuda()` e verifica di `diffusers`, `rembg`, `tsr` (`importlib.util.find_spec`), con messaggio che indica cosa manca;
  4. `generate_batch([description], force)`; se l'esito e' un'eccezione la solleva.
- Nessun mock qui; nessun import di `contracts`.
- CLI: positional `descrizioni...`, `--file PATH` (una per riga, ignora righe vuote e `#`, senza duplicati), `--force`.

**Soluzione temporanea da consegnare**: `generate.py` **intero** a fine blocco C (tutte le sezioni 1-7 tranne `--filter-missing`).

**Test utente**
```
# Colab
!python -m src.asset_pipeline.generate "a bean bag" "a ceramic mug" "a rubber plant in a pot"
# locale senza GPU, dopo aver copiato i .glb
uv run python -c "from src.asset_pipeline.generate import from_text; print(from_text('a bean bag'))"
uv run python -c "from src.asset_pipeline.generate import from_text; from_text('a never generated chair')"
```
L'ultima deve sollevare `RuntimeError` con messaggio chiaro, senza crash di import.

---

## BLOCCO D

### P13 - Pre-generazione degli oggetti mancanti (`generate.py` + Colab)

**Da fare**
- File `src/asset_pipeline/scene_objects.txt` (tracciato in Git): una descrizione inglese per riga, `#` per i commenti; l'utente lo riempie con gli oggetti delle 30 scene (dal benchmark del Membro 4 o a mano). Consegnare una versione iniziale con 10-15 esempi plausibili (scrivania, lampada, tappeto, pouf, tazza, pianta, ecc.).
- `filter_missing(input_path, output_path) -> list[str]` + CLI `--filter-missing [FILE]` (default `config.SCENE_OBJECTS_PATH`): per ogni descrizione `retrieve.search(desc, k=1)[0]` (import lazy), confronto con `config.THRESHOLD` (errore chiaro se `None`); stampa tabella `descrizione | asset piu' vicino | score | Poly Haven / TripoSR`; scrive su `config.MISSING_OBJECTS_PATH` solo quelle sotto soglia; stampa quante sono gia' in cache.
- Posizione: `generate.py`, nuova sezione `# --- Strumenti: filter-missing` subito prima della CLI (`retrieve` importato solo dentro la funzione). Gli helper non cambiano.
- Celle Colab da consegnare (testo pronto da incollare):
  1. `!git clone -b modulo_3__asset_pipeline https://github.com/r-bat05/Progetto-AI-applicata.git` + `%cd Progetto-AI-applicata`
  2. `!git clone https://github.com/VAST-AI-Research/TripoSR.git third_party/TripoSR`
  3. `!pip install trimesh pillow numpy omegaconf einops transformers diffusers accelerate rembg onnxruntime huggingface-hub xatlas moderngl` e `!pip install git+https://github.com/tatsy/torchmcubes.git` (senza pin; se compaiono conflitti di versione, consegnare i pin corretti)
  4. caricare `missing_objects.txt` in `src/asset_pipeline/` e lanciare `!python -m src.asset_pipeline.generate --file src/asset_pipeline/missing_objects.txt`
  5. `!zip -r triposr_assets.zip assets_cache/triposr data/asset_pipeline/generated` e download
- Procedura locale: scompattare lo zip nella radice del repo (finiscono in `assets_cache/triposr/` e `data/asset_pipeline/generated/`).

**Soluzione temporanea da consegnare**: `generate.py` **intero** finale + `scene_objects.txt` iniziale + le 5 celle Colab. Se la chat si interrompe prima di `--filter-missing`: consegnare comunque le celle Colab con `--file` su un `missing_objects.txt` scritto a mano.

**Test utente**
```
uv run python -m src.asset_pipeline.generate --filter-missing
```
poi Colab, poi di nuovo in locale `from_text` su ogni riga di `missing_objects.txt` (deve restituire il percorso dalla cache).

### P14 - Controllo in Blender e correzioni

**Da fare (l'utente)**: importare in Blender (File > Import > glTF 2.0) 3 `.glb` da `assets_cache/triposr/` e controllare:
- base sul pavimento, oggetto centrato sull'origine;
- fronte: in Blender il fronte glTF +Z diventa -Y; annotare di quanti gradi e' sfasato;
- dimensioni plausibili rispetto alla tabella;
- colori per vertice visibili (Material Preview);
- fori o parti mancanti sul lato non visibile.

**Da fare (Claude), in base al report dell'utente**
- Fronte sfasato: consegnare il nuovo `TRIPOSR_YAW_DEG` (spezzone `config.py`) e, se serve, un'ulteriore voce nella tabella per oggetti simmetrici.
- Fronte instabile tra oggetti: confronto "front view" vs "three-quarter view" (cambio di `GEN_PROMPT_TEMPLATE`) e relativo spezzone.
- Colori invisibili in Blender: consegnare la correzione di export (materiale PBR bianco esplicito in `normalize_mesh`, file `generate_mesh.py`) oppure la variante con texture (`--bake-texture` di TripoSR, richiede `xatlas` e `moderngl`).
- Dimensioni errate: correzione dei valori in `TYPICAL_SIZE_M`.

**Soluzione temporanea da consegnare**: ogni correzione come spezzone isolato con posizione precisa (`config.py` o il file `generate*.py` interessato), applicabile senza rigenerare tutto il file; dopo la correzione: `--force` sui `.glb` interessati.

### P15 - Documentazione e consegna del passo

**Da fare**
- `prove_terminale.bat`: aggiungere in fondo il blocco `REM passo 10` con: `--dry-run`, `--selftest`, `--from-mesh`, `--filter-missing`, `from_text` dalla cache, test senza GPU (eccezione pulita), note Colab (celle e zip), commenti `REM` in italiano nello stile del file.
- `modulo3_scaletta.md`: paragrafo `**Cosa e' stato fatto nel passo 10**` (stesso formato dei passi 7-9: cosa e' stato fatto, `**Limiti:**`, `**File:**`), con i numeri reali forniti dall'utente: oggetti generati, tempo medio per oggetto (`meta.json`), VRAM, yaw scelto, risultato del controllo in Blender. Limiti da riportare: lato non visibile ricostruito a stima, colori per vertice, orientamento dipendente dall'immagine, scala da tabella, generazione dal vivo non garantita senza GPU.
- `cose_da_sistemare_altri_moduli.md`: voce per il Membro 1: i `.glb` di TripoSR sono in metri, Y-up, base a Y=0, con colori per vertice (non texture), il materiale non va sovrascritto.
- Rimandati al passo 13 (non fare ora): README (comandi `uv run`, Colab, crediti SD-Turbo/TripoSR/Poly Haven e licenze), `metrics.json`.

**Soluzione temporanea da consegnare**: i tre spezzoni separati (uno per file), indipendenti tra loro.

**Contratto verso il passo 11 (da non rompere)**
- `generate.from_text(description: str, force: bool = False) -> Path` relativo alla radice, con `/` dopo `.as_posix()`.
- Solleva eccezioni; non salva mai il mock; non importa `contracts`.
- `config.GENERATED_GLB_DIR` e `generate.generated_path()` riusabili da `cache.py`.

## 5. Checklist finale del passo 10

- [ ] `--dry-run` e `--selftest` OK in locale (Windows, senza GPU)
- [ ] `--from-mesh` su una mesh grezza da Colab: base a Y=0, altezza da tabella
- [ ] 3 oggetti generati su Colab con tempi in `meta.json`
- [ ] `from_text` dalla cache in locale, senza torch
- [ ] `from_text` senza cache e senza GPU: `RuntimeError` pulita
- [ ] `missing_objects.txt` prodotto da `--filter-missing`; tutti gli oggetti pre-generati
- [ ] Controllo in Blender di 3 asset (fronte, scala, colori)
- [ ] `prove_terminale.bat`, scaletta e `cose_da_sistemare_altri_moduli.md` aggiornati
- [ ] Commit: `generate.py`, `generate_common.py`, `generate_mesh.py`, `generate_gpu.py`, `generate_selftest.py`, `config.py`, `.gitignore`, `scene_objects.txt`, `missing_objects.txt`, `prove_terminale.bat`, `modulo3_scaletta.md`, `cose_da_sistemare_altri_moduli.md`
````

## `src/asset_pipeline/download.py`
```py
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
```

## `src/asset_pipeline/evaluate.py`
```py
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
```

## `src/asset_pipeline/export_metrics.py`
```py
"""Modulo 3 - Passo 13: esporta metrics.json per il Membro 4 e per la relazione.

Legge i risultati gia' calcolati (passi 6, 7 e 8), controlla che vengano dallo stesso
catalogo, dagli stessi pesi e dalla stessa soglia e scrive metrics.json in
src/asset_pipeline/ (su Git, a differenza di data/). Accanto copia threshold.svg.
Non ricalcola nulla e non modifica i file in data/.

Formato di metrics.json:
    baseline, finetuned  recall@1 e recall@5 (da 0 a 1) sulle query di test scritte a mano
    loss_curve           loss di train e validazione per epoca (0 = zero-shot)
    threshold            soglia di confidenza di config.py
    examples             query di test in cui il primo risultato passa da sbagliato a
                         giusto ("improved") o da giusto a sbagliato ("worsened")
    details              tutti gli split, metriche della soglia e parametri del training

Uso (dalla radice del repository, dopo evaluate --baseline, --finetuned e --threshold):
    uv run python -m src.asset_pipeline.export_metrics
    uv run python -m src.asset_pipeline.export_metrics --train-log PERCORSO/train_log.json
"""
import argparse
import json
import sys
from pathlib import Path

from src.asset_pipeline import config
from src.asset_pipeline.generate_common import _write_atomic

EVAL_SPLIT = "test"       # numeri finali: mai usato per scegliere epoca o soglia
EVAL_SOURCE = "queries"   # query scritte a mano: l'uso reale
TRAINING_KEYS = ("variant", "lr", "batch_size", "epochs", "seed", "device")


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def check_inputs(baseline: dict, finetuned: dict, threshold: dict, log: dict,
                 best_epoch: int) -> list[str]:
    """Elenco delle incoerenze tra i file (vuoto se si possono esportare)."""
    errors: list[str] = []
    for name, data in (("baseline_metrics", baseline), ("finetuned_metrics", finetuned),
                       ("threshold_metrics", threshold), ("train_log", log)):
        if data["catalog_fingerprint"] != config.EVAL_CATALOG_FINGERPRINT:
            errors.append(f"{name}: catalogo {data['catalog_fingerprint']} invece di "
                          f"{config.EVAL_CATALOG_FINGERPRINT}")

    model = (config.CLIP_MODEL_NAME, config.CLIP_PRETRAINED, config.SPLIT_SEED)
    for name, report in (("baseline_metrics", baseline), ("finetuned_metrics", finetuned)):
        if (report["model_name"], report["pretrained"], report["split_seed"]) != model:
            errors.append(f"{name}: modello o seed dello split diversi da config.py")
    if baseline.get("weights") is not None:   # le prime baseline non hanno il campo
        errors.append("baseline_metrics non e' zero-shot: rifai evaluate --baseline")
    if finetuned["weights"] is None:
        errors.append("finetuned_metrics e' zero-shot: rifai evaluate --finetuned")
    if ((threshold["threshold"], threshold["weights_tag"])
            != (config.THRESHOLD, config.THRESHOLD_WEIGHTS_TAG)):
        errors.append("threshold_metrics non corrisponde a config.py: rifai "
                      "evaluate --threshold e aggiorna config.py")

    history = {entry["epoch"]: entry for entry in log["history"]}
    if sorted(history) != list(range(log["epochs"] + 1)):
        errors.append("train_log: training incompleto")
    # La validazione salvata da evaluate deve coincidere con quella dell'epoca nel log:
    # cosi' si scoprono file rimasti da un'altra run (epoca 0 = zero-shot)
    for name, report, epoch in (("baseline_metrics", baseline, 0),
                                ("finetuned_metrics", finetuned, best_epoch)):
        if epoch not in history or history[epoch]["metrics"] != report["metrics"]["val"]:
            errors.append(f"{name} non corrisponde all'epoca {epoch} del train_log")

    cases = [[(case["text"], case["relevant_ids"])
              for case in report["details"][EVAL_SPLIT][EVAL_SOURCE]]
             for report in (baseline, finetuned)]
    if cases[0] != cases[1]:
        errors.append("query diverse tra baseline e finetuned: rifai le due valutazioni")
    return errors


def changed_examples(baseline_cases: list[dict], finetuned_cases: list[dict]) -> list[dict]:
    """Query in cui il primo risultato cambia esito: prima i miglioramenti."""
    examples = []
    for base, tuned in zip(baseline_cases, finetuned_cases):
        base_top1, tuned_top1 = base["top"][0][0], tuned["top"][0][0]
        tuned_ok = tuned_top1 in base["relevant_ids"]
        if (base_top1 in base["relevant_ids"]) != tuned_ok:
            examples.append({"query": base["text"], "baseline_top1": base_top1,
                             "finetuned_top1": tuned_top1,
                             "outcome": "improved" if tuned_ok else "worsened",
                             "relevant_ids": base["relevant_ids"]})
    return sorted(examples, key=lambda example: example["outcome"])   # ordine stabile


def build_report(baseline: dict, finetuned: dict, threshold: dict, log: dict,
                 best_epoch: int) -> dict:
    """Contenuto di metrics.json. ValueError se i file non sono coerenti."""
    errors = check_inputs(baseline, finetuned, threshold, log, best_epoch)
    if errors:
        raise ValueError("risultati non coerenti:\n  - " + "\n  - ".join(errors))

    def headline(report: dict) -> dict:
        values = report["metrics"][EVAL_SPLIT][EVAL_SOURCE]
        return {f"recall@{k}": values[f"recall@{k}"] for k in config.RECALL_KS}

    baseline_cases = baseline["details"][EVAL_SPLIT][EVAL_SOURCE]
    return {
        "baseline": headline(baseline),
        "finetuned": headline(finetuned),
        "loss_curve": [{key: entry[key] for key in ("epoch", "train", "val")}
                       for entry in log["history"]],
        "threshold": threshold["threshold"],
        "examples": changed_examples(baseline_cases,
                                     finetuned["details"][EVAL_SPLIT][EVAL_SOURCE]),
        "details": {
            "headline": {"split": EVAL_SPLIT, "source": EVAL_SOURCE, "n": len(baseline_cases)},
            "recall": {"baseline": baseline["metrics"], "finetuned": finetuned["metrics"]},
            "threshold_metrics": threshold["metrics"],
            "weights_tag": threshold["weights_tag"],
            "training": {key: log[key] for key in TRAINING_KEYS} | {"best_epoch": best_epoch},
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Esporta metrics.json (passo 13).")
    parser.add_argument("--train-log", type=Path,
                        help="train_log.json della run dei pesi attivi "
                             "(default: checkpoints/<run>/train_log.json)")
    args = parser.parse_args()

    if not config.WEIGHTS_PATH.is_file():
        print(f"Pesi mancanti: {config.WEIGHTS_PATH}")
        return 1
    import torch  # import locali: lenti, servono solo qui
    from src.asset_pipeline.retrieve import weights_tag

    tag = weights_tag()
    if tag != config.THRESHOLD_WEIGHTS_TAG:
        print(f"Pesi attivi {tag}, soglia calcolata per {config.THRESHOLD_WEIGHTS_TAG}: "
              "usa i pesi giusti oppure rifai evaluate --finetuned e --threshold")
        return 1
    weights = torch.load(config.WEIGHTS_PATH, map_location="cpu", weights_only=True)

    paths = {
        "baseline": config.BASELINE_METRICS_PATH,
        "finetuned": config.FINETUNED_METRICS_PATH,
        "threshold": config.THRESHOLD_METRICS_PATH,
        "log": args.train_log or config.CHECKPOINTS_DIR / weights["run"] / "train_log.json",
    }
    missing = [str(path) for path in paths.values() if not path.is_file()]
    if missing:
        print("File mancanti:\n  " + "\n  ".join(missing))
        return 1

    try:
        data = {name: _read_json(path) for name, path in paths.items()}
        if data["log"]["run"] != weights["run"]:
            raise ValueError(f"train_log della run {data['log']['run']}, "
                             f"pesi della run {weights['run']}")
        report = build_report(data["baseline"], data["finetuned"], data["threshold"],
                              data["log"], weights["epoch"])
    except KeyError as exc:
        print(f"Campo mancante in un file dei risultati: {exc}")
        return 1
    except ValueError as exc:   # comprende JSON non valido
        print(exc)
        return 1

    text = json.dumps(report, indent=2, ensure_ascii=False) + "\n"
    _write_atomic(config.METRICS_EXPORT_PATH, text.encode("utf-8"))
    print(f"Scritto {config.METRICS_EXPORT_PATH}")
    if config.THRESHOLD_PLOT_PATH.is_file():
        _write_atomic(config.THRESHOLD_PLOT_EXPORT_PATH,
                      config.THRESHOLD_PLOT_PATH.read_bytes())
        print(f"Copiato {config.THRESHOLD_PLOT_EXPORT_PATH}")
    else:
        print(f"ATTENZIONE: manca {config.THRESHOLD_PLOT_PATH} (rifai evaluate --threshold)")

    for name in ("baseline", "finetuned"):
        print(f"  {name:<10}" + "  ".join(f"{key} {value:.1%}"
                                          for key, value in report[name].items()))
    outcomes = [example["outcome"] for example in report["examples"]]
    print(f"  epoca migliore {weights['epoch']}, soglia {report['threshold']}, esempi: "
          f"{outcomes.count('improved')} migliorati, {outcomes.count('worsened')} peggiorati")
    return 0


if __name__ == "__main__":
    sys.exit(main())
```

## `src/asset_pipeline/generate.py`
```py
"""Modulo 3 - Passo 10: generazione di asset con TripoSR (testo -> immagine -> mesh -> .glb).

Questo file contiene l'API (from_text, generate_batch), lo strumento filter_missing
e la riga di comando.
Il resto e' nei moduli helper, che non importano mai generate:
    generate_common.py    chiavi, percorsi, prompt, scrittura atomica, dimensioni
    generate_mesh.py      orientamento, pulizia, scala, pivot, export (solo CPU)
    generate_gpu.py       SD-Turbo, rembg, TripoSR, pipeline
    generate_selftest.py  controlli senza GPU
I moduli pesanti (torch, diffusers, rembg, tsr) si importano solo dentro le funzioni.

Output finale:  assets_cache/triposr/<chiave>.glb
Intermedi:      data/asset_pipeline/generated/<chiave>/

Uso (dalla radice del repository):
    uv run python -m src.asset_pipeline.generate --dry-run "a wooden desk lamp" "The Bean Bag"
    uv run python -m src.asset_pipeline.generate --orient-only mesh_grezza.ply prova_orient.glb
    uv run python -m src.asset_pipeline.generate --from-mesh mesh_grezza.ply "a bean bag"
    uv run python -m src.asset_pipeline.generate --selftest
    uv run python -m src.asset_pipeline.generate --filter-missing   (serve l'indice CLIP)
    uv run python -m src.asset_pipeline.generate --image-only "a bean bag"   (GPU: Colab)
    uv run python -m src.asset_pipeline.generate --raw-only "a bean bag"     (GPU: Colab)
    uv run python -m src.asset_pipeline.generate "a bean bag" "a ceramic mug"
    uv run python -m src.asset_pipeline.generate --file oggetti.txt --force

La generazione vera richiede una GPU; un asset gia' in cache si ottiene anche senza.
"""
import argparse
import sys
from pathlib import Path

import trimesh

from src.asset_pipeline import config
from src.asset_pipeline.generate_common import (_display_path, _relative, _write_atomic,
                                                build_prompt, flat_slab_for,
                                                generated_path, is_forced_generate, make_key,
                                                normalize_description, seed_from_key,
                                                size_for, work_dir)
from src.asset_pipeline.helper_generate.generate_gpu import (_add_tsr_path, _detach, _load_sd,
                                             _new_rembg_session, _preprocess,
                                             _require_cuda, _run_pipeline,
                                             _text_to_images)
from src.asset_pipeline.helper_generate.generate_mesh import (_from_raw_mesh_info, _orient, build_flat_glb,
                                              from_raw_mesh, normalize_mesh)
from src.asset_pipeline.helper_generate.generate_selftest import selftest

# Nomi pubblici: chi importava da generate continua a funzionare
__all__ = ["build_prompt", "filter_missing", "from_raw_mesh", "from_text", "generate_batch", "generated_path",
           "main", "make_key", "normalize_description", "normalize_mesh", "seed_from_key",
           "selftest", "size_for", "work_dir"]


# --- 1. API: from_text, generate_batch


def generate_batch(descriptions, force: bool = False) -> dict[str, Path | Exception]:
    """Genera i .glb di piu' descrizioni caricando ogni modello una sola volta.

    Restituisce {descrizione normalizzata: percorso relativo del .glb oppure
    Exception}, nell'ordine di ingresso (una descrizione non valida ha come chiave
    il testo originale). Le descrizioni gia' in cache vengono saltate, salvo force.
    RuntimeError se serve generare e mancano GPU o dipendenze.
    """
    results: dict = {}
    pending: list[str] = []
    for text in descriptions:
        try:
            normalized = normalize_description(text)
        except ValueError as exc:
            results[str(text)] = _detach(exc)
            continue
        if normalized in results:                        # duplicato
            continue
        target = generated_path(normalized)
        if target.is_file() and not force:
            results[normalized] = _display_path(target)
            print(f"in cache  : {results[normalized].as_posix()}")
        else:
            results[normalized] = None                   # tiene il posto nell'ordine
            pending.append(normalized)
    # Oggetti piatti (tappeti): lastra procedurale, senza GPU ne' TripoSR
    flat = [text for text in pending if flat_slab_for(text) is not None]
    for text in flat:
        try:
            results[text] = build_flat_glb(text)
            print(f"lastra    : {results[text].as_posix()}  (oggetto piatto, senza TripoSR)")
        except Exception as exc:  # noqa: BLE001 - un errore non ferma gli altri oggetti
            results[text] = _detach(exc)
    gpu_pending = [text for text in pending if text not in flat]
    if gpu_pending:
        results.update(_run_pipeline(gpu_pending))
    return results


def from_text(description: str, force: bool = False) -> Path:
    """Descrizione -> percorso relativo del .glb (come convert.from_polyhaven).

    Se il .glb e' in cache (e non force) risponde senza importare torch. Altrimenti
    genera (gli oggetti piatti, come i tappeti, senza GPU) e in caso di problemi solleva
    un'eccezione: il mock e' compito di resolve_asset (passo 11).
    """
    normalized = normalize_description(description)
    target = generated_path(normalized)
    if target.is_file() and not force:
        return _display_path(target)
    outcome = generate_batch([normalized], force=force)[normalized]
    if isinstance(outcome, Exception):
        raise outcome
    return outcome


# --- 2. Strumenti: filter-missing


def filter_missing(input_path: Path = config.SCENE_OBJECTS_PATH,
                   output_path: Path = config.MISSING_OBJECTS_PATH) -> list[str]:
    """Scrive in output_path le descrizioni che Poly Haven non copre.

    Stessa regola di resolve_asset: score CLIP top-1 >= THRESHOLD -> Poly Haven,
    altrimenti TripoSR; le descrizioni in config.FORCE_GENERATE vanno a TripoSR comunque.
    Sovrascrive output_path, anche se non manca nulla.
    Restituisce le descrizioni mancanti. Solleva un'eccezione se il file di
    ingresso, la soglia, i pesi o l'indice non sono utilizzabili.
    """
    descriptions = list(dict.fromkeys(
        normalize_description(text) for text in _read_descriptions(input_path)))
    if not descriptions:
        raise ValueError(f"nessuna descrizione in {input_path}")
    if config.THRESHOLD is None:
        raise ValueError("THRESHOLD non impostata in config.py: esegui evaluate --threshold")

    from src.asset_pipeline import retrieve      # import locale: carica torch e open_clip

    tag = retrieve.weights_tag()
    if tag != config.THRESHOLD_WEIGHTS_TAG:
        raise ValueError(f"la soglia vale per i pesi {config.THRESHOLD_WEIGHTS_TAG}, "
                         f"quelli attivi sono {tag}: controlla {config.WEIGHTS_PATH}")

    missing: list[str] = []
    cached = 0
    rows = []
    for description in descriptions:
        asset_id, score = retrieve.search(description, k=1)[0]
        source = "Poly Haven"
        if score < config.THRESHOLD:
            source = "TripoSR"
        elif is_forced_generate(description):
            source = "TripoSR (forzato)"
        if source != "Poly Haven":
            missing.append(description)
            if generated_path(description).is_file():
                cached += 1
                source += " (in cache)"
        rows.append(f"{ascii(description[:40]):<42} {asset_id[:32]:<32} {score:.4f}  {source}")

    print(f"Soglia: {config.THRESHOLD:.6f}")
    print(f"{'descrizione':<42} {'asset piu vicino':<32} {'score':<6}  esito")
    print("\n".join(rows))

    lines = ["# Generato da generate --filter-missing", *missing]
    _write_atomic(Path(output_path), ("\n".join(lines) + "\n").encode("utf-8"))
    print(f"\nMancanti: {len(missing)} su {len(descriptions)}, gia' in cache: {cached}")
    print(f"Scritto  : {_display_path(output_path).as_posix()}")
    return missing


# --- 3. CLI


def _print_dry_run(text: str) -> None:
    """Stampa tutto cio' che la descrizione determina, senza generare nulla."""
    key = make_key(text)
    mode, meters = size_for(text)
    print(f"descrizione : {normalize_description(text)!a}")
    print(f"chiave      : {key}")
    print(f"prompt      : {build_prompt(text)!a}")
    print(f"seed        : {seed_from_key(key)}")
    print(f"dimensione  : {mode} {meters:g} m")
    print(f"forzato     : {'si, sempre TripoSR' if is_forced_generate(text) else 'no'}")
    print(f"forma       : {'lastra piatta, senza TripoSR' if flat_slab_for(text) else 'TripoSR'}")
    print(f"glb         : {_relative(generated_path(text)).as_posix()}")
    print(f"lavoro      : {_relative(work_dir(text)).as_posix()}")
    print()


def _run_orient_only(mesh_arg: str, out_arg: str) -> int:
    """Carica una mesh grezza, la orienta ed esporta .glb (senza scala ne' pivot)."""
    mesh_path, out_path = Path(mesh_arg), Path(out_arg)
    if out_path.suffix.lower() != ".glb":
        print(f"ERRORE il file di uscita deve finire con .glb: {out_arg!a}")
        return 1
    try:
        mesh = trimesh.load(mesh_path, force="mesh")
        if not isinstance(mesh, trimesh.Trimesh) or len(mesh.faces) == 0:
            raise ValueError("il file non contiene una mesh con facce")
        oriented = _orient(mesh)
        _write_atomic(out_path, oriented.export(file_type="glb"))
    except (OSError, ValueError) as exc:
        print(f"ERRORE {exc}")
        return 1
    print(f"orientata : {out_path}")
    print(f"estensioni: {oriented.extents.round(4).tolist()}  (x, y, z in metri/unita' del file)")
    return 0


def _run_from_mesh(mesh_arg: str, description: str) -> int:
    """Mesh grezza -> .glb normalizzato in assets_cache/triposr/ (sovrascrive)."""
    try:
        path, info = _from_raw_mesh_info(mesh_arg, description)
    except (OSError, ValueError) as exc:
        print(f"ERRORE {exc}")
        return 1
    print(f"glb       : {path.as_posix()}")
    print(f"misura    : {info['size_mode']} {info['size_m']:g} m")
    print(f"estensioni: {info['extents_m']}  (x, y, z in metri)")
    print(f"facce     : {info['faces']}")
    return 0


def _run_image_only(descriptions: list[str]) -> int:
    """Testo -> immagine -> sfondo rimosso: salva image.png e input.png.

    Prima tutte le immagini, poi lo sfondo: se la seconda fase non parte (TripoSR o
    rembg mancanti) le image.png restano comunque disponibili.
    """
    try:
        _require_cuda()
        pipe = _load_sd()
    except ImportError as exc:
        print(f"ERRORE modulo mancante: {exc} (pip install diffusers transformers accelerate)")
        return 1
    except (RuntimeError, OSError) as exc:
        print(f"ERRORE {exc}")
        return 1
    images, errors = _text_to_images(pipe, descriptions)
    for normalized in images:
        # un input.png di un run precedente non corrisponderebbe alla nuova immagine
        (work_dir(normalized) / "input.png").unlink(missing_ok=True)
        print(f"immagine  : {_display_path(work_dir(normalized) / 'image.png').as_posix()}")
    if not images:
        print(f"\nImmagini: 0 ok, {len(errors)} errori")
        return 1

    try:
        _add_tsr_path()
        session = _new_rembg_session()
    except Exception as exc:  # noqa: BLE001 - anche il download del modello puo' fallire
        print(f"ERRORE sfondo non rimosso: {type(exc).__name__}: {exc}")
        return 1

    prepared, failed = 0, len(errors)
    for normalized, image in images.items():
        target = work_dir(normalized) / "input.png"
        try:
            _preprocess(image, session, target)
        except Exception as exc:  # noqa: BLE001 - un errore per oggetto non ferma gli altri
            failed += 1
            print(f"ERRORE {normalized[:40]!a}: {type(exc).__name__}: {exc}")
            continue
        prepared += 1
        print(f"input     : {_display_path(target).as_posix()}")
    print(f"\nImmagini: {len(images)} ok, input: {prepared} ok, errori: {failed}")
    return 0 if prepared and not failed else 1


def _read_descriptions(path_arg: str) -> list[str]:
    """Una descrizione per riga; ignora le righe vuote e quelle che iniziano con #."""
    # utf-8-sig: toglie il BOM che Blocco note e PowerShell possono aggiungere
    lines = Path(path_arg).read_text(encoding="utf-8-sig").splitlines()
    return [line.strip() for line in lines
            if line.strip() and not line.strip().startswith("#")]


def _print_outcomes(results: dict) -> int:
    """Riepilogo di un batch; restituisce l'exit code."""
    failed = {name: out for name, out in results.items() if isinstance(out, Exception)}
    print()
    for name, exc in failed.items():
        print(f"ERRORE {name[:40]!a}: {type(exc).__name__}: {exc}")
    print(f"Totale: {len(results) - len(failed)} ok, {len(failed)} errori")
    return 0 if results and not failed else 1


def _run_generate(descriptions: list[str], force: bool, raw_only: bool) -> int:
    """Generazione completa (.glb) oppure solo mesh grezze (--raw-only)."""
    try:
        if raw_only:
            valid = dict.fromkeys(normalize_description(text) for text in descriptions)
            results = _run_pipeline(list(valid), normalize=False)
        else:
            results = generate_batch(descriptions, force=force)
    except Exception as exc:  # noqa: BLE001 - GPU/moduli mancanti o download fallito
        print(f"ERRORE {type(exc).__name__}: {exc}")
        return 1
    return _print_outcomes(results)


def _run_filter_missing(input_arg: str) -> int:
    """filter_missing con errori leggibili (senza traceback)."""
    try:
        filter_missing(Path(input_arg))
    except Exception as exc:  # noqa: BLE001 - file, pesi, indice o moduli mancanti
        print(f"ERRORE {type(exc).__name__}: {exc}")
        return 1
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Generazione di asset 3D con TripoSR (passo 10).")
    parser.add_argument("descrizioni", nargs="*", help="descrizioni in inglese")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true",
                      help="stampa chiave, prompt, seed, dimensione e percorsi senza generare nulla")
    mode.add_argument("--orient-only", nargs=2, metavar=("MESH", "OUT_GLB"),
                      help="orienta una mesh grezza (.ply/.obj/.glb) ed esporta .glb, senza scala/pivot")
    mode.add_argument("--from-mesh", metavar="MESH",
                      help="mesh grezza di TripoSR -> .glb normalizzato in assets_cache/triposr/ "
                           "(serve una descrizione)")
    mode.add_argument("--selftest", action="store_true",
                      help="controlli su orientamento, pulizia, scala e pivot (senza GPU)")
    mode.add_argument("--image-only", action="store_true",
                      help="testo -> immagine -> sfondo rimosso (serve GPU CUDA e TripoSR): "
                           "salva image.png e input.png")
    mode.add_argument("--raw-only", action="store_true",
                      help="testo -> mesh_raw.ply senza normalizzazione (serve GPU CUDA)")
    mode.add_argument("--filter-missing", nargs="?", metavar="FILE",
                      const=str(config.SCENE_OBJECTS_PATH),
                      help="scrive in missing_objects.txt le descrizioni sotto soglia "
                           "(default: scene_objects.txt)")
    parser.add_argument("--file", metavar="PATH",
                        help="file con una descrizione per riga (# per i commenti)")
    parser.add_argument("--force", action="store_true",
                        help="rigenera anche se il .glb e' gia' in cache")
    args = parser.parse_args(argv)

    if args.filter_missing is not None:
        if args.descrizioni or args.file or args.force:
            parser.error("--filter-missing non si usa con descrizioni, --file o --force")
        return _run_filter_missing(args.filter_missing)

    if args.force and (args.dry_run or args.orient_only or args.from_mesh
                       or args.selftest or args.image_only or args.raw_only):
        parser.error("--force vale solo per la generazione completa")
    if args.file:
        if args.orient_only or args.from_mesh or args.selftest:
            parser.error("--file non si usa con --orient-only, --from-mesh e --selftest")
        try:
            args.descrizioni += _read_descriptions(args.file)
        except (OSError, ValueError) as exc:          # ValueError: file non UTF-8
            print(f"ERRORE lettura di {args.file!a}: {exc}")
            return 1

    if args.selftest:
        if args.descrizioni:
            parser.error("--selftest non accetta descrizioni")
        return 0 if selftest() else 1

    if args.orient_only:
        if args.descrizioni:
            parser.error("--orient-only non accetta descrizioni")
        return _run_orient_only(*args.orient_only)

    if args.from_mesh:
        if len(args.descrizioni) != 1:
            parser.error("--from-mesh richiede esattamente una descrizione")
        return _run_from_mesh(args.from_mesh, args.descrizioni[0])

    if args.image_only:
        if not args.descrizioni:
            parser.error("--image-only richiede almeno una descrizione")
        return _run_image_only(args.descrizioni)

    if not args.descrizioni:
        parser.error("indica almeno una descrizione (come argomento o con --file)")
    if not args.dry_run:
        return _run_generate(args.descrizioni, args.force, args.raw_only)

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
```

## `src/asset_pipeline/generate_common.py`
```py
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
```

## `src/asset_pipeline/helper_generate/__init__.py`
```py

```

## `src/asset_pipeline/helper_generate/generate_gpu.py`
```py
"""Modulo 3 - Passo 10: backend GPU (SD-Turbo -> rembg -> TripoSR).

torch, diffusers, rembg, PIL e tsr si importano solo dentro le funzioni: il file
si puo' importare anche nell'ambiente uv senza GPU.

Non si lancia direttamente. Si usa da (su Colab o PC NVIDIA, dalla radice del repository):
    uv run python -m src.asset_pipeline.generate "a bean bag"
"""
import gc
import importlib.metadata
import importlib.util
import io
import json
import sys
import time
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import trimesh

from src.asset_pipeline import config
from src.asset_pipeline.generate_common import (_display_path, _write_atomic, build_prompt,
                                                generated_path, make_key,
                                                normalize_description, seed_from_key,
                                                work_dir)
from src.asset_pipeline.helper_generate.generate_mesh import normalize_mesh
if TYPE_CHECKING:  # solo per i tipi: PIL non si importa a livello di modulo
    from PIL import Image


# --- GPU e memoria


def _require_cuda() -> None:
    """RuntimeError con messaggio chiaro se manca torch o la GPU CUDA."""
    try:
        import torch
    except ImportError as exc:
        raise RuntimeError("torch non e' installato: la generazione si fa su Colab o su un PC "
                           "NVIDIA con un ambiente separato (pre-genera con --file su Colab)"
                           ) from exc
    if not torch.cuda.is_available():
        raise RuntimeError("TripoSR richiede una GPU CUDA: pre-genera con --file su Colab")


def _require_backend() -> None:
    """RuntimeError se manca qualcosa per generare: GPU, moduli, repo TripoSR.

    Si controlla tutto PRIMA di caricare i modelli, per non scoprirlo dopo minuti.
    """
    _require_cuda()
    modules = ("diffusers", "transformers", "huggingface_hub", "rembg", "onnxruntime",
               "omegaconf", "einops", "imageio", "torchmcubes")
    missing = [name for name in modules if importlib.util.find_spec(name) is None]
    if missing:
        raise RuntimeError(f"moduli mancanti: {', '.join(missing)} "
                           "(vedi le celle di installazione per Colab)")
    # TripoSR carica i pesi con load_state_dict: da transformers 5 i layer del ViT
    # hanno altri nomi e il caricamento fallirebbe
    version = importlib.metadata.version("transformers")
    if int(version.split(".")[0]) >= 5:
        raise RuntimeError(f"transformers {version} non e' compatibile con TripoSR: "
                           'pip install "transformers<5" "diffusers<0.40" "huggingface-hub<1.0"')
    _add_tsr_path()


def _detach(exc: Exception) -> Exception:
    """Stacca traceback ed eccezioni concatenate da un errore che verra' conservato.

    Il traceback tiene vivi i frame, e quindi i tensori sulla GPU che referenziano:
    senza questo, dopo un OutOfMemoryError la memoria non si libera.
    """
    exc.__context__ = None
    exc.__cause__ = None
    return exc.with_traceback(None)


def _free_gpu() -> None:
    """Restituisce la memoria GPU non piu' usata.

    I riferimenti ai modelli vanno azzerati PRIMA dal chiamante (del / None).
    """
    gc.collect()
    import torch

    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()


def _log_vram(label: str) -> None:
    """Stampa la VRAM occupata dai tensori di PyTorch."""
    import torch

    if torch.cuda.is_available():
        print(f"VRAM      : {torch.cuda.memory_allocated() / 1024**3:.2f} GB ({label})")


# --- Testo -> immagine (SD-Turbo)


def _load_sd():
    """Carica SD-Turbo in fp16 sulla GPU (da chiamare una volta per batch)."""
    import torch
    from diffusers import AutoPipelineForText2Image

    pipe = AutoPipelineForText2Image.from_pretrained(
        config.SD_MODEL_ID, torch_dtype=torch.float16, variant="fp16")
    pipe = pipe.to("cuda")
    pipe.set_progress_bar_config(disable=True)
    return pipe


def _save_image(image: "Image.Image", path: Path) -> None:
    """Salva un'immagine PNG in modo atomico (riusa _write_atomic)."""
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    _write_atomic(path, buffer.getvalue())


def _text_to_images(pipe, descriptions, timings: dict[str, float] | None = None
                    ) -> tuple[dict[str, "Image.Image"], dict[str, Exception]]:
    """Descrizioni -> immagini con SD-Turbo; salva work_dir/image.png per ciascuna.

    Seed deterministico dalla chiave. Un'immagine fallita non ferma le altre: l'errore
    viene stampato e raccolto. Restituisce (immagini, errori), entrambi indicizzati
    dalla descrizione normalizzata (o dal testo originale se non e' normalizzabile).
    Se timings e' dato, ci scrive i secondi impiegati per ogni immagine.
    """
    import torch

    images: dict[str, "Image.Image"] = {}
    errors: dict[str, Exception] = {}
    for text in dict.fromkeys(descriptions):          # senza duplicati, ordine mantenuto
        label = str(text)
        out_of_memory = False
        try:
            normalized = normalize_description(text)
            label = normalized
            if normalized in images:                  # duplicato dopo la normalizzazione
                continue
            seed = seed_from_key(make_key(normalized))
            generator = torch.Generator("cuda").manual_seed(seed)
            start = time.perf_counter()
            image = pipe(prompt=build_prompt(normalized),
                         num_inference_steps=config.SD_STEPS,
                         guidance_scale=config.SD_GUIDANCE,
                         height=config.SD_IMAGE_SIZE,
                         width=config.SD_IMAGE_SIZE,
                         generator=generator).images[0]
            if timings is not None:
                timings[normalized] = time.perf_counter() - start
            _save_image(image, work_dir(normalized) / "image.png")
            images[normalized] = image
        except Exception as exc:  # noqa: BLE001 - un errore per oggetto non ferma il batch
            out_of_memory = isinstance(exc, torch.cuda.OutOfMemoryError)
            print(f"ERRORE {label[:40]!a}: {type(exc).__name__}: {exc}")
            errors[label] = _detach(exc)
        if out_of_memory:        # fuori dall'except: qui il traceback non esiste piu'
            _free_gpu()
    return images, errors


# --- Rimozione dello sfondo (rembg)


def _add_tsr_path() -> None:
    """Rende importabile il pacchetto tsr della repo TripoSR (aggiunto una sola volta)."""
    root = config.TRIPOSR_DIR.resolve()
    if not (root / "tsr").is_dir():
        raise RuntimeError(f"TripoSR non trovato in {root.as_posix()!a}: clona TripoSR in "
                           "third_party/TripoSR (o imposta la variabile TRIPOSR_DIR)")
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))


def _new_rembg_session():
    """Sessione rembg: da creare una volta per batch (al primo uso scarica il modello).

    I moduli si controllano prima dell'import: senza onnxruntime alcune versioni di
    rembg chiudono il processo invece di sollevare ImportError.
    """
    missing = [name for name in ("rembg", "onnxruntime")
               if importlib.util.find_spec(name) is None]
    if missing:
        raise RuntimeError(f"moduli mancanti: {', '.join(missing)} "
                           "(pip install rembg onnxruntime)")
    import rembg

    return rembg.new_session(config.REMBG_MODEL_ID)


def _preprocess(image: "Image.Image", rembg_session,
                out_path: Path | None = None) -> "Image.Image":
    """Immagine di SD-Turbo -> input di TripoSR (stessi passaggi di run.py).

    Rimuove lo sfondo, inquadra l'oggetto con TRIPOSR_FOREGROUND_RATIO e compone su
    grigio 0.5. Se out_path e' dato salva il PNG. ValueError se rembg non trova nulla.
    """
    _add_tsr_path()
    from PIL import Image
    from tsr.utils import remove_background, resize_foreground

    # convert("RGB") scarta un eventuale alpha: lo sfondo viene sempre ricalcolato
    cutout = remove_background(image.convert("RGB"), rembg_session).convert("RGBA")
    box = cutout.getchannel("A").getbbox()
    if box is None or box[2] - box[0] < 2 or box[3] - box[1] < 2:
        raise ValueError("rembg non ha trovato l'oggetto (nessun primo piano)")
    framed = resize_foreground(cutout, config.TRIPOSR_FOREGROUND_RATIO)

    rgba = np.asarray(framed, dtype=np.float32) / 255.0
    alpha = rgba[:, :, 3:4]
    rgb = rgba[:, :, :3] * alpha + (1.0 - alpha) * 0.5
    result = Image.fromarray((rgb * 255.0).astype(np.uint8))
    if out_path is not None:
        _save_image(result, out_path)
    return result


# --- Immagine -> mesh (TripoSR)


def _load_triposr():
    """Carica TripoSR sulla GPU (da chiamare una volta per batch)."""
    _add_tsr_path()
    from tsr.system import TSR

    model = TSR.from_pretrained(config.TRIPOSR_MODEL_ID,
                                config_name="config.yaml", weight_name="model.ckpt")
    model.renderer.set_chunk_size(config.TRIPOSR_CHUNK_SIZE)
    model.to("cuda")
    model.eval()
    return model


def _image_to_mesh(model, image: "Image.Image") -> trimesh.Trimesh:
    """Immagine preparata -> mesh grezza (sistema TripoSR) con colori per vertice."""
    import torch

    with torch.no_grad():
        scene_codes = model([image], device="cuda")
        mesh = model.extract_mesh(scene_codes, True,     # True = colori per vertice
                                  resolution=config.TRIPOSR_MC_RESOLUTION)[0]
    if len(mesh.faces) == 0:
        raise ValueError("TripoSR ha prodotto una mesh vuota")
    return mesh


# --- Pipeline a due fasi


def _write_meta(folder: Path, meta: dict) -> None:
    """Salva meta.json (parametri e tempi della generazione) nella cartella di lavoro."""
    _write_atomic(folder / "meta.json", json.dumps(meta, indent=2).encode("utf-8"))


def _run_pipeline(descriptions: list[str], normalize: bool = True
                  ) -> dict[str, Path | Exception]:
    """Esegue le due fasi su descrizioni gia' normalizzate e senza duplicati.

    Fase 1: tutte le immagini con SD-Turbo, poi il modello viene scaricato dalla GPU.
    Fase 2: rembg -> TripoSR -> (se normalize) .glb; con normalize=False si ferma a
    mesh_raw.ply. Gli errori del singolo oggetto finiscono nel risultato; quelli di
    caricamento dei modelli si propagano, perche' riguardano tutto il batch.
    """
    _require_backend()
    import torch

    results: dict[str, Path | Exception] = {}
    image_times: dict[str, float] = {}

    # Fase 1: testo -> immagine
    _log_vram("prima di SD-Turbo")
    pipe = _load_sd()
    _log_vram("SD-Turbo caricato")
    images, image_errors = _text_to_images(pipe, descriptions, image_times)
    results.update(image_errors)
    del pipe
    _free_gpu()
    _log_vram("SD-Turbo scaricato")
    if not images:
        return results

    # gli intermedi di un run precedente non corrispondono alla nuova immagine
    for normalized in images:
        for name in ("input.png", "mesh_raw.ply", "meta.json"):
            (work_dir(normalized) / name).unlink(missing_ok=True)

    # Fase 2: immagine -> mesh -> .glb
    session = _new_rembg_session()
    model = _load_triposr()
    _log_vram("TripoSR caricato")
    for normalized, image in images.items():
        folder = work_dir(normalized)
        out_of_memory = False
        try:
            torch.cuda.reset_peak_memory_stats()
            start = time.perf_counter()
            prepared = _preprocess(image, session, folder / "input.png")
            rembg_done = time.perf_counter()
            mesh = _image_to_mesh(model, prepared)
            mesh_done = time.perf_counter()
            raw_path = folder / "mesh_raw.ply"
            _write_atomic(raw_path, mesh.export(file_type="ply"))

            key = make_key(normalized)
            meta = {
                "description": normalized,
                "prompt": build_prompt(normalized),
                "seed": seed_from_key(key),
                "t_image_s": round(image_times[normalized], 3),
                "t_rembg_s": round(rembg_done - start, 3),
                "t_triposr_s": round(mesh_done - rembg_done, 3),
                "vram_peak_gb": round(torch.cuda.max_memory_allocated() / 1024**3, 3),
                "raw_faces": int(len(mesh.faces)),
            }
            output = raw_path
            if normalize:
                output = generated_path(normalized)
                before = time.perf_counter()
                meta.update(normalize_mesh(mesh, normalized, output))
                meta["t_normalize_s"] = round(time.perf_counter() - before, 3)
            _write_meta(folder, meta)
            results[normalized] = _display_path(output)
            print(f"generato  : {_display_path(output).as_posix()} "
                  f"(TripoSR {meta['t_triposr_s']:.1f} s, picco {meta['vram_peak_gb']:.2f} GB)")
        except Exception as exc:  # noqa: BLE001 - un errore per oggetto non ferma il batch
            out_of_memory = isinstance(exc, torch.cuda.OutOfMemoryError)
            print(f"ERRORE {normalized[:40]!a}: {type(exc).__name__}: {exc}")
            results[normalized] = _detach(exc)
        if out_of_memory:
            _free_gpu()

    del model
    _free_gpu()
    _log_vram("TripoSR scaricato")
    return results
```

## `src/asset_pipeline/helper_generate/generate_mesh.py`
```py
"""Modulo 3 - Passo 10: normalizzazione della mesh di TripoSR (solo CPU).

Pulizia -> orientamento -> scala -> pivot -> export .glb, con controllo del file
prima di scriverlo. Non importa torch, diffusers, rembg ne' tsr.

Non si lancia direttamente. Si usa da (dalla radice del repository):
    uv run python -m src.asset_pipeline.generate --from-mesh mesh_grezza.ply "a bean bag"
"""
import io
import re
from pathlib import Path

import numpy as np
import trimesh

from src.asset_pipeline import config
from src.asset_pipeline.generate_common import (_display_path, _write_atomic, flat_slab_for,
                                                generated_path, normalize_description,
                                                size_for)


# Matrice 4x4 TripoSR (Z-up) -> glTF (Y-up): (x, y, z) -> (-y, z, -x).
# Equivale a to_gradio_3d_orientation di TripoSR (rot. -90 gradi su X, poi +90 su Y).
_TSR_TO_GLTF = np.array([[0.0, -1.0, 0.0, 0.0],
                         [0.0, 0.0, 1.0, 0.0],
                         [-1.0, 0.0, 0.0, 0.0],
                         [0.0, 0.0, 0.0, 1.0]])


# --- Orientamento, pulizia, scala, pivot


def _orient(mesh: trimesh.Trimesh) -> trimesh.Trimesh:
    """Copia della mesh dal sistema di TripoSR (Z-up) a quello glTF (Y-up, fronte +Z).

    Dopo la matrice applica TRIPOSR_YAW_DEG gradi attorno a Y (saltata se 0).
    Non modifica l'oggetto in ingresso.
    """
    oriented = mesh.copy()
    oriented.apply_transform(_TSR_TO_GLTF)
    if config.TRIPOSR_YAW_DEG:
        yaw = trimesh.transformations.rotation_matrix(
            np.deg2rad(config.TRIPOSR_YAW_DEG), [0.0, 1.0, 0.0])
        oriented.apply_transform(yaw)
    return oriented


def _vertex_components(edges: np.ndarray, n_vertices: int) -> np.ndarray:
    """Etichetta di componente connessa per ogni vertice (solo numpy, senza scipy).

    Propagazione del minimo con "pointer jumping": ogni etichetta e' l'indice del
    vertice piu' basso del proprio componente. Termina perche' le etichette
    possono solo diminuire.
    """
    labels = np.arange(n_vertices)
    if len(edges) == 0:
        return labels
    a, b = edges[:, 0], edges[:, 1]
    while True:
        low = np.minimum(labels[a], labels[b])
        new = labels.copy()
        np.minimum.at(new, labels[a], low)
        np.minimum.at(new, labels[b], low)
        while True:                      # appiattisce le catene di etichette
            jumped = new[new]
            if np.array_equal(jumped, new):
                break
            new = jumped
        if np.array_equal(new, labels):
            return labels
        labels = new


def _clean(mesh: trimesh.Trimesh) -> trimesh.Trimesh:
    """Toglie i frammenti staccati, tenendo i colori per vertice.

    Un componente connesso resta se ha almeno MESH_MIN_COMPONENT_RATIO x le facce
    del componente piu' grande. ValueError se non resta geometria.
    """
    faces = np.asarray(mesh.faces)
    if len(faces) == 0:
        raise ValueError("mesh senza facce")
    edges = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    labels = _vertex_components(edges, len(mesh.vertices))
    face_labels = labels[faces[:, 0]]            # i tre vertici di una faccia sono nello stesso componente
    sizes = np.bincount(face_labels, minlength=len(mesh.vertices))
    keep = sizes >= config.MESH_MIN_COMPONENT_RATIO * sizes.max()
    face_mask = keep[face_labels]

    cleaned = mesh.copy()
    cleaned.update_faces(face_mask)
    cleaned.remove_unreferenced_vertices()
    if len(cleaned.faces) == 0 or len(cleaned.vertices) == 0:
        raise ValueError("nessuna geometria dopo la pulizia")
    return cleaned


def _scale_to_target(mesh: trimesh.Trimesh,
                     description: str) -> tuple[trimesh.Trimesh, tuple[str, float]]:
    """Scala uniforme: altezza (estensione Y) o lato piu' lungo = metri della tabella.

    Da chiamare DOPO _orient (l'altezza e' l'asse Y). Restituisce (mesh, (modo, metri)).
    """
    mode, meters = size_for(description)
    if mode not in ("height", "longest"):
        raise ValueError(f"modo di misura sconosciuto: {mode!r}")
    extents = np.asarray(mesh.extents, dtype=float)
    measure = float(extents[1]) if mode == "height" else float(extents.max())
    if measure < 1e-6:
        raise ValueError(f"mesh degenere: {mode} = {measure:g}")
    scaled = mesh.copy()
    scaled.apply_scale(meters / measure)
    return scaled, (mode, meters)


def _pivot(mesh: trimesh.Trimesh) -> trimesh.Trimesh:
    """Copia con la base a Y=0 e il centro della base su X=Z=0 (formula di convert.py)."""
    pivoted = mesh.copy()
    (min_x, min_y, min_z), (max_x, _, max_z) = pivoted.bounds
    pivoted.apply_translation((-(min_x + max_x) / 2, -min_y, -(min_z + max_z) / 2))
    return pivoted


# --- Controllo ed export


def _measure(extents, mode: str) -> float:
    """Misura di riferimento delle estensioni: altezza (Y) o lato piu' lungo."""
    extents = np.asarray(extents, dtype=float)
    return float(extents[1]) if mode == "height" else float(extents.max())


def _scene_bounds(data: bytes) -> np.ndarray:
    """Riapre un .glb in memoria e restituisce i limiti [[min x,y,z], [max x,y,z]]."""
    scene = trimesh.load(io.BytesIO(data), file_type="glb", force="scene")
    bounds = scene.bounds
    if bounds is None:
        raise ValueError("il .glb non contiene geometria")
    bounds = np.asarray(bounds, dtype=float)
    if not np.all(np.isfinite(bounds)):
        raise ValueError("il .glb contiene coordinate non valide")
    return bounds


def _check_glb(data: bytes, expected: tuple[str, float]) -> None:
    """Riapre il .glb e verifica pivot e misura. ValueError se qualcosa non torna.

    expected = (modo, metri). Tolleranze: GEN_PIVOT_TOLERANCE_M (metri) per base e
    centro, GEN_SIZE_TOLERANCE (relativa) per la misura.
    """
    low, high = _scene_bounds(data)
    tol = config.GEN_PIVOT_TOLERANCE_M
    base = float(low[1])
    center_x = float((low[0] + high[0]) / 2)
    center_z = float((low[2] + high[2]) / 2)
    if abs(base) > tol:
        raise ValueError(f"base a Y={base:g} m, attesa 0")
    if abs(center_x) > tol or abs(center_z) > tol:
        raise ValueError(f"centro non sull'origine: X={center_x:g}, Z={center_z:g}")
    mode, meters = expected
    measure = _measure(high - low, mode)
    if abs(measure - meters) > config.GEN_SIZE_TOLERANCE * meters:
        raise ValueError(f"{mode} = {measure:g} m, attesa {meters:g} m")


def normalize_mesh(mesh: trimesh.Trimesh, description: str, out_path: Path) -> dict:
    """Mesh grezza di TripoSR -> .glb pronto (metri, Y-up, base a Y=0, centrata).

    Ordine fisso: _clean -> _orient -> _scale_to_target -> _pivot -> export.
    Il .glb viene prima esportato in memoria e controllato: se il controllo
    fallisce (ValueError) non viene scritto nulla. Sovrascrive out_path.
    Restituisce {"size_mode", "size_m", "extents_m", "faces"}.
    """
    if not isinstance(mesh, trimesh.Trimesh):
        raise ValueError("serve una trimesh.Trimesh")
    cleaned = _clean(mesh)
    oriented = _orient(cleaned)
    scaled, target = _scale_to_target(oriented, description)
    final = _pivot(scaled)
    data = final.export(file_type="glb")
    _check_glb(data, target)
    _write_atomic(Path(out_path), data)
    return {
        "size_mode": target[0],
        "size_m": float(target[1]),
        "extents_m": [round(float(v), 6) for v in final.extents],
        "faces": int(len(final.faces)),
    }


# --- Mesh grezza su file


def _load_raw_mesh(mesh_path) -> trimesh.Trimesh:
    """Carica una mesh grezza (.ply/.obj/.glb) come unica Trimesh con facce."""
    mesh = trimesh.load(Path(mesh_path), force="mesh")
    if not isinstance(mesh, trimesh.Trimesh) or len(mesh.faces) == 0:
        raise ValueError("il file non contiene una mesh con facce")
    return mesh


def _from_raw_mesh_info(mesh_path, description: str,
                        out_path: Path | None = None) -> tuple[Path, dict]:
    """Come from_raw_mesh, ma restituisce anche il dizionario di normalize_mesh."""
    target = Path(out_path) if out_path is not None else generated_path(description)
    info = normalize_mesh(_load_raw_mesh(mesh_path), description, target)
    return _display_path(target), info


def from_raw_mesh(mesh_path, description: str, out_path: Path | None = None) -> Path:
    """Mesh grezza (.ply/.obj/.glb, sistema TripoSR) -> .glb normalizzato.

    out_path di default: generated_path(description) (sovrascrive se esiste).
    Restituisce il percorso relativo alla radice (assoluto solo se out_path e'
    fuori dal repository).
    """
    return _from_raw_mesh_info(mesh_path, description, out_path)[0]


# --- Oggetti piatti (tappeti): lastra procedurale, senza TripoSR


def _flat_color(description: str) -> tuple[int, int, int]:
    """Colore della lastra: la prima parola di config.FLAT_COLORS nella descrizione."""
    words = re.findall(r"[a-z]+", normalize_description(description))
    for word in words:
        if word in config.FLAT_COLORS:
            return config.FLAT_COLORS[word]
    return config.FLAT_DEFAULT_COLOR


def build_flat_glb(description: str, out_path: Path | None = None) -> Path:
    """Costruisce il .glb di un oggetto piatto (tappeto) senza GPU. Sovrascrive out_path.

    Lastra di config.FLAT_OBJECTS_M con colore per vertice, in metri, Y-up, base a Y=0,
    centrata in X e Z. Il .glb e' controllato come quelli di TripoSR prima di essere
    scritto. ValueError se la descrizione non e' un oggetto piatto. Restituisce il
    percorso (relativo alla radice se nel repository).
    """
    slab = flat_slab_for(description)
    if slab is None:
        raise ValueError(f"{description!r} non e' un oggetto piatto (config.FLAT_OBJECTS_M)")
    length, thickness, width = slab
    mesh = trimesh.creation.box(extents=(length, thickness, width))
    mesh.unmerge_vertices()                       # vertici separati: ombreggiatura piatta
    rgba = np.array([*_flat_color(description), 255], dtype=np.uint8)
    mesh.visual.vertex_colors = np.tile(rgba, (len(mesh.vertices), 1))
    data = _pivot(mesh).export(file_type="glb")
    _check_glb(data, ("longest", float(max(slab))))
    target = Path(out_path) if out_path is not None else generated_path(description)
    _write_atomic(target, data)
    return _display_path(target)
```

## `src/asset_pipeline/helper_generate/generate_selftest.py`
```py
"""Modulo 3 - Passo 10: controlli senza GPU su normalizzazione e dimensioni.

Scrive solo in una cartella temporanea.

Uso (dalla radice del repository):
    uv run python -m src.asset_pipeline.generate --selftest
"""
import tempfile
from pathlib import Path

import numpy as np
import trimesh

from src.asset_pipeline import config
from src.asset_pipeline.generate_common import (flat_slab_for, is_forced_generate, make_key,
                                                normalize_description, size_for)
from src.asset_pipeline.helper_generate.generate_mesh import (_check_glb, _clean, _measure, _orient,
                                              _scale_to_target, _scene_bounds,
                                              build_flat_glb, normalize_mesh)


# Estensioni (x, y, z) del corpo della mesh sintetica, senza il frammento
_SYNTH_BODY_EXTENTS = (0.4, 0.7, 1.2)


def _synthetic_raw_mesh() -> tuple[trimesh.Trimesh, int]:
    """Mesh sintetica nel sistema TripoSR (Z-up): asimmetrica, fuori dall'origine.

    Corpo: parallelepipedo 0.4 x 0.7 x 1.2 (x, y, z), suddiviso 4 volte (3072 facce),
    centrato in (5, -3, 2). Piu' un cubetto staccato di 12 facce (0,4% del corpo,
    sotto la soglia MESH_MIN_COMPONENT_RATIO) che _clean deve eliminare.
    Restituisce (mesh, facce del corpo).
    """
    body = trimesh.creation.box(extents=_SYNTH_BODY_EXTENTS)
    for _ in range(4):
        body = body.subdivide()
    body.apply_translation((5.0, -3.0, 2.0))
    fragment = trimesh.creation.box(extents=(0.02, 0.02, 0.02))
    fragment.apply_translation((9.0, 8.0, 7.0))
    return trimesh.util.concatenate([body, fragment]), int(len(body.faces))


def selftest() -> bool:
    """Controlli senza GPU su orientamento, pulizia, scala, pivot ed export.

    Scrive solo in una cartella temporanea. Restituisce True se tutto e' OK.
    """
    results: list[bool] = []

    def check(label: str, ok: bool, detail: str = "") -> None:
        results.append(bool(ok))
        suffix = f"  [{detail}]" if detail else ""
        print(f"{'OK    ' if ok else 'ERRORE'} {label}{suffix}")

    try:
        raw, body_faces = _synthetic_raw_mesh()
        raw_extents = np.asarray(raw.extents, dtype=float)       # x, y, z grezzi
        bounds_before = np.array(raw.bounds)
        description = "a desk lamp"

        # Orientamento
        oriented = _orient(raw)
        o_ext = np.asarray(oriented.extents, dtype=float)
        check("orientamento: estensione Y = estensione Z grezza",
              np.isclose(o_ext[1], raw_extents[2], atol=1e-9),
              f"{o_ext[1]:.4f} vs {raw_extents[2]:.4f}")
        if config.TRIPOSR_YAW_DEG % 180 == 0:
            check("orientamento: X = Y grezza, Z = X grezza",
                  np.allclose(o_ext, [raw_extents[1], raw_extents[2], raw_extents[0]], atol=1e-9),
                  f"{o_ext.round(4).tolist()}")
        else:
            print("SALTATO orientamento X/Z: TRIPOSR_YAW_DEG non multiplo di 180")
        check("orientamento: mesh in ingresso non modificata",
              np.allclose(raw.bounds, bounds_before))

        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            out = Path(tmp) / "selftest.glb"
            info = normalize_mesh(raw, description, out)
            data = out.read_bytes()
            low, high = _scene_bounds(data)
            extents = high - low

            # Scala
            mode, meters = size_for(description)
            check(f"misura finale = tabella ({mode} {meters:g} m)",
                  abs(_measure(extents, mode) - meters) < 1e-4,
                  f"{_measure(extents, mode):.5f}")
            # Pivot
            check("base a Y=0", abs(low[1]) < 1e-4, f"{low[1]:.6f}")
            check("centro X/Z = 0",
                  abs((low[0] + high[0]) / 2) < 1e-4 and abs((low[2] + high[2]) / 2) < 1e-4,
                  f"{(low[0] + high[0]) / 2:.6f}, {(low[2] + high[2]) / 2:.6f}")
            # Pulizia
            check("frammento staccato rimosso", info["faces"] == body_faces,
                  f"facce {info['faces']} vs corpo {body_faces}")
            # Estensioni complete del .glb riaperto
            # Attese calcolate sul corpo: il frammento e' stato tolto da _clean
            body = np.asarray(_SYNTH_BODY_EXTENTS, dtype=float)
            measure_body = float(body[2]) if mode == "height" else float(body.max())
            expected = np.array([body[1], body[2], body[0]]) * (meters / measure_body)
            axes = slice(None) if config.TRIPOSR_YAW_DEG % 180 == 0 else slice(1, 2)
            check(".glb riaperto: estensioni attese",
                  np.allclose(extents[axes], expected[axes], atol=1e-4),
                  f"{extents.round(4).tolist()} vs {expected.round(4).tolist()}")
            # Determinismo / sovrascrittura
            normalize_mesh(raw, description, out)
            check("secondo run (sovrascrittura) identico", out.read_bytes() == data)

            # Modo "longest"
            rug_mode, rug_m = size_for("a wool rug")
            out_rug = Path(tmp) / "selftest_rug.glb"
            normalize_mesh(raw, "a wool rug", out_rug)
            low_r, high_r = _scene_bounds(out_rug.read_bytes())
            check(f"misura finale = tabella (rug: {rug_mode} {rug_m:g} m)",
                  abs(_measure(high_r - low_r, rug_mode) - rug_m) < 1e-4,
                  f"{_measure(high_r - low_r, rug_mode):.5f}")

        # Oggetti piatti: lastra procedurale (nessuna GPU)
        check("flat_slab_for: 'a wool rug' e 'a table rug' sono piatti, 'a table with a rug' no",
              flat_slab_for("a wool rug") is not None and flat_slab_for("a table rug") is not None
              and flat_slab_for("a table with a rug") is None)
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            flat_out = Path(tmp) / "selftest_flat.glb"
            build_flat_glb("a red wool rug", flat_out)
            low_f, high_f = _scene_bounds(flat_out.read_bytes())
            ext_f = high_f - low_f
            length, thickness, width = config.FLAT_OBJECTS_M["rug"]
            check("tappeto: estensioni = lastra (X lunga, Y sottile, Z larga)",
                  np.allclose(ext_f, [length, thickness, width], atol=1e-4),
                  f"{ext_f.round(4).tolist()}")
            check("tappeto: base a Y=0 e centrato",
                  abs(low_f[1]) < 1e-4 and abs(low_f[0] + high_f[0]) < 1e-4
                  and abs(low_f[2] + high_f[2]) < 1e-4)
            flat_mesh = trimesh.load(flat_out, force="mesh")
            colors = np.asarray(flat_mesh.visual.vertex_colors)[:, :3]
            check("tappeto: colore 'red' dalla descrizione",
                  np.all(colors == config.FLAT_COLORS["red"]), f"{colors[0].tolist()}")
            try:
                build_flat_glb("a desk lamp", Path(tmp) / "no.glb")
                refused = False
            except ValueError:
                refused = True
            check("build_flat_glb rifiuta un oggetto non piatto", refused)

        # Il controllo deve rifiutare un .glb non centrato
        scaled, target = _scale_to_target(_orient(_clean(raw)), description)
        try:
            _check_glb(scaled.export(file_type="glb"), target)
            rejected = False
        except ValueError:
            rejected = True
        check("_check_glb rifiuta un pivot sbagliato", rejected)

        # size_for
        cases = [("floor lamp", config.TYPICAL_SIZE_M["floor lamp"]),
                 ("a side table", config.TYPICAL_SIZE_M["side table"]),
                 ("a wool rug", config.TYPICAL_SIZE_M["rug"]),
                 ("a strange gadget", config.DEFAULT_SIZE_M)]
        # Sostantivo principale: ultima parola chiave prima della prima preposizione
        cases += [("a table lamp", config.TYPICAL_SIZE_M["lamp"]),
                  ("a side table lamp", config.TYPICAL_SIZE_M["lamp"]),
                  ("a book on a table", config.TYPICAL_SIZE_M["book"]),
                  ("a vase with a plant", config.TYPICAL_SIZE_M["vase"]),
                  ("a rubber plant in a pot", config.TYPICAL_SIZE_M["plant"]),
                  ("a stack of books", config.TYPICAL_SIZE_M["books"]),
                  ("a built-in shelf", config.TYPICAL_SIZE_M["shelf"])]
        for text, wanted in cases:
            got = size_for(text)
            check(f"size_for({text!a})", got == wanted, f"{got[0]} {got[1]:g}")

        # Chiave di cache: articolo, maiuscole e punteggiatura finale non contano
        variants = ["bean bag", "a bean bag", "The Bean Bag", "  AN bean   bag. ", "a the bean bag"]
        keys = {make_key(text) for text in variants}
        check("make_key: 5 varianti di 'bean bag' -> una sola chiave", len(keys) == 1,
              ", ".join(sorted(keys)))
        check("normalize_description: articolo e punteggiatura tolti",
              normalize_description("The Wooden Desk!") == "wooden desk")
        check("is_forced_generate: 'A Wool Rug.' e' forzato", is_forced_generate("A Wool Rug."))
        check("is_forced_generate: 'wooden desk' non e' forzato",
              not is_forced_generate("wooden desk"))
        for bad in ("the", "a.", "   "):
            try:
                normalize_description(bad)
                raised = False
            except ValueError:
                raised = True
            check(f"normalize_description({bad!a}) solleva ValueError", raised)
    except Exception as exc:  # errore imprevisto: il selftest fallisce, non crasha
        print(f"ERRORE imprevisto: {type(exc).__name__}: {exc}")
        return False

    errors = results.count(False)
    print(f"\nSelftest: {len(results)} controlli, {errors} errori")
    return errors == 0
```

## `src/asset_pipeline/inputs/eval_queries.json`
```json
[
  {"split": "val", "scenario": "seating", "query": "padded Victorian seat with carved wooden armrests", "relevant_ids": ["ArmChair_01", "GreenChair_01"]},
  {"split": "test", "scenario": "seating", "query": "old-fashioned hairdresser's seat in tufted leather", "relevant_ids": ["BarberShopChair_01"]},
  {"split": "val", "scenario": "seating", "query": "wooden chair that sways back and forth", "relevant_ids": ["Rockingchair_01"]},
  {"split": "test", "scenario": "seating", "query": "blue plastic classroom chair with metal legs", "relevant_ids": ["SchoolChair_01"]},
  {"split": "val", "scenario": "seating", "query": "cheap white stackable garden chair", "relevant_ids": ["plastic_monobloc_chair_01"]},
  {"split": "test", "scenario": "seating", "query": "tall seat for a pub counter", "relevant_ids": ["bar_chair_round_01", "metal_stool_01", "metal_stool_03"]},
  {"split": "val", "scenario": "seating", "query": "short timber seat without a backrest", "relevant_ids": ["chinese_stool", "folding_wooden_stool", "painted_wooden_stool", "wooden_stool_01", "wooden_stool_02", "metal_stool_02"]},
  {"split": "test", "scenario": "seating", "query": "soft leather footrest for the living room", "relevant_ids": ["Ottoman_01"]},
  {"split": "val", "scenario": "seating", "query": "retro leather recliner with a curved wooden shell", "relevant_ids": ["mid_century_lounge_chair"]},
  {"split": "test", "scenario": "seating", "query": "high-backed leather seat for the dinner table", "relevant_ids": ["dining_chair_02"]},
  {"split": "val", "scenario": "seating", "query": "large leather couch", "relevant_ids": ["sofa_02", "sofa_03"]},
  {"split": "test", "scenario": "seating", "query": "long wooden bench with room for several people", "relevant_ids": ["painted_wooden_bench", "painted_wooden_sofa", "modular_street_seating", "chinese_sofa"]},
  {"split": "val", "scenario": "seating", "query": "distressed white farmhouse kitchen chair", "relevant_ids": ["painted_wooden_chair_01", "painted_wooden_chair_02"]},
  {"split": "test", "scenario": "tables", "query": "wooden desk for studying", "relevant_ids": ["SchoolDesk_01"]},
  {"split": "val", "scenario": "tables", "query": "large grey steel workstation with drawers", "relevant_ids": ["metal_office_desk"]},
  {"split": "test", "scenario": "tables", "query": "bedside table with a drawer or a shelf", "relevant_ids": ["ClassicNightstand_01", "painted_wooden_nightstand", "side_table_01", "side_table_tall_01"]},
  {"split": "val", "scenario": "tables", "query": "narrow carved table to place against a hallway wall", "relevant_ids": ["ClassicConsole_01", "chinese_console_table"]},
  {"split": "test", "scenario": "tables", "query": "low white marble table with curved metal legs", "relevant_ids": ["coffee_table_round_01"]},
  {"split": "val", "scenario": "tables", "query": "contemporary low living room table made partly of stone", "relevant_ids": ["modern_coffee_table_01", "modern_coffee_table_02", "coffee_table_round_01"]},
  {"split": "test", "scenario": "tables", "query": "rustic table with a perforated metal frame and bolted planks", "relevant_ids": ["industrial_coffee_table"]},
  {"split": "val", "scenario": "tables", "query": "round dining table on a central pedestal", "relevant_ids": ["round_wooden_table_01", "round_wooden_table_02"]},
  {"split": "test", "scenario": "tables", "query": "table covered with a checkered cloth", "relevant_ids": ["dining_table"]},
  {"split": "val", "scenario": "tables", "query": "plain rectangular farmhouse kitchen table", "relevant_ids": ["painted_wooden_table", "wooden_table_02"]},
  {"split": "test", "scenario": "tables", "query": "outdoor park table with attached benches", "relevant_ids": ["wooden_picnic_table"]},
  {"split": "val", "scenario": "storage", "query": "bookcase with open shelves", "relevant_ids": ["Shelf_01", "wooden_bookshelf_worn", "wooden_display_shelves_01", "painted_wooden_cabinet_02", "painted_wooden_shelves", "steel_frame_shelves_01", "steel_frame_shelves_02", "steel_frame_shelves_03", "chinese_cabinet"]},
  {"split": "test", "scenario": "storage", "query": "rusty industrial metal shelving unit", "relevant_ids": ["worn_metal_rack"]},
  {"split": "val", "scenario": "storage", "query": "wooden chest of drawers", "relevant_ids": ["GothicCommode_01", "vintage_wooden_drawer_01", "drawer_cabinet", "chinese_commode"]},
  {"split": "test", "scenario": "storage", "query": "antique cupboard with glass doors for displaying dishes", "relevant_ids": ["vintage_cabinet_01"]},
  {"split": "val", "scenario": "storage", "query": "long low sideboard with slatted doors", "relevant_ids": ["modern_wooden_cabinet"]},
  {"split": "test", "scenario": "storage", "query": "folding oriental room divider painted with birds", "relevant_ids": ["chinese_screen_panels"]},
  {"split": "val", "scenario": "storage", "query": "rolling trolley carrying a coffee machine", "relevant_ids": ["CoffeeCart_01"]},
  {"split": "test", "scenario": "storage", "query": "two-wheeled dolly for moving heavy boxes", "relevant_ids": ["hand_truck"]},
  {"split": "val", "scenario": "beds", "query": "dark carved wooden bed with four posts", "relevant_ids": ["GothicBed_01"]},
  {"split": "test", "scenario": "beds", "query": "rusty metal hospital cot without a mattress", "relevant_ids": ["old_bed_frame"]},
  {"split": "val", "scenario": "beds", "query": "antique couch for napping with a floral quilt", "relevant_ids": ["vintage_day_bed"]},
  {"split": "test", "scenario": "lighting", "query": "lamp to put on a work desk", "relevant_ids": ["desk_lamp_arm_01", "industrial_pipe_lamp"]},
  {"split": "val", "scenario": "lighting", "query": "ornate brass multi-arm ceiling light", "relevant_ids": ["Chandelier_01", "Chandelier_02", "Chandelier_03"]},
  {"split": "test", "scenario": "lighting", "query": "frosted glass globe hanging from the ceiling", "relevant_ids": ["modern_ceiling_lamp_01"]},
  {"split": "val", "scenario": "lighting", "query": "factory pendant light hanging inside a metal cage", "relevant_ids": ["caged_hanging_light", "hanging_industrial_lamp"]},
  {"split": "test", "scenario": "lighting", "query": "wall light with a protective cage", "relevant_ids": ["industrial_caged_sconce", "industrial_wall_lamp"]},
  {"split": "val", "scenario": "lighting", "query": "old portable fuel light with a glass globe and carry handle", "relevant_ids": ["Lantern_01"]},
  {"split": "test", "scenario": "lighting", "query": "candle holder for the dinner table", "relevant_ids": ["brass_candleholders", "wooden_candlestick"]},
  {"split": "val", "scenario": "lighting", "query": "battery powered hand torch", "relevant_ids": ["pastic_torch_6v", "small_plastic_torch", "portable_searchlight", "signal_flashlight", "vintage_flashlight"]},
  {"split": "test", "scenario": "lighting", "query": "old iron light for a city sidewalk", "relevant_ids": ["street_lamp_01", "street_lamp_02"]},
  {"split": "val", "scenario": "lighting", "query": "glass bulb with a screw base", "relevant_ids": ["lightbulb_01", "lightbulb_led"]},
  {"split": "test", "scenario": "electronics", "query": "old TV set with a bulky screen", "relevant_ids": ["Television_01", "television_02"]},
  {"split": "val", "scenario": "electronics", "query": "beige portable computer from the early nineties", "relevant_ids": ["classic_laptop"]},
  {"split": "test", "scenario": "electronics", "query": "1980s stereo with two big speakers", "relevant_ids": ["boombox"]},
  {"split": "val", "scenario": "electronics", "query": "handheld controller for video games", "relevant_ids": ["gamepad"]},
  {"split": "test", "scenario": "electronics", "query": "pocket tape player for listening to music", "relevant_ids": ["cassette_player", "portable_cassette_player"]},
  {"split": "val", "scenario": "electronics", "query": "surveillance device mounted on a wall", "relevant_ids": ["security_camera_01", "security_camera_02"]},
  {"split": "test", "scenario": "electronics", "query": "machine with spinning reels that shows home movies", "relevant_ids": ["filmstrip_projector_8mm"]},
  {"split": "val", "scenario": "kitchen", "query": "cooker with four hotplates and an oven", "relevant_ids": ["electric_stove"]},
  {"split": "test", "scenario": "kitchen", "query": "old boxy appliance for reheating leftovers", "relevant_ids": ["vintage_microwave"]},
  {"split": "val", "scenario": "kitchen", "query": "rotating blades overhead to cool the room", "relevant_ids": ["ceiling_fan"]},
  {"split": "test", "scenario": "kitchen", "query": "floral porcelain teapot with matching cups and saucers", "relevant_ids": ["tea_set_01"]},
  {"split": "val", "scenario": "kitchen", "query": "brass cooking pot or pan", "relevant_ids": ["brass_pan_01", "brass_pot_01", "brass_pot_02"]},
  {"split": "test", "scenario": "kitchen", "query": "wooden dish for holding fruit", "relevant_ids": ["wooden_bowl_01", "wooden_bowl_02", "carved_wooden_plate"]},
  {"split": "val", "scenario": "kitchen", "query": "pitcher for pouring milk", "relevant_ids": ["jug_01", "metal_jug"]},
  {"split": "test", "scenario": "kitchen", "query": "thick plank for chopping ingredients", "relevant_ids": ["wooden_cutting_board"]},
  {"split": "val", "scenario": "food", "query": "flaky French breakfast pastry", "relevant_ids": ["croissant"]},
  {"split": "test", "scenario": "food", "query": "sweet dessert with a topping", "relevant_ids": ["carrot_cake", "strawberry_chocolate_cake"]},
  {"split": "val", "scenario": "food", "query": "raw vegetables for cooking", "relevant_ids": ["yellow_onion", "sweet_potato", "food_ginger_01"]},
  {"split": "test", "scenario": "decor", "query": "framed oil painting with a golden border", "relevant_ids": ["fancy_picture_frame_01", "fancy_picture_frame_02"]},
  {"split": "val", "scenario": "decor", "query": "gilded Victorian looking glass", "relevant_ids": ["ornate_mirror_01"]},
  {"split": "test", "scenario": "decor", "query": "porcelain or clay vase for flowers", "relevant_ids": ["antique_ceramic_vase_01", "ceramic_vase_01", "ceramic_vase_02", "ceramic_vase_03", "ceramic_vase_04"]},
  {"split": "val", "scenario": "decor", "query": "marble head and shoulders sculpture of a man", "relevant_ids": ["marble_bust_01"]},
  {"split": "test", "scenario": "decor", "query": "bronze sculpture of a sea animal", "relevant_ids": ["bronze_ray_statue", "bronze_shark_statue", "bronze_whale_statue"]},
  {"split": "val", "scenario": "decor", "query": "colorful cushions for the couch", "relevant_ids": ["throw_pillows_01"]},
  {"split": "test", "scenario": "decor", "query": "tall pendulum clock standing on the floor", "relevant_ids": ["vintage_grandfather_clock_01"]},
  {"split": "val", "scenario": "decor", "query": "twin bell clock that wakes you up in the morning", "relevant_ids": ["alarm_clock_01"]},
  {"split": "test", "scenario": "decor", "query": "indoor greenery in a pot", "relevant_ids": ["potted_plant_01", "potted_plant_02", "potted_plant_04"]},
  {"split": "val", "scenario": "decor", "query": "row of books to put on a shelf", "relevant_ids": ["book_encyclopedia_set_01", "decorative_book_set_01"]},
  {"split": "test", "scenario": "decor", "query": "pirate's trunk full of loot", "relevant_ids": ["treasure_chest"]},
  {"split": "val", "scenario": "personal_office", "query": "lens with a handle for reading tiny print", "relevant_ids": ["magnifying_glass_01"]},
  {"split": "test", "scenario": "personal_office", "query": "cup holding pens and pencils", "relevant_ids": ["stationery_supplies"]},
  {"split": "val", "scenario": "personal_office", "query": "seat with big wheels for a hospital patient", "relevant_ids": ["wheelchair_01"]},
  {"split": "test", "scenario": "personal_office", "query": "gold timepiece carried in a waistcoat", "relevant_ids": ["pocket_watch", "vintage_pocket_watch"]},
  {"split": "val", "scenario": "personal_office", "query": "two-lens device for seeing far away", "relevant_ids": ["binoculars", "vintage_binocular"]},
  {"split": "test", "scenario": "leisure", "query": "tiny four-stringed guitar", "relevant_ids": ["Ukulele_01"]},
  {"split": "val", "scenario": "leisure", "query": "board game with kings, queens and pawns", "relevant_ids": ["chess_set"]},
  {"split": "test", "scenario": "leisure", "query": "soccer ball", "relevant_ids": ["football", "dirty_football"]},
  {"split": "val", "scenario": "tools", "query": "tool for driving nails", "relevant_ids": ["cross_pein_hammer", "wooden_hammer_01", "sledgehammer_01"]},
  {"split": "test", "scenario": "tools", "query": "tool for tightening bolts and nuts", "relevant_ids": ["adjustable_wrench", "combination_wrench", "pipe_wrench", "ratchet_wrench"]},
  {"split": "val", "scenario": "tools", "query": "cordless power tool for making holes", "relevant_ids": ["Drill_01"]},
  {"split": "test", "scenario": "tools", "query": "toothed hand tool for cutting through a plank or a rod", "relevant_ids": ["handsaw_wood", "rusted_hacksaw"]},
  {"split": "val", "scenario": "tools", "query": "steps for reaching high places", "relevant_ids": ["ladder_sectioned_01", "wooden_ladder", "wooden_ladder_02"]},
  {"split": "test", "scenario": "tools", "query": "implement for splitting firewood", "relevant_ids": ["hatchet", "wooden_axe", "wooden_axe_02", "wooden_axe_03"]},
  {"split": "val", "scenario": "garden_nature", "query": "metal container with a spout for watering flowers", "relevant_ids": ["watering_can_metal_01"]},
  {"split": "test", "scenario": "garden_nature", "query": "little bearded figure with a pointed red hat", "relevant_ids": ["garden_gnome"]},
  {"split": "val", "scenario": "garden_nature", "query": "tall adult conifer tree", "relevant_ids": ["fir_tree_01", "pine_tree_01"]},
  {"split": "test", "scenario": "garden_nature", "query": "small wildflowers for a meadow", "relevant_ids": ["celandine_01", "dandelion_01", "flower_empodium", "flower_gazania", "flower_heliophila", "flower_stinkkruid", "flower_ursinia", "periwinkle_plant", "leipoldtia_schultzei", "shrub_sorrel_01", "shrub_01"]},
  {"split": "val", "scenario": "garden_nature", "query": "single huge rock lying on the ground", "relevant_ids": ["boulder_01", "coast_rocks_05", "namaqualand_boulder_02", "namaqualand_boulder_03", "namaqualand_boulder_04", "namaqualand_boulder_05", "namaqualand_boulder_06", "rock_07", "rock_09"]},
  {"split": "test", "scenario": "garden_nature", "query": "stones collected from the lunar surface", "relevant_ids": ["moon_rock_01", "moon_rock_02", "moon_rock_03", "moon_rock_04", "moon_rock_05", "moon_rock_06", "moon_rock_07"]},
  {"split": "val", "scenario": "outdoor_misc", "query": "wooden sailing vessel with tall masts", "relevant_ids": ["dutch_ship_large_01", "dutch_ship_large_02", "dutch_ship_medium", "ship_pinnace"]},
  {"split": "test", "scenario": "outdoor_misc", "query": "red cylinder used to put out flames", "relevant_ids": ["korean_fire_extinguisher_01"]},
  {"split": "val", "scenario": "outdoor_misc", "query": "oak cask from a wine cellar", "relevant_ids": ["wine_barrel_01", "wooden_barrels_01"]},
  {"split": "test", "scenario": "outdoor_misc", "query": "yellow folding board warning of a slippery surface", "relevant_ids": ["WetFloorSign_01"]},
  {"split": "val", "scenario": "outdoor_misc", "query": "metal security blind that rolls down over a shopfront", "relevant_ids": ["rollershutter_door", "rollershutter_window_01", "rollershutter_window_02", "rollershutter_window_03"]},
  {"split": "test", "scenario": "outdoor_misc", "query": "curved samurai blade", "relevant_ids": ["antique_katana_01"]},
  {"split": "val", "scenario": "absent", "query": "flat widescreen computer monitor", "relevant_ids": []},
  {"split": "test", "scenario": "absent", "query": "mechanical computer keyboard", "relevant_ids": []},
  {"split": "val", "scenario": "absent", "query": "wireless computer mouse", "relevant_ids": []},
  {"split": "test", "scenario": "absent", "query": "modern touchscreen smartphone", "relevant_ids": []},
  {"split": "val", "scenario": "absent", "query": "over-ear headphones", "relevant_ids": []},
  {"split": "test", "scenario": "absent", "query": "inkjet printer for documents", "relevant_ids": []},
  {"split": "val", "scenario": "absent", "query": "mesh office chair on rolling casters", "relevant_ids": []},
  {"split": "test", "scenario": "absent", "query": "wall-mounted dry erase whiteboard", "relevant_ids": []},
  {"split": "val", "scenario": "absent", "query": "tall floor lamp with a fabric drum shade", "relevant_ids": []},
  {"split": "test", "scenario": "absent", "query": "window with a white frame and clear glass panes", "relevant_ids": []},
  {"split": "val", "scenario": "absent", "query": "pair of long fabric curtains", "relevant_ids": []},
  {"split": "test", "scenario": "absent", "query": "patterned floor rug", "relevant_ids": []},
  {"split": "val", "scenario": "absent", "query": "shapeless bean bag seat", "relevant_ids": []},
  {"split": "test", "scenario": "absent", "query": "bunk bed for two children", "relevant_ids": []},
  {"split": "val", "scenario": "absent", "query": "double door refrigerator", "relevant_ids": []},
  {"split": "test", "scenario": "absent", "query": "front loading washing machine", "relevant_ids": []},
  {"split": "val", "scenario": "absent", "query": "white porcelain toilet", "relevant_ids": []},
  {"split": "test", "scenario": "absent", "query": "freestanding bathtub", "relevant_ids": []},
  {"split": "val", "scenario": "absent", "query": "pop-up bread toaster", "relevant_ids": []},
  {"split": "test", "scenario": "absent", "query": "standing pedestal fan", "relevant_ids": []},
  {"split": "val", "scenario": "absent", "query": "world globe on a desk stand", "relevant_ids": []},
  {"split": "test", "scenario": "absent", "query": "two-wheeled road bicycle", "relevant_ids": []},
  {"split": "val", "scenario": "absent", "query": "passenger jet airplane", "relevant_ids": []},
  {"split": "test", "scenario": "absent", "query": "skateboard", "relevant_ids": []},
  {"split": "val", "scenario": "absent", "query": "tennis racket", "relevant_ids": []},
  {"split": "test", "scenario": "absent", "query": "basketball hoop with a net", "relevant_ids": []},
  {"split": "val", "scenario": "absent", "query": "camping tent", "relevant_ids": []},
  {"split": "test", "scenario": "absent", "query": "grand piano", "relevant_ids": []},
  {"split": "val", "scenario": "absent", "query": "acoustic drum kit", "relevant_ids": []},
  {"split": "test", "scenario": "absent", "query": "violin with its bow", "relevant_ids": []},
  {"split": "val", "scenario": "absent", "query": "fluffy teddy bear", "relevant_ids": []},
  {"split": "test", "scenario": "absent", "query": "golden retriever dog", "relevant_ids": []},
  {"split": "val", "scenario": "absent", "query": "pepperoni pizza", "relevant_ids": []},
  {"split": "test", "scenario": "absent", "query": "whole striped watermelon", "relevant_ids": []},
  {"split": "val", "scenario": "absent", "query": "open rain umbrella", "relevant_ids": []},
  {"split": "test", "scenario": "absent", "query": "school backpack", "relevant_ids": []},
  {"split": "val", "scenario": "absent", "query": "electric sewing machine", "relevant_ids": []},
  {"split": "test", "scenario": "absent", "query": "manual typewriter", "relevant_ids": []},
  {"split": "val", "scenario": "absent", "query": "astronomical telescope on a tripod", "relevant_ids": []},
  {"split": "test", "scenario": "absent", "query": "vinyl record turntable", "relevant_ids": []}
]
```

## `src/asset_pipeline/metrics/metrics.json`
```json
{
  "baseline": {
    "recall@1": 0.78,
    "recall@5": 0.9
  },
  "finetuned": {
    "recall@1": 0.84,
    "recall@5": 0.9
  },
  "loss_curve": [
    {
      "epoch": 0,
      "train": null,
      "val": 0.1927433199553679
    },
    {
      "epoch": 1,
      "train": 0.5624128742651506,
      "val": 0.18330327398740712
    },
    {
      "epoch": 2,
      "train": 0.5048112571239471,
      "val": 0.17655211480525443
    },
    {
      "epoch": 3,
      "train": 0.3895806074142456,
      "val": 0.1723863515907373
    },
    {
      "epoch": 4,
      "train": 0.3599442189390009,
      "val": 0.16962709344135454
    },
    {
      "epoch": 5,
      "train": 0.43080100281672046,
      "val": 0.1663554038088291
    },
    {
      "epoch": 6,
      "train": 0.3438220809806477,
      "val": 0.16280444275038555
    },
    {
      "epoch": 7,
      "train": 0.2848153568126939,
      "val": 0.1589854027932653
    },
    {
      "epoch": 8,
      "train": 0.4016401334242387,
      "val": 0.1556788813919784
    },
    {
      "epoch": 9,
      "train": 0.32076851752671326,
      "val": 0.15376678162899154
    },
    {
      "epoch": 10,
      "train": 0.3221351219849153,
      "val": 0.15256804117980677
    },
    {
      "epoch": 11,
      "train": 0.23457888209007002,
      "val": 0.1515623336801162
    },
    {
      "epoch": 12,
      "train": 0.18549340015107935,
      "val": 0.1501410724595189
    },
    {
      "epoch": 13,
      "train": 0.18619016354734247,
      "val": 0.14872672367626086
    },
    {
      "epoch": 14,
      "train": 0.18676150725646454,
      "val": 0.14756060507482824
    },
    {
      "epoch": 15,
      "train": 0.19448667019605637,
      "val": 0.1467248102566466
    },
    {
      "epoch": 16,
      "train": 0.17901388115503572,
      "val": 0.1453687811198716
    },
    {
      "epoch": 17,
      "train": 0.14902832426808096,
      "val": 0.14418418546063969
    },
    {
      "epoch": 18,
      "train": 0.21462382342327724,
      "val": 0.14261647854716733
    },
    {
      "epoch": 19,
      "train": 0.12958762862465598,
      "val": 0.14139346353327617
    },
    {
      "epoch": 20,
      "train": 0.1463334887203845,
      "val": 0.14079872831606713
    }
  ],
  "threshold": 0.253958,
  "examples": [
    {
      "query": "tall seat for a pub counter",
      "baseline_top1": "painted_wooden_stool",
      "finetuned_top1": "metal_stool_03",
      "outcome": "improved",
      "relevant_ids": [
        "bar_chair_round_01",
        "metal_stool_01",
        "metal_stool_03"
      ]
    },
    {
      "query": "rusty metal hospital cot without a mattress",
      "baseline_top1": "rusted_hacksaw",
      "finetuned_top1": "old_bed_frame",
      "outcome": "improved",
      "relevant_ids": [
        "old_bed_frame"
      ]
    },
    {
      "query": "old iron light for a city sidewalk",
      "baseline_top1": "security_light",
      "finetuned_top1": "street_lamp_02",
      "outcome": "improved",
      "relevant_ids": [
        "street_lamp_01",
        "street_lamp_02"
      ]
    }
  ],
  "details": {
    "headline": {
      "split": "test",
      "source": "queries",
      "n": 50
    },
    "recall": {
      "baseline": {
        "val": {
          "assets": {
            "n": 78,
            "recall@1": 0.717948717948718,
            "recall@5": 0.9230769230769231
          },
          "groups": {
            "n": 78,
            "recall@1": 0.7564102564102564,
            "recall@5": 0.9358974358974359
          },
          "queries": {
            "n": 50,
            "recall@1": 0.78,
            "recall@5": 0.92
          }
        },
        "test": {
          "assets": {
            "n": 78,
            "recall@1": 0.5641025641025641,
            "recall@5": 0.8589743589743589
          },
          "groups": {
            "n": 78,
            "recall@1": 0.6025641025641025,
            "recall@5": 0.8974358974358975
          },
          "queries": {
            "n": 50,
            "recall@1": 0.78,
            "recall@5": 0.9
          }
        }
      },
      "finetuned": {
        "val": {
          "assets": {
            "n": 78,
            "recall@1": 0.7307692307692307,
            "recall@5": 0.9615384615384616
          },
          "groups": {
            "n": 78,
            "recall@1": 0.7692307692307693,
            "recall@5": 0.9743589743589743
          },
          "queries": {
            "n": 50,
            "recall@1": 0.78,
            "recall@5": 0.92
          }
        },
        "test": {
          "assets": {
            "n": 78,
            "recall@1": 0.6153846153846154,
            "recall@5": 0.8589743589743589
          },
          "groups": {
            "n": 78,
            "recall@1": 0.7051282051282052,
            "recall@5": 0.8974358974358975
          },
          "queries": {
            "n": 50,
            "recall@1": 0.84,
            "recall@5": 0.9
          }
        }
      }
    },
    "threshold_metrics": {
      "val": {
        "n_present": 50,
        "n_absent": 20,
        "present_accepted": 0.92,
        "absent_rejected": 1.0,
        "balanced_accuracy": 0.96,
        "false_accepts": 0,
        "false_rejects": 4,
        "error_rate": 0.05714285714285714,
        "top1_correct_when_accepted": 0.8260869565217391,
        "auc": 0.97
      },
      "test": {
        "n_present": 50,
        "n_absent": 20,
        "present_accepted": 0.9,
        "absent_rejected": 0.95,
        "balanced_accuracy": 0.925,
        "false_accepts": 1,
        "false_rejects": 5,
        "error_rate": 0.08571428571428572,
        "top1_correct_when_accepted": 0.8222222222222222,
        "auc": 0.983
      }
    },
    "weights_tag": "finetuned-5dadb02918aa",
    "training": {
      "variant": "proj",
      "lr": 1e-05,
      "batch_size": 32,
      "epochs": 20,
      "seed": 42,
      "device": "cpu",
      "best_epoch": 8
    }
  }
}
```

## `src/asset_pipeline/retrieve.py`
```py
"""Modulo 3 - Passi 6 e 7: indice di embedding CLIP e ricerca.

Se esiste config.WEIGHTS_PATH (passo 7) usa i pesi fine-tuned, altrimenti
quelli zero-shot.

Uso (dalla radice del repository, dopo il download del passo 3):
    uv run python -m src.asset_pipeline.retrieve                  # crea l'indice se serve
    uv run python -m src.asset_pipeline.retrieve --refresh        # lo ricrea comunque
    uv run python -m src.asset_pipeline.retrieve "wooden chair"   # cerca nel catalogo
"""
import argparse
import hashlib
import sys
from collections.abc import Callable, Sequence
from functools import lru_cache
from pathlib import Path

import open_clip
import torch
import torch.nn.functional as F
from PIL import Image

from src.asset_pipeline import config
from src.asset_pipeline.download import load_catalog, thumbnail_path

# --- Modello ed embedding ---------------------------------------------------

def active_weights() -> Path | None:
    """Pesi fine-tuned attivi, None se si usa il modello zero-shot."""
    return config.WEIGHTS_PATH if config.WEIGHTS_PATH.exists() else None


def weights_tag() -> str:
    """Identifica i pesi attivi: cambia a ogni nuovo fine-tuning.

    Salvato in index.pt, impedisce di usare embedding calcolati con altri pesi.
    """
    path = active_weights()
    if path is None:
        return "zeroshot"
    return "finetuned-" + hashlib.sha256(path.read_bytes()).hexdigest()[:12]


def load_weights(model: torch.nn.Module, path: Path) -> None:
    """Sovrascrive nel modello i soli parametri addestrati al passo 7."""
    data = torch.load(path, map_location="cpu", weights_only=True)
    if (data["model_name"], data["pretrained"]) != (config.CLIP_MODEL_NAME,
                                                    config.CLIP_PRETRAINED):
        raise ValueError(f"{path.name} e' stato addestrato su un altro modello")
    unexpected = model.load_state_dict(data["state"], strict=False).unexpected_keys
    if unexpected:
        raise ValueError(f"{path.name}: parametri sconosciuti {unexpected}")


def load_clip(device: str, weights: Path | None = None,
              ) -> tuple[torch.nn.Module, Callable, Callable]:
    """(modello, preprocess, tokenizer). Senza weights il modello e' zero-shot.

    Il modello e' gia' in modalita' eval e sul device richiesto.
    Il primo avvio scarica i pesi da internet; poi usa la cache locale.
    """
    model, _, preprocess = open_clip.create_model_and_transforms(
        config.CLIP_MODEL_NAME, pretrained=config.CLIP_PRETRAINED)
    if weights is not None:
        load_weights(model, weights)
    tokenizer = open_clip.get_tokenizer(config.CLIP_MODEL_NAME)
    return model.to(device).eval(), preprocess, tokenizer


@torch.no_grad()
def encode_images(model: torch.nn.Module, preprocess: Callable,
                  paths: Sequence[Path], device: str) -> torch.Tensor:
    """Embedding normalizzati (N x D, float32, su CPU), nell'ordine di paths.

    Il modello deve essere in modalita' eval.
    """
    if not paths:
        raise ValueError("nessuna immagine da codificare")
    batches = []
    for start in range(0, len(paths), config.EMBED_BATCH_SIZE):
        pixels = []
        for path in paths[start:start + config.EMBED_BATCH_SIZE]:
            with Image.open(path) as image:
                pixels.append(preprocess(image.convert("RGB")))
        features = model.encode_image(torch.stack(pixels).to(device))
        batches.append(F.normalize(features.float(), dim=-1).cpu())
    return torch.cat(batches)


@torch.no_grad()
def encode_texts(model: torch.nn.Module, tokenizer: Callable,
                 texts: Sequence[str], device: str) -> torch.Tensor:
    """Come encode_images, per i testi. Oltre 77 token il testo viene troncato."""
    if not texts:
        raise ValueError("nessun testo da codificare")
    batches = []
    for start in range(0, len(texts), config.EMBED_BATCH_SIZE):
        tokens = tokenizer(list(texts[start:start + config.EMBED_BATCH_SIZE]))
        features = model.encode_text(tokens.to(device))
        batches.append(F.normalize(features.float(), dim=-1).cpu())
    return torch.cat(batches)


def rank(queries: torch.Tensor, gallery: torch.Tensor, ids: Sequence[str],
         k: int) -> list[list[tuple[str, float]]]:
    """Per ogni query i migliori k (ID, similarita' coseno), dal piu' simile.

    queries e gallery devono essere gia' normalizzati.
    """
    top = (queries @ gallery.T).topk(min(k, len(ids)), dim=1)
    return [[(ids[i], score) for i, score in zip(indices, scores)]
            for indices, scores in zip(top.indices.tolist(), top.values.tolist())]


# --- Indice -----------------------------------------------------------------

def _check_overwrite() -> None:
    """Un indice fine-tuned non va sostituito con uno zero-shot."""
    if active_weights() is not None or not config.INDEX_PATH.exists():
        return
    data = torch.load(config.INDEX_PATH, map_location="cpu", weights_only=True)
    if str(data.get("tag")).startswith("finetuned"):
        raise FileExistsError(
            f"{config.INDEX_PATH} e' fine-tuned: cancellalo a mano "
            "se vuoi davvero sostituirlo")


def build_index(catalog: dict[str, dict]) -> int:
    """Codifica tutte le miniature e salva index.pt. Restituisce quanti asset."""
    _check_overwrite()   # prima del lavoro lento
    ids = sorted(catalog)
    paths = [thumbnail_path(asset_id) for asset_id in ids]
    missing = [path.name for path in paths if not path.exists()]
    if missing:
        raise FileNotFoundError(
            f"{len(missing)} miniature mancanti (es. {missing[0]}): "
            "esegui src.asset_pipeline.download")

    device = config.get_device()
    print(f"Indicizzo {len(ids)} miniature (device: {device})...")
    tag = weights_tag()
    model, preprocess, _ = load_clip(device, active_weights())
    embeddings = encode_images(model, preprocess, paths, device)

    config.INDEX_PATH.parent.mkdir(parents=True, exist_ok=True)
    tmp = config.INDEX_PATH.with_name(config.INDEX_PATH.name + ".tmp")
    torch.save({"model_name": config.CLIP_MODEL_NAME,
                "pretrained": config.CLIP_PRETRAINED,
                "tag": tag,
                "ids": ids,
                "embeddings": embeddings}, tmp)
    tmp.replace(config.INDEX_PATH)   # mai un indice a meta' con il nome finale
    return len(ids)


def load_index(catalog: dict[str, dict]) -> tuple[list[str], torch.Tensor]:
    """(ID, embedding) da index.pt.

    Errore se manca o se non corrisponde a modello, pesi o catalogo attuali.
    """
    if not config.INDEX_PATH.exists():
        raise FileNotFoundError(
            f"Indice mancante: {config.INDEX_PATH} (esegui src.asset_pipeline.retrieve)")

    data = torch.load(config.INDEX_PATH, map_location="cpu", weights_only=True)
    expected = (config.CLIP_MODEL_NAME, config.CLIP_PRETRAINED,
                weights_tag(), sorted(catalog))
    found = (data["model_name"], data["pretrained"], data.get("tag"), data["ids"])
    if found != expected or len(data["embeddings"]) != len(data["ids"]):
        raise ValueError(
            "Indice non aggiornato: esegui src.asset_pipeline.retrieve --refresh")
    return data["ids"], data["embeddings"]


# --- Ricerca ----------------------------------------------------------------

@lru_cache(maxsize=1)
def _runtime() -> tuple[torch.nn.Module, Callable, list[str], torch.Tensor]:
    """Modello e indice, caricati una sola volta (su INFERENCE_DEVICE)."""
    ids, gallery = load_index(load_catalog())   # prima l'indice: fallisce subito
    model, _, tokenizer = load_clip(config.INFERENCE_DEVICE, active_weights())
    return model, tokenizer, ids, gallery


def search(description: str, k: int = 5) -> list[tuple[str, float]]:
    """I k asset piu' simili alla descrizione (in inglese): [(ID, score), ...]."""
    if not description.strip():
        raise ValueError("descrizione vuota")
    if k < 1:
        raise ValueError("k deve essere almeno 1")
    model, tokenizer, ids, gallery = _runtime()
    query = encode_texts(model, tokenizer, [description], config.INFERENCE_DEVICE)
    return rank(query, gallery, ids, k)[0]


# --- Controllo manuale ------------------------------------------------------

def main() -> int:
    parser = argparse.ArgumentParser(description="Indice CLIP e ricerca nel catalogo.")
    parser.add_argument("query", nargs="?", help="descrizione in inglese da cercare")
    parser.add_argument("--refresh", action="store_true",
                        help="ricrea index.pt anche se e' valido")
    args = parser.parse_args()

    catalog = load_catalog()
    rebuild = args.refresh
    if not rebuild:
        try:
            load_index(catalog)
        except (FileNotFoundError, ValueError) as exc:
            print(exc)
            rebuild = True
    if rebuild:
        try:
            count = build_index(catalog)
        except FileExistsError as exc:
            print(exc)
            return 1
        print(f"Indice salvato: {config.INDEX_PATH} ({count} asset)")
    elif args.query is None:
        print(f"Indice gia' aggiornato: {config.INDEX_PATH}")

    if args.query is not None:
        print(f"\nRisultati per {args.query!r}:")
        for position, (asset_id, score) in enumerate(search(args.query), start=1):
            print(f"  {position}. {score:.4f}  {asset_id}  ({catalog[asset_id]['name']})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
```

## `src/asset_pipeline/train.py`
```py
"""Modulo 3 - Passo 7: fine-tuning di CLIP sulle coppie miniatura/testo di Poly Haven.

Uso (dalla radice del repository, dopo i passi 3 e 4):
    uv run python -m src.asset_pipeline.train                  # proiezioni + logit_scale
    uv run python -m src.asset_pipeline.train --last-block     # + ultimo blocco dei due encoder
    uv run python -m src.asset_pipeline.train --lr 5e-5 --epochs 10
    uv run python -m src.asset_pipeline.train --output-dir /content/drive/MyDrive/c4   # Colab

Ogni epoca salva un checkpoint (solo i pesi addestrati) e aggiorna train_log.json.
L'epoca migliore si sceglie solo sulla validazione; il test si misura a parte
con "evaluate --finetuned".
"""
import argparse
import json
import math
import random
import sys
from collections.abc import Callable
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from src.asset_pipeline import config
from src.asset_pipeline.dataset import AssetDataset, group_key, load_splits
from src.asset_pipeline.download import load_catalog
from src.asset_pipeline.evaluate import catalog_fingerprint, evaluate_model
from src.asset_pipeline.retrieve import build_index, load_clip

# Testi di validazione usati per scegliere l'epoca: query a mano (uso reale)
# e asset di val, mai visti in training (generalizzazione)
SELECTION_SOURCES = ("queries", "groups")


# --- Dati -------------------------------------------------------------------

class GroupedDataset(Dataset):
    """AssetDataset con in piu' l'indice del gruppo di varianti di ogni asset."""

    def __init__(self, catalog: dict[str, dict], asset_ids: list[str],
                 preprocess: Callable, *, random_text: bool) -> None:
        self.pairs = AssetDataset(catalog, asset_ids, preprocess,
                                  random_text=random_text)
        keys = [group_key(catalog[asset_id]["name"]) for asset_id in asset_ids]
        index = {key: n for n, key in enumerate(sorted(set(keys)))}
        self.groups = [index[key] for key in keys]

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, i: int) -> tuple[torch.Tensor, str, int]:
        pixels, text = self.pairs[i]
        return pixels, text, self.groups[i]


# --- Modello e loss ---------------------------------------------------------

def unfreeze(model: torch.nn.Module,
             last_block: bool) -> dict[str, torch.nn.Parameter]:
    """Congela tutto tranne i parametri da addestrare e li restituisce per nome."""
    prefixes = ["visual.proj", "text_projection", "logit_scale"]
    if last_block:
        visual_last = len(model.visual.transformer.resblocks) - 1
        text_last = len(model.transformer.resblocks) - 1
        prefixes += [f"visual.transformer.resblocks.{visual_last}", "visual.ln_post",
                     f"transformer.resblocks.{text_last}", "ln_final"]

    model.requires_grad_(False)
    trainable: dict[str, torch.nn.Parameter] = {}
    for prefix in prefixes:
        found = {name: param for name, param in model.named_parameters()
                 if name == prefix or name.startswith(prefix + ".")}
        if not found:   # mai addestrare in silenzio meno del previsto
            raise RuntimeError(
                f"Nessun parametro '{prefix}' in {config.CLIP_MODEL_NAME}")
        trainable |= found
    for param in trainable.values():
        param.requires_grad_(True)
    return trainable


def contrastive_loss(logit_scale: torch.Tensor, images: torch.Tensor,
                     texts: torch.Tensor, groups: torch.Tensor) -> torch.Tensor:
    """InfoNCE simmetrica su embedding normalizzati.

    Le varianti dello stesso gruppo presenti nel batch hanno testi quasi uguali:
    non vanno usate come negativi l'una dell'altra.
    """
    logits = logit_scale.exp() * images @ texts.T
    same_group = groups[:, None] == groups[None, :]
    same_group.fill_diagonal_(False)   # la diagonale e' la coppia corretta
    logits = logits.masked_fill(same_group, float("-inf"))
    labels = torch.arange(len(images), device=logits.device)
    return (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels)) / 2


def run_epoch(model: torch.nn.Module, tokenizer: Callable, loader: DataLoader,
              device: str, optimizer: torch.optim.Optimizer | None = None) -> float:
    """Loss media per coppia. Con optimizer addestra, senza misura soltanto.

    Il modello resta in eval: ViT-B/32 non ha dropout ne' batch norm.
    """
    total, count = 0.0, 0
    with torch.set_grad_enabled(optimizer is not None):
        for pixels, texts, groups in loader:
            images = F.normalize(model.encode_image(pixels.to(device)), dim=-1)
            tokens = tokenizer(list(texts)).to(device)
            captions = F.normalize(model.encode_text(tokens), dim=-1)
            loss = contrastive_loss(model.logit_scale, images, captions,
                                    groups.to(device))
            if optimizer is not None:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                with torch.no_grad():   # limite usato da CLIP: scala <= 100
                    model.logit_scale.clamp_(0.0, math.log(100.0))
            total += loss.item() * len(texts)
            count += len(texts)
    return total / count


def selection_score(metrics: dict) -> tuple[float, float]:
    """(Recall@5, Recall@1) di validazione, medie su SELECTION_SOURCES."""
    return tuple(
        sum(metrics[source][f"recall@{k}"] for source in SELECTION_SOURCES)
        / len(SELECTION_SOURCES)
        for k in sorted(config.RECALL_KS, reverse=True))


# --- Salvataggio ------------------------------------------------------------

def save_atomic(data: dict, path: Path) -> None:
    """torch.save senza lasciare file a meta' con il nome finale."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    torch.save(data, tmp)
    tmp.replace(path)


def promote(checkpoint: dict) -> bool:
    """Rende attivi i pesi, a meno che quelli gia' attivi siano uguali o migliori."""
    if config.WEIGHTS_PATH.exists():
        current = torch.load(config.WEIGHTS_PATH, map_location="cpu",
                             weights_only=True)
        same_catalog = (current["catalog_fingerprint"]
                        == checkpoint["catalog_fingerprint"])
        if same_catalog and tuple(current["score"]) >= tuple(checkpoint["score"]):
            return False
    save_atomic(checkpoint, config.WEIGHTS_PATH)
    return True


# --- Training ---------------------------------------------------------------

def train(args: argparse.Namespace) -> int:
    random.seed(config.TRAIN_SEED)        # scelta dei testi
    torch.manual_seed(config.TRAIN_SEED)  # ordine dei batch

    catalog = load_catalog()
    splits = load_splits(catalog)
    fingerprint = catalog_fingerprint(catalog)
    device = config.get_device()

    variant = "last_block" if args.last_block else "proj"
    run_name = f"{variant}_lr{args.lr:g}_bs{args.batch_size}"
    run_dir = args.output_dir / run_name
    run_dir.mkdir(parents=True, exist_ok=True)

    # Si parte sempre dai pesi zero-shot, mai da un fine-tuning precedente
    model, preprocess, tokenizer = load_clip(device)
    trainable = unfreeze(model, args.last_block)

    train_data = GroupedDataset(catalog, splits["train"], preprocess, random_text=True)
    val_data = GroupedDataset(catalog, splits["val"], preprocess, random_text=False)
    if not 2 <= args.batch_size <= len(train_data):
        print(f"--batch-size deve essere tra 2 e {len(train_data)}")
        return 1
    train_loader = DataLoader(train_data, batch_size=args.batch_size,
                              shuffle=True, drop_last=True)
    val_loader = DataLoader(val_data, batch_size=args.batch_size)

    # Weight decay solo sulle matrici, non su logit_scale, bias e layer norm
    optimizer = torch.optim.AdamW(
        [{"params": [p for p in trainable.values() if p.ndim >= 2],
          "weight_decay": config.TRAIN_WEIGHT_DECAY},
         {"params": [p for p in trainable.values() if p.ndim < 2],
          "weight_decay": 0.0}],
        lr=args.lr)

    def validate() -> tuple[float, dict]:
        loss = run_epoch(model, tokenizer, val_loader, device)
        metrics, _ = evaluate_model(model, preprocess, tokenizer, device,
                                    catalog, splits=("val",))
        return loss, metrics["val"]

    history: list[dict] = []

    def record(epoch: int, train_loss: float | None,
               val_loss: float, metrics: dict) -> None:
        history.append({"epoch": epoch, "train": train_loss, "val": val_loss,
                        "metrics": metrics})
        log = {"run": run_name, "variant": variant, "lr": args.lr,
               "batch_size": args.batch_size, "epochs": args.epochs,
               "seed": config.TRAIN_SEED, "device": device,
               "catalog_fingerprint": fingerprint, "history": history}
        (run_dir / "train_log.json").write_text(json.dumps(log, indent=2),
                                                encoding="utf-8")
        train_text = "  -  " if train_loss is None else f"{train_loss:.3f}"
        recalls = "  ".join(f"{source} R@5 {metrics[source]['recall@5']:.1%}"
                            for source in SELECTION_SOURCES)
        print(f"epoca {epoch:>2}/{args.epochs}  loss train {train_text}  "
              f"val {val_loss:.3f}  {recalls}")

    print(f"Run {run_name} (device: {device}): {len(train_data)} asset di train, "
          f"{sum(p.numel() for p in trainable.values()):,} parametri addestrabili")

    val_loss, metrics = validate()   # epoca 0: riferimento zero-shot
    zero_shot_score = selection_score(metrics)
    record(0, None, val_loss, metrics)

    best: dict | None = None
    best_key: tuple = ()
    for epoch in range(1, args.epochs + 1):
        train_loss = run_epoch(model, tokenizer, train_loader, device, optimizer)
        val_loss, metrics = validate()
        score = selection_score(metrics)

        checkpoint = {
            "model_name": config.CLIP_MODEL_NAME,
            "pretrained": config.CLIP_PRETRAINED,
            "catalog_fingerprint": fingerprint,
            "run": run_name,
            "epoch": epoch,
            "score": list(score),
            "state": {name: param.detach().cpu().clone()
                      for name, param in trainable.items()},
        }
        save_atomic(checkpoint, run_dir / f"epoch_{epoch:02d}.pt")
        record(epoch, train_loss, val_loss, metrics)

        key = (*score, -val_loss)   # a parita' di Recall vince la loss piu' bassa
        if best is None or key > best_key:
            best, best_key = checkpoint, key
            save_atomic(best, run_dir / "best.pt")

    best_score = tuple(best["score"])
    print(f"\nEpoca migliore: {best['epoch']}  ({run_dir / 'best.pt'})")
    print(f"Validazione R@5 / R@1: zero-shot {zero_shot_score[0]:.1%} / "
          f"{zero_shot_score[1]:.1%}, fine-tuned {best_score[0]:.1%} / "
          f"{best_score[1]:.1%}")

    if best_score <= zero_shot_score:
        print("Nessun miglioramento: i pesi NON vengono attivati. Per le metriche:\n"
              f"  uv run python -m src.asset_pipeline.evaluate --finetuned "
              f"\"{run_dir / 'best.pt'}\"")
        return 0
    if not promote(best):
        print(f"I pesi gia' attivi sono uguali o migliori: {config.WEIGHTS_PATH} "
              "resta invariato.")
        return 0

    print(f"Pesi attivati: {config.WEIGHTS_PATH}")
    del model, optimizer, trainable   # libera memoria prima di reindicizzare
    count = build_index(catalog)
    print(f"Indice ricreato: {config.INDEX_PATH} ({count} asset)\n"
          "Numeri finali: uv run python -m src.asset_pipeline.evaluate --finetuned")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Fine-tuning di CLIP sul catalogo.")
    parser.add_argument("--epochs", type=int, default=config.TRAIN_EPOCHS)
    parser.add_argument("--batch-size", type=int, default=config.TRAIN_BATCH_SIZE)
    parser.add_argument("--lr", type=float, default=config.TRAIN_LR)
    parser.add_argument("--last-block", action="store_true",
                        help="sblocca anche l'ultimo blocco dei due encoder")
    parser.add_argument("--output-dir", type=Path, default=config.CHECKPOINTS_DIR,
                        help="cartella di checkpoint e log")
    args = parser.parse_args()
    if args.epochs < 1 or args.lr <= 0:
        parser.error("--epochs deve essere almeno 1 e --lr positivo")
    return train(args)


if __name__ == "__main__":
    sys.exit(main())
```
