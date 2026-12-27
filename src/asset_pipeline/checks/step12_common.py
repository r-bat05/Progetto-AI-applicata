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
