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
