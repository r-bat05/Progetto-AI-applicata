"""Rigenerazione di deliverable_html/ dai run definitivi.

`site` accetta qualunque log, anche di prova. La cartella consegnata finisce su Git, quindi
qui si rifiuta cio' che falserebbe i risultati e non si scrive nulla finche' restano errori.
"""
from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Optional

from ..benchmark.batch_files import STATUS_FILE, read_status
from ..benchmark.metrics import MODES, build_report
from ..benchmark.runner import run_id_for
from ..benchmark.schema import load_dataset
from .build_site import _is_mock, _log_files, _resolve, _rows, build_site
from .dashboard import clip_metrics


@dataclass
class Check:
    errors: list[str] = field(default_factory=list)      # bloccano la rigenerazione
    warnings: list[str] = field(default_factory=list)


def _short(items: list[str], limit: int = 5) -> str:
    return ", ".join(items[:limit]) + (f" e altre {len(items) - limit}" if len(items) > limit else "")


def check_batch(report: dict, batch: Path, check: Check, accept_failed: bool = False) -> None:
    """Il batch deve essere reale, completo e con il VLM che ha sempre risposto."""
    if report["batch"].get("mode") != "real":
        check.errors.append("il batch non viene da --pipeline real (batch.json assente o di prova)")

    runs = report["runs"]
    found = {(r["mode"], r["scene_id"], r["repeat"]) for r in runs}
    repeats = range(1, max(r["repeat"] for r in runs) + 1)
    for mode in MODES:
        missing = [f"{s.scene_id} r{k}" for s in load_dataset().scenes for k in repeats
                   if (mode, s.scene_id, k) not in found]
        if missing:
            check.errors.append(f"{mode}: {len(missing)} esecuzioni mancanti ({_short(missing)}): "
                                "completale con bench run --resume")

    skipped = sorted({r["scene_id"] for r in runs if r["vlm_skipped"]})
    if skipped:
        check.errors.append(f"VLM senza risposta in {_short(skipped)}: il confronto non vale, "
                            "rilancia bench run --resume")

    statuses = {mode: read_status(Path(batch) / mode / STATUS_FILE) for mode in MODES}
    failed = []
    for r in runs:
        if not r["completed"]:
            run_id = run_id_for(r["scene_id"], r["mode"], r["repeat"])
            reason = statuses[r["mode"]].get(run_id, {}).get("reason") or "motivo non registrato"
            failed.append(f"{run_id}: {reason[:150]}")
    if failed:
        text = f"{len(failed)} esecuzioni fallite:\n  " + "\n  ".join(failed)
        if accept_failed:
            check.warnings.append(text)
        else:
            check.errors.append(text + "\n  Se dipendono da LLM o Blender spento usa bench run "
                                "--resume; se sono errori veri del sistema usa --accept-failed")


def demo_sessions(sources: Iterable[Path], check: Check) -> set[str]:
    """run_id delle sessioni dimostrative. Rifiuta stub, dati di prova e render sovrascritti."""
    sources = list(sources)
    ids: set[str] = set()
    used: Counter = Counter()                  # file di render citati dai log
    for path in _log_files(sources):           # ValueError se un percorso non esiste
        rows = _rows(path)
        if _is_mock(path):
            check.errors.append(f"{path}: viene da un batch di prova")
        if any(r.render_path and "mocks" in Path(r.render_path.replace("\\", "/")).parts for r in rows):
            check.errors.append(f"{path.name}: usa il render segnaposto di mocks/, non e' una "
                                "sessione vera")
        for row in rows:
            ids.add(row.run_id)
            used.update(p for p in (row.render_path, row.glb_path) if p)
    shared = sorted(p for p, n in used.items() if n > 1)
    if shared:
        check.errors.append(f"piu' tentativi citano lo stesso file ({_short(shared, 2)}): il render "
                            "e' stato sovrascritto e le pagine mostrerebbero immagini sbagliate")
    if sources and not ids:
        check.errors.append("--runs: nessun log valido")
    return ids


def check_files(sources: Iterable[Path], check: Check) -> None:
    """Un file citato e assente diventerebbe un'immagine o un audio mancante nelle pagine."""
    cited = {p for path in _log_files(sources) for row in _rows(path)
             for p in (row.render_path, row.glb_path, row.audio_path) if p}
    missing = sorted(p for p in cited if _resolve(p) is None)
    if missing:
        check.errors.append(f"{len(missing)} file citati nei log non esistono ({_short(missing, 3)}): "
                            "copia la cartella completa nella posizione originale")


def check_extras(info: dict, calibration: Path, clip: Path, check: Check) -> None:
    """Sezioni facoltative della dashboard: se mancano il sito si genera lo stesso."""
    try:
        model = json.loads(Path(calibration).read_text(encoding="utf-8-sig"))["model"]
    except (OSError, ValueError, KeyError, TypeError):
        check.warnings.append(f"calibrazione non disponibile ({calibration}): esegui calibrate")
    else:
        if info.get("vlm_model") not in (None, model):
            check.warnings.append(f"calibrazione fatta con {model}, benchmark con {info['vlm_model']}")
    if clip_metrics(clip) is None:
        check.warnings.append(f"metriche CLIP non disponibili ({clip}): unisci il branch del Modulo C")


def make_deliverable(batch: Path, out: Path, demo: Iterable[Path], glb_extra: set[str],
                     calibration: Path, clip: Path,
                     accept_failed: bool = False) -> tuple[Optional[int], Check]:
    """-> (numero di sessioni, esito dei controlli). Numero None = rifiutato, nulla di scritto.

    Modelli 3D incorporati: sessioni dimostrative + `glb_extra` (tutti i run del benchmark
    renderebbero la cartella troppo pesante per Git).
    """
    batch, demo = Path(batch), list(demo)
    check = Check()
    report = build_report(batch)
    check_batch(report, batch, check, accept_failed)
    demo_ids = demo_sessions(demo, check)
    check_files([*demo, batch], check)

    known = demo_ids | {run_id_for(r["scene_id"], r["mode"], r["repeat"]) for r in report["runs"]}
    if unknown := sorted(glb_extra - known):
        check.errors.append(f"--glb-sessions: run_id sconosciuti: {', '.join(unknown)}")
    glb = demo_ids | glb_extra
    if not glb:
        check.warnings.append("nessun modello 3D incluso: il Viewer resta vuoto, usa --runs "
                              "o --glb-sessions")
    if not demo_ids:
        check.warnings.append("nessuna sessione dimostrativa (--runs): la consegna le richiede")
    check_extras(report["batch"], calibration, clip, check)
    if check.errors:
        return None, check

    text = json.dumps(report, indent=2, ensure_ascii=False)
    (batch / "results.json").write_text(text, encoding="utf-8")
    count = build_site(demo, out, glb_sessions=glb, bench=batch,
                       calibration=calibration, clip_metrics=clip)
    return count, check
