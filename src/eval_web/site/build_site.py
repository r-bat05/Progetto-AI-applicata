"""Log RunLog -> sito statico apribile con doppio clic (file://)."""
from __future__ import annotations

import hashlib
import json
import logging
import shutil
from pathlib import Path
from typing import Iterable, Optional

from ...contracts import Action, RunLog
from ..paths import REPO_ROOT, rel_posix
from ..vlm.judge import SKIPPED_PREFIX
from .graph_diff import diff_graphs

log = logging.getLogger(__name__)
TEMPLATES = Path(__file__).resolve().parent / "templates"
MARKER = ".site-build"          # solo una cartella con questo file puo' essere ripulita


def _log_files(sources: Iterable[Path]) -> list[Path]:
    files: set[Path] = set()
    for source in map(Path, sources):
        if source.is_file():
            files.add(source.resolve())
        elif source.is_dir():
            for pattern in ("log.jsonl", "*_turn*.json"):      # benchmark e main.py
                files.update(p.resolve() for p in source.rglob(pattern))
        else:
            raise ValueError(f"percorso inesistente: {source}")
    return sorted(files)


def _rows(path: Path) -> list[RunLog]:
    text = path.read_text(encoding="utf-8")
    chunks = text.splitlines() if path.suffix == ".jsonl" else [text]
    rows = []
    for number, chunk in enumerate(chunks, 1):
        if not chunk.strip():
            continue
        try:
            rows.append(RunLog.model_validate_json(chunk))
        except ValueError as exc:
            log.warning("saltato %s (riga %d): %s", path, number, str(exc).splitlines()[0])
    return rows


def _is_mock(path: Path) -> bool:
    for folder in list(path.parents)[:4]:
        batch = folder / "batch.json"
        if batch.is_file():
            try:
                return json.loads(batch.read_text(encoding="utf-8")).get("mode") == "mock"
            except ValueError:
                return False
    return False


def _copy_asset(stored: Optional[str], assets: Path) -> Optional[str]:
    """Copia un PNG/WAV nel sito e ritorna il percorso relativo; None se manca."""
    if not stored:
        return None
    source = Path(stored.replace("\\", "/"))
    if not source.is_absolute():
        source = REPO_ROOT / source
    if not source.is_file():
        log.warning("file mancante: %s", stored)
        return None
    name = hashlib.sha1(source.read_bytes()).hexdigest()[:16] + source.suffix.lower()
    shutil.copyfile(source, assets / name)
    return f"assets/{name}"


def _action(action: Action) -> str:
    data = action.model_dump(exclude_none=True, exclude={"op", "object_id", "relations"})
    parts = [action.op, action.object_id or ""]
    parts += [f"[{r.relation} {r.target_id}]" for r in action.relations]
    parts += [f"{key}={value}" for key, value in data.items()]
    return " ".join(p for p in parts if p)


def _verdict(row: RunLog) -> dict:
    feedback = row.vlm_feedback
    if row.graph_after is None:
        return {"status": "error"}
    if feedback is None:
        return {"status": "off"}
    if feedback.fix_suggestion.startswith(SKIPPED_PREFIX):
        return {"status": "skipped", "suggestion": feedback.fix_suggestion}
    return {"status": "valid" if feedback.is_valid else "invalid",
            "missing": feedback.missing_objects, "failed": feedback.failed_relations,
            "suggestion": feedback.fix_suggestion}


def _attempt(row: RunLog, assets: Path) -> dict:
    plan = row.plan
    return {
        "attempt": row.attempt,
        "duration": row.duration_s,
        "transcript": plan.transcript if plan else "",
        "actions": [_action(a) for a in plan.actions] if plan else [],
        "diff": diff_graphs(row.graph_before, row.graph_after),
        "render": _copy_asset(row.render_path, assets),
        "audio": _copy_asset(row.audio_path, assets),
        "assets": [{"source": a.source, "score": round(a.similarity_score, 3),
                    "name": Path(a.mesh_path).name} for a in row.assets],
        "verdict": _verdict(row),
    }


def _sessions(files: list[Path], assets: Path, wanted: Optional[set[str]]) -> list[dict]:
    sessions = []
    single: dict[str, list[RunLog]] = {}        # main.py: un file per turno, stesso run_id
    groups: list[tuple[Path, str, list[RunLog]]] = []
    for path in files:
        by_run: dict[str, list[RunLog]] = {}
        for row in _rows(path):
            by_run.setdefault(row.run_id, []).append(row)
        for run_id, rows in by_run.items():
            if path.suffix == ".jsonl":
                groups.append((path, run_id, rows))
            else:
                if run_id not in single:
                    single[run_id] = []
                    groups.append((path, run_id, single[run_id]))
                single[run_id].extend(rows)
    for path, run_id, rows in groups:
        if wanted and run_id not in wanted:
            continue
        turns: dict[int, dict] = {}
        for row in sorted(rows, key=lambda r: (r.turn, r.attempt)):
            turn = turns.setdefault(row.turn, {"turn": row.turn, "command": row.user_command,
                                               "attempts": []})
            turn["attempts"].append(_attempt(row, assets))
        sessions.append({"id": run_id, "source": rel_posix(path), "mock": _is_mock(path),
                         "verification": rows[0].verification_enabled,
                         "turns": list(turns.values())})
    return sorted(sessions, key=lambda s: (s["id"], s["source"]))


def build_site(sources: Iterable[Path], out: Path, sessions: Optional[set[str]] = None,
               mock: bool = False) -> int:
    """Genera il sito in `out` e ritorna il numero di sessioni."""
    files = _log_files(sources)
    out = Path(out)
    if out.exists() and any(out.iterdir()) and not (out / MARKER).is_file():
        raise ValueError(f"{out} non e' vuota e non e' un sito generato: non la tocco")
    out.mkdir(parents=True, exist_ok=True)
    (out / MARKER).write_text("generato da `python -m src.eval_web site`\n", encoding="utf-8")
    for name in ("assets", "data"):
        shutil.rmtree(out / name, ignore_errors=True)
        (out / name).mkdir()
    found = _sessions(files, out / "assets", sessions)
    if not found:
        raise ValueError("nessuna sessione valida nei percorsi indicati")
    for template in TEMPLATES.iterdir():
        shutil.copyfile(template, out / template.name)
    payload = {"mock": mock or any(s["mock"] for s in found), "sessions": found}
    (out / "data" / "sessions.js").write_text(
        "window.SITE = " + json.dumps(payload, ensure_ascii=False) + ";\n", encoding="utf-8")
    return len(found)
