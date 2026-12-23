"""Lettura/scrittura dei file di un batch: log.jsonl e status.jsonl.

Ogni riga viene scritta con una sola write(), poi flush + fsync: se il processo muore, al
massimo resta troncata l'ULTIMA riga, che le funzioni di lettura ignorano.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

STATUS_FILE = "status.jsonl"


def append_line(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8", newline="\n") as handle:
        handle.write(text + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def append_status(path: Path, record: dict) -> None:
    append_line(path, json.dumps(record, ensure_ascii=False))


def read_status(path: Path) -> dict[str, dict]:
    """run_id -> ultimo record scritto. Righe illeggibili (troncate) ignorate."""
    result: dict[str, dict] = {}
    if not path.exists():
        return result
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            record = json.loads(line)
        except ValueError:
            continue
        if isinstance(record, dict) and isinstance(record.get("run_id"), str):
            result[record["run_id"]] = record
    return result


def _owner(line: str):
    """run_id di una riga di log, o None se la riga non e' un oggetto JSON valido."""
    try:
        record = json.loads(line)
    except ValueError:
        return None
    return record.get("run_id") if isinstance(record, dict) else None


def run_ids_in_log(log_path: Path) -> set[str]:
    if not log_path.exists():
        return set()
    owners = (_owner(line) for line in log_path.read_text(encoding="utf-8").splitlines() if line.strip())
    return {owner for owner in owners if owner}


def drop_run(log_path: Path, run_id: str) -> int:
    """Toglie dal log le righe di `run_id` e quelle illeggibili. Ritorna quante ne ha tolte."""
    if not log_path.exists():
        return 0
    kept, dropped = [], 0
    for line in log_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        owner = _owner(line)
        if owner is None or owner == run_id:
            dropped += 1
        else:
            kept.append(line)
    tmp = log_path.with_name(log_path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8", newline="\n") as handle:
        handle.write("".join(line + "\n" for line in kept))
    os.replace(tmp, log_path)
    return dropped
