"""Percorsi comuni del Modulo D."""
from __future__ import annotations

import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
MODULE_DIR = Path(__file__).resolve().parent
CALIBRATION_RESULTS = REPO_ROOT / "data" / "calibration" / "results.json"    # comando calibrate
CLIP_METRICS = REPO_ROOT / "src" / "asset_pipeline" / "metrics" / "metrics.json"       # esportato dal Modulo C


def rel_posix(path: Path, base: Path = REPO_ROOT) -> str:
    """Percorso relativo alla radice del repo con '/', come richiesto dai contratti."""
    try:
        return Path(os.path.relpath(Path(path).resolve(), base)).as_posix()
    except ValueError:      # Windows: disco diverso, non esiste un percorso relativo
        return Path(path).resolve().as_posix()


def self_ignored_dir(path: Path) -> Path:
    """Crea una cartella di output che Git ignora, senza toccare il .gitignore condiviso."""
    path.mkdir(parents=True, exist_ok=True)
    marker = path / ".gitignore"
    if not marker.exists():
        marker.write_text("*\n", encoding="utf-8")
    return path
