"""Dati della pagina Benchmark: metriche del batch, calibrazione del giudice e retrieval CLIP."""
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Optional

from ..benchmark.metrics import build_report
from ..paths import rel_posix

log = logging.getLogger(__name__)


def _optional_json(path: Optional[Path], required: tuple[str, ...]) -> Optional[dict]:
    """JSON facoltativo: se manca o e' malformato la sezione risulta 'non disponibile'."""
    if path is None or not Path(path).is_file():
        return None
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    except ValueError as exc:
        log.warning("%s non leggibile: %s", path, exc)
        return None
    if not isinstance(data, dict) or not all(key in data for key in required):
        log.warning("%s ignorato: servono le chiavi %s", path, ", ".join(required))
        return None
    return data


def clip_metrics(path: Optional[Path]) -> Optional[dict]:
    """metrics.json del Modulo C (baseline, finetuned, loss_curve) -> dati della pagina."""
    data = _optional_json(path, ("baseline", "finetuned", "loss_curve"))
    if data is None:
        return None
    try:
        return {
            "epochs": [{"epoch": e["epoch"], "train_loss": e["train"], "val_loss": e["val"]}
                       for e in data["loss_curve"]],
            "recall": {name: {f"R@{k}": data[source][f"recall@{k}"] for k in (1, 5)}
                       for source, name in (("baseline", "zero_shot"), ("finetuned", "fine_tuned"))},
        }
    except (KeyError, TypeError) as exc:
        log.warning("%s ignorato: campo mancante o di tipo errato (%s)", path, exc)
        return None


def _benchmark(batch: Path) -> dict:
    report = build_report(batch)
    keys = ("scene_id", "category", "trap", "mode", "repeat", "success", "completed")
    runs = [{**{k: run[k] for k in keys},
             "relations": run["final"]["relations"],
             # stesso valore di "source" nelle sessioni: collega la scena a render e feedback
             "source": rel_posix(Path(batch) / run["mode"] / run["scene_id"] / "log.jsonl")}
            for run in report["runs"]]
    return {**{k: report[k] for k in ("summary", "by_category", "trap_scenes", "paired",
                                      "vlm_detection")},
            "mock": report["batch"].get("mode") == "mock", "runs": runs}


def dashboard_data(batch: Optional[Path], calibration: Optional[Path],
                   clip: Optional[Path]) -> dict:
    return {
        "benchmark": _benchmark(Path(batch)) if batch else None,
        "calibration": _optional_json(calibration, ("relations", "scene_validity",
                                                    "missing_objects")),
        "clip": clip_metrics(clip),
    }
