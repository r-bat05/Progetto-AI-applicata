"""Runner del benchmark: esegue le scene SENZA (baseline) e CON (verified) il ciclo VLM.

Per ogni turno ripete lo stesso ciclo di main.py:
    plan_from_voice -> apply_plan -> render_scene -> [solo verified] verify_render
Se il verificatore boccia il render, il pianificatore riceve lo STESSO comando, il grafo
CORRENTE (gia' modificato dal tentativo precedente) e il feedback; al massimo
`max_corrections` correzioni. La baseline fa un solo tentativo per turno.

File prodotti (percorsi nei log: relativi alla radice del repo, con "/"):
    <batch>/batch.json                        impostazioni del batch
    <batch>/<modo>/status.jsonl               esito di ogni esecuzione (done | failed)
    <batch>/<modo>/<scena>/log.jsonl          una riga RunLog per TENTATIVO
    <batch>/<modo>/<scena>/r<k>/t<T>_a<A>.*   render, glb e json di Blender

Il modulo D non importa A, B, C a livello di modulo: `real_pipeline()` li carica
solo quando serve.
"""
from __future__ import annotations

import json
import os
import shutil
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Callable, Optional

from ...contracts import AssetResult, RunLog, SceneActionPlan, SceneGraph, VLMFeedback
from ..paths import rel_posix
from ..vlm.judge import SKIPPED_PREFIX
from .batch_files import STATUS_FILE, append_line, append_status, drop_run, read_status, run_ids_in_log
from .schema import BenchmarkScene, load_dataset

MODES = ("baseline", "verified")
MODE_TAG = {"baseline": "base", "verified": "ver"}
DEFAULT_MAX_CORRECTIONS = 2
MAX_CONSECUTIVE_FAILURES = 3

AssetResolver = Callable[[str], AssetResult]
Progress = Callable[[str], None]


def _no_reset(scene_id: str) -> None:
    return None


@dataclass(frozen=True)
class Pipeline:
    """Le funzioni dei 4 moduli (firme di interfaces.py) + il reset della memoria del pianificatore."""
    name: str                                   # "real" | "mock" (finisce in batch.json come `mode`)
    plan_from_voice: Callable[[str, SceneGraph, Optional[VLMFeedback]], SceneActionPlan]
    apply_plan: Callable[[SceneGraph, SceneActionPlan, AssetResolver], SceneGraph]
    render_scene: Callable[[SceneGraph, Path, str], tuple[SceneGraph, Path, Path]]
    resolve_asset: AssetResolver
    verify_render: Callable[[Path, str, SceneGraph], VLMFeedback]
    reset_scene: Callable[[str], None] = _no_reset
    info: dict = field(default_factory=dict)    # modelli usati: salvati e controllati al --resume


def real_pipeline() -> Pipeline:
    """Pipeline vera: importa A, B, C solo qui (serve .env gia' caricato, cwd = radice repo)."""
    from ... import llm_client
    from ...asset_pipeline.api import resolve_asset
    from ...blender_engine.api import apply_plan, render_scene
    from ...voice_agent import api as voice
    from ..api import verify_render
    from ..vlm.judge import model_name

    return Pipeline(
        name="real",
        plan_from_voice=voice.plan_from_voice,
        apply_plan=apply_plan,
        render_scene=render_scene,
        resolve_asset=resolve_asset,
        verify_render=verify_render,
        # la cronologia del Modulo B e' per scene_id: senza reset la modalita' verified
        # erediterebbe quella della baseline. Se il branch di B non lo espone, nessun reset.
        reset_scene=getattr(voice, "reset_session", _no_reset),
        info={"llm_model": llm_client.MODEL, "vlm_model": model_name(),
              "unclear_policy": os.getenv("VLM_UNCLEAR_POLICY", "pass")},
    )


class RunFailed(Exception):
    """Un tentativo e' fallito: l'esecuzione viene segnata 'failed' (la scena conta come fallita)."""


def run_id_for(scene_id: str, mode: str, repeat: int) -> str:
    return f"{scene_id}-{MODE_TAG[mode]}-r{repeat}"


def _recording(resolver: AssetResolver, sink: list[AssetResult]) -> AssetResolver:
    def wrapped(description: str) -> AssetResult:
        result = resolver(description)
        sink.append(result)
        return result
    return wrapped


def _feedback_key(feedback: VLMFeedback) -> tuple:
    return (tuple(sorted(feedback.missing_objects)), tuple(sorted(feedback.failed_relations)))


def _ops(plan: Optional[SceneActionPlan]) -> str:
    return ", ".join(a.op for a in plan.actions) if plan and plan.actions else "nessuna azione"


def _run_turn(pipeline: Pipeline, graph: SceneGraph, turn: int, command: str, run_id: str,
              verified: bool, max_corrections: int, files_dir: Path, log_path: Path,
              progress: Progress, audio_path: Optional[str] = None) -> SceneGraph:
    """Un turno = 1 tentativo (baseline) o fino a 1 + max_corrections (verified).
    Scrive una riga RunLog per tentativo e ritorna il grafo dell'ultimo render."""
    feedback: Optional[VLMFeedback] = None
    previous_key = None
    for attempt in range(1 + (max_corrections if verified else 0)):
        started = time.perf_counter()
        assets: list[AssetResult] = []
        plan = rendered = png = glb = verdict = None
        error = ""
        try:
            plan = pipeline.plan_from_voice(command, graph, feedback)
            applied = pipeline.apply_plan(graph, plan, _recording(pipeline.resolve_asset, assets))
            rendered, png, glb = pipeline.render_scene(applied, files_dir, f"t{turn}_a{attempt}")
            for produced in (png, glb):
                if not Path(produced).is_file():
                    raise FileNotFoundError(f"file di render mancante: {produced}")
            if verified:
                verdict = pipeline.verify_render(Path(png), command, rendered)
        except Exception as exc:  # noqa: BLE001 - qualunque errore di un modulo = esecuzione fallita
            error = f"{type(exc).__name__}: {exc}"
        ok = not error
        row = RunLog(
            run_id=run_id, turn=turn, attempt=attempt, user_command=command,
            verification_enabled=verified, audio_path=audio_path, plan=plan, graph_before=graph,
            graph_after=rendered if ok else None,           # None = render fallito (lo legge metrics)
            render_path=rel_posix(Path(png)) if ok else None,
            glb_path=rel_posix(Path(glb)) if ok else None,
            assets=assets, vlm_feedback=verdict,
            duration_s=round(time.perf_counter() - started, 2),
        )
        append_line(log_path, row.model_dump_json())
        where = f"turno {turn}, tentativo {attempt}"
        if error:
            raise RunFailed(f"{where}: {error}")
        progress(f"      t{turn} a{attempt}: {_ops(plan)}"
                 + (f" -> {'valido' if verdict.is_valid else 'NON valido'}" if verdict else ""))
        if verdict is not None and verdict.fix_suggestion.startswith(SKIPPED_PREFIX):
            raise RunFailed(f"{where}: VLM non raggiungibile ({verdict.fix_suggestion[:200]})")
        graph = rendered
        if not verified or verdict.is_valid:
            break
        key = _feedback_key(verdict)
        if key == previous_key:         # stesso feedback due volte di fila: nessun progresso
            break
        previous_key, feedback = key, verdict
    return graph


def run_one(pipeline: Pipeline, scene: BenchmarkScene, mode: str, repeat: int, mode_dir: Path,
            max_corrections: int, progress: Progress) -> dict:
    """Esegue una scena in una modalita'. Non solleva (tranne Ctrl+C): ritorna il record di stato."""
    verified = mode == "verified"
    run_id = run_id_for(scene.scene_id, mode, repeat)
    scene_dir = mode_dir / scene.scene_id
    log_path = scene_dir / "log.jsonl"
    files_dir = scene_dir / f"r{repeat}"
    scene_dir.mkdir(parents=True, exist_ok=True)
    drop_run(log_path, run_id)                      # niente righe doppie se si rilancia
    shutil.rmtree(files_dir, ignore_errors=True)    # niente file di run precedenti da rileggere
    started = time.perf_counter()
    turns_done, status, reason = 0, "done", ""
    try:
        pipeline.reset_scene(scene.scene_id)
        graph = SceneGraph(scene_id=scene.scene_id)
        for turn, spec in enumerate(scene.turns, 1):
            graph = _run_turn(pipeline, graph, turn, spec.command, run_id, verified,
                              max_corrections, files_dir, log_path, progress)
            turns_done = turn
    except RunFailed as exc:
        status, reason = "failed", str(exc)
    except Exception as exc:  # noqa: BLE001 - es. reset_scene
        status, reason = "failed", f"{type(exc).__name__}: {exc}"
    return {
        "run_id": run_id, "scene_id": scene.scene_id, "mode": mode, "repeat": repeat,
        "status": status, "reason": reason, "turns_done": turns_done,
        "duration_s": round(time.perf_counter() - started, 1),
        "finished_at": datetime.now().isoformat(timespec="seconds"),
    }


def prepare_batch(batch_dir: Path, pipeline: Pipeline, max_corrections: Optional[int],
                  resume: bool) -> int:
    """Crea (o riapre con --resume) batch.json. Ritorna max_corrections da usare.
    Solleva ValueError se il batch non e' coerente (messaggio gia' pronto per l'utente)."""
    path = batch_dir / "batch.json"
    if path.exists():
        if not resume:
            raise ValueError(f"il batch {batch_dir.name} esiste gia': usa --resume per proseguirlo "
                             "oppure un altro --batch-id")
        stored = json.loads(path.read_text(encoding="utf-8"))
        if stored.get("mode") != pipeline.name:
            raise ValueError(f"il batch e' stato creato con --pipeline {stored.get('mode')}")
        for key, value in pipeline.info.items():
            if key in stored and stored[key] != value:
                raise ValueError(f"{key} e' cambiato ({stored[key]} -> {value}): un batch deve usare "
                                 "gli stessi modelli dall'inizio alla fine")
        if max_corrections is not None and max_corrections != stored["max_corrections"]:
            raise ValueError(f"--max-corrections {max_corrections} diverso da quello del batch "
                             f"({stored['max_corrections']})")
        return int(stored["max_corrections"])
    if resume:
        raise ValueError(f"--resume: batch {batch_dir} non trovato")
    if batch_dir.exists() and any(batch_dir.iterdir()):
        raise ValueError(f"{batch_dir} non e' vuota e non contiene batch.json: scegli un altro --batch-id")
    effective = DEFAULT_MAX_CORRECTIONS if max_corrections is None else max_corrections
    batch_dir.mkdir(parents=True, exist_ok=True)
    settings = {"batch_id": batch_dir.name, "mode": pipeline.name,
                "created": datetime.now().isoformat(timespec="seconds"),
                "max_corrections": effective, **pipeline.info}
    path.write_text(json.dumps(settings, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return effective


def select_scenes(scene_ids: Optional[list[str]]) -> list[BenchmarkScene]:
    scenes = load_dataset().scenes
    if not scene_ids:
        return list(scenes)
    known = {s.scene_id for s in scenes}
    unknown = sorted(set(scene_ids) - known)
    if unknown:
        raise ValueError(f"scene sconosciute: {', '.join(unknown)}")
    wanted = set(scene_ids)
    return [s for s in scenes if s.scene_id in wanted]       # ordine del dataset


@dataclass
class BatchResult:
    done: int = 0
    failed: int = 0
    skipped: int = 0
    aborted: bool = False


def run_batch(pipeline: Pipeline, batch_dir: Path, scenes: list[BenchmarkScene],
              modes: tuple[str, ...] = MODES, repeats: int = 1,
              max_corrections: Optional[int] = None, resume: bool = False,
              progress: Progress = print) -> BatchResult:
    """Ordine: scena -> ripetizione -> modalita', cosi' un'interruzione lascia coppie complete."""
    max_corrections = prepare_batch(batch_dir, pipeline, max_corrections, resume)
    statuses = {m: read_status(batch_dir / m / STATUS_FILE) for m in modes}
    result = BatchResult()
    consecutive = 0
    total = len(scenes) * repeats * len(modes)
    n = 0
    for scene in scenes:
        for repeat in range(1, repeats + 1):
            for mode in modes:
                n += 1
                mode_dir = batch_dir / mode
                run_id = run_id_for(scene.scene_id, mode, repeat)
                if (statuses[mode].get(run_id, {}).get("status") == "done"
                        and run_id in run_ids_in_log(mode_dir / scene.scene_id / "log.jsonl")):
                    result.skipped += 1
                    progress(f"[{n}/{total}] {run_id}: gia' completa, salto")
                    continue
                progress(f"[{n}/{total}] {run_id}")
                record = run_one(pipeline, scene, mode, repeat, mode_dir, max_corrections, progress)
                append_status(mode_dir / STATUS_FILE, record)
                if record["status"] == "done":
                    result.done += 1
                    consecutive = 0
                    progress(f"    ok in {record['duration_s']}s")
                    continue
                result.failed += 1
                consecutive += 1
                progress(f"    FALLITA: {record['reason']}")
                if consecutive >= MAX_CONSECUTIVE_FAILURES:
                    result.aborted = True
                    progress(f"{consecutive} esecuzioni fallite di fila: mi fermo. Controlla LLM/VLM/Blender, "
                             "poi rilancia con --resume.")
                    return result
    return result
