## `src/eval_web/__init__.py`
```py

```

## `src/eval_web/__main__.py`
```py
"""CLI del Modulo D:  python -m src.eval_web <comando> [opzioni]"""
from __future__ import annotations

import argparse
import importlib.util
import json
import logging
import os
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path

from dotenv import load_dotenv

from ..contracts import SceneGraph
from .paths import CALIBRATION_RESULTS, CLIP_METRICS, MODULE_DIR, REPO_ROOT, self_ignored_dir

_WINDOWS_BLENDER = r"C:\Program Files\Blender Foundation\Blender 5.3\blender.exe"


def _check_dataset(_args) -> int:
    from .benchmark.schema import load_dataset
    scenes = load_dataset().scenes
    print(f"Dataset valido: {len(scenes)} scene, {sum(len(s.turns) for s in scenes)} turni, "
          f"{sum(len(s.final.relations) for s in scenes)} relazioni finali.")
    return 0


def _mock_logs(args) -> int:
    from .fixtures.mock_data import generate
    batch = generate(args.out)
    print(f"Dati FINTI generati in: {batch}")
    return 0


def _make_calibration(args) -> int:
    script = MODULE_DIR / "vlm" / "calibration_blender.py"
    options = [str(args.out.resolve()), "--engine", args.engine]
    blender = os.getenv("BLENDER_PATH") or shutil.which("blender")
    if not blender and Path(_WINDOWS_BLENDER).exists():
        blender = _WINDOWS_BLENDER
    if blender:
        command = [blender, "--background", "--python-exit-code", "1", "--python", str(script), "--", *options]
    elif importlib.util.find_spec("bpy"):
        command = [sys.executable, str(script), *options]
    else:
        print("Blender non trovato: imposta BLENDER_PATH nel file .env", file=sys.stderr)
        return 1
    code = subprocess.run(command).returncode
    print(f"Calibrazione scritta in {args.out}" if code == 0 else f"Blender ha fallito (codice {code})")
    return code


def _verify(args) -> int:
    from .vlm.judge import evaluate_render, model_name
    if args.case:
        from .vlm.calibration import CALIBRATION_DIR, CalibrationSet
        text = (CALIBRATION_DIR / "calibration.json").read_text(encoding="utf-8")
        case = {c.case_id: c for c in CalibrationSet.model_validate_json(text).cases}.get(args.case)
        if case is None:
            print(f"Caso sconosciuto: {args.case} (usa c01 ... c19)", file=sys.stderr)
            return 1
        image, graph, prompt = CALIBRATION_DIR / case.image, case.graph, case.user_prompt
        false = [f"{r.subject} {r.relation} {r.target}" for r in case.truth.relations if not r.holds]
        print(f"Immagine: {image}\nAtteso: is_valid={case.truth.is_valid} | relazioni false: {false} | "
              f"mancanti: {case.truth.missing_ids + case.truth.missing_names}")
    else:
        image, prompt = args.image, args.prompt
        # utf-8-sig: Windows PowerShell salva i file con il BOM
        graph = SceneGraph.model_validate_json(args.graph.read_text(encoding="utf-8-sig"))
    outcome = evaluate_render(image, prompt, graph)
    print(f"Modello: {model_name()} | stato: {outcome.status} | {outcome.duration_s}s")
    if outcome.judgement:
        print(outcome.judgement.model_dump_json(indent=2))
    print(outcome.feedback.model_dump_json(indent=2))
    return 0 if outcome.status == "ok" else 2


def _check_blender(_args) -> int:
    from ..blender_engine.api import render_scene   # import qui: BLENDER_PATH e' gia' caricato
    from .checks import run_probe
    try:
        results = run_probe(render_scene)
    except RuntimeError as exc:
        print(exc, file=sys.stderr)
        return 1
    print()
    for name, ok, detail in results:
        print(f"{'OK  ' if ok else 'FAIL'} {name} ({detail})")
    return 0 if all(ok for _, ok, _ in results) else 2


def _percent(value) -> str:
    return "n/d" if value is None else f"{value:.0%}"


def _calibrate(args) -> int:
    from .vlm.calibration import run_calibration
    from .vlm.judge import model_name
    print(f"Modello: {model_name()}")
    report = {"model": model_name(), **run_calibration(args.cases, progress=print)}
    self_ignored_dir(args.out.parent)
    args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nCasi valutati: {report['n_evaluated']}/{report['n_cases']}")
    for key, title in (("relations", "Errori di relazione"), ("scene_validity", "Scene non valide")):
        s = report[key]
        print(f"{title}: precision {_percent(s['precision'])}, recall {_percent(s['recall'])}, "
              f"F1 {_percent(s['f1'])}, accuracy {_percent(s['accuracy'])} "
              f"(tp {s['tp']}, fp {s['fp']}, fn {s['fn']}, tn {s['tn']})")
    m = report["missing_objects"]
    print(f"Oggetti mancanti: trovati {m['found']}/{m['expected']}, falsi allarmi {m['false_alarms']}")
    print(f"Verdetti 'unclear': {report['unclear_verdicts']}\nReport: {args.out}")
    return 0 if report["n_evaluated"] else 2


def _bench_eval(args) -> int:
    from .benchmark.metrics import build_report
    from .benchmark.report import format_scene, format_summary
    try:
        report = build_report(args.batch)
    except ValueError as exc:
        print(exc, file=sys.stderr)
        return 1
    if report["batch"].get("mode") == "mock":
        print("*** DATI DI PROVA (mock): i numeri NON sono risultati sperimentali ***\n")
    if args.scene:
        text = format_scene(report, args.scene.upper())
        if text is None:
            print(f"Scena {args.scene} non presente in {args.batch}", file=sys.stderr)
            return 1
        print(text)
        return 0
    out = args.out or args.batch / "results.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(format_summary(report))
    print(f"\nRisultati completi: {out}")
    return 0


def _bench_run(args) -> int:
    from .benchmark import runner
    out = args.out.resolve()                      # prima del chdir
    if args.pipeline == "real":
        os.chdir(REPO_ROOT)                       # A risolve i mesh relativi alla cartella corrente
        try:
            pipeline = runner.real_pipeline()
        except ImportError as exc:
            print(f"Moduli A/B/C non importabili ({exc}): unisci i loro branch a questo.", file=sys.stderr)
            return 1
    else:
        from .benchmark.mock_pipeline import mock_pipeline
        pipeline = mock_pipeline()
    batch_id = args.batch_id or datetime.now().strftime("%Y%m%d-%H%M%S")
    batch_dir = out / batch_id
    try:
        scenes = runner.select_scenes([s.strip().upper() for s in args.scenes.split(",") if s.strip()]
                                      if args.scenes else None)
        modes = tuple(m.strip() for m in args.modes.split(","))
        if not set(modes) <= set(runner.MODES):
            raise ValueError(f"--modes: valori ammessi {', '.join(runner.MODES)}")
        self_ignored_dir(out)
        print(f"Batch: {batch_dir}  (pipeline {args.pipeline})")
        result = runner.run_batch(pipeline, batch_dir, scenes, modes, args.repeats,
                                  args.max_corrections, args.resume, progress=print)
    except ValueError as exc:
        print(exc, file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print(f"\nInterrotto. Riprendi con: --batch-id {batch_id} --resume", file=sys.stderr)
        return 130
    print(f"\nCompletate {result.done}, fallite {result.failed}, saltate {result.skipped}.")
    if result.failed or result.aborted:
        print(f"Rilancia con: --batch-id {batch_id} --resume", file=sys.stderr)
    else:
        print(f"Metriche: python -m src.eval_web bench eval {batch_dir}")
    return 2 if result.failed or result.aborted else 0


def _site(args) -> int:
    from .site.build_site import build_site
    wanted = set(args.sessions.split(",")) if args.sessions else None
    glb = set(args.glb_sessions.split(",")) if args.glb_sessions else None
    if not args.runs and not args.bench:
        print("indica i log con --runs e/o un batch con --bench", file=sys.stderr)
        return 1
    try:
        count = build_site(args.runs, args.out, wanted, args.mock, glb,
                           args.bench, args.calibration, args.clip_metrics)
    except ValueError as exc:
        print(exc, file=sys.stderr)
        return 1
    print(f"{count} sessioni. Apri {args.out / 'index.html'}")
    return 0


def _deliverable(args) -> int:
    from .site.deliverable import make_deliverable
    extra = {s.strip() for s in args.glb_sessions.split(",") if s.strip()} if args.glb_sessions else set()
    try:
        count, check = make_deliverable(args.bench, args.out, args.runs, extra, args.calibration,
                                        args.clip_metrics, args.accept_failed)
    except ValueError as exc:
        print(exc, file=sys.stderr)
        return 1
    for text in check.warnings:
        print(f"ATTENZIONE: {text}")
    for text in check.errors:
        print(f"ERRORE: {text}", file=sys.stderr)
    if count is None:
        print("Nessun file scritto.", file=sys.stderr)
        return 2
    print(f"{count} sessioni. Apri {args.out / 'index.html'}, poi fai commit di {args.out.name}/")
    return 0


def _session(args) -> int:
    from .benchmark import runner
    from .session import AUDIO_SUFFIXES, Recorder, record_session
    # percorsi resi assoluti prima del chdir
    inputs = [str(Path(i).resolve()) if i.lower().endswith(AUDIO_SUFFIXES) else i for i in args.inputs]
    out = args.out.resolve()
    os.chdir(REPO_ROOT)                           # A risolve i mesh relativi alla cartella corrente
    try:
        recorder = Recorder(runner.real_pipeline(), out, args.name, not args.no_verify,
                            args.max_corrections)
    except ImportError as exc:
        print(f"Moduli A/B/C non importabili ({exc}): unisci i loro branch a questo.", file=sys.stderr)
        return 1
    except ValueError as exc:
        print(exc, file=sys.stderr)
        return 1
    return record_session(recorder, inputs, args.mic)


def main(argv: list[str] | None = None) -> int:
    load_dotenv()
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    parser = argparse.ArgumentParser(prog="python -m src.eval_web")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("check-dataset", help="valida le 30 scene").set_defaults(run=_check_dataset)

    p = sub.add_parser("mock-logs", help="genera log, PNG e GLB finti")
    p.add_argument("--out", type=Path, default=REPO_ROOT / "data" / "mock_runs")
    p.set_defaults(run=_mock_logs)

    p = sub.add_parser("make-calibration", help="rigenera i render di calibrazione con Blender")
    p.add_argument("--out", type=Path, default=MODULE_DIR / "fixtures" / "calibration")
    p.add_argument("--engine", choices=("eevee", "cycles"), default="eevee")
    p.set_defaults(run=_make_calibration)

    p = sub.add_parser("site", help="genera le pagine HTML dai log")
    p.add_argument("--runs", type=Path, nargs="+", default=[], help="cartelle o file di log")
    p.add_argument("--bench", type=Path, help="batch per la dashboard (cartella con baseline/ e verified/)")
    p.add_argument("--calibration", type=Path, default=CALIBRATION_RESULTS)
    p.add_argument("--clip-metrics", type=Path, default=CLIP_METRICS,
                   help="metrics.json del Modulo C (default: src/asset_pipeline/metrics/metrics.json)")
    p.add_argument("--out", type=Path, default=REPO_ROOT / "deliverable_html")
    p.add_argument("--sessions", help="run_id da includere, separati da virgole (default: tutti)")
    p.add_argument("--glb-sessions", help="run_id di cui includere il modello 3D (default: tutti)")
    p.add_argument("--mock", action="store_true", help="forza il banner DATI DI PROVA")
    p.set_defaults(run=_site)

    p = sub.add_parser("session", help="registra una sessione dimostrativa a voce o a testo")
    p.add_argument("inputs", nargs="*", help="comandi o file audio, in ordine (vuoto = interattivo)")
    p.add_argument("--name", required=True, help="nome della sessione (lettere, cifre, - e _)")
    p.add_argument("--mic", type=float, help="secondi registrati dal microfono premendo Invio")
    p.add_argument("--no-verify", action="store_true", help="senza ciclo VLM")
    p.add_argument("--max-corrections", type=int, default=2)
    p.add_argument("--out", type=Path, default=REPO_ROOT / "data" / "sessions")
    p.set_defaults(run=_session)

    p = sub.add_parser("deliverable", help="rigenera deliverable_html/ dai run definitivi")
    p.add_argument("--bench", type=Path, required=True, help="batch reale completo")
    p.add_argument("--runs", type=Path, nargs="+", default=[], help="log delle sessioni dimostrative")
    p.add_argument("--glb-sessions", help="run_id del benchmark di cui includere il modello 3D")
    p.add_argument("--calibration", type=Path, default=CALIBRATION_RESULTS)
    p.add_argument("--clip-metrics", type=Path, default=CLIP_METRICS)
    p.add_argument("--accept-failed", action="store_true",
                   help="accetta le scene fallite (dopo aver letto i motivi): contano come errori")
    p.add_argument("--out", type=Path, default=REPO_ROOT / "deliverable_html")
    p.set_defaults(run=_deliverable)

    p = sub.add_parser("verify", help="verifica un render col VLM")
    p.add_argument("--case", help="caso di calibrazione (es. c01), al posto delle tre opzioni sotto")
    p.add_argument("--image", type=Path)
    p.add_argument("--graph", type=Path, help="file JSON di un SceneGraph")
    p.add_argument("--prompt")
    p.set_defaults(run=_verify)

    sub.add_parser("check-blender", help="controlla il posizionamento del Modulo A (serve Blender)"
                   ).set_defaults(run=_check_blender)

    p = sub.add_parser("calibrate", help="misura precision/recall del giudice VLM")
    p.add_argument("--cases", type=Path, default=MODULE_DIR / "fixtures" / "calibration" / "calibration.json")
    p.add_argument("--out", type=Path, default=CALIBRATION_RESULTS)
    p.set_defaults(run=_calibrate)

    bench = sub.add_parser("bench", help="benchmark sulle 30 scene").add_subparsers(
        dest="bench_command", required=True)
    p = bench.add_parser("run", help="esegue le scene senza e con il ciclo VLM")
    p.add_argument("--pipeline", choices=("real", "mock"), required=True,
                   help="real = moduli A/B/C/D veri; mock = pipeline finta, solo per provare il runner")
    p.add_argument("--batch-id", help="nome del batch (default: data-ora); obbligatorio con --resume")
    p.add_argument("--out", type=Path, default=None,
                   help="default: data/runs (real) oppure data/mock_runs (mock)")
    p.add_argument("--scenes", help="elenco separato da virgole, es. S01,S09,S21 (default: tutte)")
    p.add_argument("--modes", default="baseline,verified")
    p.add_argument("--repeats", type=int, default=1)
    p.add_argument("--max-corrections", type=int, default=None,
                   help=f"correzioni per turno in verified (default {2}, o quello del batch con --resume)")
    p.add_argument("--resume", action="store_true", help="salta le esecuzioni gia' complete")
    p.set_defaults(run=_bench_run)

    p = bench.add_parser("eval", help="calcola le metriche dai log di un batch")
    p.add_argument("batch", type=Path, help="cartella con baseline/ e verified/")
    p.add_argument("--out", type=Path, help="default: <batch>/results.json")
    p.add_argument("--scene", help="mostra il dettaglio di una scena (es. S09), senza scrivere file")
    p.set_defaults(run=_bench_eval)

    args = parser.parse_args(argv)
    if args.command == "bench" and args.bench_command == "run":
        if args.resume and not args.batch_id:
            parser.error("--resume richiede --batch-id")
        if args.repeats < 1 or (args.max_corrections is not None and args.max_corrections < 0):
            parser.error("--repeats deve essere >= 1 e --max-corrections >= 0")
        if args.out is None:
            args.out = REPO_ROOT / "data" / ("runs" if args.pipeline == "real" else "mock_runs")
    if args.command == "session":
        if args.max_corrections < 0 or (args.mic is not None and args.mic <= 0):
            parser.error("--max-corrections deve essere >= 0 e --mic > 0")
        if args.mic and args.inputs:
            parser.error("--mic vale solo in modalita' interattiva (senza comandi in riga)")
    if args.command == "verify" and not args.case and None in (args.image, args.graph, args.prompt):
        parser.error("verify richiede --case oppure --image, --graph e --prompt")
    return args.run(args)


if __name__ == "__main__":
    sys.exit(main())
```

## `src/eval_web/api.py`
```py
"""MEMBRO 4 - API ufficiale del modulo (firma in src/interfaces.py)."""
from __future__ import annotations

from pathlib import Path

from ..contracts import SceneGraph, VLMFeedback
from .vlm.judge import evaluate_render


def verify_render(render_path: Path, user_prompt: str, graph: SceneGraph) -> VLMFeedback:
    """Il VLM confronta il render con il grafo e la richiesta.

    Non solleva eccezioni: se il VLM non e' raggiungibile restituisce is_valid=True
    con fix_suggestion che inizia per "VERIFICATION_SKIPPED".
    """
    return evaluate_render(Path(render_path), user_prompt, graph).feedback
```

## `src/eval_web/benchmark/__init__.py`
```py

```

## `src/eval_web/benchmark/batch_files.py`
```py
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
```

## `src/eval_web/benchmark/geometry_eval.py`
```py
"""Valutazione geometrica (oggettiva, senza VLM) di un grafo di scena contro la ground-truth.

Ogni oggetto e' ridotto alla sua AABB: position = centro della base, bbox_size = ingombro.
bbox_size e' gia' allineata agli assi del MONDO (il Modulo A la misura dopo aver applicato
rotazione e scala), quindi rotation_deg qui NON va riapplicata.
Le relazioni seguono gli assi del mondo di contracts.py, non il punto di vista della camera.
Si guarda dove stanno davvero gli oggetti: le spatial_relations dichiarate nel grafo sono ignorate.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Literal, Optional

from ...contracts import Relation, SceneGraph, SceneObject, Vec3
from .schema import BenchmarkScene, GTObject

Status = Literal["satisfied", "violated", "missing_object", "not_evaluable"]
STATUSES: tuple[Status, ...] = ("satisfied", "violated", "missing_object", "not_evaluable")

# asse (0 = x, 1 = y) e segno dello scarto soggetto - riferimento
_DIRECTIONS = {"left_of": (0, -1), "right_of": (0, 1), "in_front_of": (1, -1), "behind": (1, 1)}
# Parole dopo cui il nome principale e' finito. I composti col trattino ("built-in",
# "south-facing") restano interi.
_CLAUSE = re.compile(
    r"(?<![\w-])(?:with|in|on|onto|for|and|near|under|underneath|beneath|from|that|next|beside"
    r"|behind|between|by|facing|against|above|below|over|atop|inside|to|at|made\s+(?:of|out))"
    r"(?![\w-])|,")
_COLLECTIVES = {"stack", "pile", "set", "chest", "group", "row", "bunch", "pair", "collection"}


@dataclass(frozen=True)
class GeoTol:
    """Soglie del benchmark: vanno fissate PRIMA del run finale."""
    support_m: float = 0.05     # |base del soggetto - cima dell'appoggio|
    overlap_m: float = 0.02     # sovrapposizione tollerata tra due ingombri
    next_to_m: float = 0.60     # distanza massima nel piano per next_to
    focal_mm: float = 0.5
    height_m: float = 0.05      # variazione minima di quota per "camera piu' bassa/alta"
    eps: float = 1e-6           # solo per gli arrotondamenti in virgola mobile


@dataclass(frozen=True)
class Box:
    lo: Vec3
    hi: Vec3

    @classmethod
    def of(cls, obj: SceneObject) -> Optional["Box"]:
        if obj.bbox_size is None:
            return None
        (x, y, z), (w, d, h) = obj.position, obj.bbox_size
        return cls((x - w / 2, y - d / 2, z), (x + w / 2, y + d / 2, z + h))

    def center(self, axis: int) -> float:
        return (self.lo[axis] + self.hi[axis]) / 2

    def overlap(self, other: "Box", axis: int) -> float:
        """Lunghezza comune sull'asse; negativa = distanza tra i due."""
        return min(self.hi[axis], other.hi[axis]) - max(self.lo[axis], other.lo[axis])


def _footprint_overlap(a: Box, b: Box) -> float:
    """> 0 se le impronte a terra si intersecano (vale la penetrazione minore)."""
    return min(a.overlap(b, 0), a.overlap(b, 1))


def _rests_on(a: Box, b: Box, tol: GeoTol) -> bool:
    return (abs(a.lo[2] - b.hi[2]) <= tol.support_m + tol.eps
            and _footprint_overlap(a, b) > tol.eps)


def check_relation(relation: Relation, a: Box, b: Box, tol: GeoTol = GeoTol()) -> tuple[bool, str]:
    """"a <relation> b" -> (vera, spiegazione con i numeri)."""
    if relation == "on_top_of":
        gap = a.lo[2] - b.hi[2]
        inside = all(b.lo[i] - tol.eps <= a.center(i) <= b.hi[i] + tol.eps for i in (0, 1))
        ok = abs(gap) <= tol.support_m + tol.eps and inside
        return ok, (f"base - cima = {gap:+.3f} m (ammessi ±{tol.support_m}), "
                    f"centro {'dentro' if inside else 'FUORI'} l'impronta")

    # Relazioni nel piano: le impronte devono essere separate. Esclude sia le compenetrazioni
    # sia il soggetto rimasto sopra (o sospeso sopra) il riferimento.
    penetration = _footprint_overlap(a, b)
    clear = penetration <= tol.overlap_m + tol.eps
    note = "" if clear else f"; impronte sovrapposte di {penetration:.3f} m"
    if relation == "next_to":
        gap = math.hypot(max(-a.overlap(b, 0), 0.0), max(-a.overlap(b, 1), 0.0))
        return (clear and gap <= tol.next_to_m + tol.eps,
                f"distanza nel piano = {gap:.3f} m (max {tol.next_to_m}){note}")

    axis, sign = _DIRECTIONS[relation]
    delta = (a.center(0) - b.center(0), a.center(1) - b.center(1))
    ok = delta[axis] * sign > tol.eps and abs(delta[axis]) + tol.eps >= abs(delta[1 - axis])
    wanted = f"d{'xy'[axis]} {'>' if sign > 0 else '<'} 0 e dominante"
    return ok and clear, f"dx = {delta[0]:+.3f}, dy = {delta[1]:+.3f} (serve {wanted}){note}"


# --- aggancio delle label della ground-truth agli oggetti del grafo ---------------------

def _singular(word: str) -> str:
    if len(word) > 3 and word.endswith("es") and word[:-2].endswith(("x", "ch", "sh", "ss")):
        return word[:-2]
    if len(word) > 2 and word.endswith("s") and not word.endswith("ss"):
        return word[:-1]
    return word


def words(text: str) -> tuple[str, ...]:
    return tuple(_singular(w) for w in re.findall(r"[a-z]+", text.lower()))


def head_phrase(description: str) -> tuple[str, ...]:
    """Gruppo nominale principale: "lamp with a shade" -> lamp, "stack of books" -> book."""
    parts = _CLAUSE.split(description.lower())[0].split(" of ")
    head = words(parts[0])
    if len(parts) > 1 and head and head[-1] in _COLLECTIVES:
        head = words(parts[1])
    if len(head) > 1 and head[-1] == "set":     # "television set"
        head = head[:-1]
    return head


def match_objects(gt_objects: list[GTObject], graph: SceneGraph) -> dict[str, Optional[SceneObject]]:
    """label -> oggetto del grafo (uno a uno), o None.

    Una keyword deve essere il NOME PRINCIPALE della descrizione o dell'id: cercarla ovunque
    farebbe contare "desk lamp" come scrivania.
    """
    candidates = []
    for gi, gt in enumerate(gt_objects):
        for oi, obj in enumerate(graph.objects):
            sources = ((2, head_phrase(obj.description)), (1, words(obj.id)))
            hits = [(level, len(kw)) for kw in map(words, gt.keywords)
                    for level, source in sources if kw and source[-len(kw):] == kw]
            if hits:        # prima la descrizione, poi la keyword piu' lunga, poi l'ordine
                level, length = max(hits)
                candidates.append((-level, -length, oi, gi))

    matched: dict[str, Optional[SceneObject]] = {gt.label: None for gt in gt_objects}
    used: set[int] = set()
    for *_, oi, gi in sorted(candidates):
        label = gt_objects[gi].label
        if matched[label] is None and oi not in used:
            matched[label] = graph.objects[oi]
            used.add(oi)
    return matched


# --- diagnostica fisica del grafo -------------------------------------------------------

def _boxes(graph: SceneGraph) -> list[tuple[str, Box]]:
    pairs = ((o.id, Box.of(o)) for o in graph.objects)
    return [(i, box) for i, box in pairs if box is not None]


def collisions(graph: SceneGraph, tol: GeoTol = GeoTol()) -> list[str]:
    """Coppie di oggetti che si compenetrano su tutti e tre gli assi."""
    boxes = _boxes(graph)
    return [f"{i} / {j}" for n, (i, a) in enumerate(boxes) for j, b in boxes[n + 1:]
            if min(a.overlap(b, axis) for axis in range(3)) > tol.overlap_m + tol.eps]


def floating(graph: SceneGraph, tol: GeoTol = GeoTol()) -> list[str]:
    """Oggetti sollevati da terra senza nulla sotto che li regga."""
    boxes = _boxes(graph)
    return [i for i, a in boxes
            if a.lo[2] > tol.support_m + tol.eps
            and not any(j != i and _rests_on(a, b, tol) for j, b in boxes)]


# --- valutazione di un turno ------------------------------------------------------------

@dataclass
class MatchedObject:
    id: str
    position: Vec3
    bbox_size: Optional[Vec3]


@dataclass
class RelationResult:
    subject: str
    relation: str
    target: str
    status: Status
    detail: str


@dataclass
class Outcome:
    name: str
    ok: bool
    detail: str = ""


@dataclass
class TurnEval:
    turn: int                                   # da 1
    matched: dict[str, Optional[MatchedObject]]
    relations: list[RelationResult]
    present: list[Outcome]
    absent: list[Outcome]
    state: list[Outcome]
    collisions: list[str]
    floating: list[str]
    extra_objects: list[str]                    # oggetti del grafo senza label (anche doppioni)

    @property
    def relations_ok(self) -> bool:
        return all(r.status == "satisfied" for r in self.relations)

    @property
    def objects_ok(self) -> bool:
        return all(o.ok for o in self.present + self.absent)

    @property
    def full_ok(self) -> bool:
        return self.relations_ok and self.objects_ok and all(o.ok for o in self.state)


def _state_checks(scene: BenchmarkScene, turn: int, graph: Optional[SceneGraph],
                  previous: Optional[SceneGraph], matched: dict[str, Optional[SceneObject]],
                  tol: GeoTol) -> list[Outcome]:
    wanted = scene.turns[turn - 1].expect.state
    checks: list[Outcome] = []
    if wanted.lighting_preset:
        got = graph.lighting_preset if graph else None
        checks.append(Outcome("lighting_preset", got == wanted.lighting_preset,
                              f"atteso {wanted.lighting_preset}, trovato {got}"))
    if wanted.camera_focal_mm is not None:
        got = graph.camera_focal_mm if graph else None
        ok = got is not None and abs(got - wanted.camera_focal_mm) <= tol.focal_mm
        checks.append(Outcome("camera_focal_mm", ok,
                              f"atteso {wanted.camera_focal_mm:g}, trovato {got}"))
    if wanted.camera_height:
        if graph is None or previous is None:
            checks.append(Outcome("camera_height", False, "manca il grafo di confronto"))
        else:
            before, after = previous.camera_position[2], graph.camera_position[2]
            change = after - before if wanted.camera_height == "higher" else before - after
            checks.append(Outcome("camera_height", change > tol.height_m,
                                  f"attesa {wanted.camera_height}: z {before:.2f} -> {after:.2f}"))
    for label, preset in wanted.materials.items():
        got = matched[label].material_preset if matched[label] else None
        checks.append(Outcome(f"material:{label}", got == preset,
                              f"atteso {preset}, trovato {got}"))
    return checks


def evaluate_turn(scene: BenchmarkScene, turn: int, graph: Optional[SceneGraph],
                  previous: Optional[SceneGraph] = None, tol: GeoTol = GeoTol()) -> TurnEval:
    """graph: grafo alla fine del turno (None = turno mai arrivato in fondo -> tutto fallito).
    previous: grafo alla fine del turno precedente (serve per camera piu' bassa/alta)."""
    expect = scene.turns[turn - 1].expect
    matched = match_objects(scene.objects, graph) if graph else {o.label: None for o in scene.objects}

    relations = []
    for r in expect.relations:
        subject, target = matched[r.subject], matched[r.target]
        if subject is None or target is None:
            missing = [n for n, o in ((r.subject, subject), (r.target, target)) if o is None]
            status, detail = "missing_object", f"assente: {', '.join(missing)}"
        else:
            a, b = Box.of(subject), Box.of(target)
            if a is None or b is None:
                status, detail = "not_evaluable", "bbox_size mancante"
            else:
                ok, detail = check_relation(r.relation, a, b, tol)
                status = "satisfied" if ok else "violated"
        relations.append(RelationResult(r.subject, r.relation, r.target, status, detail))

    used = {o.id for o in matched.values() if o}
    return TurnEval(
        turn=turn,
        matched={k: MatchedObject(o.id, o.position, o.bbox_size) if o else None
                 for k, o in matched.items()},
        relations=relations,
        present=[Outcome(n, matched[n] is not None) for n in expect.objects_present],
        # senza grafo non si puo' dire che la rimozione sia riuscita
        absent=[Outcome(n, graph is not None and matched[n] is None) for n in expect.objects_absent],
        state=_state_checks(scene, turn, graph, previous, matched, tol),
        collisions=collisions(graph, tol) if graph else [],
        floating=floating(graph, tol) if graph else [],
        extra_objects=[o.id for o in graph.objects if o.id not in used] if graph else [],
    )
```

## `src/eval_web/benchmark/metrics.py`
```py
"""Metriche del benchmark: log RunLog di un batch -> confronto con/senza ciclo VLM.

Struttura attesa:  <batch>/<baseline|verified>/<scene_id>/log.jsonl  (+ <batch>/batch.json)
La metrica principale (RSR) usa il grafo dell'ultimo tentativo del turno finale.
"""
from __future__ import annotations

import json
import math
import re
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Optional

from ...contracts import RunLog
from ..vlm.calibration import _cell, _scores
from ..vlm.judge import SKIPPED_PREFIX
from .batch_files import STATUS_FILE, read_status
from .geometry_eval import STATUSES, GeoTol, TurnEval, evaluate_turn
from .schema import BenchmarkScene, load_dataset

MODES = ("baseline", "verified")
CATEGORIES = ("base", "spatial", "multiturn")
_REPEAT = re.compile(r"-r(\d+)$")


@dataclass
class RunEval:
    """Una scena eseguita una volta in una modalita'."""
    scene_id: str
    category: str
    trap: bool
    mode: str
    repeat: int
    completed: bool                 # tutti i turni arrivati in fondo
    turns: list[TurnEval]
    final: TurnEval
    attempts_per_turn: list[int]
    duration_s: float
    vlm_calls: int
    vlm_skipped: int                # verify_render senza risposta del VLM (fail-open)
    vlm_matrix: list[int]           # [tp, fp, fn, tn], positivo = "scena sbagliata"
    assets: dict[str, int]
    render_path: Optional[str]

    @property
    def success(self) -> bool:
        return self.completed and self.final.relations_ok

    @property
    def full_success(self) -> bool:
        return self.completed and self.final.full_ok


def evaluate_run(scene: BenchmarkScene, logs: list[RunLog], mode: str, repeat: int = 1,
                 completed: bool = True, tol: GeoTol = GeoTol()) -> RunEval:
    """logs: le righe di una sola esecuzione, in ordine. Vuoti o parziali = scena fallita."""
    by_turn: dict[int, list[RunLog]] = {}
    for entry in logs:
        if not 1 <= entry.turn <= len(scene.turns):
            raise ValueError(f"{scene.scene_id}: turno {entry.turn} non previsto dal dataset")
        by_turn.setdefault(entry.turn, []).append(entry)
    completed = (completed and len(by_turn) == len(scene.turns)
                 and by_turn[len(scene.turns)][-1].graph_after is not None)     # render fallito

    turns: list[TurnEval] = []
    previous = None
    matrix = [0, 0, 0, 0]
    calls = skipped = 0
    for turn in sorted(by_turn):
        for row in by_turn[turn]:
            feedback = row.vlm_feedback
            if feedback is None:
                continue
            if feedback.fix_suggestion.startswith(SKIPPED_PREFIX):
                skipped += 1
                continue
            calls += 1
            # il VLM giudica oggetti e relazioni, non luce/focale/materiali
            truth = evaluate_turn(scene, turn, row.graph_after, previous, tol)
            matrix[_cell(not (truth.relations_ok and truth.objects_ok), not feedback.is_valid)] += 1
        graph = by_turn[turn][-1].graph_after
        turns.append(evaluate_turn(scene, turn, graph, previous, tol))
        previous = graph or previous

    final = turns[-1] if completed else evaluate_turn(scene, len(scene.turns), None, tol=tol)
    return RunEval(
        scene_id=scene.scene_id, category=scene.category, trap=scene.trap, mode=mode, repeat=repeat,
        completed=completed, turns=turns, final=final,
        attempts_per_turn=[len(by_turn[t]) for t in sorted(by_turn)],
        duration_s=round(sum(e.duration_s for e in logs), 2),
        vlm_calls=calls, vlm_skipped=skipped, vlm_matrix=matrix,
        assets=dict(Counter(a.source for e in logs for a in e.assets)),
        render_path=logs[-1].render_path if logs else None,
    )


def read_log(path: Path, mode: str) -> dict[str, list[RunLog]]:
    """run_id -> righe. Se una esecuzione e' stata ripetuta nello stesso file vale l'ultima."""
    runs: dict[str, list[RunLog]] = {}
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            entry = RunLog.model_validate_json(line)
        except ValueError as exc:
            raise ValueError(f"{path}, riga {number}: log non valido ({exc})") from exc
        if entry.verification_enabled != (mode == "verified"):
            raise ValueError(f"{path}, riga {number}: verification_enabled non coerente con '{mode}'")
        if entry.turn == 1 and entry.attempt == 0:
            runs[entry.run_id] = []
        runs.setdefault(entry.run_id, []).append(entry)
    return runs


def load_batch(batch_dir: Path, tol: GeoTol = GeoTol()) -> list[RunEval]:
    """Valuta tutte le esecuzioni. Una cartella di scena senza log conta come fallita."""
    batch = Path(batch_dir)
    scenes = {s.scene_id: s for s in load_dataset().scenes}
    results: list[RunEval] = []
    for mode in MODES:
        # se il runner ha scritto status.jsonl, e' completa solo un'esecuzione segnata 'done'
        status_path = batch / mode / STATUS_FILE
        status = read_status(status_path)
        for folder in sorted(p for p in (batch / mode).glob("*") if p.is_dir()):
            scene = scenes.get(folder.name)
            if scene is None:
                raise ValueError(f"{folder}: scena non presente nel dataset")
            log_path = folder / "log.jsonl"
            runs = read_log(log_path, mode) if log_path.exists() else {}
            for run_id, logs in (runs or {"": []}).items():
                match = _REPEAT.search(run_id)
                done = not status_path.exists() or status.get(run_id, {}).get("status") == "done"
                results.append(evaluate_run(scene, logs, mode, int(match[1]) if match else 1,
                                            completed=done, tol=tol))
    if not results:
        raise ValueError(f"nessuna esecuzione trovata in {batch}")
    return results


def _ratio(part: float, whole: float) -> Optional[float]:
    return part / whole if whole else None


def aggregate(runs: list[RunEval]) -> dict:
    relations = [r for run in runs for r in run.final.relations]
    status = Counter(r.status for r in relations)
    per_turn = [n for run in runs for n in run.attempts_per_turn]
    assets = sum((Counter(run.assets) for run in runs), Counter())
    total_s = sum(run.duration_s for run in runs)

    def outcomes(name: str) -> dict:
        items = [o for run in runs for o in getattr(run.final, name)]
        return {"expected": len(items), "ok": sum(o.ok for o in items)}

    return {
        "runs": len(runs),
        "incomplete": sum(not r.completed for r in runs),
        "relations": {"expected": len(relations), **{s: status[s] for s in STATUSES}},
        # le relazioni non valutabili restano nel denominatore: stima prudente
        "rsr": _ratio(status["satisfied"], len(relations)),
        "scene_success": _ratio(sum(r.success for r in runs), len(runs)),
        "full_success": _ratio(sum(r.full_success for r in runs), len(runs)),
        "objects_present": outcomes("present"),
        "objects_absent": outcomes("absent"),
        "state": outcomes("state"),
        "collisions": sum(len(r.final.collisions) for r in runs),
        "floating": sum(len(r.final.floating) for r in runs),
        "extra_objects": sum(len(r.final.extra_objects) for r in runs),
        "assets": dict(assets),
        "mock_share": _ratio(assets["mock"], sum(assets.values())),
        "turns": len(per_turn),
        "attempts_per_turn": _ratio(sum(per_turn), len(per_turn)),
        "attempts_histogram": {str(k): v for k, v in sorted(Counter(per_turn).items())},
        "total_s": round(total_s, 2),
        "seconds_per_turn": _ratio(total_s, len(per_turn)),
        "vlm_calls": sum(r.vlm_calls for r in runs),
        "vlm_skipped": sum(r.vlm_skipped for r in runs),
    }


def mcnemar_exact(only_first: int, only_second: int) -> float:
    """p-value esatto (binomiale, due code) sulle coppie discordanti."""
    n = only_first + only_second
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, k) for k in range(min(only_first, only_second) + 1))
    return min(1.0, 2 * tail / 2 ** n)


def paired(runs: list[RunEval]) -> dict:
    """Confronto scena per scena. Con piu' ripetizioni, riuscita = successo nella maggioranza."""
    by_scene: dict[str, dict[str, list[bool]]] = {}
    for run in runs:
        by_scene.setdefault(run.scene_id, {}).setdefault(run.mode, []).append(run.success)

    groups: dict[str, list[str]] = {k: [] for k in
                                    ("recovered", "worsened", "both_ok", "both_failed", "unpaired")}
    for scene_id, modes in sorted(by_scene.items()):
        if set(modes) != set(MODES):
            groups["unpaired"].append(scene_id)
            continue
        base, ver = (sum(modes[m]) * 2 > len(modes[m]) for m in MODES)
        key = ("both_ok" if base and ver else "recovered" if ver else
               "worsened" if base else "both_failed")
        groups[key].append(scene_id)
    return {**groups,
            "mcnemar_p": mcnemar_exact(len(groups["recovered"]), len(groups["worsened"]))}


def build_report(batch_dir: Path, tol: GeoTol = GeoTol()) -> dict:
    """Tutto cio' che va in results.json (letto poi dalla dashboard)."""
    runs = load_batch(batch_dir, tol)
    info_path = Path(batch_dir) / "batch.json"
    info = json.loads(info_path.read_text(encoding="utf-8-sig")) if info_path.exists() else {}

    def per_mode(subset: list[RunEval]) -> dict:
        groups = {m: [r for r in subset if r.mode == m] for m in MODES}
        return {m: aggregate(g) for m, g in groups.items() if g}

    repeats = sorted({r.repeat for r in runs})
    detection = [sum(cells) for cells in zip(*(r.vlm_matrix for r in runs))]
    return {
        "batch": info,
        "tolerances": asdict(tol),
        "summary": per_mode(runs),
        "by_category": {c: per_mode([r for r in runs if r.category == c])
                        for c in CATEGORIES if any(r.category == c for r in runs)},
        "trap_scenes": per_mode([r for r in runs if r.trap]),
        "rsr_per_repeat": {str(k): {m: a["rsr"] for m, a in
                                    per_mode([r for r in runs if r.repeat == k]).items()}
                           for k in repeats},
        "paired": paired(runs),
        "vlm_detection": _scores(*detection),
        "runs": [{**asdict(r), "success": r.success, "full_success": r.full_success}
                 for r in runs],
    }
```

## `src/eval_web/benchmark/mock_pipeline.py`
```py
"""Pipeline FINTA (--pipeline mock): serve solo a provare il runner, senza Blender ne' LLM.

Non misura nulla del sistema vero: i risultati escono marcati `mode: "mock"`.
Gli errori sono iniettati con le stesse costanti di fixtures/mock_data.py:
- scene in FIXED_AT: al turno finale il primo render e' sbagliato, la correzione lo sistema
  (se il valore e' None non si sistema mai);
- FALSE_ALARM: il primo render e' giusto, ma il "VLM" lo boccia e la correzione lo rovina.
Il "VLM" finto e' un oracolo: controlla con geometry_eval le relazioni dichiarate nel grafo.
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Optional

from ...contracts import (Action, AssetResult, SceneActionPlan, SceneGraph, SceneObject,
                          VLMFeedback)
from ..fixtures.mock_data import (DESCRIPTIONS, FALSE_ALARM, FIXED_AT, SIZES, _asset, corrupt,
                                  graph_for, layout, plan_between, write_glb, write_png)
from .geometry_eval import Box, check_relation
from .runner import Pipeline
from .schema import BenchmarkScene, load_dataset

_TAG = re.compile(r"t(\d+)_a(\d+)")
_LABEL_OF = {desc: label for label, desc in DESCRIPTIONS.items()}


def _label(object_id: str) -> str:
    return object_id.rsplit("_", 1)[0]


class _Mock:
    def __init__(self) -> None:
        self.scenes: dict[str, BenchmarkScene] = {s.scene_id: s for s in load_dataset().scenes}
        self._targets: dict[tuple[str, int], SceneGraph] = {}

    # ---- helpers -------------------------------------------------------------------------
    def _scene_turn(self, graph: SceneGraph, command: str) -> tuple[BenchmarkScene, int]:
        scene = self.scenes[graph.scene_id]
        for turn, spec in enumerate(scene.turns, 1):
            if spec.command == command:
                return scene, turn
        raise ValueError(f"{scene.scene_id}: comando non presente nel dataset: {command!r}")

    def _target(self, scene: BenchmarkScene, turn: int) -> SceneGraph:
        key = (scene.scene_id, turn)
        if key not in self._targets:
            previous = SceneGraph(scene_id=scene.scene_id) if turn == 1 else self._target(scene, turn - 1)
            self._targets[key] = graph_for(scene, scene.turns[turn - 1].expect, previous)
        return self._targets[key]

    @staticmethod
    def _should_break(scene_id: str, final: bool, attempt: int) -> bool:
        if not final:
            return False
        if scene_id == FALSE_ALARM:
            return attempt >= 1
        if scene_id in FIXED_AT:
            fixed_at = FIXED_AT[scene_id]
            return fixed_at is None or attempt < min(fixed_at, 1)
        return False

    # ---- le 5 funzioni della pipeline ----------------------------------------------------
    def plan_from_voice(self, command: str, graph: SceneGraph,
                        feedback: Optional[VLMFeedback] = None) -> SceneActionPlan:
        scene, turn = self._scene_turn(graph, command)
        if feedback is None:
            return plan_between(command, graph, self._target(scene, turn))
        by_id = {o.id: o for o in graph.objects}
        subjects = dict.fromkeys(text.split()[0] for text in feedback.failed_relations)
        actions = [Action(op="move_relative", object_id=s, relations=by_id[s].spatial_relations)
                   for s in subjects if s in by_id and by_id[s].spatial_relations]
        return SceneActionPlan(transcript=command, actions=actions)

    def resolve_asset(self, description: str) -> AssetResult:
        return _asset(_LABEL_OF.get(description, description))

    def apply_plan(self, graph: SceneGraph, plan: SceneActionPlan, resolver) -> SceneGraph:
        g = graph.model_copy(deep=True)
        for a in plan.actions:
            by_id = {o.id: o for o in g.objects}
            if a.op == "add_object":
                asset = resolver(a.description)
                g.objects = [o for o in g.objects if o.id != a.object_id] + [SceneObject(
                    id=a.object_id, description=a.description, mesh_path=asset.mesh_path,
                    material_preset=a.material_preset, spatial_relations=list(a.relations))]
            elif a.op == "remove_object":
                g.objects = [o for o in g.objects if o.id != a.object_id]
                for o in g.objects:
                    o.spatial_relations = [r for r in o.spatial_relations if r.target_id != a.object_id]
            elif a.op == "move_relative" and a.object_id in by_id:
                by_id[a.object_id].spatial_relations = list(a.relations)
            elif a.op == "set_material" and a.object_id in by_id:
                by_id[a.object_id].material_preset = a.material_preset
            elif a.op == "set_light":
                g.lighting_preset = a.lighting_preset
            elif a.op == "set_camera":
                if a.camera_focal_mm:
                    g.camera_focal_mm = a.camera_focal_mm
                if a.camera_height_delta:
                    x, y, z = g.camera_position
                    g.camera_position = (x, y, round(z + a.camera_height_delta, 3))
        return g

    def render_scene(self, graph: SceneGraph, output_dir: Path,
                     tag: str = "step") -> tuple[SceneGraph, Path, Path]:
        match = _TAG.fullmatch(tag)
        if not match:
            raise ValueError(f"tag non valido: {tag!r} (atteso t<turno>_a<tentativo>)")
        turn, attempt = int(match[1]), int(match[2])
        scene = self.scenes[graph.scene_id]
        labels = [_label(o.id) for o in graph.objects]
        relations = [(_label(o.id), r.relation, _label(r.target_id))
                     for o in graph.objects for r in o.spatial_relations]
        positions = layout(labels, relations)
        rendered = graph.model_copy(deep=True)
        for o in rendered.objects:
            o.position, o.bbox_size = positions[_label(o.id)], SIZES[_label(o.id)]
        if (self._should_break(scene.scene_id, turn == len(scene.turns), attempt)
                and any(o.spatial_relations for o in rendered.objects)):
            rendered, _ = corrupt(rendered)
        output_dir.mkdir(parents=True, exist_ok=True)
        png, glb = output_dir / f"{tag}.png", output_dir / f"{tag}.glb"
        write_png(png, rendered)
        write_glb(glb, rendered)
        return rendered, png, glb

    def verify_render(self, render_path: Path, user_prompt: str, graph: SceneGraph) -> VLMFeedback:
        scene = self.scenes[graph.scene_id]
        by_id = {o.id: o for o in graph.objects}
        failed = []
        for o in graph.objects:
            for r in o.spatial_relations:
                a, b = Box.of(o), Box.of(by_id[r.target_id]) if r.target_id in by_id else None
                if a is None or b is None or not check_relation(r.relation, a, b)[0]:
                    failed.append(f"{o.id} {r.relation} {r.target_id}")
        if not failed and scene.scene_id == FALSE_ALARM and user_prompt == scene.turns[-1].command:
            first = next((o, r) for o in graph.objects for r in o.spatial_relations)
            failed = [f"{first[0].id} {first[1].relation} {first[1].target_id}"]   # falso allarme
        if not failed:
            return VLMFeedback(is_valid=True)
        return VLMFeedback(
            is_valid=False, failed_relations=failed,
            fix_suggestion=f"Not satisfied: {failed[0]}. Use move_relative on {failed[0].split()[0]}.")


def mock_pipeline() -> Pipeline:
    mock = _Mock()
    return Pipeline(name="mock", plan_from_voice=mock.plan_from_voice, apply_plan=mock.apply_plan,
                    render_scene=mock.render_scene, resolve_asset=mock.resolve_asset,
                    verify_render=mock.verify_render)
```

## `src/eval_web/benchmark/report.py`
```py
"""Stampa a terminale di results.json (solo testo compatibile con la console di Windows)."""
from __future__ import annotations

from typing import Optional


def _percent(value: Optional[float]) -> str:
    return "n/d" if value is None else f"{value:.1%}"


def _number(value: Optional[float], digits: int) -> str:
    return "n/d" if value is None else f"{value:.{digits}f}"


def _count(outcomes: dict) -> str:
    return f"{outcomes['ok']}/{outcomes['expected']}"


_ROWS = (
    ("Esecuzioni (incomplete)", lambda a: f"{a['runs']} ({a['incomplete']})"),
    ("RSR (turno finale)", lambda a: f"{_percent(a['rsr'])} "
     f"({a['relations']['satisfied']}/{a['relations']['expected']})"),
    ("  violate", lambda a: str(a["relations"]["violated"])),
    ("  con oggetto mancante", lambda a: str(a["relations"]["missing_object"])),
    ("  non valutabili (bbox)", lambda a: str(a["relations"]["not_evaluable"])),
    ("Scene con tutte le relazioni", lambda a: _percent(a["scene_success"])),
    ("Scene del tutto corrette", lambda a: _percent(a["full_success"])),
    ("Oggetti richiesti presenti", lambda a: _count(a["objects_present"])),
    ("Rimozioni riuscite", lambda a: _count(a["objects_absent"])),
    ("Luce/camera/materiali", lambda a: _count(a["state"])),
    ("Compenetrazioni / sospesi", lambda a: f"{a['collisions']} / {a['floating']}"),
    ("Oggetti in piu'", lambda a: str(a["extra_objects"])),
    ("Asset mock", lambda a: _percent(a["mock_share"])),
    ("Tentativi per turno", lambda a: _number(a["attempts_per_turn"], 2)),
    ("Secondi per turno", lambda a: _number(a["seconds_per_turn"], 1)),
    ("Chiamate VLM (saltate)", lambda a: f"{a['vlm_calls']} ({a['vlm_skipped']})"),
)

_PAIRS = (("recovered", "Recuperate dal VLM"), ("worsened", "Peggiorate dal VLM"),
          ("both_failed", "Fallite in entrambe"), ("unpaired", "Senza confronto"))


def format_summary(report: dict) -> str:
    summary = report["summary"]
    modes = list(summary)
    lines = [f"{'':<30}" + "".join(f"{m:>18}" for m in modes)]
    lines += [f"{title:<30}" + "".join(f"{value(summary[m]):>18}" for m in modes)
              for title, value in _ROWS]

    lines.append("\nPer categoria: RSR / scene con tutte le relazioni")
    groups = {**report["by_category"], "insidiose (trap)": report["trap_scenes"]}
    for name, by_mode in groups.items():
        lines.append(f"{name:<30}" + "".join(
            f"{_percent(by_mode[m]['rsr']) + ' / ' + _percent(by_mode[m]['scene_success']):>18}"
            if m in by_mode else f"{'-':>18}" for m in modes))

    paired = report["paired"]
    lines.append("")
    lines += [f"{title} ({len(paired[key])}): {', '.join(paired[key]) or '-'}"
              for key, title in _PAIRS]
    lines.append(f"Riuscite in entrambe: {len(paired['both_ok'])} | "
                 f"McNemar esatto p = {paired['mcnemar_p']:.4f}")

    d = report["vlm_detection"]
    if d["tp"] + d["fp"] + d["fn"] + d["tn"]:
        lines.append(f"Rilevamento errori del VLM (contro la geometria): precision "
                     f"{_percent(d['precision'])}, recall {_percent(d['recall'])} "
                     f"(tp {d['tp']}, fp {d['fp']}, fn {d['fn']}, tn {d['tn']})")
    incomplete = sum(a["incomplete"] for a in summary.values())
    if incomplete:
        lines.append(f"\nATTENZIONE: {incomplete} esecuzioni incomplete (fallite o interrotte): "
                     "rilancia `bench run --batch-id ... --resume` prima di leggere i numeri.")
    skipped = sum(a["vlm_skipped"] for a in summary.values())
    if skipped:
        lines.append(f"\nATTENZIONE: {skipped} verifiche saltate (VLM non raggiungibile): "
                     "il confronto con/senza VLM non e' affidabile per quelle scene.")
    return "\n".join(lines)


def _vector(values) -> str:
    return "n/d" if values is None else "(" + ", ".join(f"{v:g}" for v in values) + ")"


def format_scene(report: dict, scene_id: str) -> Optional[str]:
    """Dettaglio con i numeri, per i controlli a mano. None se la scena non c'e'."""
    runs = [r for r in report["runs"] if r["scene_id"] == scene_id]
    if not runs:
        return None
    lines: list[str] = []
    for run in runs:
        verdict = "RIUSCITA" if run["success"] else "NON riuscita"
        note = "" if run["completed"] else " (INCOMPLETA: non tutti i turni eseguiti)"
        lines.append(f"\n{scene_id} | {run['mode']} r{run['repeat']} | {verdict}{note}")
        for turn in run["turns"]:
            lines.append(f"  Turno {turn['turn']}")
            for label, obj in turn["matched"].items():
                found = "(assente)" if obj is None else (
                    f"{obj['id']}: pos {_vector(obj['position'])}, "
                    f"ingombro {_vector(obj['bbox_size'])}")
                lines.append(f"    {label:<11} {found}")
            for r in turn["relations"]:
                mark = "OK" if r["status"] == "satisfied" else "NO"
                lines.append(f"    [{mark}] {r['subject']} {r['relation']} {r['target']}: {r['detail']}")
            for o in turn["state"]:
                lines.append(f"    [{'OK' if o['ok'] else 'NO'}] {o['name']}: {o['detail']}")
            for o in turn["absent"]:
                lines.append(f"    [{'OK' if o['ok'] else 'NO'}] {o['name']} rimosso")
            for key, title in (("collisions", "compenetrazioni"), ("floating", "sospesi"),
                               ("extra_objects", "oggetti in piu'")):
                if turn[key]:
                    lines.append(f"    {title}: {', '.join(turn[key])}")
    return "\n".join(lines).lstrip("\n")
```

## `src/eval_web/benchmark/runner.py`
```py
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
```

## `src/eval_web/benchmark/scenes_30.json`
```json
{"version": 2, "scenes": [
 {"scene_id": "S01", "category": "base", "trap": false, "notes": "",
  "objects": [
    {"label": "desk", "keywords": ["desk"]},
    {"label": "lamp", "keywords": ["lamp"]}],
  "turns": [
    {"command": "Una scrivania di legno con una lampada appoggiata sopra.",
     "expect": {"objects_present": ["desk", "lamp"],
      "relations": [
        {"subject": "lamp", "relation": "on_top_of", "target": "desk"}]}}]},
 {"scene_id": "S02", "category": "base", "trap": false, "notes": "",
  "objects": [
    {"label": "desk", "keywords": ["desk"]},
    {"label": "chair", "keywords": ["chair", "armchair"]}],
  "turns": [
    {"command": "Metti una scrivania e una sedia davanti alla scrivania.",
     "expect": {"objects_present": ["desk", "chair"],
      "relations": [
        {"subject": "chair", "relation": "in_front_of", "target": "desk"}]}}]},
 {"scene_id": "S03", "category": "base", "trap": false, "notes": "",
  "objects": [
    {"label": "sofa", "keywords": ["sofa", "couch"]},
    {"label": "plant", "keywords": ["plant", "houseplant"]}],
  "turns": [
    {"command": "Un divano con una pianta alla sua sinistra.",
     "expect": {"objects_present": ["sofa", "plant"],
      "relations": [
        {"subject": "plant", "relation": "left_of", "target": "sofa"}]}}]},
 {"scene_id": "S04", "category": "base", "trap": false, "notes": "",
  "objects": [
    {"label": "table", "keywords": ["table"]},
    {"label": "vase", "keywords": ["vase"]},
    {"label": "stool", "keywords": ["stool"]}],
  "turns": [
    {"command": "Un tavolo con un vaso sopra e uno sgabello a destra del tavolo.",
     "expect": {"objects_present": ["table", "vase", "stool"],
      "relations": [
        {"subject": "vase", "relation": "on_top_of", "target": "table"},
        {"subject": "stool", "relation": "right_of", "target": "table"}]}}]},
 {"scene_id": "S05", "category": "base", "trap": false, "notes": "",
  "objects": [
    {"label": "bed", "keywords": ["bed"]},
    {"label": "nightstand", "keywords": ["nightstand", "bedside table", "night table"]}],
  "turns": [
    {"command": "Una camera da letto con un letto e un comodino accanto.",
     "expect": {"objects_present": ["bed", "nightstand"],
      "relations": [
        {"subject": "nightstand", "relation": "next_to", "target": "bed"}]}}]},
 {"scene_id": "S06", "category": "base", "trap": false, "notes": "",
  "objects": [
    {"label": "cabinet", "keywords": ["cabinet", "sideboard", "cupboard", "tv stand"]},
    {"label": "globe", "keywords": ["globe"]}],
  "turns": [
    {"command": "Un mobile basso con un mappamondo appoggiato in cima.",
     "expect": {"objects_present": ["cabinet", "globe"],
      "relations": [
        {"subject": "globe", "relation": "on_top_of", "target": "cabinet"}]}}]},
 {"scene_id": "S07", "category": "base", "trap": false, "notes": "",
  "objects": [
    {"label": "desk", "keywords": ["desk"]},
    {"label": "window", "keywords": ["window"]}],
  "turns": [
    {"command": "Una scrivania con una finestra dietro.",
     "expect": {"objects_present": ["desk", "window"],
      "relations": [
        {"subject": "window", "relation": "behind", "target": "desk"}]}}]},
 {"scene_id": "S08", "category": "base", "trap": false, "notes": "",
  "objects": [
    {"label": "desk", "keywords": ["desk"]},
    {"label": "laptop", "keywords": ["laptop", "laptop computer", "notebook computer"]},
    {"label": "bin", "keywords": ["bin", "trash can", "garbage can", "wastebasket", "waste basket"]}],
  "turns": [
    {"command": "Una scrivania con sopra un portatile, e un cestino vicino alla scrivania.",
     "expect": {"objects_present": ["desk", "laptop", "bin"],
      "relations": [
        {"subject": "laptop", "relation": "on_top_of", "target": "desk"},
        {"subject": "bin", "relation": "next_to", "target": "desk"}]}}]},
 {"scene_id": "S09", "category": "spatial", "trap": false, "notes": "catena di on_top_of",
  "objects": [
    {"label": "desk", "keywords": ["desk"]},
    {"label": "books", "keywords": ["book"]},
    {"label": "lamp", "keywords": ["lamp"]},
    {"label": "chair", "keywords": ["chair", "armchair"]},
    {"label": "plant", "keywords": ["plant", "houseplant"]}],
  "turns": [
    {"command": "Sulla scrivania c'è una pila di libri con sopra una lampada; davanti alla scrivania una sedia e alla sua sinistra una pianta.",
     "expect": {"objects_present": ["desk", "books", "lamp", "chair", "plant"],
      "relations": [
        {"subject": "books", "relation": "on_top_of", "target": "desk"},
        {"subject": "lamp", "relation": "on_top_of", "target": "books"},
        {"subject": "chair", "relation": "in_front_of", "target": "desk"},
        {"subject": "plant", "relation": "left_of", "target": "desk"}]}}]},
 {"scene_id": "S10", "category": "spatial", "trap": false, "notes": "",
  "objects": [
    {"label": "desk", "keywords": ["desk"]},
    {"label": "laptop", "keywords": ["laptop", "laptop computer", "notebook computer"]},
    {"label": "mug", "keywords": ["mug", "cup"]},
    {"label": "plant", "keywords": ["plant", "houseplant"]},
    {"label": "chair", "keywords": ["chair", "armchair"]}],
  "turns": [
    {"command": "Scrivania con un portatile sopra e una tazza a destra del portatile, sempre sulla scrivania. A sinistra della scrivania una pianta, davanti una sedia.",
     "expect": {"objects_present": ["desk", "laptop", "mug", "plant", "chair"],
      "relations": [
        {"subject": "laptop", "relation": "on_top_of", "target": "desk"},
        {"subject": "mug", "relation": "on_top_of", "target": "desk"},
        {"subject": "mug", "relation": "right_of", "target": "laptop"},
        {"subject": "plant", "relation": "left_of", "target": "desk"},
        {"subject": "chair", "relation": "in_front_of", "target": "desk"}]}}]},
 {"scene_id": "S11", "category": "spatial", "trap": false, "notes": "",
  "objects": [
    {"label": "sofa", "keywords": ["sofa", "couch"]},
    {"label": "table", "keywords": ["table"]},
    {"label": "vase", "keywords": ["vase"]},
    {"label": "books", "keywords": ["book"]},
    {"label": "lamp", "keywords": ["lamp"]}],
  "turns": [
    {"command": "Un divano con davanti un tavolino; sul tavolino un vaso e, a destra del vaso, dei libri. A destra del divano una lampada da terra.",
     "expect": {"objects_present": ["sofa", "table", "vase", "books", "lamp"],
      "relations": [
        {"subject": "table", "relation": "in_front_of", "target": "sofa"},
        {"subject": "vase", "relation": "on_top_of", "target": "table"},
        {"subject": "books", "relation": "on_top_of", "target": "table"},
        {"subject": "books", "relation": "right_of", "target": "vase"},
        {"subject": "lamp", "relation": "right_of", "target": "sofa"}]}}]},
 {"scene_id": "S12", "category": "spatial", "trap": true, "notes": "il soggetto viene nominato dopo il riferimento",
  "objects": [
    {"label": "desk", "keywords": ["desk"]},
    {"label": "plant", "keywords": ["plant", "houseplant"]},
    {"label": "bookshelf", "keywords": ["bookshelf", "bookcase", "book shelf", "shelving unit"]},
    {"label": "chair", "keywords": ["chair", "armchair"]},
    {"label": "globe", "keywords": ["globe"]}],
  "turns": [
    {"command": "A sinistra della scrivania c'è una pianta, dietro la scrivania una libreria, davanti una sedia e sopra la scrivania un mappamondo.",
     "expect": {"objects_present": ["desk", "plant", "bookshelf", "chair", "globe"],
      "relations": [
        {"subject": "plant", "relation": "left_of", "target": "desk"},
        {"subject": "bookshelf", "relation": "behind", "target": "desk"},
        {"subject": "chair", "relation": "in_front_of", "target": "desk"},
        {"subject": "globe", "relation": "on_top_of", "target": "desk"}]}}]},
 {"scene_id": "S13", "category": "spatial", "trap": false, "notes": "",
  "objects": [
    {"label": "bed", "keywords": ["bed"]},
    {"label": "nightstand", "keywords": ["nightstand", "bedside table", "night table"]},
    {"label": "lamp", "keywords": ["lamp"]},
    {"label": "clock", "keywords": ["clock"]},
    {"label": "wardrobe", "keywords": ["wardrobe", "closet", "armoire"]}],
  "turns": [
    {"command": "Un letto con a destra un comodino; sul comodino una lampada e, alla sinistra della lampada, una sveglia. A sinistra del letto un armadio.",
     "expect": {"objects_present": ["bed", "nightstand", "lamp", "clock", "wardrobe"],
      "relations": [
        {"subject": "nightstand", "relation": "right_of", "target": "bed"},
        {"subject": "lamp", "relation": "on_top_of", "target": "nightstand"},
        {"subject": "clock", "relation": "on_top_of", "target": "nightstand"},
        {"subject": "clock", "relation": "left_of", "target": "lamp"},
        {"subject": "wardrobe", "relation": "left_of", "target": "bed"}]}}]},
 {"scene_id": "S14", "category": "spatial", "trap": true, "notes": "frase relativa: la candela sta sui libri",
  "objects": [
    {"label": "table", "keywords": ["table"]},
    {"label": "books", "keywords": ["book"]},
    {"label": "candle", "keywords": ["candle"]},
    {"label": "stool", "keywords": ["stool"]},
    {"label": "window", "keywords": ["window"]}],
  "turns": [
    {"command": "La pila di libri su cui poggia la candela sta sul tavolo; il tavolo ha uno sgabello alla sua destra e una finestra alle spalle.",
     "expect": {"objects_present": ["table", "books", "candle", "stool", "window"],
      "relations": [
        {"subject": "books", "relation": "on_top_of", "target": "table"},
        {"subject": "candle", "relation": "on_top_of", "target": "books"},
        {"subject": "stool", "relation": "right_of", "target": "table"},
        {"subject": "window", "relation": "behind", "target": "table"}]}}]},
 {"scene_id": "S15", "category": "spatial", "trap": true, "notes": "inversione del punto di vista",
  "objects": [
    {"label": "chair", "keywords": ["chair", "armchair"]},
    {"label": "desk", "keywords": ["desk"]},
    {"label": "lamp", "keywords": ["lamp"]},
    {"label": "box", "keywords": ["box"]}],
  "turns": [
    {"command": "La sedia deve avere la scrivania dietro di sé. Sulla scrivania metti una lampada che abbia una scatola alla sua destra.",
     "expect": {"objects_present": ["chair", "desk", "lamp", "box"],
      "relations": [
        {"subject": "chair", "relation": "in_front_of", "target": "desk"},
        {"subject": "lamp", "relation": "on_top_of", "target": "desk"},
        {"subject": "box", "relation": "on_top_of", "target": "desk"},
        {"subject": "box", "relation": "right_of", "target": "lamp"}]}}]},
 {"scene_id": "S16", "category": "spatial", "trap": false, "notes": "",
  "objects": [
    {"label": "cabinet", "keywords": ["cabinet", "sideboard", "cupboard", "tv stand"]},
    {"label": "television", "keywords": ["television", "tv"]},
    {"label": "speaker", "keywords": ["speaker", "loudspeaker"]},
    {"label": "plant", "keywords": ["plant", "houseplant"]},
    {"label": "sofa", "keywords": ["sofa", "couch"]}],
  "turns": [
    {"command": "Un televisore sopra un mobile, una cassa a destra del mobile, una pianta a sinistra del mobile e un divano davanti al mobile.",
     "expect": {"objects_present": ["cabinet", "television", "speaker", "plant", "sofa"],
      "relations": [
        {"subject": "television", "relation": "on_top_of", "target": "cabinet"},
        {"subject": "speaker", "relation": "right_of", "target": "cabinet"},
        {"subject": "plant", "relation": "left_of", "target": "cabinet"},
        {"subject": "sofa", "relation": "in_front_of", "target": "cabinet"}]}}]},
 {"scene_id": "S17", "category": "spatial", "trap": false, "notes": "",
  "objects": [
    {"label": "desk", "keywords": ["desk"]},
    {"label": "window", "keywords": ["window"]},
    {"label": "chair", "keywords": ["chair", "armchair"]},
    {"label": "lamp", "keywords": ["lamp"]},
    {"label": "books", "keywords": ["book"]}],
  "turns": [
    {"command": "Una stanza di studio: scrivania con una finestra dietro e una sedia davanti; sopra la scrivania una lampada e dei libri alla destra della lampada.",
     "expect": {"objects_present": ["desk", "window", "chair", "lamp", "books"],
      "relations": [
        {"subject": "window", "relation": "behind", "target": "desk"},
        {"subject": "chair", "relation": "in_front_of", "target": "desk"},
        {"subject": "lamp", "relation": "on_top_of", "target": "desk"},
        {"subject": "books", "relation": "on_top_of", "target": "desk"},
        {"subject": "books", "relation": "right_of", "target": "lamp"}]}}]},
 {"scene_id": "S18", "category": "spatial", "trap": true, "notes": "negazione; 'alla sua sinistra' si riferisce al divano",
  "objects": [
    {"label": "sofa", "keywords": ["sofa", "couch"]},
    {"label": "stool", "keywords": ["stool"]},
    {"label": "mug", "keywords": ["mug", "cup"]},
    {"label": "table", "keywords": ["table"]},
    {"label": "lamp", "keywords": ["lamp"]}],
  "turns": [
    {"command": "Accanto al divano, non sopra, metti uno sgabello con una tazza appoggiata. Davanti al divano un tavolino, alla sua sinistra una lampada da terra.",
     "expect": {"objects_present": ["sofa", "stool", "mug", "table", "lamp"],
      "relations": [
        {"subject": "stool", "relation": "next_to", "target": "sofa"},
        {"subject": "mug", "relation": "on_top_of", "target": "stool"},
        {"subject": "table", "relation": "in_front_of", "target": "sofa"},
        {"subject": "lamp", "relation": "left_of", "target": "sofa"}]}}]},
 {"scene_id": "S19", "category": "spatial", "trap": false, "notes": "",
  "objects": [
    {"label": "dresser", "keywords": ["dresser", "drawers"]},
    {"label": "mirror", "keywords": ["mirror"]},
    {"label": "vase", "keywords": ["vase"]},
    {"label": "bottle", "keywords": ["bottle"]}],
  "turns": [
    {"command": "Una cassettiera con uno specchio dietro; sulla cassettiera un vaso e una bottiglia a sinistra del vaso.",
     "expect": {"objects_present": ["dresser", "mirror", "vase", "bottle"],
      "relations": [
        {"subject": "mirror", "relation": "behind", "target": "dresser"},
        {"subject": "vase", "relation": "on_top_of", "target": "dresser"},
        {"subject": "bottle", "relation": "on_top_of", "target": "dresser"},
        {"subject": "bottle", "relation": "left_of", "target": "vase"}]}}]},
 {"scene_id": "S20", "category": "spatial", "trap": false, "notes": "",
  "objects": [
    {"label": "desk", "keywords": ["desk"]},
    {"label": "monitor", "keywords": ["monitor", "computer screen"]},
    {"label": "keyboard", "keywords": ["keyboard"]},
    {"label": "mug", "keywords": ["mug", "cup"]}],
  "turns": [
    {"command": "Sulla scrivania un monitor, davanti al monitor una tastiera e a destra della tastiera una tazza.",
     "expect": {"objects_present": ["desk", "monitor", "keyboard", "mug"],
      "relations": [
        {"subject": "monitor", "relation": "on_top_of", "target": "desk"},
        {"subject": "keyboard", "relation": "on_top_of", "target": "desk"},
        {"subject": "keyboard", "relation": "in_front_of", "target": "monitor"},
        {"subject": "mug", "relation": "on_top_of", "target": "desk"},
        {"subject": "mug", "relation": "right_of", "target": "keyboard"}]}}]},
 {"scene_id": "S21", "category": "multiturn", "trap": false, "notes": "",
  "objects": [
    {"label": "desk", "keywords": ["desk"]},
    {"label": "window", "keywords": ["window"]},
    {"label": "chair", "keywords": ["chair", "armchair"]},
    {"label": "lamp", "keywords": ["lamp"]}],
  "turns": [
    {"command": "Una stanza di studio con una scrivania di legno davanti a una finestra, una sedia davanti alla scrivania e una lampada sopra, luce del mattino.",
     "expect": {"objects_present": ["desk", "window", "chair", "lamp"],
      "relations": [
        {"subject": "window", "relation": "behind", "target": "desk"},
        {"subject": "chair", "relation": "in_front_of", "target": "desk"},
        {"subject": "lamp", "relation": "on_top_of", "target": "desk"}],
      "state": {"lighting_preset": "morning_sun"}}},
    {"command": "Sposta la lampada a sinistra della scrivania.",
     "expect": {"objects_present": ["desk", "window", "chair", "lamp"],
      "relations": [
        {"subject": "window", "relation": "behind", "target": "desk"},
        {"subject": "chair", "relation": "in_front_of", "target": "desk"},
        {"subject": "lamp", "relation": "left_of", "target": "desk"}],
      "state": {"lighting_preset": "morning_sun"}}},
    {"command": "Camera più bassa, obiettivo 50 mm.",
     "expect": {"objects_present": ["desk", "window", "chair", "lamp"],
      "relations": [
        {"subject": "window", "relation": "behind", "target": "desk"},
        {"subject": "chair", "relation": "in_front_of", "target": "desk"},
        {"subject": "lamp", "relation": "left_of", "target": "desk"}],
      "state": {"lighting_preset": "morning_sun", "camera_focal_mm": 50, "camera_height": "lower"}}}]},
 {"scene_id": "S22", "category": "multiturn", "trap": false, "notes": "",
  "objects": [
    {"label": "desk", "keywords": ["desk"]},
    {"label": "window", "keywords": ["window"]},
    {"label": "chair", "keywords": ["chair", "armchair"]},
    {"label": "lamp", "keywords": ["lamp"]}],
  "turns": [
    {"command": "Una scrivania con dietro una finestra, una sedia davanti e una lampada sopra.",
     "expect": {"objects_present": ["desk", "window", "chair", "lamp"],
      "relations": [
        {"subject": "window", "relation": "behind", "target": "desk"},
        {"subject": "chair", "relation": "in_front_of", "target": "desk"},
        {"subject": "lamp", "relation": "on_top_of", "target": "desk"}]}},
    {"command": "Togli la sedia.",
     "expect": {"objects_present": ["desk", "window", "lamp"],
      "objects_absent": ["chair"],
      "relations": [
        {"subject": "window", "relation": "behind", "target": "desk"},
        {"subject": "lamp", "relation": "on_top_of", "target": "desk"}]}},
    {"command": "Fai la scrivania in legno di noce.",
     "expect": {"objects_present": ["desk", "window", "lamp"],
      "objects_absent": ["chair"],
      "relations": [
        {"subject": "window", "relation": "behind", "target": "desk"},
        {"subject": "lamp", "relation": "on_top_of", "target": "desk"}],
      "state": {"materials": {"desk": "walnut_wood"}}}}]},
 {"scene_id": "S23", "category": "multiturn", "trap": false, "notes": "",
  "objects": [
    {"label": "sofa", "keywords": ["sofa", "couch"]},
    {"label": "table", "keywords": ["table"]},
    {"label": "lamp", "keywords": ["lamp"]},
    {"label": "vase", "keywords": ["vase"]}],
  "turns": [
    {"command": "Un divano con un tavolino davanti e una lampada da terra a sinistra del divano.",
     "expect": {"objects_present": ["sofa", "table", "lamp"],
      "relations": [
        {"subject": "table", "relation": "in_front_of", "target": "sofa"},
        {"subject": "lamp", "relation": "left_of", "target": "sofa"}]}},
    {"command": "Metti un vaso sopra il tavolino.",
     "expect": {"objects_present": ["sofa", "table", "lamp", "vase"],
      "relations": [
        {"subject": "table", "relation": "in_front_of", "target": "sofa"},
        {"subject": "lamp", "relation": "left_of", "target": "sofa"},
        {"subject": "vase", "relation": "on_top_of", "target": "table"}]}},
    {"command": "Ora una luce calda da sera.",
     "expect": {"objects_present": ["sofa", "table", "lamp", "vase"],
      "relations": [
        {"subject": "table", "relation": "in_front_of", "target": "sofa"},
        {"subject": "lamp", "relation": "left_of", "target": "sofa"},
        {"subject": "vase", "relation": "on_top_of", "target": "table"}],
      "state": {"lighting_preset": "evening_warm"}}}]},
 {"scene_id": "S24", "category": "multiturn", "trap": false, "notes": "",
  "objects": [
    {"label": "desk", "keywords": ["desk"]},
    {"label": "chair", "keywords": ["chair", "armchair"]},
    {"label": "plant", "keywords": ["plant", "houseplant"]}],
  "turns": [
    {"command": "Una scrivania con una sedia davanti e una pianta alla sua destra.",
     "expect": {"objects_present": ["desk", "chair", "plant"],
      "relations": [
        {"subject": "chair", "relation": "in_front_of", "target": "desk"},
        {"subject": "plant", "relation": "right_of", "target": "desk"}]}},
    {"command": "Sposta la pianta a sinistra della scrivania.",
     "expect": {"objects_present": ["desk", "chair", "plant"],
      "relations": [
        {"subject": "chair", "relation": "in_front_of", "target": "desk"},
        {"subject": "plant", "relation": "left_of", "target": "desk"}]}}]},
 {"scene_id": "S25", "category": "multiturn", "trap": false, "notes": "",
  "objects": [
    {"label": "bed", "keywords": ["bed"]},
    {"label": "nightstand", "keywords": ["nightstand", "bedside table", "night table"]},
    {"label": "lamp", "keywords": ["lamp"]},
    {"label": "wardrobe", "keywords": ["wardrobe", "closet", "armoire"]}],
  "turns": [
    {"command": "Un letto con un comodino a destra, una lampada sul comodino e un armadio a sinistra del letto.",
     "expect": {"objects_present": ["bed", "nightstand", "lamp", "wardrobe"],
      "relations": [
        {"subject": "nightstand", "relation": "right_of", "target": "bed"},
        {"subject": "lamp", "relation": "on_top_of", "target": "nightstand"},
        {"subject": "wardrobe", "relation": "left_of", "target": "bed"}]}},
    {"command": "Fai notte e usa un obiettivo da 24 mm.",
     "expect": {"objects_present": ["bed", "nightstand", "lamp", "wardrobe"],
      "relations": [
        {"subject": "nightstand", "relation": "right_of", "target": "bed"},
        {"subject": "lamp", "relation": "on_top_of", "target": "nightstand"},
        {"subject": "wardrobe", "relation": "left_of", "target": "bed"}],
      "state": {"lighting_preset": "night", "camera_focal_mm": 24}}}]},
 {"scene_id": "S26", "category": "multiturn", "trap": false, "notes": "",
  "objects": [
    {"label": "table", "keywords": ["table"]},
    {"label": "bottle", "keywords": ["bottle"]},
    {"label": "stool", "keywords": ["stool"]}],
  "turns": [
    {"command": "Un tavolo con una bottiglia sopra e uno sgabello davanti.",
     "expect": {"objects_present": ["table", "bottle", "stool"],
      "relations": [
        {"subject": "bottle", "relation": "on_top_of", "target": "table"},
        {"subject": "stool", "relation": "in_front_of", "target": "table"}]}},
    {"command": "Sposta lo sgabello dietro il tavolo.",
     "expect": {"objects_present": ["table", "bottle", "stool"],
      "relations": [
        {"subject": "bottle", "relation": "on_top_of", "target": "table"},
        {"subject": "stool", "relation": "behind", "target": "table"}]}},
    {"command": "Camera più alta.",
     "expect": {"objects_present": ["table", "bottle", "stool"],
      "relations": [
        {"subject": "bottle", "relation": "on_top_of", "target": "table"},
        {"subject": "stool", "relation": "behind", "target": "table"}],
      "state": {"camera_height": "higher"}}}]},
 {"scene_id": "S27", "category": "multiturn", "trap": false, "notes": "",
  "objects": [
    {"label": "cabinet", "keywords": ["cabinet", "sideboard", "cupboard", "tv stand"]},
    {"label": "globe", "keywords": ["globe"]},
    {"label": "clock", "keywords": ["clock"]},
    {"label": "plant", "keywords": ["plant", "houseplant"]}],
  "turns": [
    {"command": "Un mobile con sopra un mappamondo, un orologio a destra del mobile e una pianta a sinistra.",
     "expect": {"objects_present": ["cabinet", "globe", "clock", "plant"],
      "relations": [
        {"subject": "globe", "relation": "on_top_of", "target": "cabinet"},
        {"subject": "clock", "relation": "right_of", "target": "cabinet"},
        {"subject": "plant", "relation": "left_of", "target": "cabinet"}]}},
    {"command": "Rimuovi il mappamondo e metti l'orologio sopra il mobile.",
     "expect": {"objects_present": ["cabinet", "clock", "plant"],
      "objects_absent": ["globe"],
      "relations": [
        {"subject": "clock", "relation": "on_top_of", "target": "cabinet"},
        {"subject": "plant", "relation": "left_of", "target": "cabinet"}]}}]},
 {"scene_id": "S28", "category": "multiturn", "trap": false, "notes": "",
  "objects": [
    {"label": "desk", "keywords": ["desk"]},
    {"label": "laptop", "keywords": ["laptop", "laptop computer", "notebook computer"]},
    {"label": "lamp", "keywords": ["lamp"]}],
  "turns": [
    {"command": "Una scrivania con un portatile sopra.",
     "expect": {"objects_present": ["desk", "laptop"],
      "relations": [
        {"subject": "laptop", "relation": "on_top_of", "target": "desk"}]}},
    {"command": "Aggiungi una lampada in ottone sulla scrivania, a destra del portatile.",
     "expect": {"objects_present": ["desk", "laptop", "lamp"],
      "relations": [
        {"subject": "laptop", "relation": "on_top_of", "target": "desk"},
        {"subject": "lamp", "relation": "on_top_of", "target": "desk"},
        {"subject": "lamp", "relation": "right_of", "target": "laptop"}],
      "state": {"materials": {"lamp": "brushed_brass"}}}},
    {"command": "Scrivania in metallo nero e luce da studio.",
     "expect": {"objects_present": ["desk", "laptop", "lamp"],
      "relations": [
        {"subject": "laptop", "relation": "on_top_of", "target": "desk"},
        {"subject": "lamp", "relation": "on_top_of", "target": "desk"},
        {"subject": "lamp", "relation": "right_of", "target": "laptop"}],
      "state": {"lighting_preset": "studio", "materials": {"lamp": "brushed_brass", "desk": "black_metal"}}}}]},
 {"scene_id": "S29", "category": "multiturn", "trap": false, "notes": "",
  "objects": [
    {"label": "wardrobe", "keywords": ["wardrobe", "closet", "armoire"]},
    {"label": "mirror", "keywords": ["mirror"]},
    {"label": "basket", "keywords": ["basket"]}],
  "turns": [
    {"command": "Un armadio con uno specchio a destra e un cesto a sinistra.",
     "expect": {"objects_present": ["wardrobe", "mirror", "basket"],
      "relations": [
        {"subject": "mirror", "relation": "right_of", "target": "wardrobe"},
        {"subject": "basket", "relation": "left_of", "target": "wardrobe"}]}},
    {"command": "Sposta il cesto davanti all'armadio.",
     "expect": {"objects_present": ["wardrobe", "mirror", "basket"],
      "relations": [
        {"subject": "mirror", "relation": "right_of", "target": "wardrobe"},
        {"subject": "basket", "relation": "in_front_of", "target": "wardrobe"}]}},
    {"command": "Camera più bassa e obiettivo 28 mm.",
     "expect": {"objects_present": ["wardrobe", "mirror", "basket"],
      "relations": [
        {"subject": "mirror", "relation": "right_of", "target": "wardrobe"},
        {"subject": "basket", "relation": "in_front_of", "target": "wardrobe"}],
      "state": {"camera_focal_mm": 28, "camera_height": "lower"}}}]},
 {"scene_id": "S30", "category": "multiturn", "trap": false, "notes": "",
  "objects": [
    {"label": "sofa", "keywords": ["sofa", "couch"]},
    {"label": "plant", "keywords": ["plant", "houseplant"]},
    {"label": "box", "keywords": ["box"]}],
  "turns": [
    {"command": "Un divano con una pianta a sinistra e una scatola davanti.",
     "expect": {"objects_present": ["sofa", "plant", "box"],
      "relations": [
        {"subject": "plant", "relation": "left_of", "target": "sofa"},
        {"subject": "box", "relation": "in_front_of", "target": "sofa"}]}},
    {"command": "Il divano deve essere in tessuto grigio.",
     "expect": {"objects_present": ["sofa", "plant", "box"],
      "relations": [
        {"subject": "plant", "relation": "left_of", "target": "sofa"},
        {"subject": "box", "relation": "in_front_of", "target": "sofa"}],
      "state": {"materials": {"sofa": "gray_fabric"}}}},
    {"command": "Metti la scatola sopra il divano, con la luce di mezzogiorno.",
     "expect": {"objects_present": ["sofa", "plant", "box"],
      "relations": [
        {"subject": "plant", "relation": "left_of", "target": "sofa"},
        {"subject": "box", "relation": "on_top_of", "target": "sofa"}],
      "state": {"lighting_preset": "midday", "materials": {"sofa": "gray_fabric"}}}}]}
]}
```

## `src/eval_web/benchmark/schema.py`
```py
"""Schema e validatore del dataset di benchmark (ground-truth).

La ground-truth usa LABEL (es. "lamp"), non id: gli id li sceglie il Modulo B.
L'aggancio label -> oggetto del grafo avviene tramite `keywords` (in inglese), confrontate
con il nome principale di descrizione o id (vedi geometry_eval.match_objects).
`expect` e' CUMULATIVO: elenca tutto cio' che deve valere dopo quel turno.
"""
from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Literal, Optional

from pydantic import Field

from ...contracts import Contract, LightingPreset, MaterialPreset, Relation
from ..paths import MODULE_DIR

DATASET_PATH = MODULE_DIR / "benchmark" / "scenes_30.json"

Category = Literal["base", "spatial", "multiturn"]
CATEGORY_COUNTS = {"base": 8, "spatial": 12, "multiturn": 10}
MIN_FINAL_RELATIONS = 80
_LATERAL = ("left_of", "right_of", "in_front_of", "behind", "next_to")


class GTObject(Contract):
    label: str
    keywords: list[str] = Field(min_length=1)


class ExpectedRelation(Contract):
    subject: str
    relation: Relation
    target: str


class StateCheck(Contract):
    lighting_preset: Optional[LightingPreset] = None
    camera_focal_mm: Optional[float] = None
    camera_height: Optional[Literal["lower", "higher"]] = None  # rispetto al turno precedente
    materials: dict[str, MaterialPreset] = Field(default_factory=dict)


class Expect(Contract):
    objects_present: list[str]
    objects_absent: list[str] = Field(default_factory=list)
    relations: list[ExpectedRelation] = Field(default_factory=list)
    state: StateCheck = Field(default_factory=StateCheck)


class TurnSpec(Contract):
    command: str
    expect: Expect


class BenchmarkScene(Contract):
    scene_id: str
    category: Category
    trap: bool = False          # formulazione linguistica insidiosa
    notes: str = ""
    objects: list[GTObject]
    turns: list[TurnSpec] = Field(min_length=1)

    @property
    def final(self) -> Expect:
        return self.turns[-1].expect


class Dataset(Contract):
    version: int
    scenes: list[BenchmarkScene]


def _connected(nodes: set[str], edges: list[tuple[str, str]]) -> bool:
    if len(nodes) < 2:
        return True
    reached, frontier = set(), [next(iter(nodes))]
    while frontier:
        n = frontier.pop()
        if n in reached:
            continue
        reached.add(n)
        frontier += [b if a == n else a for a, b in edges if n in (a, b)]
    return nodes <= reached


def _has_cycle(edges: list[tuple[str, str]]) -> bool:
    graph: dict[str, list[str]] = {}
    for a, b in edges:
        graph.setdefault(a, []).append(b)

    def visit(n: str, stack: set[str]) -> bool:
        if n in stack:
            return True
        return any(visit(m, stack | {n}) for m in graph.get(n, []))

    return any(visit(n, set()) for n in graph)


def _check_turn(scene: BenchmarkScene, i: int, labels: set[str]) -> list[str]:
    exp = scene.turns[i].expect
    where = f"{scene.scene_id} turno {i + 1}"
    errors: list[str] = []
    present, absent = set(exp.objects_present), set(exp.objects_absent)
    for name in present | absent | set(exp.state.materials):
        if name not in labels:
            errors.append(f"{where}: label non dichiarata '{name}'")
    if present & absent:
        errors.append(f"{where}: label sia presente sia assente {sorted(present & absent)}")
    if set(exp.state.materials) - present:
        errors.append(f"{where}: materiale richiesto su oggetto non presente")
    if i == 0 and exp.state.camera_height:
        errors.append(f"{where}: camera_height richiede un turno precedente")

    triples = [(r.subject, r.relation, r.target) for r in exp.relations]
    if len(triples) != len(set(triples)):
        errors.append(f"{where}: relazioni duplicate")
    for s, rel, t in triples:
        if s == t:
            errors.append(f"{where}: auto-relazione su '{s}'")
        if s not in present or t not in present:
            errors.append(f"{where}: relazione '{s} {rel} {t}' con oggetto non presente")

    # Due oggetti diversi nella stessa posizione laterale si compenetrerebbero.
    # (next_to e right_of producono la stessa posizione nel Modulo A)
    slots = Counter(("right_of" if r == "next_to" else r, t)
                    for _, r, t in triples if r in _LATERAL)
    errors += [f"{where}: piu' oggetti in '{r} {t}'" for (r, t), n in slots.items() if n > 1]

    on_top = [(s, t) for s, r, t in triples if r == "on_top_of"]
    lateral = [(s, t) for s, r, t in triples if r in _LATERAL]
    if _has_cycle(on_top):
        errors.append(f"{where}: ciclo di on_top_of")
    supports: dict[str, set[str]] = {}
    for s, t in on_top:
        supports.setdefault(t, set()).add(s)
    for t, siblings in supports.items():
        if not _connected(siblings, [e for e in lateral if set(e) <= siblings]):
            errors.append(f"{where}: oggetti su '{t}' senza relazione laterale tra loro")
    if not _connected(present, on_top + lateral):
        errors.append(f"{where}: oggetti senza alcuna relazione che li colleghi")
    return errors


def validate_dataset(ds: Dataset) -> list[str]:
    """Ritorna la lista degli errori (vuota = dataset coerente)."""
    errors: list[str] = []
    ids = [s.scene_id for s in ds.scenes]
    if ids != [f"S{i:02d}" for i in range(1, len(ids) + 1)]:
        errors.append("scene_id non progressivi (S01, S02, ...)")
    counts = Counter(s.category for s in ds.scenes)
    if dict(counts) != CATEGORY_COUNTS:
        errors.append(f"categorie attese {CATEGORY_COUNTS}, trovate {dict(counts)}")

    for scene in ds.scenes:
        sid = scene.scene_id
        labels = [o.label for o in scene.objects]
        if len(labels) != len(set(labels)):
            errors.append(f"{sid}: label ripetute")
        keywords = [(o.label, k) for o in scene.objects for k in o.keywords]
        for label, k in keywords:
            if k != k.lower().strip():
                errors.append(f"{sid}: keyword non normalizzata '{k}'")
            errors += [f"{sid}: keyword ambigue '{k}' ({label}) / '{k2}' ({l2})"
                       for l2, k2 in keywords
                       if l2 != label and k2.split()[-len(k.split()):] == k.split()]
        for i in range(len(scene.turns)):
            errors += _check_turn(scene, i, set(labels))

        n_turns, n_obj = len(scene.turns), len(scene.objects)
        n_rel = len(scene.final.relations)
        if scene.category == "base" and not (n_turns == 1 and 2 <= n_obj <= 3 and 1 <= n_rel <= 2):
            errors.append(f"{sid}: fuori dai limiti 'base'")
        if scene.category == "spatial" and not (n_turns == 1 and 3 <= n_obj <= 5 and 3 <= n_rel <= 5):
            errors.append(f"{sid}: fuori dai limiti 'spatial'")
        if scene.category == "multiturn" and not 2 <= n_turns <= 3:
            errors.append(f"{sid}: fuori dai limiti 'multiturn'")

    total = sum(len(s.final.relations) for s in ds.scenes)
    if total < MIN_FINAL_RELATIONS:
        errors.append(f"relazioni finali {total} < {MIN_FINAL_RELATIONS}")
    return errors


def load_dataset(path: Path = DATASET_PATH) -> Dataset:
    ds = Dataset.model_validate_json(Path(path).read_text(encoding="utf-8"))
    errors = validate_dataset(ds)
    if errors:
        raise ValueError("dataset non valido:\n- " + "\n- ".join(errors))
    return ds
```

## `src/eval_web/chat_modulo-d_F1-F2.md`
````md
Il branch `modulo-d-eval-web` su GitHub è ancora uguale a `main`, quindi **usa il nuovo `modulo_D_F1_F2.zip`**: aggiunge `verify --case` e `check-blender`.

**Rettifica:** il Modulo B non ha modificato i file bloccati, come avevo detto. È solo partito da un `main` vecchio. Ha però cambiato il modello in `.env.example` con uno solo testo.

Ho scritto i comandi per **PowerShell**, dalla radice del repo. Ho provato le operazioni su Linux con Blender come libreria (`bpy` 5.3.1), non su Windows, con `blender.exe` o con un modello vero. Metti i file scaricati in `Download`.

**1. Preparazione**

```
git fetch --all
git switch modulo-d-eval-web
git pull
Expand-Archive "$HOME\Downloads\modulo_D_F1_F2.zip" -DestinationPath . -Force
if (!(Test-Path .env)) { Copy-Item .env.example .env }
Add-Content .env "`nVLM_MODEL=qwen3-vl:8b"

```

**2. F1: dataset e dati finti**

```
uv run python -m src.eval_web check-dataset
uv run --with pytest python -m pytest src/eval_web/tests -q
uv run python -m src.eval_web mock-logs
ii data\mock_runs\mock\verified\S09\t1_a0.png
ii data\mock_runs\mock\verified\S09\t1_a1.png

```

* \[ \] Risultano 30 scene, 47 turni, 87 relazioni.

* \[ \] Passano 59 test.

* \[ \] Le due immagini differiscono (errore inserito apposta, poi corretto).

* \[ \] Avete riletto le frasi in `src\eval_web\benchmark\scenes_30.json`.

**3. F2: verificatore**

**Con VLM irraggiungibile**

```
$env:LLM_BASE_URL="http://127.0.0.1:1/v1"
uv run python -m src.eval_web verify --case c01
Remove-Item Env:LLM_BASE_URL

```

* \[ \] Compaiono `unavailable` e `VERIFICATION_SKIPPED`, senza crash.

**Con Ollama acceso**

```
ollama pull qwen3-vl:8b
"c01","c02","c09","c15","c16" | % { uv run python -m src.eval_web verify --case $_ }
uv run python -m src.eval_web calibrate

```

* \[ \] Lo stato è sempre `ok`.

* \[ \] c01 e c09 (camera girata di 180°) risultano validi.

* \[ \] c02 segnala la relazione, c15 il cubo mancante, c16 il cono mancante.

* \[ \] In `calibrate`, precision e recall sulle relazioni arrivano almeno all’80% (soglia indicativa mia).

**4. Commit**

```
git add src/eval_web
git commit -m "Modulo D: F1 + F2"
git push

```

**5. Integrazione (branch di prova, non fare push)**

```
git switch -c prova-integrazione
git merge origin/feat/modulo-a-blender --no-edit
git merge origin/modulo_3__asset_pipeline --no-edit   # 3 conflitti attesi
git checkout --theirs .gitignore mocks/_generate.py mocks/sample_scene_graph.json
Add-Content .gitignore "`noutputs/`ncontesto_progetto.md"
git add .gitignore mocks
git commit --no-edit
git merge origin/feature/moduloB --no-edit            # 2 conflitti attesi
git checkout --ours mocks/sample_scene_graph.json uv.lock
uv lock
git add mocks uv.lock
git commit --no-edit

```

Il primo `uv run` successivo scarica anche `torch`, che è pesante.

```
uv run --with pytest python -m pytest src/eval_web/tests src/tests -q
uv run python -m src.asset_pipeline.generate --selftest

```

* \[ \] Passano 74 test (D e B).

* \[ \] L’autotest di C riporta 34 controlli e 0 errori.

**6. Modulo A, prima e dopo la patch**

```
$env:BLENDER_PATH="C:\Program Files\Blender Foundation\Blender 5.3\blender.exe" # adatta il percorso
uv run python -m src.eval_web check-blender
git apply --ignore-whitespace "$HOME\Downloads\fix_modulo_A.patch"
uv run python -m src.eval_web check-blender
uv run python -m src.blender_engine.test_local

```

* \[ \] Prima della patch compaiono 4 `FAIL`.

* \[ \] Dopo la patch compaiono 4 `OK`.

**7. Pipeline completa**

```
uv run python main.py "sposta la lampada a sinistra"
ii outputs\latest\step.png
Get-ChildItem runs | Sort-Object LastWriteTime | Select-Object -Last 1 | Get-Content

```

* \[ \] Il log viene scritto e `vlm_feedback` non contiene `VERIFICATION_SKIPPED`.

Con un LLM simulato la catena arriva in fondo. Con il modello vero non è ancora stata provata.

**8. Pulizia**

```
git restore .
git switch modulo-d-eval-web
git clean -fdx outputs runs
git branch -D prova-integrazione

```

**Mandami** `data\calibration\results.json` e l’output di ogni passo che non torna. Al Membro 1 vanno la patch e `note_integrazione.md`.

Per le prossime fasi ho due appunti. In F3 il valutatore dovrà penalizzare gli oggetti sospesi, che il controllo «a sinistra di» non rileva. In F5 adatterò la dashboard al formato reale di `metrics.json` del Modulo C.
````

## `src/eval_web/chat_modulo-d_F3.md`
````md
# Chat con Claude — Checklist di controlli (F3 / Modulo D)

## Utente
Dammi la checklist completa di controlli da fare per rendere definitivo il passo

## Claude
Eseguo prima ogni controllo su un clone pulito, così i risultati attesi che vi do sono quelli reali.

*Eseguiti 2 comandi >*

Eseguite i controlli in ordine, in PowerShell, dalla radice del progetto. Ho ricavato i risultati attesi eseguendo i controlli 1–5 su un clone pulito di `b85f5f1`. Se un risultato è diverso, fermatevi e mandatemi l'output.

### 0. Preparazione

```powershell
git switch modulo-d-eval-web
git pull
git log -1 --oneline
Expand-Archive -Force "$HOME\Downloads\F3_modulo_D.zip" -DestinationPath .
git status --short
```

- [ ] L'ultimo commit è `b85f5f1`. Se è diverso non estrae lo zip, perché sovrascrive file interi.
- [ ] `git status` mostra 10 file: 5 modificati (`M`) e 5 nuovi (`??`).

### 1. Test e dataset

```powershell
uv run --with pytest python -m pytest src/eval_web/tests -q
uv run python -m src.eval_web check-dataset
```

- [ ] `148 passed`
- [ ] `30 scene, 47 turni, 87 relazioni finali`

### 2. Metriche sui dati finti

```powershell
uv run python -m src.eval_web mock-logs
uv run python -m src.eval_web bench eval data/mock_runs/mock
```

| Voce | baseline | verified |
| :--- | :--- | :--- |
| RSR | 86.2% (75/87) | 95.4% (83/87) |
| Scene con tutte le relazioni | 70.0% | 90.0% |
| Compenetrazioni / sospesi | 2 / 1 | 0 / 0 |
| Chiamate VLM (saltate) | 0 (0) | 59 (0) |

- [ ] I valori coincidono con la tabella.
- [ ] Recuperate 7, peggiorate 1 (S07), fallite in entrambe 2 (S15, S28), McNemar p = 0.0703.
- [ ] Esiste `data/mock_runs/mock/results.json`.

### 3. Controlli a mano su quattro scene

```powershell
uv run python -m src.eval_web bench eval data/mock_runs/mock --scene S09
```

Ripetete con `S20`, `S21` e `S22`.

- [ ] **S09 baseline:** `books on_top_of desk` è NO. La base dei libri è a 0 e il piano a 0,75, quindi -0,75. Il centro è a x = 1,25, oltre la semi-larghezza di 0,7.
- [ ] **S09 verified:** pianta a x = -(0,7 + 0,175 + 0,05) = -0,925. Sedia a y = -(0,35 + 0,25 + 0,05) = -0,65. Lampada a z = 0,75 + 0,15 = 0,90.
- [ ] **S20 baseline:** sono NO `monitor on_top_of desk` e `keyboard in_front_of monitor`.
- [ ] **S21, turno 3:** focale 50 e camera da z 2,00 a 1,50, entrambe OK.
- [ ] **S22:** dal turno 2 la sedia risulta rimossa. Al turno 3 il materiale è `walnut_wood`, e solo in baseline `window behind desk` è NO.

### 4. Regole «sopra» e «vicino a»

Copiate tutto il blocco, con `'@` a inizio riga:

```powershell
@'
from src.contracts import SceneObject
from src.eval_web.benchmark.geometry_eval import Box, check_relation

desk = Box.of(SceneObject(id="desk_01", description="desk", position=(0, 0, 0), bbox_size=(1.4, 0.7, 0.75)))
cases = {"A": (0, 0, 0.75), "B": (-1.0, 0, 0), "C": (-0.3, 0, 0.75), "D": (-1.0, -1.2, 0), "E": (-1.0, 0, 0.75)}
for name, position in cases.items():
    lamp = Box.of(SceneObject(id="lamp_01", description="lamp", position=position, bbox_size=(0.25, 0.25, 0.45)))
    print(name, position)
    for relation in ("on_top_of", "left_of", "in_front_of", "next_to"):
        ok, detail = check_relation(relation, lamp, desk)
        print("  ", "SI" if ok else "NO", relation, "|", detail)
'@ | uv run python -
```

| Caso | Posizione della lampada | Relazioni con SI |
| :--- | :--- | :--- |
| A | sul piano | `on_top_of` |
| B | a terra, a sinistra | `left_of`, `next_to` |
| C | sul piano, spostata a sinistra | `on_top_of` |
| D | in diagonale, più avanti che a sinistra | `in_front_of` |
| E | sospesa a sinistra | `left_of`, `next_to` |

- [ ] I SI coincidono con la tabella, e secondo voi corrispondono al significato italiano delle relazioni.
- [ ] In D la distanza è √(0,175² + 0,725²) = 0,746 m, oltre il limite di 0,60.

Potete cambiare le posizioni in `cases` per provare altre situazioni.

### 5. Esecuzione fallita

```powershell
Remove-Item data/mock_runs/mock/baseline/S01/log.jsonl
uv run python -m src.eval_web bench eval data/mock_runs/mock
uv run python -m src.eval_web mock-logs
```

- [ ] In baseline compaiono `30 (1)` e RSR `85.1% (74/87)`: la scena persa conta come fallita e non sparisce. L'ultimo comando ripristina i dati.

### 6. Decisioni del gruppo

- [ ] **Soglie** (in `GeoTol`, dentro `geometry_eval.py`): appoggio 0,05 m, sovrapposizione 0,02 m, «vicino» 0,60 m, focale 0,5 mm, altezza camera 0,05 m. Vanno fissate prima del run vero.
- [ ] **Oggetti sospesi** (caso E): consiglio di lasciare la relazione valida e riportare i sospesi a parte.
- [ ] **Sinonimi** in `scenes_30.json`: controllate che nessuno indichi un oggetto diverso da quello della scena.
- [ ] **Differenze dalla scaletta** elencate nel messaggio precedente: approvate.

### 7. Chiusura

```powershell
git add src/eval_web
git status --short
git commit -m "F3 (Modulo D): valutatore geometrico e metriche del benchmark"
git push
```

- [ ] Prima del commit ci sono solo i 10 file, nessuno dentro `data/`.

F3 è definitiva quando tutte le caselle sono spuntate. I difetti del solver (S20, S23, S25, S27, S29, S30) vanno segnalati al Membro 1 ma non bloccano F3. I numeri sperimentali arriveranno con F4 e con i moduli A, B e C integrati.
````

## `src/eval_web/checks.py`
```py
"""Controllo del posizionamento del Modulo A (richiede il suo codice e Blender).

Tre render consecutivi della stessa scena: il grafo di uno e' l'ingresso del successivo,
come succede nei turni veri.
"""
from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Callable, Optional

from ..contracts import SceneGraph, SceneObject, SpatialRelation

TOL = 0.01


def probe_scene() -> SceneGraph:
    # scrivania lontana dall'origine: e' li' che la deriva di on_top_of si vede
    return SceneGraph(scene_id="probe", objects=[
        SceneObject(id="desk_01", description="wooden desk", position=(1.0, 0.0, 0.0)),
        SceneObject(id="lamp_01", description="desk lamp",
                    spatial_relations=[SpatialRelation(relation="on_top_of", target_id="desk_01")]),
    ])


def run_probe(render: Callable, out_dir: Optional[Path] = None) -> list[tuple[str, bool, str]]:
    """render: render_scene(graph, output_dir, tag). -> [(controllo, superato, dettaglio)]."""
    out = Path(out_dir or tempfile.mkdtemp(prefix="probe_"))
    first = render(probe_scene(), out, "r1")[0]
    if any(o.bbox_size is None for o in first.objects):
        raise RuntimeError("bbox_size assente: render_scene e' ancora lo stub, fai prima il merge del Modulo A")
    second = render(first, out, "r2")[0]
    moved = second.model_copy(deep=True)
    moved.objects[1].spatial_relations = [SpatialRelation(relation="left_of", target_id="desk_01")]
    third = render(moved, out, "r3")[0]

    desk, lamp = first.objects
    top = desk.position[2] + desk.bbox_size[2]
    drift = max(abs(a - b) for x, y in zip(first.objects, second.objects)
                for a, b in zip(x.position, y.position))
    lamp_z = third.objects[1].position[2]
    return [
        ("pivot alla base (scrivania a terra)", abs(desk.position[2]) < TOL, f"z = {desk.position[2]:.3f}"),
        ("lampada appoggiata sulla scrivania", abs(lamp.position[2] - top) < TOL,
         f"z = {lamp.position[2]:.3f}, piano = {top:.3f}"),
        ("secondo render identico al primo", drift < TOL, f"spostamento massimo = {drift:.3f} m"),
        ("lampada tolta dalla scrivania torna a terra", abs(lamp_z) < TOL, f"z = {lamp_z:.3f}"),
    ]
```

## `src/eval_web/fixtures/__init__.py`
```py

```

## `src/eval_web/fixtures/calibration/calibration.json`
```json
{
 "cases": [
  {
   "case_id": "c01",
   "image": "c01.png",
   "user_prompt": "Un cubo rosso sopra il tavolo di legno.",
   "graph": {
    "scene_id": "c01",
    "camera_position": [
     0.0,
     -4.0,
     2.2
    ],
    "camera_target": [
     0.0,
     0.0,
     0.6
    ],
    "camera_focal_mm": 35.0,
    "objects": [
     {
      "id": "table_01",
      "description": "wooden table",
      "position": [
       0,
       0,
       0
      ],
      "bbox_size": [
       1.2,
       0.8,
       0.75
      ],
      "spatial_relations": []
     },
     {
      "id": "cube_01",
      "description": "red cube",
      "position": [
       0,
       0,
       0.75
      ],
      "bbox_size": [
       0.3,
       0.3,
       0.3
      ],
      "spatial_relations": [
       {
        "relation": "on_top_of",
        "target_id": "table_01"
       }
      ]
     }
    ]
   },
   "truth": {
    "relations": [
     {
      "subject": "cube_01",
      "relation": "on_top_of",
      "target": "table_01",
      "holds": true
     }
    ],
    "missing_ids": [],
    "missing_names": []
   }
  },
  {
   "case_id": "c02",
   "image": "c02.png",
   "user_prompt": "Un cubo rosso sopra il tavolo di legno.",
   "graph": {
    "scene_id": "c02",
    "camera_position": [
     0.0,
     -4.0,
     2.2
    ],
    "camera_target": [
     0.0,
     0.0,
     0.6
    ],
    "camera_focal_mm": 35.0,
    "objects": [
     {
      "id": "table_01",
      "description": "wooden table",
      "position": [
       -0.3,
       0,
       0
      ],
      "bbox_size": [
       1.2,
       0.8,
       0.75
      ],
      "spatial_relations": []
     },
     {
      "id": "cube_01",
      "description": "red cube",
      "position": [
       0.85,
       -0.2,
       0
      ],
      "bbox_size": [
       0.3,
       0.3,
       0.3
      ],
      "spatial_relations": [
       {
        "relation": "on_top_of",
        "target_id": "table_01"
       }
      ]
     }
    ]
   },
   "truth": {
    "relations": [
     {
      "subject": "cube_01",
      "relation": "on_top_of",
      "target": "table_01",
      "holds": false
     }
    ],
    "missing_ids": [],
    "missing_names": []
   }
  },
  {
   "case_id": "c03",
   "image": "c03.png",
   "user_prompt": "Una sfera blu a sinistra del cubo rosso.",
   "graph": {
    "scene_id": "c03",
    "camera_position": [
     0.0,
     -4.0,
     2.2
    ],
    "camera_target": [
     0.0,
     0.0,
     0.6
    ],
    "camera_focal_mm": 35.0,
    "objects": [
     {
      "id": "sphere_01",
      "description": "blue sphere",
      "position": [
       -0.7,
       0,
       0
      ],
      "bbox_size": [
       0.32,
       0.32,
       0.32
      ],
      "spatial_relations": [
       {
        "relation": "left_of",
        "target_id": "cube_01"
       }
      ]
     },
     {
      "id": "cube_01",
      "description": "red cube",
      "position": [
       0.5,
       0,
       0
      ],
      "bbox_size": [
       0.3,
       0.3,
       0.3
      ],
      "spatial_relations": []
     }
    ]
   },
   "truth": {
    "relations": [
     {
      "subject": "sphere_01",
      "relation": "left_of",
      "target": "cube_01",
      "holds": true
     }
    ],
    "missing_ids": [],
    "missing_names": []
   }
  },
  {
   "case_id": "c04",
   "image": "c04.png",
   "user_prompt": "Una sfera blu a sinistra del cubo rosso.",
   "graph": {
    "scene_id": "c04",
    "camera_position": [
     0.0,
     -4.0,
     2.2
    ],
    "camera_target": [
     0.0,
     0.0,
     0.6
    ],
    "camera_focal_mm": 35.0,
    "objects": [
     {
      "id": "sphere_01",
      "description": "blue sphere",
      "position": [
       0.7,
       0,
       0
      ],
      "bbox_size": [
       0.32,
       0.32,
       0.32
      ],
      "spatial_relations": [
       {
        "relation": "left_of",
        "target_id": "cube_01"
       }
      ]
     },
     {
      "id": "cube_01",
      "description": "red cube",
      "position": [
       -0.5,
       0,
       0
      ],
      "bbox_size": [
       0.3,
       0.3,
       0.3
      ],
      "spatial_relations": []
     }
    ]
   },
   "truth": {
    "relations": [
     {
      "subject": "sphere_01",
      "relation": "left_of",
      "target": "cube_01",
      "holds": false
     }
    ],
    "missing_ids": [],
    "missing_names": []
   }
  },
  {
   "case_id": "c05",
   "image": "c05.png",
   "user_prompt": "Un cilindro verde a destra del tavolo e una sfera blu a sinistra del tavolo.",
   "graph": {
    "scene_id": "c05",
    "camera_position": [
     0.0,
     -4.0,
     2.2
    ],
    "camera_target": [
     0.0,
     0.0,
     0.6
    ],
    "camera_focal_mm": 35.0,
    "objects": [
     {
      "id": "table_01",
      "description": "wooden table",
      "position": [
       0,
       0,
       0
      ],
      "bbox_size": [
       1.2,
       0.8,
       0.75
      ],
      "spatial_relations": []
     },
     {
      "id": "cylinder_01",
      "description": "green cylinder",
      "position": [
       1.0,
       0,
       0
      ],
      "bbox_size": [
       0.22,
       0.22,
       0.45
      ],
      "spatial_relations": [
       {
        "relation": "right_of",
        "target_id": "table_01"
       }
      ]
     },
     {
      "id": "sphere_01",
      "description": "blue sphere",
      "position": [
       -1.0,
       0,
       0
      ],
      "bbox_size": [
       0.32,
       0.32,
       0.32
      ],
      "spatial_relations": [
       {
        "relation": "left_of",
        "target_id": "table_01"
       }
      ]
     }
    ]
   },
   "truth": {
    "relations": [
     {
      "subject": "cylinder_01",
      "relation": "right_of",
      "target": "table_01",
      "holds": true
     },
     {
      "subject": "sphere_01",
      "relation": "left_of",
      "target": "table_01",
      "holds": true
     }
    ],
    "missing_ids": [],
    "missing_names": []
   }
  },
  {
   "case_id": "c06",
   "image": "c06.png",
   "user_prompt": "Il cilindro verde dietro il tavolo, il cubo rosso sopra il tavolo.",
   "graph": {
    "scene_id": "c06",
    "camera_position": [
     0.0,
     -4.0,
     2.2
    ],
    "camera_target": [
     0.0,
     0.0,
     0.6
    ],
    "camera_focal_mm": 35.0,
    "objects": [
     {
      "id": "table_01",
      "description": "wooden table",
      "position": [
       0,
       0,
       0
      ],
      "bbox_size": [
       1.2,
       0.8,
       0.75
      ],
      "spatial_relations": []
     },
     {
      "id": "cylinder_01",
      "description": "green cylinder",
      "position": [
       0.2,
       -0.85,
       0
      ],
      "bbox_size": [
       0.22,
       0.22,
       0.45
      ],
      "spatial_relations": [
       {
        "relation": "behind",
        "target_id": "table_01"
       }
      ]
     },
     {
      "id": "cube_01",
      "description": "red cube",
      "position": [
       0,
       0,
       0.75
      ],
      "bbox_size": [
       0.3,
       0.3,
       0.3
      ],
      "spatial_relations": [
       {
        "relation": "on_top_of",
        "target_id": "table_01"
       }
      ]
     }
    ]
   },
   "truth": {
    "relations": [
     {
      "subject": "cylinder_01",
      "relation": "behind",
      "target": "table_01",
      "holds": false
     },
     {
      "subject": "cube_01",
      "relation": "on_top_of",
      "target": "table_01",
      "holds": true
     }
    ],
    "missing_ids": [],
    "missing_names": []
   }
  },
  {
   "case_id": "c07",
   "image": "c07.png",
   "user_prompt": "Il cubo rosso a sinistra della sfera blu.",
   "graph": {
    "scene_id": "c07",
    "camera_position": [
     4.0,
     0.0,
     2.2
    ],
    "camera_target": [
     0.0,
     0.0,
     0.6
    ],
    "camera_focal_mm": 35.0,
    "objects": [
     {
      "id": "cube_01",
      "description": "red cube",
      "position": [
       -0.7,
       -0.35,
       0
      ],
      "bbox_size": [
       0.3,
       0.3,
       0.3
      ],
      "spatial_relations": [
       {
        "relation": "left_of",
        "target_id": "sphere_01"
       }
      ]
     },
     {
      "id": "sphere_01",
      "description": "blue sphere",
      "position": [
       0.5,
       0.35,
       0
      ],
      "bbox_size": [
       0.32,
       0.32,
       0.32
      ],
      "spatial_relations": []
     }
    ]
   },
   "truth": {
    "relations": [
     {
      "subject": "cube_01",
      "relation": "left_of",
      "target": "sphere_01",
      "holds": true
     }
    ],
    "missing_ids": [],
    "missing_names": []
   }
  },
  {
   "case_id": "c08",
   "image": "c08.png",
   "user_prompt": "La sfera blu a sinistra del cubo rosso.",
   "graph": {
    "scene_id": "c08",
    "camera_position": [
     4.0,
     0.0,
     2.2
    ],
    "camera_target": [
     0.0,
     0.0,
     0.6
    ],
    "camera_focal_mm": 35.0,
    "objects": [
     {
      "id": "cube_01",
      "description": "red cube",
      "position": [
       -0.7,
       -0.35,
       0
      ],
      "bbox_size": [
       0.3,
       0.3,
       0.3
      ],
      "spatial_relations": []
     },
     {
      "id": "sphere_01",
      "description": "blue sphere",
      "position": [
       0.5,
       0.35,
       0
      ],
      "bbox_size": [
       0.32,
       0.32,
       0.32
      ],
      "spatial_relations": [
       {
        "relation": "left_of",
        "target_id": "cube_01"
       }
      ]
     }
    ]
   },
   "truth": {
    "relations": [
     {
      "subject": "sphere_01",
      "relation": "left_of",
      "target": "cube_01",
      "holds": false
     }
    ],
    "missing_ids": [],
    "missing_names": []
   }
  },
  {
   "case_id": "c09",
   "image": "c09.png",
   "user_prompt": "Il cubo rosso a sinistra della sfera blu.",
   "graph": {
    "scene_id": "c09",
    "camera_position": [
     0.0,
     4.0,
     2.2
    ],
    "camera_target": [
     0.0,
     0.0,
     0.6
    ],
    "camera_focal_mm": 35.0,
    "objects": [
     {
      "id": "cube_01",
      "description": "red cube",
      "position": [
       -0.6,
       0,
       0
      ],
      "bbox_size": [
       0.3,
       0.3,
       0.3
      ],
      "spatial_relations": [
       {
        "relation": "left_of",
        "target_id": "sphere_01"
       }
      ]
     },
     {
      "id": "sphere_01",
      "description": "blue sphere",
      "position": [
       0.6,
       0,
       0
      ],
      "bbox_size": [
       0.32,
       0.32,
       0.32
      ],
      "spatial_relations": []
     }
    ]
   },
   "truth": {
    "relations": [
     {
      "subject": "cube_01",
      "relation": "left_of",
      "target": "sphere_01",
      "holds": true
     }
    ],
    "missing_ids": [],
    "missing_names": []
   }
  },
  {
   "case_id": "c10",
   "image": "c10.png",
   "user_prompt": "Il cilindro verde davanti al cubo rosso.",
   "graph": {
    "scene_id": "c10",
    "camera_position": [
     0.0,
     4.0,
     2.2
    ],
    "camera_target": [
     0.0,
     0.0,
     0.6
    ],
    "camera_focal_mm": 35.0,
    "objects": [
     {
      "id": "cylinder_01",
      "description": "green cylinder",
      "position": [
       0.25,
       -0.6,
       0
      ],
      "bbox_size": [
       0.22,
       0.22,
       0.45
      ],
      "spatial_relations": [
       {
        "relation": "in_front_of",
        "target_id": "cube_01"
       }
      ]
     },
     {
      "id": "cube_01",
      "description": "red cube",
      "position": [
       -0.25,
       0.4,
       0
      ],
      "bbox_size": [
       0.3,
       0.3,
       0.3
      ],
      "spatial_relations": []
     }
    ]
   },
   "truth": {
    "relations": [
     {
      "subject": "cylinder_01",
      "relation": "in_front_of",
      "target": "cube_01",
      "holds": true
     }
    ],
    "missing_ids": [],
    "missing_names": []
   }
  },
  {
   "case_id": "c11",
   "image": "c11.png",
   "user_prompt": "Il cilindro verde davanti al cubo rosso.",
   "graph": {
    "scene_id": "c11",
    "camera_position": [
     0.0,
     4.0,
     2.2
    ],
    "camera_target": [
     0.0,
     0.0,
     0.6
    ],
    "camera_focal_mm": 35.0,
    "objects": [
     {
      "id": "cylinder_01",
      "description": "green cylinder",
      "position": [
       -0.25,
       0.6,
       0
      ],
      "bbox_size": [
       0.22,
       0.22,
       0.45
      ],
      "spatial_relations": [
       {
        "relation": "in_front_of",
        "target_id": "cube_01"
       }
      ]
     },
     {
      "id": "cube_01",
      "description": "red cube",
      "position": [
       0.25,
       -0.4,
       0
      ],
      "bbox_size": [
       0.3,
       0.3,
       0.3
      ],
      "spatial_relations": []
     }
    ]
   },
   "truth": {
    "relations": [
     {
      "subject": "cylinder_01",
      "relation": "in_front_of",
      "target": "cube_01",
      "holds": false
     }
    ],
    "missing_ids": [],
    "missing_names": []
   }
  },
  {
   "case_id": "c12",
   "image": "c12.png",
   "user_prompt": "Il cubo rosso a destra della sfera blu.",
   "graph": {
    "scene_id": "c12",
    "camera_position": [
     2.8284,
     -2.8284,
     2.2
    ],
    "camera_target": [
     0.0,
     0.0,
     0.6
    ],
    "camera_focal_mm": 35.0,
    "objects": [
     {
      "id": "cube_01",
      "description": "red cube",
      "position": [
       0.7,
       0.1,
       0
      ],
      "bbox_size": [
       0.3,
       0.3,
       0.3
      ],
      "spatial_relations": [
       {
        "relation": "right_of",
        "target_id": "sphere_01"
       }
      ]
     },
     {
      "id": "sphere_01",
      "description": "blue sphere",
      "position": [
       -0.5,
       -0.1,
       0
      ],
      "bbox_size": [
       0.32,
       0.32,
       0.32
      ],
      "spatial_relations": []
     }
    ]
   },
   "truth": {
    "relations": [
     {
      "subject": "cube_01",
      "relation": "right_of",
      "target": "sphere_01",
      "holds": true
     }
    ],
    "missing_ids": [],
    "missing_names": []
   }
  },
  {
   "case_id": "c13",
   "image": "c13.png",
   "user_prompt": "Un cilindro verde vicino al cubo rosso.",
   "graph": {
    "scene_id": "c13",
    "camera_position": [
     0.0,
     -4.0,
     2.2
    ],
    "camera_target": [
     0.0,
     0.0,
     0.6
    ],
    "camera_focal_mm": 35.0,
    "objects": [
     {
      "id": "cube_01",
      "description": "red cube",
      "position": [
       -0.2,
       0,
       0
      ],
      "bbox_size": [
       0.3,
       0.3,
       0.3
      ],
      "spatial_relations": []
     },
     {
      "id": "cylinder_01",
      "description": "green cylinder",
      "position": [
       0.2,
       0,
       0
      ],
      "bbox_size": [
       0.22,
       0.22,
       0.45
      ],
      "spatial_relations": [
       {
        "relation": "next_to",
        "target_id": "cube_01"
       }
      ]
     }
    ]
   },
   "truth": {
    "relations": [
     {
      "subject": "cylinder_01",
      "relation": "next_to",
      "target": "cube_01",
      "holds": true
     }
    ],
    "missing_ids": [],
    "missing_names": []
   }
  },
  {
   "case_id": "c14",
   "image": "c14.png",
   "user_prompt": "Un cilindro verde vicino al cubo rosso.",
   "graph": {
    "scene_id": "c14",
    "camera_position": [
     0.0,
     -4.0,
     2.2
    ],
    "camera_target": [
     0.0,
     0.0,
     0.6
    ],
    "camera_focal_mm": 35.0,
    "objects": [
     {
      "id": "cube_01",
      "description": "red cube",
      "position": [
       -1.4,
       0.4,
       0
      ],
      "bbox_size": [
       0.3,
       0.3,
       0.3
      ],
      "spatial_relations": []
     },
     {
      "id": "cylinder_01",
      "description": "green cylinder",
      "position": [
       1.4,
       -0.4,
       0
      ],
      "bbox_size": [
       0.22,
       0.22,
       0.45
      ],
      "spatial_relations": [
       {
        "relation": "next_to",
        "target_id": "cube_01"
       }
      ]
     }
    ]
   },
   "truth": {
    "relations": [
     {
      "subject": "cylinder_01",
      "relation": "next_to",
      "target": "cube_01",
      "holds": false
     }
    ],
    "missing_ids": [],
    "missing_names": []
   }
  },
  {
   "case_id": "c15",
   "image": "c15.png",
   "user_prompt": "Un cubo rosso sopra il tavolo di legno.",
   "graph": {
    "scene_id": "c15",
    "camera_position": [
     0.0,
     -4.0,
     2.2
    ],
    "camera_target": [
     0.0,
     0.0,
     0.6
    ],
    "camera_focal_mm": 35.0,
    "objects": [
     {
      "id": "table_01",
      "description": "wooden table",
      "position": [
       0,
       0,
       0
      ],
      "bbox_size": [
       1.2,
       0.8,
       0.75
      ],
      "spatial_relations": []
     },
     {
      "id": "cube_01",
      "description": "red cube",
      "position": [
       0,
       0,
       0.75
      ],
      "bbox_size": [
       0.3,
       0.3,
       0.3
      ],
      "spatial_relations": [
       {
        "relation": "on_top_of",
        "target_id": "table_01"
       }
      ]
     }
    ]
   },
   "truth": {
    "relations": [
     {
      "subject": "cube_01",
      "relation": "on_top_of",
      "target": "table_01",
      "holds": false
     }
    ],
    "missing_ids": [
     "cube_01"
    ],
    "missing_names": []
   }
  },
  {
   "case_id": "c16",
   "image": "c16.png",
   "user_prompt": "Un tavolo di legno con sopra un cono giallo.",
   "graph": {
    "scene_id": "c16",
    "camera_position": [
     0.0,
     -4.0,
     2.2
    ],
    "camera_target": [
     0.0,
     0.0,
     0.6
    ],
    "camera_focal_mm": 35.0,
    "objects": [
     {
      "id": "table_01",
      "description": "wooden table",
      "position": [
       0,
       0,
       0
      ],
      "bbox_size": [
       1.2,
       0.8,
       0.75
      ],
      "spatial_relations": []
     }
    ]
   },
   "truth": {
    "relations": [],
    "missing_ids": [],
    "missing_names": [
     "yellow cone"
    ]
   }
  },
  {
   "case_id": "c17",
   "image": "c17.png",
   "user_prompt": "Un cono giallo sul tavolo e una sfera blu dietro al tavolo.",
   "graph": {
    "scene_id": "c17",
    "camera_position": [
     0.0,
     -4.0,
     2.2
    ],
    "camera_target": [
     0.0,
     0.0,
     0.6
    ],
    "camera_focal_mm": 35.0,
    "objects": [
     {
      "id": "table_01",
      "description": "wooden table",
      "position": [
       0,
       0,
       0
      ],
      "bbox_size": [
       1.2,
       0.8,
       0.75
      ],
      "spatial_relations": []
     },
     {
      "id": "cone_01",
      "description": "yellow cone",
      "position": [
       0.25,
       0,
       0.75
      ],
      "bbox_size": [
       0.32,
       0.32,
       0.4
      ],
      "spatial_relations": [
       {
        "relation": "on_top_of",
        "target_id": "table_01"
       }
      ]
     },
     {
      "id": "sphere_01",
      "description": "blue sphere",
      "position": [
       0.85,
       0.9,
       0
      ],
      "bbox_size": [
       0.32,
       0.32,
       0.32
      ],
      "spatial_relations": [
       {
        "relation": "behind",
        "target_id": "table_01"
       }
      ]
     }
    ]
   },
   "truth": {
    "relations": [
     {
      "subject": "cone_01",
      "relation": "on_top_of",
      "target": "table_01",
      "holds": true
     },
     {
      "subject": "sphere_01",
      "relation": "behind",
      "target": "table_01",
      "holds": true
     }
    ],
    "missing_ids": [],
    "missing_names": []
   }
  },
  {
   "case_id": "c18",
   "image": "c18.png",
   "user_prompt": "Un cubo rosso sopra il tavolo di legno.",
   "graph": {
    "scene_id": "c18",
    "camera_position": [
     0.0,
     -4.0,
     2.2
    ],
    "camera_target": [
     0.0,
     0.0,
     0.6
    ],
    "camera_focal_mm": 35.0,
    "objects": [
     {
      "id": "table_01",
      "description": "wooden table",
      "position": [
       0,
       0,
       0
      ],
      "bbox_size": [
       1.2,
       0.8,
       0.75
      ],
      "spatial_relations": []
     },
     {
      "id": "cube_01",
      "description": "red cube",
      "position": [
       0,
       -0.1,
       0
      ],
      "bbox_size": [
       0.3,
       0.3,
       0.3
      ],
      "spatial_relations": [
       {
        "relation": "on_top_of",
        "target_id": "table_01"
       }
      ]
     }
    ]
   },
   "truth": {
    "relations": [
     {
      "subject": "cube_01",
      "relation": "on_top_of",
      "target": "table_01",
      "holds": false
     }
    ],
    "missing_ids": [],
    "missing_names": []
   }
  },
  {
   "case_id": "c19",
   "image": "c19.png",
   "user_prompt": "La sfera blu a destra del cubo rosso.",
   "graph": {
    "scene_id": "c19",
    "camera_position": [
     2.8284,
     -2.8284,
     2.2
    ],
    "camera_target": [
     0.0,
     0.0,
     0.6
    ],
    "camera_focal_mm": 35.0,
    "objects": [
     {
      "id": "sphere_01",
      "description": "blue sphere",
      "position": [
       -0.6,
       0,
       0
      ],
      "bbox_size": [
       0.32,
       0.32,
       0.32
      ],
      "spatial_relations": [
       {
        "relation": "right_of",
        "target_id": "cube_01"
       }
      ]
     },
     {
      "id": "cube_01",
      "description": "red cube",
      "position": [
       0.6,
       0,
       0
      ],
      "bbox_size": [
       0.3,
       0.3,
       0.3
      ],
      "spatial_relations": []
     }
    ]
   },
   "truth": {
    "relations": [
     {
      "subject": "sphere_01",
      "relation": "right_of",
      "target": "cube_01",
      "holds": false
     }
    ],
    "missing_ids": [],
    "missing_names": []
   }
  }
 ]
}
```

## `src/eval_web/fixtures/mock_data.py`
```py
"""Dati finti deterministici per provare valutatore, runner e pagine senza Blender ne' LLM.

Produce, per le 30 scene e per le due modalita', log RunLog validi con PNG e GLB
semplificati. Gli errori sono iniettati di proposito (vedi FIXED_AT) e i dati sono
marcati mode="mock" in batch.json: NON sono risultati sperimentali.
"""
from __future__ import annotations

import json
import math
import struct
import zlib
from pathlib import Path

from ...contracts import (Action, AssetResult, CameraKeyframe, RunLog, SceneActionPlan, SceneGraph,
                          SceneObject, SpatialRelation, VLMFeedback)
from ..benchmark.schema import BenchmarkScene, Expect, load_dataset
from ..paths import rel_posix, self_ignored_dir

MESH = "mocks/dummy_asset.glb"
GAP = 0.05
SIZES = {  # (x, y, z) in metri
    "desk": (1.4, .7, .75), "chair": (.5, .5, .9), "lamp": (.25, .25, .45), "books": (.3, .22, .15),
    "plant": (.35, .35, .6), "window": (1.2, .1, 1.6), "bookshelf": (.9, .35, 1.8), "sofa": (1.9, .85, .8),
    "table": (1.0, .6, .45), "vase": (.2, .2, .3), "cabinet": (1.2, .45, .7), "bed": (1.6, 2.0, .55),
    "nightstand": (.6, .4, .55), "globe": (.3, .3, .4), "stool": (.4, .4, .45), "wardrobe": (1.2, .6, 2.0),
    "mirror": (.6, .05, 1.2), "laptop": (.35, .25, .22), "bin": (.3, .3, .4), "mug": (.09, .09, .1),
    "candle": (.08, .08, .18), "box": (.25, .2, .15), "clock": (.15, .08, .15), "television": (1.1, .1, .65),
    "speaker": (.25, .25, .5), "dresser": (1.1, .5, .8), "bottle": (.09, .09, .3), "monitor": (.6, .2, .45),
    "keyboard": (.44, .15, .03), "basket": (.4, .4, .35),
}
DESCRIPTIONS = {"books": "stack of books", "bin": "trash bin"}
# scena -> tentativo in cui il ciclo VLM corregge l'errore iniettato (None = mai)
FIXED_AT = {"S04": 1, "S09": 1, "S12": 2, "S15": None, "S17": 1, "S20": 2, "S22": 1, "S26": 1, "S28": None}
FALSE_ALARM = "S07"            # caso "peggiorata": il VLM sbaglia e rovina una scena corretta
FLYTHROUGH = {"S21", "S29"}
AXIS = {"left_of": (0, -1), "right_of": (0, 1), "next_to": (0, 1), "in_front_of": (1, -1), "behind": (1, 1)}


def _seed(*parts) -> int:
    return zlib.crc32("|".join(map(str, parts)).encode())


def oid(label: str) -> str:
    return f"{label}_01"


def layout(labels: list[str], relations: list[tuple[str, str, str]]) -> dict[str, tuple[float, float, float]]:
    """Posizioni (centro della base) che soddisfano le relazioni, target prima del soggetto."""
    pos: dict[str, tuple[float, float, float]] = {}
    pending = list(labels)
    while pending:
        ready = [l for l in pending if all(t in pos for s, _, t in relations if s == l)]
        if not ready:
            raise ValueError(f"relazioni cicliche tra {pending}")
        for label in ready:
            own = sorted((r for r in relations if r[0] == label), key=lambda r: r[1] != "on_top_of")
            p = list(pos[own[0][2]]) if own else [0.0, 0.0, 0.0]
            for _, relation, target in own:
                t, ts, size = pos[target], SIZES[target], SIZES[label]
                if relation == "on_top_of":
                    p = [t[0], t[1], t[2] + ts[2]]
                else:
                    axis, sign = AXIS[relation]
                    p[axis] = t[axis] + sign * ((ts[axis] + size[axis]) / 2 + GAP)
                    p[1 - axis] = t[1 - axis]      # allineato al riferimento, o urta i vicini
            pos[label] = (round(p[0], 4), round(p[1], 4), round(p[2], 4))
            pending.remove(label)
    return pos


def _orbit(position, target, focal) -> list[CameraKeyframe]:
    dx, dy = position[0] - target[0], position[1] - target[1]
    radius, start = math.hypot(dx, dy), math.atan2(dy, dx)
    return [CameraKeyframe(frame=f, focal_mm=focal, target=target, position=(
        round(target[0] + radius * math.cos(start + 2 * math.pi * (f - 1) / 59), 4),
        round(target[1] + radius * math.sin(start + 2 * math.pi * (f - 1) / 59), 4),
        position[2])) for f in range(1, 61)]


def graph_for(scene: BenchmarkScene, expect: Expect, previous: SceneGraph) -> SceneGraph:
    """Il grafo 'corretto' dopo un turno."""
    relations = [(r.subject, r.relation, r.target) for r in expect.relations]
    positions = layout(expect.objects_present, relations)
    old = {o.id: o for o in previous.objects}
    objects = []
    for label in expect.objects_present:
        kept = old.get(oid(label))
        objects.append(SceneObject(
            id=oid(label), description=DESCRIPTIONS.get(label, label), mesh_path=MESH,
            position=positions[label], bbox_size=SIZES[label],
            material_preset=expect.state.materials.get(label, kept.material_preset if kept else None),
            spatial_relations=[SpatialRelation(relation=r, target_id=oid(t))
                               for s, r, t in relations if s == label]))
    x, y, z = previous.camera_position
    z += {"lower": -0.5, "higher": 0.5, None: 0.0}[expect.state.camera_height]
    return SceneGraph(
        scene_id=scene.scene_id, objects=objects, camera_position=(x, y, round(z, 3)),
        camera_target=previous.camera_target,
        camera_focal_mm=expect.state.camera_focal_mm or previous.camera_focal_mm,
        lighting_preset=expect.state.lighting_preset or previous.lighting_preset)


def corrupt(graph: SceneGraph) -> tuple[SceneGraph, str]:
    """Viola geometricamente la prima relazione (le relazioni dichiarate restano invariate)."""
    g = graph.model_copy(deep=True)
    by_id = {o.id: o for o in g.objects}
    subject = next(o for o in g.objects if o.spatial_relations)
    rel = subject.spatial_relations[0]
    target = by_id[rel.target_id]
    x, y, z = subject.position
    tx, ty, tz = target.position
    if rel.relation == "on_top_of":
        subject.position = (round(tx + (target.bbox_size[0] + subject.bbox_size[0]) / 2 + .4, 4), ty, tz)
    elif AXIS[rel.relation][0] == 0:
        subject.position = (round(2 * tx - x, 4), y, z)
    else:
        subject.position = (x, round(2 * ty - y, 4), z)
    return g, f"{subject.id} {rel.relation} {rel.target_id}"


def plan_between(command: str, before: SceneGraph, after: SceneGraph) -> SceneActionPlan:
    old, new = {o.id: o for o in before.objects}, {o.id: o for o in after.objects}
    actions = [Action(op="remove_object", object_id=i) for i in old if i not in new]
    for i, o in new.items():
        if i not in old:
            actions.append(Action(op="add_object", object_id=i, description=o.description,
                                  relations=o.spatial_relations, material_preset=o.material_preset))
            continue
        if o.spatial_relations != old[i].spatial_relations:
            actions.append(Action(op="move_relative", object_id=i, relations=o.spatial_relations))
        if o.material_preset != old[i].material_preset:
            actions.append(Action(op="set_material", object_id=i, material_preset=o.material_preset))
    if after.lighting_preset != before.lighting_preset:
        actions.append(Action(op="set_light", lighting_preset=after.lighting_preset))
    focal = after.camera_focal_mm if after.camera_focal_mm != before.camera_focal_mm else None
    height = round(after.camera_position[2] - before.camera_position[2], 3) or None
    if focal or height:
        actions.append(Action(op="set_camera", camera_focal_mm=focal, camera_height_delta=height))
    return SceneActionPlan(transcript=command, actions=actions)


def _asset(label: str) -> AssetResult:
    source = "triposr" if label in {"globe", "mirror", "candle"} else "mock" if label == "bin" else "polyhaven_clip"
    score = 0.0 if source == "mock" else round(0.18 + _seed("score", label) % 160 / 1000, 3)
    return AssetResult(mesh_path=MESH, source=source, similarity_score=score, metadata={"mock": True})


def _color(label: str) -> tuple[int, int, int]:
    h = _seed("color", label)
    return 60 + h % 160, 60 + (h >> 8) % 160, 60 + (h >> 16) % 160


def write_png(path: Path, graph: SceneGraph, width: int = 320, height: int = 240) -> None:
    """Vista frontale schematica (asse x orizzontale, z verticale)."""
    pixels = bytearray((205, 210, 216) * (width * height))

    def fill(x0, x1, z0, z1, color):
        left, right = (int((v + 3.5) / 7.0 * width) for v in (x0, x1))
        top, bottom = (int(height - (v + 0.5) / 3.0 * height) for v in (z1, z0))
        for row in range(max(top, 0), min(bottom, height)):
            a, b = max(left, 0), min(right, width)
            if b > a:
                pixels[(row * width + a) * 3:(row * width + b) * 3] = bytes(color) * (b - a)

    fill(-3.5, 3.5, -0.5, 0.0, (150, 145, 138))
    for o in sorted(graph.objects, key=lambda o: -o.position[1]):     # prima i piu' lontani
        (x, _, z), (w, _, h) = o.position, o.bbox_size
        fill(x - w / 2, x + w / 2, z, z + h, _color(o.id[:-3]))

    raw = b"".join(b"\x00" + bytes(pixels[r * width * 3:(r + 1) * width * 3]) for r in range(height))

    def chunk(kind: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))

    path.write_bytes(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
                     + chunk(b"IDAT", zlib.compress(raw, 6)) + chunk(b"IEND", b""))


def write_glb(path: Path, graph: SceneGraph) -> None:
    """Un parallelepipedo per oggetto. Blender (x, y, z) -> glTF Y-up (x, z, -y)."""
    corners = [(x, y, z) for x in (-.5, .5) for y in (-.5, .5) for z in (-.5, .5)]
    faces = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
    indices = [i for a, b, c, d in faces for i in (a, b, c, a, c, d)]
    positions = b"".join(struct.pack("<3f", *c) for c in corners)
    index_data = struct.pack(f"<{len(indices)}H", *indices)
    binary = positions + index_data
    binary += b"\x00" * (-len(binary) % 4)

    nodes, meshes, materials = [], [], []
    for i, o in enumerate(graph.objects):
        (x, y, z), (w, d, h) = o.position, o.bbox_size
        r, g, b = (c / 255 for c in _color(o.id[:-3]))
        materials.append({"pbrMetallicRoughness": {"baseColorFactor": [r, g, b, 1], "metallicFactor": 0},
                          "doubleSided": True})
        meshes.append({"primitives": [{"attributes": {"POSITION": 0}, "indices": 1, "material": i}]})
        nodes.append({"name": o.id, "mesh": i, "translation": [x, z + h / 2, -y], "scale": [w, h, d]})
    document = {
        "asset": {"version": "2.0"}, "scene": 0, "scenes": [{"nodes": list(range(len(nodes)))}],
        "nodes": nodes, "meshes": meshes, "materials": materials,
        "buffers": [{"byteLength": len(binary)}],
        "bufferViews": [{"buffer": 0, "byteOffset": 0, "byteLength": len(positions), "target": 34962},
                        {"buffer": 0, "byteOffset": len(positions), "byteLength": len(index_data), "target": 34963}],
        "accessors": [{"bufferView": 0, "componentType": 5126, "count": 8, "type": "VEC3",
                       "min": [-.5, -.5, -.5], "max": [.5, .5, .5]},
                      {"bufferView": 1, "componentType": 5123, "count": len(indices), "type": "SCALAR"}],
    }
    text = json.dumps(document, separators=(",", ":")).encode()
    text += b" " * (-len(text) % 4)
    path.write_bytes(struct.pack("<4sII", b"glTF", 2, 28 + len(text) + len(binary))
                     + struct.pack("<I4s", len(text), b"JSON") + text
                     + struct.pack("<I4s", len(binary), b"BIN\x00") + binary)


def _feedback(failed: str) -> VLMFeedback:
    subject = failed.split()[0]
    return VLMFeedback(is_valid=False, failed_relations=[failed],
                       fix_suggestion=f"Not satisfied: {failed}. Use move_relative on {subject}.")


def _attempts(scene_id: str, turn_is_final: bool, verified: bool,
              correct: SceneGraph) -> list[tuple[SceneGraph, VLMFeedback | None]]:
    """Sequenza (grafo renderizzato, feedback) dei tentativi di un turno."""
    ok = VLMFeedback(is_valid=True)
    broken, failed = corrupt(correct) if correct.objects and any(
        o.spatial_relations for o in correct.objects) else (correct, "")
    if turn_is_final and scene_id == FALSE_ALARM and verified:
        return [(correct, _feedback(failed)), (broken, _feedback(failed))]
    if not (turn_is_final and scene_id in FIXED_AT):
        return [(correct, ok if verified else None)]
    if not verified:
        return [(broken, None)]
    fixed_at = FIXED_AT[scene_id]
    if fixed_at is None:              # feedback identico due volte: il ciclo si ferma
        return [(broken, _feedback(failed))] * 2
    return [(broken, _feedback(failed))] * fixed_at + [(correct, ok)]


def generate(out_dir: Path) -> Path:
    """Scrive <out_dir>/mock/{baseline,verified}/<scene_id>/ e ritorna la cartella del batch."""
    batch = self_ignored_dir(Path(out_dir)) / "mock"
    scenes = load_dataset().scenes
    for mode in ("baseline", "verified"):
        verified = mode == "verified"
        for scene in scenes:
            folder = batch / mode / scene.scene_id
            folder.mkdir(parents=True, exist_ok=True)
            run_id = f"{scene.scene_id}-{'ver' if verified else 'base'}-r1"
            intended = current = SceneGraph(scene_id=scene.scene_id)
            lines = []
            for turn, spec in enumerate(scene.turns, 1):
                final = turn == len(scene.turns)
                correct = graph_for(scene, spec.expect, intended)
                if final and scene.scene_id in FLYTHROUGH:
                    correct.flythrough_keyframes = _orbit(correct.camera_position, correct.camera_target,
                                                          correct.camera_focal_mm)
                sequence = _attempts(scene.scene_id, final, verified, correct)
                for attempt, (graph, feedback) in enumerate(sequence):
                    stem = folder / f"t{turn}_a{attempt}"
                    write_png(stem.with_suffix(".png"), graph)
                    write_glb(stem.with_suffix(".glb"), graph)
                    plan = (plan_between(spec.command, current, graph) if attempt == 0 else
                            SceneActionPlan(transcript=spec.command, actions=[
                                Action(op="move_relative", object_id=o.id, relations=o.spatial_relations)
                                for o in graph.objects if o.spatial_relations][:1]))
                    added = [a.object_id[:-3] for a in plan.actions if a.op == "add_object"]
                    log = RunLog(
                        run_id=run_id, turn=turn, attempt=attempt, user_command=spec.command,
                        verification_enabled=verified, plan=plan, graph_before=current, graph_after=graph,
                        render_path=rel_posix(stem.with_suffix(".png")),
                        glb_path=rel_posix(stem.with_suffix(".glb")),
                        assets=[_asset(label) for label in added], vlm_feedback=feedback,
                        duration_s=round(3 + _seed(run_id, turn, attempt) % 900 / 100, 2))
                    lines.append(log.model_dump_json())
                    current = graph
                intended = correct
            (folder / "log.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (batch / "batch.json").write_text(json.dumps({"batch_id": "mock", "mode": "mock"}), encoding="utf-8")
    return batch
```

## `src/eval_web/MODULO_D_scaletta.md`
````md
# Modulo D — Critico Visivo VLM, Benchmark 30 scene & Pagine HTML dinamiche
**Membro 4 · Scaletta di implementazione (6 fasi)**

---

## 0. Decisioni di progetto (leggere prima di tutto)

| # | Decisione | Perché |
|---|-----------|--------|
| D1 | **Il verificatore in-loop usa solo il VLM** (`verify_render`), mentre **la metrica del benchmark è calcolata in modo oggettivo dal grafo di scena** (geometria su posizioni + `bbox_size`), non dal VLM. | Se il giudice del ciclo fosse anche il giudice del benchmark, la misura sarebbe circolare. Il VLM guida la correzione, la geometria misura il risultato. |
| D2 | **Il VLM non vede mai la ground-truth del benchmark.** Le relazioni da verificare sono quelle dichiarate nel grafo (`SceneObject.spatial_relations`) + la richiesta utente. | Altrimenti il ciclo "barerebbe" e il confronto con/senza VLM non avrebbe valore. |
| D3 | **Relazioni tradotte nel punto di vista della camera prima di interrogare il VLM.** Il contratto definisce sinistra/destra/davanti/dietro sugli assi del **mondo**, il VLM vede l'**immagine**: calcolo io, in modo deterministico, come appare ogni relazione dalla camera (`camera_position`/`camera_target`). | Elimina la fonte d'errore più grande dei VLM piccoli (sinistra/destra dopo un'orbita della camera). |
| D4 | **Schema interno del giudice separato da `contracts.py`.** Il VLM risponde con un JSON più ricco (verdetto per ogni oggetto/relazione), poi lo converto in `VLMFeedback` (invariato). | `contracts.py` è congelato; lo schema interno vive in `eval_web/` e nessun altro modulo lo vede. |
| D5 | **Pagine HTML 100% offline con doppio clic (`file://`).** Dati in file `.js` (non `fetch` di JSON), librerie in versione **UMD** copiate in locale, GLB incorporati in base64. | Chrome blocca `fetch`/moduli ES su `file://`. Verificato: esistono `model-viewer-umd.min.js` (v4.4.0) e `chart.umd.js` (Chart.js v4.6.3). |
| D6 | **Flythrough guidato dai `flythrough_keyframes` del grafo, non dall'animazione dentro il GLB.** | `<model-viewer>` ignora le camere/animazioni di camera del glTF. Converto i keyframe (Z-up metri → Y-up glTF) e muovo io la camera orbitale via JS. |
| D7 | **Nessuna nuova dipendenza runtime.** Solo `pydantic` e `openai` già presenti; pytest come dipendenza di sviluppo. PNG/GLB di prova generati in Python puro. | Meno attrito su `uv run`, meno rischi di incompatibilità tra i 4 PC. |
| D8 | **Runner con pipeline iniettabile** (`real` / `mock`). Il Modulo D non importa A, B, C a livello di modulo: li carica solo con `--pipeline real`. | Resta indipendente e testabile da solo, come richiesto. |
| D9 | **Valutazione separata dall'esecuzione** (`bench run` salva i log, `bench eval` calcola le metriche). | Le soglie geometriche si possono ritoccare senza rilanciare ore di pipeline. |

---

## 1. Vincoli ricavati dai file congelati

- **Firma da esporre** (`src/eval_web/api.py`): `verify_render(render_path: Path, user_prompt: str, graph: SceneGraph) -> VLMFeedback`. Nessuna altra firma pubblica obbligatoria.
- **`VLMFeedback`**: `is_valid`, `missing_objects: list[str]`, `failed_relations: list[str]`, `fix_suggestion: str`. Nessun campo extra (i `Contract` hanno `extra="forbid"`).
- **`RunLog`** è l'unità di log: una riga = **un tentativo** di un turno (`run_id`, `turn`, `attempt`, `verification_enabled`, `plan`, `graph_before/after`, `render_path`, `glb_path`, `assets`, `vlm_feedback`, `duration_s`). Le pagine HTML leggono questo e basta.
- **Assi mondo**: destra `+X`, sinistra `-X`, davanti `-Y`, dietro `+Y`; Z in alto; pivot = centro della base. Relazioni ammesse: `on_top_of, next_to, left_of, right_of, in_front_of, behind`.
- **Client**: `structured_chat(messages, schema, temperature, model)` con `VLM_MODEL` da `.env`; `image_to_data_url` (PNG). Ollama locale di default, cambio provider via `.env`.
- **Percorsi** nei log: relativi alla radice del repo, con `/`.
- `/data/` è in `.gitignore` → i log grezzi (PNG/GLB pesanti) vanno lì; la consegna (`deliverable_html/`) è in radice e **si committa**.

---

## 2. Struttura cartelle target (solo dentro `src/eval_web/` + 1 cartella in radice)

```
src/eval_web/
├── __init__.py
├── api.py                      # verify_render (firma congelata) – sostituisce lo stub
├── __main__.py                 # CLI unica: verify | calibrate | bench run | bench eval | site | mock-logs
├── vlm/
│   ├── schemas.py              # VLMJudgement (schema INTERNO, non in contracts)
│   ├── camera_geometry.py      # relazioni mondo -> come appaiono dalla camera
│   ├── prompts.py              # costruzione messaggi (system + user + immagine)
│   └── judge.py                # chiamata VLM, retry, mapping -> VLMFeedback
├── benchmark/
│   ├── schema.py               # BenchmarkScene, TurnSpec, ExpectedRelation, StateCheck
│   ├── scenes_30.json          # le 30 scene con ground-truth
│   ├── geometry_eval.py        # AABB dal grafo, test relazioni, collisioni
│   ├── metrics.py              # aggregazione con/senza VLM, per categoria
│   └── runner.py               # orchestrazione baseline vs verified, log RunLog
├── site/
│   ├── graph_diff.py           # diff SceneGraph before/after
│   ├── build_site.py           # log -> deliverable_html/
│   └── templates/              # HTML/CSS/JS statici (index, sessions, viewer, benchmark)
├── fixtures/                   # mock_logs, PNG/GLB di prova, calibration.json
└── tests/                      # pytest sulle funzioni pure

deliverable_html/               # (radice) output committato: apri index.html con doppio clic
data/runs/<batch_id>/...        # (radice, gitignored) log grezzi + render + glb
```
> I percorsi esatti saranno adattati al tuo `ls -R` (non so ancora se `mocks/` in radice esiste già; le fixture di D le tengo comunque dentro la mia cartella per non toccare file altrui).

---

## 3. Le 6 fasi

Ogni fase è consegnabile e verificabile da sola. Ordine consigliato F1 → F6; F5 può partire appena F1 ha prodotto i log finti.

### F1 — Dataset delle 30 scene, schema e fixture di prova
**Obiettivo:** avere la ground-truth e i dati finti da cui dipende tutto il resto.

**File:** `benchmark/schema.py`, `benchmark/scenes_30.json`, `fixtures/*`, comando `mock-logs`.

**Schema scena** (Pydantic, `extra="forbid"`):
```
BenchmarkScene: scene_id, category ("base"|"spatial"|"multiturn"), notes,
                objects: [{label, keywords[]}],
                turns: [{command (italiano), expect}]
expect (CUMULATIVO: tutto ciò che deve valere dopo quel turno):
   objects_present: [label]      objects_absent: [label]
   relations: [{subject, relation, target}]       # label, non id
   state: {lighting_preset?, camera_focal_mm?, camera_height: "lower"|"higher"?,
           materials: {label: preset}?}
```
- **Gli oggetti si agganciano per `keywords`** (cercate in `description`/`id` del grafo, minuscolo), perché gli `id` li sceglie il Modulo B. Regola del dataset v1: **nessuna categoria ripetuta in una scena** e keyword mai sottostringhe l'una dell'altra (es. non usare insieme "table" e "table lamp"). Un validatore lo controlla al caricamento.
- **Composizione (30 scene, ≥ 80 relazioni totali):**

| Categoria | Scene | Contenuto |
|---|---|---|
| `base` | 8 | 1 turno, 2–3 oggetti, 1–2 relazioni |
| `spatial` | 12 | 1 turno, 3–5 oggetti, 3–5 relazioni, catene (`on_top_of` su `on_top_of`), mix sinistra/destra/davanti/dietro, ~4 "trappole" linguistiche (es. "a sinistra della scrivania" dove il pianificatore può invertire) |
| `multiturn` | 10 | 2–3 turni: sposta, rimuovi, cambia materiale, luce, focale, camera più bassa/alta |

- Comandi **in italiano** (come li parlerete); in benchmark passano come testo (`plan_from_voice` accetta `str`), l'audio serve solo per le sessioni dimostrative.
- Gli oggetti sono mobili/oggetti comuni plausibili per il catalogo Poly Haven (il fallback TripoSR copre il resto).
- **Fixture:** `mock-logs` genera, in Python puro, `mock_logs.json` (JSONL di `RunLog` validi: sessioni con 1–3 tentativi, VLM valid/invalid, asset `polyhaven_clip`/`triposr`/`mock`, keyframe di flythrough), un `.glb` a cubo, PNG semplici e un `mock_benchmark` completo.

**Accettazione:** `python -m src.eval_web mock-logs` crea i file; ogni riga valida con `RunLog.model_validate_json`; il validatore del dataset passa (30 scene, conteggi per categoria, label/keyword coerenti, relazioni che puntano a label dichiarate).
**Tu verifichi:** rileggi le 30 scene e correggi le frasi/le relazioni che non ti convincono (la ground-truth è tua responsabilità scientifica).

---

### F2 — Verificatore VLM (`verify_render`)
**Obiettivo:** implementare la funzione ufficiale del modulo, robusta e misurabile.

**File:** `api.py`, `vlm/schemas.py`, `vlm/camera_geometry.py`, `vlm/prompts.py`, `vlm/judge.py`.

**Flusso di `verify_render`:**
1. **Relazioni attese** = unione di `obj.spatial_relations` di tutti gli oggetti del grafo (target già in forma `id`). Oggetti da controllare = tutti quelli del grafo.
2. **Traduzione camera** (`camera_geometry.py`, funzione pura): `forward = normalize((target − pos)_xy)`, `right = (fy, −fx, 0)` (con camera di default dà `+X`, coerente col contratto). Per ogni relazione prendo il vettore mondo (left_of → `−X`, right_of → `+X`, in_front_of → `−Y`, behind → `+Y`), calcolo `dot(d, right)` e `dot(d, forward)`: la componente dominante decide la frase ("a sinistra nell'immagine", "più vicino alla camera", ecc.). `on_top_of` / `next_to` non dipendono dalla camera.
3. **Prompt** (inglese, temperatura 0): immagine + richiesta utente + elenco `id → description` (con avviso: gli id non sono scritti nell'immagine) + una domanda per relazione, formulata già come la si vede dall'immagine.
4. **Schema interno `VLMJudgement`:** per oggetto `visibility ∈ {visible, partial, not_visible}`; per relazione `verdict ∈ {yes, no, unclear}` + `reason` breve; lista `requested_objects_not_seen` (nomi richiesti dall'utente che non compaiono nell'immagine).
5. **Mapping → `VLMFeedback`:**
   - `missing_objects` = id con `not_visible` + nomi di `requested_objects_not_seen`.
   - `failed_relations` = stringhe stabili `"<subject_id> <relation> <target_id>"` (parsabili dal Modulo B).
   - `is_valid` = nessun mancante e nessuna relazione fallita. `unclear` → trattato come **non fallita** (policy configurabile `UNCLEAR_POLICY`), per evitare cicli infiniti su ambiguità.
   - `fix_suggestion` = **template deterministico in inglese**, max ~600 caratteri, con id, motivo del VLM e operazione consigliata (`move_relative`, `add_object`, `set_camera`…). Es.: *"Relation 'lamp_01 on_top_of desk_01' not satisfied (lamp appears beside the desk). Reapply with move_relative on lamp_01."*
6. **Robustezza:** max 2 retry su JSON non valido/timeout; se il VLM resta irraggiungibile → **fail-open** (`is_valid=True`, nessuna eccezione, errore nei log del modulo) così la pipeline non si blocca.

**Calibrazione del giudice** (comando `calibrate`): legge `fixtures/calibration.json`, esegue il VLM e stampa precision/recall/F1 delle singole relazioni e dell'`is_valid`. Serve a scegliere modello e a dimostrare al professore che il giudice è affidabile.
> **Ti chiedo di preparare ~12–16 render di calibrazione** (cubi/cilindri in Blender o col Modulo A): metà con relazioni vere, metà false, almeno 2 con la camera ruotata di 90° e 180° (test della traduzione D3) e 1 a 45°. Ti darò io lo scheletro di `calibration.json` da compilare (file immagine, posa camera, oggetti, relazione, verità).

**Accettazione:** su un render di esempio ritorna un `VLMFeedback` valido senza eccezioni; la calibrazione gira e produce le metriche; con Ollama spento non crasha.
**Tu verifichi:** esegui `verify` su 3–4 immagini note e controlli che i verdetti siano sensati; lanci `calibrate` e mi riporti i numeri.

---

### F3 — Valutatore geometrico e metriche del benchmark
**Obiettivo:** misura oggettiva "quante relazioni spaziali sono soddisfatte".

**File:** `benchmark/geometry_eval.py`, `benchmark/metrics.py`.

- **AABB dal grafo:** centro XY = `position`, Z da `position.z` a `position.z + bbox_size.z` (pivot = base). Rotazione attorno a Z gestita (scambio x/y per ~90°, estensione ruotata per angoli intermedi). `bbox_size=None` → relazione "non valutabile" (conteggiata a parte: se frequente è un problema da segnalare al Modulo A).
- **Matching oggetti GT ↔ grafo** per keyword (vedi F1).
- **Regole relazioni** (tolleranze in un'unica dataclass `GeoTol`, modificabili):
  - `on_top_of`: base del soggetto ≈ cima del target (±0.05 m) **e** centro del soggetto dentro l'impronta XY del target.
  - `left_of/right_of/in_front_of/behind`: asse dominante dello scarto tra centri col segno giusto + nessuna compenetrazione volumetrica oltre 0.02 m.
  - `next_to`: distanza XY tra AABB ≤ 0.60 m, senza compenetrazione, non impilati.
- **Controlli di stato:** `lighting_preset`, `camera_focal_mm`, materiale per oggetto, camera più bassa/alta **rispetto al turno precedente**, oggetto rimosso.
- **Metriche (per scena e aggregate):**
  - **RSR** (*Relation Satisfaction Rate*) = relazioni soddisfatte / relazioni attese, **sul turno finale** → metrica principale richiesta dal progetto;
  - scene con **tutte** le relazioni soddisfatte (*scene success*);
  - presenza oggetti, controlli di stato, numero di collisioni, % asset `mock`;
  - tentativi medi, tempo medio, VLM chiamate;
  - confronto accoppiato per scena: **recuperate** (fallita senza VLM → ok con VLM), **peggiorate**, invariate; tutto ripartito per categoria.

**Accettazione:** test unitari (pytest) con grafi scritti a mano: ogni relazione ha un caso positivo e uno negativo, più rotazione 90°; le aggregazioni tornano su un benchmark finto con numeri noti.
**Tu verifichi:** controlli 3–4 casi a mano (carta e penna) e confermi che le regole di "sopra/vicino a" corrispondano a ciò che intendete.

---

### F4 — Runner del benchmark (senza vs con ciclo VLM)
**Obiettivo:** eseguire le 30 scene nelle due modalità producendo log `RunLog` completi.

**File:** `benchmark/runner.py` (+ comandi `bench run`, `bench eval`).

- **Pipeline iniettabile:** oggetto con `plan_from_voice`, `apply_plan`, `render_scene`, `resolve_asset`, `verify_render`. `--pipeline real` importa A/B/C in modo lazy; `--pipeline mock` usa implementazioni finte deterministiche (con errori iniettati) **solo per testare il runner**; i risultati mock sono marcati `mode: "mock"` e le pagine mostrano un banner "DATI DI PROVA".
- **Ciclo per turno:**
  ```
  attempt 0: plan_from_voice(comando, grafo_corrente, None) → apply_plan → render_scene
             → [solo modalità verified] verify_render(png, comando, grafo)
  se non valido e attempt < max_corrections: 
             plan_from_voice(comando, grafo_corrente, feedback) → apply_plan → render → verify …
  ```
  Una riga `RunLog` per tentativo; `resolve_asset` è avvolta per registrare gli `AssetResult` nel campo `assets`; `duration_s` misurato per tentativo.
- **Equità:** stesse scene, stessi comandi, stesso modello/temperatura; la baseline fa **un solo tentativo per turno**. Parametri: `--max-corrections` (default **2**, cioè fino a 3 render per turno), `--modes`, `--scenes S01,S07`, `--repeats` (default 1), `--resume`.
- **Convenzioni:** `run_id = "<scene_id>-<base|ver>-r<k>"`, tag render `t<turn>_a<attempt>`, output in `data/runs/<batch_id>/<mode>/<scene_id>/` (`log.jsonl`, PNG, GLB). Stop anticipato se il feedback è identico due volte di fila.
- **Resilienza:** log scritti e *flushati* dopo ogni tentativo; eccezione su una scena → registrata in `status.jsonl` (scena = fallita, motivo salvato) e si prosegue; `--resume` salta le coppie scena/modalità già complete.
- `bench eval` legge i log, applica F3 e scrive `results.json` (per scena + aggregati).

**Accettazione:** con `--pipeline mock` le 30 scene girano in entrambe le modalità, `results.json` ha RSR diverso tra le modalità e i log passano `RunLog`; interruzione a metà + `--resume` riprende senza duplicati.
**Tu verifichi:** lancio mock end-to-end; poi, appena A/B/C sono pronti, un primo giro `--pipeline real --scenes S01,S09,S21`.

---

### F5 — Generatore delle pagine HTML (consegna al posto dei video)
**Obiettivo:** `deliverable_html/index.html` da aprire con doppio clic, 3 pagine con la stessa barra di navigazione.

**File:** `site/graph_diff.py`, `site/build_site.py`, `site/templates/*`.

- **`build_site`**: valida ogni log con `RunLog`, copia PNG/WAV/GLB in `deliverable_html/assets/` con percorsi relativi, scrive `data/*.js` (`window.SESSIONS = …`), copia in `vendor/` le UMD di model-viewer e Chart.js (pinnate), incorpora in base64 solo i GLB delle sessioni scelte (avviso oltre ~8 MB). Opzioni: `--runs`, `--out`, `--sessions`, `--clip-metrics`, `--mock`.
- **Pagina 1 · Session Explorer:** elenco sessioni filtrabile; per ogni turno: comando/trascrizione + player audio (se `audio_path`), azioni del piano, **diff del grafo** (aggiunti/rimossi/spostati con Δ in metri, materiali, luce, camera), **badge asset** (`polyhaven_clip` / `triposr` / `mock` + `similarity_score`), serie di tentativi con render pre-verifica → feedback VLM (valido/mancanti/relazioni fallite/suggerimento) → render post-correzione; click per ingrandire.
- **Pagina 2 · Flythrough 3D Viewer:** `<model-viewer>` col GLB; pulsanti Play/Pausa/Reset, slider temporale, tabella dei keyframe; interpolazione fluida tra keyframe in JS. Conversione camera: Blender `(x,y,z)` → glTF `(x, z, −y)`; orbita da `θ = atan2(dx, dz)`, `φ = acos(dy/r)`, `r = |d|`; limiti di orbita allargati per non "clampare"; fps dei keyframe come costante (default 24, vedi domande aperte). Se il grafo non ha keyframe → messaggio chiaro e navigazione libera.
- **Pagina 3 · Benchmark Dashboard:** KPI (RSR con vs senza VLM, scene success, tempo, tentativi, scene recuperate/peggiorate), barre per categoria, istogramma dei tentativi, **tabella delle 30 scene filtrabile** con ispettore (relazioni attese ✔/✘ per modalità, render, feedback VLM), sezione **calibrazione del giudice VLM** (da F2) e sezione **PyTorch/CLIP** (loss curve + Recall@1/@5 zero-shot vs fine-tuned) letta da un JSON del Modulo C: se manca, mostra "non disponibile" senza rompersi.
- **Compatibilità:** niente `fetch`, niente moduli ES, nessuna CDN a runtime; testata su Chrome/Edge/Firefox.

**Accettazione:** con i dati mock `index.html` si apre da `file://` e le 3 pagine funzionano offline (copiando la cartella su un altro PC); nessun errore in console.
**Tu verifichi:** apri le pagine nei tuoi browser e mi segnali difetti grafici o di usabilità; confronti il primo keyframe del viewer con un render reale di Blender (verifica del sistema di coordinate).

---

### F6 — CLI unificata, test e packaging
**Obiettivo:** modulo consegnabile, riproducibile con `uv run`, spiegabile all'orale.

- `__main__.py` con sottocomandi: `verify`, `calibrate`, `mock-logs`, `bench run`, `bench eval`, `site`.
- **Test pytest** sulle funzioni pure: `camera_geometry`, `geometry_eval`, `metrics`, `graph_diff`, validatore dataset, mapping del giudice (con `structured_chat` simulata: policy `unclear`, fail-open, formato stringhe).
- Sezione README del Modulo D: comandi, flusso `bench run → bench eval → site`, interpretazione delle metriche e limiti noti (utile anche per la relazione di 4 pagine).
- Script/nota per rigenerare `deliverable_html/` dopo i run definitivi (Settimana 3).

**Accettazione:** `uv run pytest src/eval_web/tests` verde; da un clone pulito, i comandi del README producono il sito mock.

---

## 4. Come procediamo

1. Mi mandi `ls -R` aggiornato (richiesta in fondo).
2. Implemento **2–3 fasi alla volta**, partendo da **F1 + F2** (sono quelle che sbloccano tutto il resto e che puoi testare subito con Ollama).
3. Dopo ogni consegna mi riporti errori/risultati dei tuoi controlli manuali; correggo prima di passare oltre.
4. Ordine successivo: F3 → F4 → F5 → F6 (F5 anticipabile con i log mock).

---

## 5. Domande aperte (da chiarire con i compagni, non bloccano F1–F3)

| A chi | Domanda | Mia ipotesi di default |
|---|---|---|
| Membro 1 | `bbox_size` è già in metri **dopo scala** e allineata agli assi del mondo? Include la rotazione? | Sì, dimensioni finali; la rotazione la gestisco io (Z a 90° e angoli intermedi). |
| Membro 1 | `apply_plan` / `render_scene` ricostruiscono la scena dal grafo (stateless) o accumulano stato in Blender? Come si "azzera" tra una scena e l'altra? | Stateless; scena nuova = `SceneGraph` vuoto. Se è stateful serve un reset. |
| Membro 1 | Risoluzione e FPS fissi? | Render 1024×768 (o ≤1280 px), 24 fps, sensore 36 mm. |
| Membro 2 | Con `feedback`, `plan_from_voice` restituisce un piano **correttivo sul grafo corrente** (già modificato) o un piano completo sul grafo precedente? | Correttivo sul grafo corrente, stesso comando. |
| Membro 3 | Percorso e formato delle metriche CLIP per la dashboard. | `{"epochs":[{"epoch":1,"train_loss":..,"val_loss":..}], "recall":{"zero_shot":{"R@1":..,"R@5":..},"fine_tuned":{"R@1":..,"R@5":..}}}` in un unico JSON. |

---

## 6. Rischi e mitigazioni

| Rischio | Mitigazione |
|---|---|
| Il VLM 8B sbaglia sinistra/destra o "sopra" | D3 (traduzione camera), una domanda per relazione, calibrazione misurata; piano B documentato: etichette degli oggetti sovrapposte al render proiettando le posizioni 3D con i parametri camera (solo se la calibrazione lo giustifica). |
| Falsi positivi/negativi del VLM → il ciclo peggiora la scena | `unclear` non penalizza, stop su feedback ripetuto, metrica "scene peggiorate" riportata onestamente. |
| Il benchmark mostra poco miglioramento (baseline già alta) | È un risultato valido; per questo le scene `spatial` includono casi dove il pianificatore può sbagliare davvero. |
| Latenza VLM nei run da ~100–150 chiamate | Render ≤1280 px, `--resume`, log flushati, `--scenes` per prove parziali. |
| Ollama non risponde / JSON invalido | Retry + fail-open + errore registrato. |
| GLB troppo pesanti per base64 | Solo sessioni selezionate; avviso oltre soglia. |
| Frequenza o assi dei keyframe diversi da quelli previsti | Costanti isolate in un punto; verifica visiva col primo keyframe (F5). |
| Nome file `__init.py__` (nel messaggio) | Deve chiamarsi `__init__.py`; lo controllo nel `ls -R`. |

---

## 7. Cosa mi serve per iniziare a scrivere codice

1. **Output di `ls -R`** della radice del progetto (escludendo `.venv`, `__pycache__`, `data`).
2. I file aggiornati se qualcosa tra `contracts.py`, `interfaces.py`, `llm_client.py` o `pyproject.toml` è cambiato.
3. Tua conferma o correzione delle decisioni D1–D9 e delle ipotesi della tabella §5.
4. Indicazione di quali fasi implementare per prime (consiglio: **F1 + F2**).
````

## `src/eval_web/note_integrazione.md`
```md
# Integrazione: cosa risulta dal Modulo D

Verificato il 22/12/2026 unendo `main` 3cc014f, `feat/modulo-a-blender` dbcb3eb,
`modulo_3__asset_pipeline` 931dc16, `feature/moduloB` 67912d9. La pipeline completa arriva in fondo
(LLM e VLM simulati, Blender 5.3.1 reale, asset in fallback `mock`).

## Conflitti di merge
Prova del 24/12 (A dbcb3eb, poi C 931dc16, poi B 4f81d80, sopra il Modulo D con F6):

| Unione | File in conflitto | Come risolvere |
|---|---|---|
| A | `.gitignore` | tenere le righe di entrambi |
| C | `.gitignore`, `mocks/_generate.py`, `mocks/sample_scene_graph.json`, `uv.lock` | `.gitignore` entrambi, `mocks/` versione di C, `uv lock` |
| B | `mocks/sample_scene_graph.json`, `pyproject.toml`, `uv.lock` | in `pyproject.toml` tenere le dipendenze di tutti e un solo `pythonpath`, poi `uv lock` |

Dopo l'unione i test di D passano (204), `session` registra con i Moduli A e B veri (LLM e VLM simulati,
asset in fallback `mock` perche' nella prova mancavano torch e trimesh) e la Dashboard legge
`src/asset_pipeline/metrics/metrics.json`.

## Membro 1 (Modulo A): patch in `fix_modulo_A.patch`
| Problema | Effetto |
|---|---|
| `position` assoluta ri-sommata come offset in `on_top_of` | gli oggetti derivano a ogni turno |
| pivot dei cubi segnaposto al centro | i cubi salgono a ogni render |
| le relazioni laterali non toccano z | l'oggetto tolto dal piano resta a mezz'aria |
| `on_top_of` applicato nell'ordine della lista | può annullare una relazione laterale |
| `engine.py` non chiama `load_dotenv()` | `BLENDER_PATH` del `.env` ignorato da `main.py` |
| manca `--python-exit-code 1` | un errore del worker esce con codice 0 (comportamento documentato di Blender, non provato con `blender.exe`) |

Resta aperto: se un target viene posizionato dopo chi dipende da lui, serve un ordinamento per dipendenze.

## Membro 2 (Modulo B)
- **Rettifica:** il branch NON ha modificato i file bloccati. È partito da un `main` vecchio: conviene fare
  `git merge origin/main` sul branch.
- `.env.example` passa a `LLM_MODEL=qwen3:1.7b` (solo testo): aggiungere `VLM_MODEL=qwen3-vl:8b`.

## File condivisi (da decidere in gruppo)
- `main.py`: passa a `verify_render` il comando grezzo (con un audio serve `plan.transcript`); ogni tentativo
  sovrascrive `outputs/latest/step.png`; nel log `render_path` è assoluto, il contratto lo vuole relativo.
  Per le sessioni dimostrative usate `python -m src.eval_web session`, che non ha questi limiti.
- `.env.example`: manca `BLENDER_PATH`.
```

## `src/eval_web/paths.py`
```py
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
```

## `src/eval_web/README.md`
````md
# Modulo D: verifica VLM, benchmark e pagine HTML

Membro 4. Il modulo controlla il render con un VLM, misura le relazioni spaziali su 30 scene
e genera le pagine HTML che sostituiscono i video.

Tutti i comandi si lanciano dalla radice del repository.

## Sito di prova da un clone pulito

Non servono Blender, Ollama, `.env` o i moduli degli altri.

```bash
uv sync
uv run pytest src/eval_web/tests
uv run python -m src.eval_web check-dataset
uv run python -m src.eval_web mock-logs
uv run python -m src.eval_web bench eval data/mock_runs/mock
uv run python -m src.eval_web site --bench data/mock_runs/mock --out data/mock_site
```

Apri `data/mock_site/index.html` con un doppio clic. Il banner "DATI DI PROVA" avvisa che i numeri
sono finti: **non riportateli nella relazione**. Passate sempre `--out` con i dati di prova, perché
senza `--out` il comando `site` scrive in `deliverable_html/`.

## Comandi

Il prefisso è `uv run python -m src.eval_web`. Ogni comando accetta `--help`.

| Comando | Cosa fa | Richiede |
|---|---|---|
| `check-dataset` | Valida le 30 scene | niente |
| `mock-logs` | Genera log, PNG e GLB finti | niente |
| `verify --case c01` | Verifica un caso di calibrazione | VLM |
| `verify --image F --graph F --prompt "..."` | Verifica un render qualsiasi | VLM |
| `calibrate` | Precision e recall del VLM su 19 casi noti | VLM |
| `make-calibration` | Rigenera i 19 render | Blender |
| `check-blender` | Controlla il posizionamento del Modulo A | Modulo A, Blender |
| `bench run --pipeline real` o `mock` | Esegue le scene senza e con VLM | `real`: A, B, C, LLM, VLM, Blender |
| `bench eval <batch>` | Calcola le metriche dai log | niente |
| `site` | Genera le pagine da qualsiasi log | niente |
| `session --name demo1` | Registra una sessione a voce o a testo | A, B, C, LLM, VLM, Blender |
| `deliverable` | Rigenera `deliverable_html/` con controlli | batch reale completo |

### Configurazione (`.env` nella radice)

| Variabile | Significato | Default |
|---|---|---|
| `LLM_BASE_URL`, `LLM_API_KEY`, `LLM_MODEL` | Provider comune (`llm_client.py`) | Ollama locale |
| `VLM_MODEL` | Modello che legge le immagini | `LLM_MODEL` |
| `VLM_TIMEOUT_S` | Secondi per tentativo | 240 |
| `VLM_MIN_INTERVAL_S` | Pausa tra due chiamate (API con limiti) | 0 |
| `VLM_REASONING_EFFORT` | Thinking del modello; vuoto per non inviare il parametro | `none` |
| `VLM_UNCLEAR_POLICY` | `pass` o `fail` per i verdetti incerti | `pass` |
| `BLENDER_PATH` | Eseguibile di Blender | cercato nel sistema |

## Come funziona la verifica

`verify_render(render_path, user_prompt, graph)` manda al VLM il render, la richiesta e una domanda per
ogni relazione scritta nel grafo. Il codice traduce prima sinistra, destra, davanti e dietro dagli assi
del mondo al punto di vista della camera (`vlm/camera_geometry.py`). La risposta diventa un
`VLMFeedback` con oggetti mancanti, relazioni fallite e un suggerimento per il pianificatore.

Se il VLM non risponde, la funzione restituisce `is_valid=True` con un suggerimento che inizia per
`VERIFICATION_SKIPPED`. La pipeline prosegue; il benchmark segna invece l'esecuzione come fallita.

## Benchmark: `bench run`, `bench eval`, `site`

1. `bench run --pipeline real --batch-id finale` esegue le 30 scene in `baseline` (un tentativo per
   turno) e `verified` (fino a 2 correzioni). Scrive in `data/runs/finale/`. Per provare:
   `--scenes S01,S09`. Dopo un'interruzione: stesso `--batch-id` con `--resume`. Si ferma dopo 3
   esecuzioni fallite di fila.
2. `bench eval data/runs/finale` scrive `results.json`. Con `--scene S09` mostra i numeri di una scena.
3. `deliverable` o `site` genera le pagine.

Modelli, `VLM_UNCLEAR_POLICY` e numero di correzioni restano fissi per tutto il batch. Le soglie
geometriche stanno in `GeoTol` (`benchmark/geometry_eval.py`): decidetele prima del run finale.

### Come leggere le metriche

La geometria del grafo dà il voto, il VLM no.

| Metrica | Definizione |
|---|---|
| **RSR** (principale) | Relazioni soddisfatte / relazioni attese nel turno finale. Oggetti mancanti, ingombri assenti ed esecuzioni fallite restano nel denominatore |
| Scene con tutte le relazioni | Esecuzioni completate con tutte le relazioni finali soddisfatte |
| Scene del tutto corrette | Come sopra, più oggetti presenti o rimossi, luce, focale, camera e materiali |
| Compenetrazioni, sospesi | Difetti fisici contati a parte: non cambiano la RSR |
| Asset mock | Quota di asset sostituiti dal cubo di ripiego |
| Tentativi, secondi per turno | Il costo del ciclo; i secondi comprendono la chiamata al VLM |
| Recuperate, peggiorate | Scene che cambiano esito tra baseline e verified |
| McNemar esatto `p` | Test sulle sole scene discordanti; con 30 scene poche differenze non bastano per `p < 0.05` |
| Rilevamento errori del VLM | Precision e recall del VLM contro la geometria (classe positiva: scena sbagliata) |

Per categoria: `base` (8 scene), `spatial` (12), `multiturn` (10), più le 4 scene `trap` con frasi
insidiose. Riportate anche le scene peggiorate. Un miglioramento piccolo o nullo è un risultato valido.

## Registrare le sessioni a voce

Dopo l'unione dei branch:

```bash
uv run --extra voice python -m src.eval_web session --name demo1 --mic 6
```

Invio registra 6 secondi dal microfono. Potete anche scrivere il comando o trascinare un file audio nel
terminale; `fine` chiude. Con i comandi in riga (`session --name demo2 a.wav "camera più bassa"`)
esegue in ordine e si ferma al primo errore. Ogni turno salva audio, tentativi, render e modello 3D in
`data/sessions/<nome>/`. Un turno fallito non entra nel log e la scena resta quella di prima.
L'audio richiede `faster-whisper` (extra `voice` del Modulo B); Whisper scarica il modello al primo uso.

## Rigenerare `deliverable_html/` dopo i run definitivi

```bash
uv run python -m src.eval_web calibrate
uv run python -m src.eval_web deliverable --bench data/runs/finale --glb-sessions S21-ver-r1,S29-ver-r1
```

Aggiungete `--runs data/sessions/demo1 data/sessions/demo2`. Il comando rifiuta, senza scrivere nulla:

- un batch di prova o con esecuzioni mancanti;
- verifiche a cui il VLM non ha risposto;
- scene fallite, finché non aggiungete `--accept-failed` dopo aver letto i motivi;
- sessioni fatte con gli stub di `mocks/` o con render sovrascritti;
- file citati nei log ma assenti (cartella del batch o della sessione spostata).

`site` e `deliverable` leggono da soli `data/calibration/results.json` e
`src/asset_pipeline/metrics/metrics.json` (branch del Modulo C). Se uno manca, la sezione risulta
"Non disponibile" e `deliverable` lo segnala. Il modello 3D entra solo per le sessioni dimostrative e per quelle in
`--glb-sessions`, per non appesantire Git. Poi fate commit di `deliverable_html/`.

## Limiti noti

- **Relazione capita al contrario.** Il VLM controlla le relazioni scritte nel grafo. Se il
  pianificatore scrive "a destra" per un "a sinistra", il VLM conferma l'errore. La geometria lo conta.
- **Luce, materiali, camera.** Il VLM non li giudica; li misura solo il benchmark, dal grafo.
- **Baseline e verified sono esecuzioni separate.** L'LLM può rispondere in modo diverso anche a
  temperatura 0: usate `--repeats` per stimare quanto pesa.
- **Ingombri.** La geometria usa parallelepipedi allineati agli assi, non le mesh.
- **Sinonimi.** Un oggetto si riconosce dal nome principale della descrizione: un sinonimo assente
  dalle `keywords` di `scenes_30.json` conta come oggetto mancante.
- **Viewer 3D.** Assume 24 fps e sensore da 36 mm: confrontate il primo keyframe con un render di Blender.
- **Sessioni a voce.** Usate `session`, non `main.py`: quello salva solo l'ultimo tentativo, non conserva
  l'audio e sovrascrive il render. Se un turno fallisce, il Modulo B può comunque ricordarlo come detto.

## Struttura

```
api.py        verify_render
session.py    registratore delle sessioni
__main__.py   riga di comando
vlm/          prompt, camera, giudice, calibrazione
benchmark/    30 scene, geometria, metriche, runner, pipeline finta
site/         generatore delle pagine, consegna, template
fixtures/     dati finti e 19 render di calibrazione
tests/        uv run pytest src/eval_web/tests
```
````

## `src/eval_web/session.py`
```py
"""Registratore di sessioni dimostrative: piu' turni, a voce o a testo, sulla stessa scena.

main.py esegue un solo comando, salva solo l'ultimo tentativo, non conserva l'audio e riscrive
sempre lo stesso render. Qui ogni tentativo ha la sua riga RunLog e i suoi file, cosi' Session
Explorer e Viewer 3D mostrano la sessione intera.

    <out>/<nome>/log.jsonl        una riga RunLog per tentativo
    <out>/<nome>/files/           render, glb e json di Blender
    <out>/<nome>/audio/t<T>.*     l'audio di ogni turno

Un turno fallito (errore di un modulo, VLM muto) non entra nel log e la scena resta quella
del turno precedente: si puo' ripetere il comando.
"""
from __future__ import annotations

import re
import shutil
from pathlib import Path
from typing import Callable, Optional

from ..contracts import SceneGraph
from .benchmark.batch_files import append_line
from .benchmark.runner import Pipeline, RunFailed, _run_turn
from .paths import rel_posix, self_ignored_dir

AUDIO_SUFFIXES = (".wav", ".mp3", ".m4a", ".flac", ".ogg")
QUIT_WORDS = ("fine", "esci")
_NAME = re.compile(r"[A-Za-z0-9_-]+")

Transcriber = Callable[[Path], str]
Progress = Callable[[str], None]


def _whisper(path: Path) -> str:
    from ..voice_agent.stt import transcribe      # solo con l'audio: serve il Modulo B
    return transcribe(path)


def _microphone(path: Path, seconds: float) -> Path:
    from ..voice_agent.stt import record_wav
    return record_wav(path, seconds)


class Recorder:
    """Stato di una sessione: scena corrente e numero dell'ultimo turno salvato."""

    def __init__(self, pipeline: Pipeline, out_dir: Path, name: str, verified: bool = True,
                 max_corrections: int = 2, transcribe: Transcriber = _whisper,
                 progress: Progress = print) -> None:
        if not _NAME.fullmatch(name):
            raise ValueError(f"--name {name!r}: usa solo lettere, cifre, - e _")
        self.folder = Path(out_dir) / name
        self.log_path = self.folder / "log.jsonl"
        if self.log_path.exists():
            raise ValueError(f"la sessione {name} esiste gia' ({self.folder}): scegli un altro nome")
        self_ignored_dir(Path(out_dir))
        (self.folder / "audio").mkdir(parents=True, exist_ok=True)
        self.pipeline, self.name, self.verified = pipeline, name, verified
        self.max_corrections, self.transcribe, self.progress = max_corrections, transcribe, progress
        pipeline.reset_scene(name)                    # memoria multi-turno del Modulo B pulita
        self.graph = SceneGraph(scene_id=name)
        self.turns = 0

    def run(self, command: str) -> None:
        """Esegue un turno. command: testo oppure percorso di un file audio.
        Solleva ValueError (input inutilizzabile) o RunFailed (turno non salvato)."""
        turn = self.turns + 1
        audio = None
        if command.lower().endswith(AUDIO_SUFFIXES):
            source = Path(command)
            if not source.is_file():
                raise ValueError(f"file audio non trovato: {command}")
            audio = self.folder / "audio" / f"t{turn}{source.suffix.lower()}"
            shutil.copyfile(source, audio)
            # si trascrive qui: pianificatore, VLM e log ricevono lo stesso testo
            command = self.transcribe(audio).strip()
            if not command:
                raise ValueError("nessuna parola riconosciuta nell'audio")
        self.progress(f"Turno {turn}: {command}")

        pending = self.folder / "turn.jsonl"           # entra nel log solo se il turno riesce
        pending.unlink(missing_ok=True)
        try:
            graph = _run_turn(self.pipeline, self.graph, turn, command, self.name, self.verified,
                              self.max_corrections, self.folder / "files", pending, self.progress,
                              rel_posix(audio) if audio else None)
            for line in pending.read_text(encoding="utf-8").splitlines():
                append_line(self.log_path, line)
        finally:
            pending.unlink(missing_ok=True)
        self.graph, self.turns = graph, turn


def _attempt(recorder: Recorder, command: str, progress: Progress) -> bool:
    try:
        recorder.run(command)
        return True
    except (ValueError, RunFailed) as exc:
        progress(f"Turno NON salvato: {exc}")
    except ImportError as exc:
        progress(f"Turno NON salvato: {exc}. Per la voce serve il Modulo B e "
                 "`uv run --extra voice`.")
    except Exception as exc:  # noqa: BLE001 - microfono o Whisper: la sessione deve continuare
        progress(f"Turno NON salvato: {type(exc).__name__}: {exc}")
    return False


def record_session(recorder: Recorder, inputs: list[str], mic_seconds: Optional[float] = None,
                   ask: Callable[[str], str] = input, progress: Progress = print,
                   record: Callable[[Path, float], Path] = _microphone) -> int:
    """Con `inputs` li esegue in ordine e si ferma al primo errore; altrimenti li chiede.
    -> 0 se ci sono turni salvati senza errori in riga, 2 altrimenti."""
    failed = False
    if inputs:
        for command in inputs:
            if not _attempt(recorder, command, progress):
                failed = True
                break
    else:
        hint = f"Invio = microfono per {mic_seconds:g} s" if mic_seconds else "Invio = fine"
        while True:
            try:
                command = ask(f"comando o file audio ({hint}, 'fine' per chiudere)> ")
            except (EOFError, KeyboardInterrupt):
                break
            command = command.strip().strip("\"'")       # percorsi trascinati nel terminale
            if command.lower() in QUIT_WORDS or (not command and not mic_seconds):
                break
            if not command:
                try:
                    progress("Parla ora...")
                    command = str(record(recorder.folder / "audio" / "mic.wav", mic_seconds))
                except Exception as exc:  # noqa: BLE001 - nessun microfono o libreria mancante
                    progress(f"Registrazione fallita: {type(exc).__name__}: {exc}")
                    continue
            _attempt(recorder, command, progress)
    (recorder.folder / "audio" / "mic.wav").unlink(missing_ok=True)
    if not recorder.turns:
        progress("Nessun turno salvato.")
        return 2
    progress(f"{recorder.turns} turni in {recorder.log_path}")
    progress(f'Pagine: uv run python -m src.eval_web site --runs "{recorder.folder}" --out data/session_site')
    return 2 if failed else 0
```

## `src/eval_web/site/__init__.py`
```py

```

## `src/eval_web/site/build_site.py`
```py
"""Log RunLog -> sito statico apribile con doppio clic (file://)."""
from __future__ import annotations

import base64
import hashlib
import json
import logging
import shutil
import struct
from pathlib import Path
from typing import Iterable, Optional

from ...contracts import Action, RunLog
from ..paths import REPO_ROOT, rel_posix
from ..vlm.judge import SKIPPED_PREFIX
from .dashboard import dashboard_data
from .graph_diff import diff_graphs

log = logging.getLogger(__name__)
TEMPLATES = Path(__file__).resolve().parent / "templates"
GLB_WARNING_BYTES = 8 * 1024 * 1024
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
    data = path.read_bytes()
    try:
        text = data.decode("utf-8-sig")
    except UnicodeDecodeError:      # main.py su Windows scrive i log senza indicare la codifica
        text = data.decode("cp1252", errors="replace")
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


def _resolve(stored: Optional[str]) -> Optional[Path]:
    """Percorso di un file citato nel log; None se assente."""
    if not stored:
        return None
    source = Path(stored.replace("\\", "/"))
    if not source.is_absolute():
        source = REPO_ROOT / source
    if not source.is_file():
        log.warning("file mancante: %s", stored)
        return None
    return source


def _digest(data: bytes) -> str:
    return hashlib.sha1(data).hexdigest()[:16]


def _copy_asset(stored: Optional[str], assets: Path) -> Optional[str]:
    """Copia un PNG/WAV nel sito e ritorna il percorso relativo; None se manca."""
    source = _resolve(stored)
    if source is None:
        return None
    name = _digest(source.read_bytes()) + source.suffix.lower()
    shutil.copyfile(source, assets / name)
    return f"assets/{name}"


def _aspect(stored: Optional[str]) -> float:
    """Larghezza / altezza del render, letta dall'intestazione PNG (4:3 se manca)."""
    source = _resolve(stored)
    if source is not None:
        with source.open("rb") as handle:
            head = handle.read(24)
        if len(head) == 24 and head.startswith(b"\x89PNG"):
            width, height = struct.unpack(">II", head[16:24])
            if width and height:
                return width / height
    return 4 / 3


def _embed_glb(stored: Optional[str], folder: Path) -> Optional[str]:
    """GLB in base64 dentro un .js (fetch di file locali e' bloccato su file://)."""
    source = _resolve(stored)
    if source is None:
        return None
    data = source.read_bytes()
    name = _digest(data)
    target = folder / f"{name}.js"
    if not target.exists():
        target.write_text(f'window.GLB = window.GLB || {{}};\nGLB["{name}"] = '
                          f'"{base64.b64encode(data).decode("ascii")}";\n', encoding="ascii")
    return name


def _view(row: RunLog, glb_folder: Optional[Path]) -> dict:
    """Dati del viewer 3D: modello e camera dell'ultimo tentativo del turno."""
    graph = row.graph_after
    if graph is None:
        return {"glb": None, "aspect": 4 / 3, "keyframes": [],
                "camera": {"position": [0, -4, 2], "target": [0, 0, 0.8], "focal_mm": 35}}
    return {
        "glb": _embed_glb(row.glb_path, glb_folder) if glb_folder else None,
        "aspect": _aspect(row.render_path),
        "camera": {"position": graph.camera_position, "target": graph.camera_target,
                   "focal_mm": graph.camera_focal_mm},
        "keyframes": [k.model_dump() for k in graph.flythrough_keyframes],
    }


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


def _sessions(files: list[Path], out: Path, wanted: Optional[set[str]],
              glb_wanted: Optional[set[str]]) -> list[dict]:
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
        last: dict[int, RunLog] = {}
        glb_folder = out / "data" / "glb" if glb_wanted is None or run_id in glb_wanted else None
        for row in sorted(rows, key=lambda r: (r.turn, r.attempt)):
            turn = turns.setdefault(row.turn, {"turn": row.turn, "command": row.user_command,
                                               "attempts": []})
            turn["attempts"].append(_attempt(row, out / "assets"))
            last[row.turn] = row
        for number, row in last.items():
            turns[number]["view"] = _view(row, glb_folder)
        sessions.append({"id": run_id, "source": rel_posix(path), "mock": _is_mock(path),
                         "verification": rows[0].verification_enabled,
                         "turns": list(turns.values())})
    return sorted(sessions, key=lambda s: (s["id"], s["source"]))


def build_site(sources: Iterable[Path], out: Path, sessions: Optional[set[str]] = None,
               mock: bool = False, glb_sessions: Optional[set[str]] = None,
               bench: Optional[Path] = None, calibration: Optional[Path] = None,
               clip_metrics: Optional[Path] = None) -> int:
    """Genera il sito in `out` e ritorna il numero di sessioni."""
    files = _log_files([*sources, bench] if bench else sources)
    out = Path(out)
    if out.exists() and any(out.iterdir()) and not (out / MARKER).is_file():
        raise ValueError(f"{out} non e' vuota e non e' un sito generato: non la tocco")
    dashboard = dashboard_data(bench, calibration, clip_metrics)    # prima di toccare `out`
    out.mkdir(parents=True, exist_ok=True)
    (out / MARKER).write_text("generato da `python -m src.eval_web site`\n", encoding="utf-8")
    for name in ("assets", "data"):
        shutil.rmtree(out / name, ignore_errors=True)
        (out / name).mkdir()
    (out / "data" / "glb").mkdir()
    found = _sessions(files, out, sessions, glb_sessions)
    if not found:
        raise ValueError("nessuna sessione valida nei percorsi indicati")
    shutil.copytree(TEMPLATES, out, dirs_exist_ok=True)
    size = sum(p.stat().st_size for p in (out / "data" / "glb").iterdir())
    if size > GLB_WARNING_BYTES:
        log.warning("modelli 3D incorporati: %.0f MB; limita con --glb-sessions", size / 2**20)
    bench_mock = bool(dashboard["benchmark"] and dashboard["benchmark"]["mock"])
    payload = {"mock": mock or bench_mock or any(s["mock"] for s in found), "sessions": found}
    (out / "data" / "bench.js").write_text(
        "window.BENCH = " + json.dumps(dashboard, ensure_ascii=False) + ";\n", encoding="utf-8")
    (out / "data" / "sessions.js").write_text(
        "window.SITE = " + json.dumps(payload, ensure_ascii=False) + ";\n", encoding="utf-8")
    return len(found)
```

## `src/eval_web/site/dashboard.py`
```py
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
```

## `src/eval_web/site/deliverable.py`
```py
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
```

## `src/eval_web/site/graph_diff.py`
```py
"""Differenze leggibili tra due SceneGraph (funzione pura)."""
from __future__ import annotations

from typing import Optional

from ...contracts import SceneGraph, SceneObject

EPS = 1e-3


def _vec(values) -> str:
    return "(" + ", ".join(f"{v:.2f}" for v in values) + ")"


def _moved(a, b) -> bool:
    return any(abs(x - y) > EPS for x, y in zip(a, b))


def _relations(obj: SceneObject) -> list[str]:
    return sorted(f"{r.relation} {r.target_id}" for r in obj.spatial_relations)


def _object_changes(old: SceneObject, new: SceneObject) -> list[str]:
    changes = []
    if _moved(old.position, new.position):
        delta = [n - o for o, n in zip(old.position, new.position)]
        changes.append(f"spostato di {_vec(delta)} m")
    if _moved(old.rotation_deg, new.rotation_deg):
        changes.append(f"rotazione {_vec(old.rotation_deg)} → {_vec(new.rotation_deg)}°")
    if abs(old.scale - new.scale) > EPS:
        changes.append(f"scala {old.scale:g} → {new.scale:g}")
    if old.material_preset != new.material_preset:
        changes.append(f"materiale {old.material_preset or 'originale'} → "
                       f"{new.material_preset or 'originale'}")
    if _relations(old) != _relations(new):
        changes.append("relazioni: " + (", ".join(_relations(new)) or "nessuna"))
    return changes


def diff_graphs(before: Optional[SceneGraph], after: Optional[SceneGraph]) -> list[dict]:
    """[{kind: added|removed|changed, text}]. Lista vuota se manca uno dei due grafi."""
    if before is None or after is None:
        return []
    out: list[dict] = []

    def add(kind: str, text: str) -> None:
        out.append({"kind": kind, "text": text})

    old = {o.id: o for o in before.objects}
    new = {o.id: o for o in after.objects}
    for key, obj in new.items():
        if key not in old:
            add("added", f"{key} ({obj.description}) in {_vec(obj.position)}")
        elif changes := _object_changes(old[key], obj):
            add("changed", f"{key}: " + "; ".join(changes))
    for key in old.keys() - new.keys():
        add("removed", key)
    if before.lighting_preset != after.lighting_preset:
        add("changed", f"luce: {before.lighting_preset} → {after.lighting_preset}")
    if abs(before.camera_focal_mm - after.camera_focal_mm) > EPS:
        add("changed", f"focale: {before.camera_focal_mm:g} → {after.camera_focal_mm:g} mm")
    for name, a, b in (("posizione camera", before.camera_position, after.camera_position),
                       ("bersaglio camera", before.camera_target, after.camera_target)):
        if _moved(a, b):
            add("changed", f"{name}: {_vec(a)} → {_vec(b)}")
    if before.flythrough_keyframes != after.flythrough_keyframes:
        add("changed", f"flythrough: {len(after.flythrough_keyframes)} keyframe")
    return out
```

## `src/eval_web/tests/__init__.py`
```py

```

## `src/eval_web/tests/helpers.py`
```py
"""Utilita' di test: controllo geometrico indipendente e giudizi VLM costruiti a mano."""
import json

_AXES = {"left_of": (0, -1), "right_of": (0, 1), "in_front_of": (1, -1), "behind": (1, 1)}


def holds(relation, a_pos, a_size, b_pos, b_size) -> bool:
    delta = (a_pos[0] - b_pos[0], a_pos[1] - b_pos[1])
    if relation == "on_top_of":
        return (abs(a_pos[2] - (b_pos[2] + b_size[2])) <= 0.05
                and all(abs(delta[i]) <= b_size[i] / 2 for i in (0, 1)))
    if relation == "next_to":
        gap = [max(abs(delta[i]) - (a_size[i] + b_size[i]) / 2, 0) for i in (0, 1)]
        return (gap[0] ** 2 + gap[1] ** 2) ** 0.5 <= 0.6 and abs(a_pos[2] - b_pos[2]) <= 0.05
    axis, sign = _AXES[relation]
    return delta[axis] * sign > 0 and abs(delta[axis]) >= abs(delta[1 - axis])


def judgement(objects=None, relations=None, extra=()) -> str:
    """JSON come lo restituirebbe il VLM. objects: {id: visibility}; relations: {check_id: verdict}."""
    return json.dumps({
        "scene_description": "test",
        "objects": [{"object_id": k, "visibility": v} for k, v in (objects or {}).items()],
        "relations": [{"check_id": k, "reason": "seen beside it", "verdict": v}
                      for k, v in (relations or {}).items()],
        "requested_objects_not_seen": list(extra),
    })
```

## `src/eval_web/tests/test_calibration.py`
```py
import re

import pytest

from src.eval_web.vlm.calibration import CALIBRATION_DIR, CalibrationSet, run_calibration

from .helpers import holds, judgement

PATH = CALIBRATION_DIR / "calibration.json"
CASES = CalibrationSet.model_validate_json(PATH.read_text(encoding="utf-8")).cases


@pytest.mark.parametrize("case", CASES, ids=lambda c: c.case_id)
def test_truth_is_consistent_with_positions(case):
    assert (CALIBRATION_DIR / case.image).is_file()
    objects = {o.id: o for o in case.graph.objects}
    for r in case.truth.relations:
        a, b = objects[r.subject], objects[r.target]
        if r.subject not in case.truth.missing_ids:
            assert holds(r.relation, a.position, a.bbox_size, b.position, b.bbox_size) is r.holds


def oracle(messages, temperature):
    """Finto VLM perfetto: i casi arrivano in ordine e risponde con la verita'."""
    case = _QUEUE.pop(0)
    by_label = {f"{r.subject} {r.relation} {r.target}": r.holds for r in case.truth.relations}
    text = messages[1]["content"][1]["text"]
    verdicts = {}
    index = 0
    for o in case.graph.objects:
        for rel in o.spatial_relations:
            index += 1
            assert re.search(rf"- R{index}: ", text)
            verdicts[f"R{index}"] = "yes" if by_label[f"{o.id} {rel.relation} {rel.target_id}"] else "no"
    return judgement({i: "not_visible" for i in case.truth.missing_ids}, verdicts, case.truth.missing_names)


_QUEUE: list = []


def test_perfect_judge_scores_100():
    _QUEUE[:] = list(CASES)
    report = run_calibration(PATH, chat=oracle)
    assert report["n_evaluated"] == len(CASES)
    for key in ("relations", "scene_validity"):
        assert report[key]["precision"] == report[key]["recall"] == 1.0
    assert report["missing_objects"] == {"expected": 2, "found": 2, "false_alarms": 0}


def test_yes_man_has_zero_recall():
    report = run_calibration(PATH, chat=lambda m, t: judgement())
    assert report["relations"]["recall"] == 0.0 and report["relations"]["precision"] is None
    assert report["missing_objects"]["found"] == 0


def test_unreachable_model_is_not_counted():
    report = run_calibration(PATH, chat=lambda m, t: (_ for _ in ()).throw(ConnectionError("down")))
    assert report["n_evaluated"] == 0 and report["relations"]["accuracy"] is None
```

## `src/eval_web/tests/test_camera_geometry.py`
```py
import pytest

from src.eval_web.vlm.camera_geometry import camera_axes, describe_relation

TARGET = (0.0, 0.0, 0.8)
CAMERAS = {0: (0, -4, 2), 90: (4, 0, 2), 180: (0, 4, 2), 270: (-4, 0, 2)}


def test_default_camera_right_is_world_plus_x():
    _, right, _ = camera_axes(CAMERAS[0], TARGET)
    assert right == pytest.approx((1.0, 0.0))


@pytest.mark.parametrize("angle, expected", [
    (0, "LEFT"), (90, "FARTHER from the camera"), (180, "RIGHT"), (270, "CLOSER to the camera")])
def test_left_of_follows_the_camera(angle, expected):
    assert expected in describe_relation("left_of", "A", "B", CAMERAS[angle], TARGET)


def test_diagonal_view_states_both_components():
    text = describe_relation("right_of", "A", "B", (2.8, -2.8, 2), TARGET)
    assert "diagonally" in text and "RIGHT" in text and "CLOSER" in text


def test_top_down_camera_uses_vertical_image_axis():
    assert "HIGHER in the image" in describe_relation("behind", "A", "B", (0, 0, 6), TARGET)


@pytest.mark.parametrize("relation", ["on_top_of", "next_to"])
def test_view_independent_relations(relation):
    texts = {describe_relation(relation, "A", "B", p, TARGET) for p in CAMERAS.values()}
    assert len(texts) == 1
```

## `src/eval_web/tests/test_checks.py`
```py
import pytest

from src.eval_web.checks import run_probe


def _fake_render(drift: float, bbox=True):
    def render(graph, out_dir, tag):
        g = graph.model_copy(deep=True)
        desk, lamp = g.objects
        if bbox:
            desk.bbox_size, lamp.bbox_size = (1.6, 0.8, 0.75), (0.25, 0.25, 0.4)
        on_top = lamp.spatial_relations[0].relation == "on_top_of"
        x = lamp.position[0] + drift if tag != "r1" else desk.position[0]
        lamp.position = (x, 0.0, 0.75 if on_top else drift)
        return g, out_dir / f"{tag}.png", out_dir / f"{tag}.glb"

    return render


def test_correct_placement_passes(tmp_path):
    assert all(ok for _, ok, _ in run_probe(_fake_render(0.0), tmp_path))


def test_drift_is_detected(tmp_path):
    assert [ok for _, ok, _ in run_probe(_fake_render(1.0), tmp_path)] == [True, True, False, False]


def test_stub_is_reported(tmp_path):
    with pytest.raises(RuntimeError, match="merge"):
        run_probe(_fake_render(0.0, bbox=False), tmp_path)
```

## `src/eval_web/tests/test_dataset.py`
```py
import pytest

from src.eval_web.benchmark.schema import load_dataset, validate_dataset


@pytest.fixture(scope="module")
def dataset():
    return load_dataset()


def test_composition(dataset):
    assert len(dataset.scenes) == 30
    assert sum(len(s.final.relations) for s in dataset.scenes) >= 80
    assert sum(s.trap for s in dataset.scenes) == 4


@pytest.mark.parametrize("damage, message", [
    (lambda d: d.scenes[0].final.relations[0].__setattr__("target", "ghost"), "non presente"),
    (lambda d: d.scenes[0].objects[0].keywords.append("lamp"), "keyword ambigue"),
    (lambda d: d.scenes[8].final.relations.pop(2), "senza alcuna relazione"),
    (lambda d: d.scenes.pop(), "categorie attese"),
])
def test_validator_catches_mistakes(dataset, damage, message):
    broken = dataset.model_copy(deep=True)
    damage(broken)
    assert any(message in e for e in validate_dataset(broken))
```

## `src/eval_web/tests/test_deliverable.py`
```py
import json
import shutil

import pytest

from src.contracts import RunLog
from src.eval_web.benchmark.batch_files import append_status
from src.eval_web.fixtures.mock_data import generate
from src.eval_web.site.deliverable import make_deliverable
from src.eval_web.vlm.judge import SKIPPED_PREFIX


@pytest.fixture(scope="module")
def mock_batch(tmp_path_factory):
    return generate(tmp_path_factory.mktemp("runs"))


@pytest.fixture
def batch(mock_batch, tmp_path):
    """Copia dei dati finti marcata come reale, per provare i controlli."""
    copy = tmp_path / "batch"
    shutil.copytree(mock_batch, copy)
    (copy / "batch.json").write_text(json.dumps({"mode": "real", "vlm_model": "m"}), encoding="utf-8")
    return copy


def build(batch, tmp_path, demo=(), glb=frozenset(), **kwargs):
    return make_deliverable(batch, tmp_path / "out", demo, set(glb), tmp_path / "no_cal.json",
                            tmp_path / "no_clip.json", **kwargs)


def rows(batch, mode, scene_id):
    path = batch / mode / scene_id / "log.jsonl"
    return path, [RunLog.model_validate_json(x) for x in path.read_text(encoding="utf-8").splitlines()]


def refused(result, tmp_path, message):
    count, check = result
    assert count is None and not (tmp_path / "out").exists()
    assert any(message in e for e in check.errors), check.errors


def test_complete_real_batch_is_accepted(batch, tmp_path):
    count, check = build(batch, tmp_path, glb={"S21-ver-r1"})
    assert count == 60 and not check.errors
    assert (batch / "results.json").is_file() and (tmp_path / "out" / "index.html").is_file()
    text = (tmp_path / "out" / "data" / "sessions.js").read_text(encoding="utf-8")
    sessions = json.loads(text.split("=", 1)[1].strip().rstrip(";"))["sessions"]
    with_model = [s["id"] for s in sessions if any(t["view"]["glb"] for t in s["turns"])]
    assert with_model == ["S21-ver-r1"]                                     # solo quella scelta
    assert any("calibrazione" in w for w in check.warnings)
    assert any("CLIP" in w for w in check.warnings)


def test_mock_batch_is_refused(mock_batch, tmp_path):
    refused(build(mock_batch, tmp_path), tmp_path, "--pipeline real")


def test_missing_scene_is_refused(batch, tmp_path):
    shutil.rmtree(batch / "verified" / "S05")
    refused(build(batch, tmp_path), tmp_path, "S05 r1")


def test_silent_vlm_is_refused_even_if_failures_are_accepted(batch, tmp_path):
    path, entries = rows(batch, "verified", "S01")
    entries[-1].vlm_feedback.fix_suggestion = f"{SKIPPED_PREFIX}: spento"
    path.write_text("".join(e.model_dump_json() + "\n" for e in entries), encoding="utf-8")
    refused(build(batch, tmp_path, accept_failed=True), tmp_path, "VLM senza risposta")


def test_failed_runs_need_explicit_consent(batch, tmp_path):
    for scene in (batch / "baseline").iterdir():
        append_status(batch / "baseline" / "status.jsonl", {
            "run_id": f"{scene.name}-base-r1",
            "status": "failed" if scene.name == "S02" else "done", "reason": "piano non valido"})
    refused(build(batch, tmp_path), tmp_path, "S02-base-r1: piano non valido")
    count, check = build(batch, tmp_path, accept_failed=True)
    assert count == 60 and any("S02-base-r1" in w for w in check.warnings)


def test_unknown_glb_session_is_refused(batch, tmp_path):
    refused(build(batch, tmp_path, glb={"S99-ver-r1"}), tmp_path, "S99-ver-r1")


def demo_log(tmp_path, name, render):
    row = RunLog(run_id=name, turn=1, user_command="sposta la lampada", render_path=render)
    path = tmp_path / "demo" / f"{name}_turn1.json"
    path.parent.mkdir(exist_ok=True)
    path.write_text(row.model_dump_json(indent=2), encoding="utf-8")
    return path


def test_stub_session_is_refused(batch, tmp_path):
    path = demo_log(tmp_path, "aaaa", "C:\\repo\\mocks\\sample_render.png")
    refused(build(batch, tmp_path, demo=[path]), tmp_path, "segnaposto")


def test_overwritten_render_is_refused(batch, tmp_path):
    for name in ("aaaa", "bbbb"):
        demo_log(tmp_path, name, "outputs/latest/step.png")
    refused(build(batch, tmp_path, demo=[tmp_path / "demo"]), tmp_path, "sovrascritto")


def test_demo_session_enters_the_site(batch, tmp_path):
    render = tmp_path / "a.png"
    shutil.copyfile(batch / "verified" / "S01" / "t1_a0.png", render)
    demo_log(tmp_path, "aaaa", render.as_posix())
    count, check = build(batch, tmp_path, demo=[tmp_path / "demo"])
    assert count == 61 and not check.errors


def test_missing_files_are_refused(batch, tmp_path):
    demo_log(tmp_path, "aaaa", "outputs/mai_creato.png")
    refused(build(batch, tmp_path, demo=[tmp_path / "demo"]), tmp_path, "outputs/mai_creato.png")


def test_log_written_by_main_on_windows_is_readable(batch, tmp_path):
    render = tmp_path / "a.png"
    shutil.copyfile(batch / "verified" / "S01" / "t1_a0.png", render)
    path = demo_log(tmp_path, "aaaa", render.as_posix())
    text = path.read_text(encoding="utf-8").replace("sposta la lampada", "più in là")
    path.write_bytes(text.encode("cp1252"))
    count, _ = build(batch, tmp_path, demo=[path])
    assert count == 61
    assert "più in là" in (tmp_path / "out" / "data" / "sessions.js").read_text(encoding="utf-8")
```

## `src/eval_web/tests/test_geometry_eval.py`
```py
import pytest

from src.contracts import SceneGraph, SceneObject
from src.eval_web.benchmark.geometry_eval import (Box, GeoTol, check_relation, collisions,
                                                  evaluate_turn, floating, head_phrase,
                                                  match_objects)
from src.eval_web.benchmark.schema import GTObject, load_dataset
from src.eval_web.fixtures.mock_data import graph_for

SCENES = {s.scene_id: s for s in load_dataset().scenes}


def obj(oid, description, position=(0, 0, 0), size=(0.25, 0.25, 0.45), **extra):
    return SceneObject(id=oid, description=description, position=position, bbox_size=size, **extra)


def graph(*objects, **extra):
    return SceneGraph(scene_id="t", objects=list(objects), **extra)


DESK = obj("desk_01", "wooden desk", size=(1.4, 0.7, 0.75))     # x +-0.7, y +-0.35


@pytest.mark.parametrize("relation, position, expected", [
    ("on_top_of", (0, 0, 0.75), True),
    ("on_top_of", (0, 0, 0.79), True),          # entro 5 cm
    ("on_top_of", (0, 0, 0.82), False),         # sospeso
    ("on_top_of", (0.9, 0, 0.75), False),       # centro fuori dal piano
    ("on_top_of", (0, 0, 0), False),
    ("left_of", (-1.0, 0, 0), True),
    ("left_of", (1.0, 0, 0), False),
    ("left_of", (-0.3, 0, 0.75), False),        # ancora SOPRA la scrivania
    ("left_of", (-0.3, 0, 1.3), False),         # sospeso sopra la scrivania
    ("left_of", (-1.0, -1.2, 0), False),        # prevale "davanti"
    ("right_of", (1.0, 0, 0), True),
    ("right_of", (-1.0, 0, 0), False),
    ("in_front_of", (0, -0.7, 0), True),
    ("in_front_of", (0, 0.7, 0), False),
    ("in_front_of", (0, -0.3, 0), False),       # compenetrato
    ("behind", (0, 0.7, 0), True),
    ("behind", (0, -0.7, 0), False),
    ("next_to", (1.0, 0, 0), True),
    ("next_to", (0, -1.0, 0), True),            # "vicino" non ha direzione
    ("next_to", (1.5, 0, 0), False),            # distanza 0.675 m
    ("next_to", (0.7, 0, 0), False),            # compenetrato
    ("next_to", (0, 0, 0.75), False),           # impilato
])
def test_relations(relation, position, expected):
    ok, detail = check_relation(relation, Box.of(obj("lamp_01", "lamp", position)), Box.of(DESK))
    assert ok is expected, detail


def test_overlap_tolerance():
    left = lambda x: check_relation("left_of", Box.of(obj("a", "box", (x, 0, 0))), Box.of(DESK))[0]
    assert left(-0.805) and not left(-0.79)     # 2 cm esatti ammessi, 3.5 cm no


def test_bbox_is_already_in_world_axes():
    """Il Modulo A misura l'ingombro DOPO la rotazione: rotation_deg non va riapplicata."""
    turned = obj("desk_01", "desk", size=(0.7, 1.4, 0.75), rotation_deg=(0, 0, 90))
    assert Box.of(turned).hi == pytest.approx((0.35, 0.7, 0.75))


@pytest.mark.parametrize("description, object_id, keywords, found", [
    ("brass desk lamp", "lamp_01", ["lamp"], True),
    ("brass desk lamp", "lamp_01", ["desk"], False),
    ("lamp with a fabric shade", "x_01", ["lamp"], True),
    ("stack of old books", "x_01", ["book"], True),
    ("wooden bookshelf", "x_01", ["book"], False),
    ("chest of drawers", "x_01", ["dresser", "drawers"], True),
    ("flat screen television set", "x_01", ["television", "tv"], True),
    ("wooden bedside table", "x_01", ["nightstand", "bedside table"], True),
    ("tv stand", "x_01", ["television", "tv"], False),
    ("world map on a stand", "globe_01", ["globe"], True),      # ripiego sull'id
])
def test_matching_uses_the_head_noun(description, object_id, keywords, found):
    matched = match_objects([GTObject(label="l", keywords=keywords)],
                            graph(obj(object_id, description)))
    assert (matched["l"] is not None) is found


def test_matching_is_one_to_one():
    gts = [GTObject(label="desk", keywords=["desk"]), GTObject(label="lamp", keywords=["lamp"])]
    g = graph(obj("lamp_01", "desk lamp"), obj("desk_01", "desk"), obj("lamp_02", "floor lamp"))
    matched = match_objects(gts, g)
    assert (matched["desk"].id, matched["lamp"].id) == ("desk_01", "lamp_01")

@pytest.mark.parametrize("description, head", [
    ("floor lamp next to the sofa", "lamp"),
    ("stool beside the sofa", "stool"),
    ("lamp behind the desk", "lamp"),
    ("vase atop the table", "vase"),
    ("desk made of wood", "desk"),
    ("built-in wardrobe", "wardrobe"),
    ("south-facing window", "window"),
])
def test_position_phrases_do_not_change_the_head_noun(description, head):
    assert head_phrase(description)[-1] == head


def test_reference_object_in_a_description_is_not_stolen():
    gts = [GTObject(label="sofa", keywords=["sofa"]), GTObject(label="lamp", keywords=["lamp"])]
    g = graph(obj("lamp_01", "floor lamp next to the sofa"), obj("sofa_01", "gray sofa"))
    matched = match_objects(gts, g)
    assert (matched["sofa"].id, matched["lamp"].id) == ("sofa_01", "lamp_01")

def test_collisions_and_floating():
    g = graph(DESK, obj("a_01", "box", (0.6, 0, 0)), obj("b_01", "box", (0, 0, 0.75)),
              obj("c_01", "box", (2, 0, 0.5)))
    assert collisions(g) == ["desk_01 / a_01"]
    assert floating(g) == ["c_01"]


def test_missing_object_and_missing_bbox():
    scene = SCENES["S01"]                       # lamp on_top_of desk
    only_desk = evaluate_turn(scene, 1, graph(DESK))
    assert only_desk.relations[0].status == "missing_object"
    assert not only_desk.objects_ok and not only_desk.relations_ok

    no_bbox = evaluate_turn(scene, 1, graph(DESK, obj("lamp_01", "lamp", size=None)))
    assert no_bbox.relations[0].status == "not_evaluable"

    no_graph = evaluate_turn(SCENES["S22"], 2, None)
    assert not no_graph.full_ok and not no_graph.absent[0].ok


def _turns(scene):
    previous, result = SceneGraph(scene_id=scene.scene_id), []
    for spec in scene.turns:
        previous = graph_for(scene, spec.expect, previous)
        result.append(previous)
    return result


@pytest.mark.parametrize("scene_id", sorted(SCENES))
def test_every_ground_truth_turn_is_satisfiable(scene_id):
    """Dataset, aggancio dei nomi e soglie sono compatibili: una scena corretta passa tutto."""
    scene, previous = SCENES[scene_id], None
    for turn, correct in enumerate(_turns(scene), 1):
        result = evaluate_turn(scene, turn, correct, previous)
        assert result.full_ok, (turn, result.relations, result.state, result.present)
        assert result.collisions == result.floating == result.extra_objects == []
        previous = correct


@pytest.mark.parametrize("scene_id, turn, change, failed", [
    ("S21", 3, {"camera_focal_mm": 35.0}, "camera_focal_mm"),
    ("S21", 3, {"camera_position": (0.0, -4.0, 2.0)}, "camera_height"),
    ("S21", 3, {"lighting_preset": "night"}, "lighting_preset"),
    ("S22", 3, {}, "material:desk"),
])
def test_state_checks(scene_id, turn, change, failed):
    scene, graphs = SCENES[scene_id], _turns(SCENES[scene_id])
    broken = graphs[turn - 1].model_copy(update=change, deep=True)
    if failed == "material:desk":
        broken.objects[0].material_preset = "oak_wood"
    result = evaluate_turn(scene, turn, broken, graphs[turn - 2])
    assert [o.name for o in result.state if not o.ok] == [failed]


def test_removed_object_still_there():
    graphs = _turns(SCENES["S22"])
    result = evaluate_turn(SCENES["S22"], 2, graphs[0], graphs[0])     # la sedia e' rimasta
    assert not result.absent[0].ok and result.relations_ok and not result.full_ok


def test_tolerances_are_configurable():
    lamp = Box.of(obj("lamp_01", "lamp", (0, 0, 0.82)))
    assert check_relation("on_top_of", lamp, Box.of(DESK), GeoTol(support_m=0.1))[0]
```

## `src/eval_web/tests/test_graph_diff.py`
```py
from src.contracts import CameraKeyframe, SceneGraph, SceneObject, SpatialRelation
from src.eval_web.site.graph_diff import diff_graphs


def scene(*objects, **kwargs):
    return SceneGraph(scene_id="s", objects=list(objects), **kwargs)


def obj(oid="desk_01", **kwargs):
    return SceneObject(id=oid, description="desk", **kwargs)


def texts(before, after, kind):
    return [d["text"] for d in diff_graphs(before, after) if d["kind"] == kind]


def test_no_change_or_missing_graph_gives_empty_list():
    graph = scene(obj())
    assert diff_graphs(graph, graph.model_copy(deep=True)) == []
    assert diff_graphs(None, graph) == diff_graphs(graph, None) == []


def test_float_noise_is_ignored():
    assert diff_graphs(scene(obj(position=(1, 0, 0))), scene(obj(position=(1.0001, 0, 0)))) == []


def test_added_and_removed():
    before, after = scene(obj("desk_01")), scene(obj("chair_01", position=(1, 0, 0)))
    assert texts(before, after, "added") == ["chair_01 (desk) in (1.00, 0.00, 0.00)"]
    assert texts(before, after, "removed") == ["desk_01"]


def test_every_object_property_is_reported():
    before = scene(obj(position=(0, 0, 0)))
    after = scene(obj(position=(0.5, 0, 0), rotation_deg=(0, 0, 90), scale=2,
                      material_preset="walnut_wood",
                      spatial_relations=[SpatialRelation(relation="left_of", target_id="x")]))
    (line,) = texts(before, after, "changed")
    for part in ("spostato di (0.50, 0.00, 0.00) m", "rotazione", "scala 1", "walnut_wood", "left_of x"):
        assert part in line


def test_scene_settings_are_reported():
    after = scene(lighting_preset="night", camera_focal_mm=24, camera_position=(0, -3, 1),
                  camera_target=(0, 0, 1),
                  flythrough_keyframes=[CameraKeyframe(frame=1, position=(0, -3, 1), target=(0, 0, 1))])
    lines = " | ".join(texts(scene(), after, "changed"))
    for part in ("luce:", "focale:", "posizione camera:", "bersaglio camera:", "flythrough: 1 keyframe"):
        assert part in lines
```

## `src/eval_web/tests/test_judge.py`
````py
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest
from openai import OpenAI

import src.llm_client
from src.contracts import SceneGraph, SceneObject, SpatialRelation, VLMFeedback
from src.eval_web import api
from src.eval_web.vlm import judge
from src.interfaces import Verifier

from .helpers import judgement

PNG = Path(__file__).parents[1] / "fixtures" / "calibration" / "c01.png"


def _obj(oid, description, *relations):
    return SceneObject(id=oid, description=description,
                       spatial_relations=[SpatialRelation(relation=r, target_id=t) for r, t in relations])


@pytest.fixture
def graph():
    return SceneGraph(scene_id="s", objects=[
        _obj("desk_01", "wooden desk"),
        _obj("books_01", "stack of books", ("on_top_of", "desk_01")),
        _obj("lamp_01", "brass lamp", ("on_top_of", "desk_01"), ("right_of", "books_01")),
    ])


@pytest.fixture(autouse=True)
def _no_sleep(monkeypatch):
    monkeypatch.setattr(judge.time, "sleep", lambda _: None)
    monkeypatch.delenv("VLM_UNCLEAR_POLICY", raising=False)
    monkeypatch.delenv("VLM_REASONING_EFFORT", raising=False)


def run(graph, raw, prompt="una scrivania con sopra libri e una lampada"):
    return judge.evaluate_render(PNG, prompt, graph, chat=lambda m, t: raw)


def test_all_good(graph):
    out = run(graph, judgement(relations={"R1": "yes", "R2": "yes", "R3": "yes"}))
    assert out.status == "ok" and out.feedback == VLMFeedback(is_valid=True)


def test_failed_relation_keeps_all_relations_in_the_fix(graph):
    fb = run(graph, judgement(relations={"R1": "yes", "R2": "yes", "R3": "no"})).feedback
    assert fb.failed_relations == ["lamp_01 right_of books_01"] and not fb.is_valid
    # move_relative sostituisce le relazioni: la correzione non deve far cadere on_top_of
    assert "[on_top_of desk_01, right_of books_01]" in fb.fix_suggestion


def test_hidden_object_is_missing_and_its_relations_are_not_repeated(graph):
    fb = run(graph, judgement({"books_01": "not_visible"}, {"R1": "no", "R3": "no"})).feedback
    assert fb.missing_objects == ["books_01"] and fb.failed_relations == []
    assert "Do not add it again" in fb.fix_suggestion


@pytest.mark.parametrize("policy, valid", [("pass", True), ("fail", False)])
def test_unclear_policy(graph, monkeypatch, policy, valid):
    monkeypatch.setenv("VLM_UNCLEAR_POLICY", policy)
    assert run(graph, judgement(relations={"R1": "unclear"})).feedback.is_valid is valid


def test_extra_objects_are_filtered(graph):
    raw = judgement(extra=["lamps", "Office Chair", "camera", "walls", "lens", "desk lamp", "chair", "chair"])
    assert run(graph, raw).feedback.missing_objects == ["office chair", "chair"]


def test_removal_command_never_asks_to_add_back(graph):
    assert run(graph, judgement(extra=["chair"]), prompt="Togli la sedia").feedback.is_valid


def test_audio_path_is_not_sent_as_request(graph):
    seen = {}

    def chat(messages, temperature):
        seen["text"] = messages[1]["content"][1]["text"]
        return judgement()

    judge.evaluate_render(PNG, "runs/comando.wav", graph, chat=chat)
    assert "comando.wav" not in seen["text"] and "(not available)" in seen["text"]


def test_tolerates_think_blocks_fences_and_case(graph):
    raw = "<think>{x}</think>\n```json\n" + judgement(relations={"r3": "No"}) + "\n```"
    assert run(graph, raw).feedback.failed_relations == ["lamp_01 right_of books_01"]


def test_long_suggestion_is_capped(graph):
    fb = run(graph, judgement({o.id: "not_visible" for o in graph.objects})).feedback
    assert 0 < len(fb.fix_suggestion) <= judge.MAX_FIX_CHARS


def test_retries_with_rising_temperature_then_succeeds(graph):
    temperatures = []

    def chat(messages, temperature):
        temperatures.append(temperature)
        return "not json" if len(temperatures) < 3 else judgement()

    assert judge.evaluate_render(PNG, "x", graph, chat=chat).status == "ok"
    assert temperatures == [0.0, 0.2, 0.4]


class _Busy(Exception):
    status_code = 429


def test_rate_limit_is_retried_without_raising_temperature(graph):
    temperatures = []

    def chat(messages, temperature):
        temperatures.append(temperature)
        if len(temperatures) < 5:
            raise _Busy()
        return judgement()

    assert judge.evaluate_render(PNG, "x", graph, chat=chat).status == "ok"
    assert temperatures == [0.0] * 5


def test_persistent_rate_limit_gives_up(graph):
    calls = []

    def chat(messages, temperature):
        calls.append(1)
        raise _Busy()

    assert judge.evaluate_render(PNG, "x", graph, chat=chat).status == "unavailable"
    assert len(calls) == len(judge.RETRY_WAITS_S) + 1


def test_fail_open_is_declared(graph, tmp_path):
    for out in (run(graph, "garbage"), judge.evaluate_render(tmp_path / "no.png", "x", graph)):
        assert out.status == "unavailable" and out.feedback.is_valid
        assert out.feedback.fix_suggestion.startswith(judge.SKIPPED_PREFIX)


def test_signature_matches_the_interface():
    import inspect
    official = list(inspect.signature(Verifier.verify_render).parameters)[1:]
    assert list(inspect.signature(api.verify_render).parameters) == official


# ---------------------------------------------------------------- trasporto HTTP (server finto)
class _FakeOpenAI(BaseHTTPRequestHandler):
    requests: list = []
    mode = "ok"

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        type(self).requests.append(body)
        if self.mode == "no_model":
            return self._send(404, {"error": {"message": "model not found"}})
        if self.mode == "no_reasoning" and "reasoning_effort" in body:
            return self._send(400, {"error": {"message": "unknown field reasoning_effort"}})
        self._send(200, {"id": "x", "object": "chat.completion", "created": 0, "model": "m", "choices": [
            {"index": 0, "finish_reason": "stop",
             "message": {"role": "assistant", "content": judgement(relations={"R1": "no"})}}]})

    def _send(self, code, payload):
        data = json.dumps(payload).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *args):
        pass


@pytest.fixture
def server(monkeypatch):
    _FakeOpenAI.requests, _FakeOpenAI.mode = [], "ok"
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), _FakeOpenAI)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    monkeypatch.setattr(src.llm_client, "client",
                        OpenAI(base_url=f"http://127.0.0.1:{httpd.server_port}/v1", api_key="x"))
    monkeypatch.setenv("VLM_MODEL", "modello-vlm")
    yield _FakeOpenAI
    httpd.shutdown()


def test_request_format(graph, server):
    fb = api.verify_render(PNG, "x", graph)
    assert fb.failed_relations == ["books_01 on_top_of desk_01"]
    body = server.requests[0]
    assert body["model"] == "modello-vlm" and body["reasoning_effort"] == "none"
    assert body["response_format"]["json_schema"]["name"] == "VLMJudgement"
    assert body["messages"][1]["content"][0]["image_url"]["url"].startswith("data:image/png;base64,")


def test_provider_without_reasoning_effort(graph, server):
    server.mode = "no_reasoning"
    assert not api.verify_render(PNG, "x", graph).is_valid
    assert "reasoning_effort" not in server.requests[-1] and len(server.requests) == 2


def test_missing_model_is_not_retried(graph, server):
    server.mode = "no_model"
    assert api.verify_render(PNG, "x", graph).fix_suggestion.startswith(judge.SKIPPED_PREFIX)
    assert len(server.requests) == 1


def test_server_down_does_not_crash(graph, monkeypatch):
    monkeypatch.setattr(src.llm_client, "client", OpenAI(base_url="http://127.0.0.1:1/v1", api_key="x"))
    fb = api.verify_render(PNG, "x", graph)
    assert fb.is_valid and fb.fix_suggestion.startswith(judge.SKIPPED_PREFIX)
````

## `src/eval_web/tests/test_metrics.py`
```py
import json
import shutil

import pytest

from src.contracts import VLMFeedback
from src.eval_web.__main__ import main
from src.eval_web.benchmark.metrics import (build_report, evaluate_run, load_batch, mcnemar_exact,
                                            read_log)
from src.eval_web.benchmark.schema import load_dataset
from src.eval_web.fixtures.mock_data import generate

SCENES = {s.scene_id: s for s in load_dataset().scenes}


@pytest.fixture(scope="module")
def batch(tmp_path_factory):
    return generate(tmp_path_factory.mktemp("runs"))


@pytest.fixture(scope="module")
def report(batch):
    return build_report(batch)


def logs(batch, mode, scene_id):
    runs = read_log(batch / mode / scene_id / "log.jsonl", mode)
    return next(iter(runs.values()))


def test_known_numbers_of_the_mock_batch(report):
    """Valori ricavati a mano dagli errori iniettati in fixtures/mock_data.py."""
    base, ver = report["summary"]["baseline"], report["summary"]["verified"]
    assert (base["relations"]["satisfied"], base["relations"]["expected"]) == (75, 87)
    assert (ver["relations"]["satisfied"], ver["relations"]["expected"]) == (83, 87)
    assert base["scene_success"] == pytest.approx(21 / 30)
    assert ver["scene_success"] == pytest.approx(27 / 30)
    assert base["attempts_histogram"] == {"1": 47}
    assert ver["attempts_histogram"] == {"1": 37, "2": 8, "3": 2}
    assert (base["vlm_calls"], ver["vlm_calls"], ver["vlm_skipped"]) == (0, 59, 0)
    assert report["rsr_per_repeat"] == {"1": {"baseline": 75 / 87, "verified": 83 / 87}}


def test_paired_comparison(report):
    paired = report["paired"]
    assert paired["recovered"] == ["S04", "S09", "S12", "S17", "S20", "S22", "S26"]
    assert paired["worsened"] == ["S07"]
    assert paired["both_failed"] == ["S15", "S28"]
    assert len(paired["both_ok"]) == 20 and paired["unpaired"] == []
    assert paired["mcnemar_p"] == pytest.approx(18 / 256)


def test_vlm_detection_matrix(report):
    d = report["vlm_detection"]
    assert (d["tp"], d["fp"], d["fn"], d["tn"]) == (14, 1, 0, 44)


@pytest.mark.parametrize("b, c, p", [(0, 0, 1.0), (7, 1, 18 / 256), (1, 7, 18 / 256),
                                     (5, 0, 0.0625), (3, 3, 1.0)])
def test_mcnemar(b, c, p):
    assert mcnemar_exact(b, c) == pytest.approx(p)


def test_incomplete_run_counts_as_failed(batch):
    rows = logs(batch, "baseline", "S21")          # 3 turni
    run = evaluate_run(SCENES["S21"], rows[:2], "baseline")
    assert not run.completed and not run.success
    assert {r.status for r in run.final.relations} == {"missing_object"}
    assert len(run.final.relations) == len(SCENES["S21"].final.relations)

    crashed = evaluate_run(SCENES["S21"], rows, "baseline", completed=False)
    assert not crashed.success and len(crashed.turns) == 3

def test_failed_final_render_is_incomplete(batch):
    rows = logs(batch, "baseline", "S21")
    rows[-1] = rows[-1].model_copy(update={"graph_after": None})
    run = evaluate_run(SCENES["S21"], rows, "baseline")
    assert not run.completed and not run.success

def test_skipped_verification_is_reported(batch):
    rows = logs(batch, "verified", "S01")
    skipped = [rows[0].model_copy(update={"vlm_feedback": VLMFeedback(
        is_valid=True, fix_suggestion="VERIFICATION_SKIPPED: timeout")})]
    run = evaluate_run(SCENES["S01"], skipped, "verified")
    assert (run.vlm_calls, run.vlm_skipped, sum(run.vlm_matrix)) == (0, 1, 0)


def _copy(batch, tmp_path):
    shutil.copytree(batch, tmp_path / "b")
    return tmp_path / "b"


def test_empty_scene_folder_is_a_failed_run(batch, tmp_path):
    copy = _copy(batch, tmp_path)
    (copy / "baseline" / "S01" / "log.jsonl").unlink()
    run = next(r for r in load_batch(copy) if r.scene_id == "S01" and r.mode == "baseline")
    assert not run.completed and run.final.relations[0].status == "missing_object"


def test_last_execution_wins_and_repeats_are_separated(batch, tmp_path):
    path = _copy(batch, tmp_path) / "baseline" / "S09" / "log.jsonl"
    original = path.read_text(encoding="utf-8")
    path.write_text(original + original + original.replace("S09-base-r1", "S09-base-r2"),
                    encoding="utf-8")
    runs = read_log(path, "baseline")
    assert {k: len(v) for k, v in runs.items()} == {"S09-base-r1": 1, "S09-base-r2": 1}
    repeats = [r.repeat for r in load_batch(path.parents[2]) if r.scene_id == "S09"]
    assert sorted(repeats) == [1, 1, 2]            # baseline r1 e r2, verified r1


def test_corrupted_logs_are_rejected(batch, tmp_path):
    copy = _copy(batch, tmp_path)
    with pytest.raises(ValueError, match="non coerente"):
        read_log(copy / "verified" / "S01" / "log.jsonl", "baseline")
    path = copy / "baseline" / "S01" / "log.jsonl"
    path.write_text(path.read_text(encoding="utf-8") + '{"run_id": "tronc', encoding="utf-8")
    with pytest.raises(ValueError, match="riga 2"):
        load_batch(copy)


def test_cli(batch, tmp_path, capsys):
    out = tmp_path / "results.json"
    assert main(["bench", "eval", str(batch), "--out", str(out)]) == 0
    text = capsys.readouterr().out
    assert "DATI DI PROVA" in text and "86.2% (75/87)" in text and "95.4% (83/87)" in text
    saved = json.loads(out.read_text(encoding="utf-8"))
    assert len(saved["runs"]) == 60 and saved["tolerances"]["next_to_m"] == 0.6
    text.encode("cp1252")                          # console di Windows con output rediretto

    assert main(["bench", "eval", str(batch), "--scene", "s09"]) == 0
    detail = capsys.readouterr().out
    assert "books on_top_of desk" in detail and "[NO]" in detail
    detail.encode("cp1252")

    assert main(["bench", "eval", str(batch), "--scene", "S99"]) == 1
    assert main(["bench", "eval", str(tmp_path / "vuota")]) == 1
```

## `src/eval_web/tests/test_mock_data.py`
```py
import json
import struct

import pytest

from src.contracts import RunLog
from src.eval_web.benchmark.schema import load_dataset
from src.eval_web.fixtures.mock_data import FALSE_ALARM, FIXED_AT, generate, oid
from src.eval_web.paths import REPO_ROOT

from .helpers import holds


@pytest.fixture(scope="module")
def batch(tmp_path_factory):
    return generate(tmp_path_factory.mktemp("runs"))


def logs(batch, mode, scene_id):
    text = (batch / mode / scene_id / "log.jsonl").read_text(encoding="utf-8")
    return [RunLog.model_validate_json(line) for line in text.splitlines()]


def satisfied(graph, relations):
    objects = {o.id: o for o in graph.objects}
    return [holds(r.relation, objects[oid(r.subject)].position, objects[oid(r.subject)].bbox_size,
                  objects[oid(r.target)].position, objects[oid(r.target)].bbox_size) for r in relations]


def test_layout_matches_ground_truth_except_injected_errors(batch):
    for scene in load_dataset().scenes:
        for mode in ("baseline", "verified"):
            last = logs(batch, mode, scene.scene_id)[-1]
            expected_ok = (scene.scene_id not in FIXED_AT if mode == "baseline" else
                           FIXED_AT.get(scene.scene_id, 0) is not None and scene.scene_id != FALSE_ALARM)
            assert all(satisfied(last.graph_after, scene.final.relations)) is expected_ok, (scene.scene_id, mode)


def test_logs_are_coherent(batch):
    for path in batch.rglob("log.jsonl"):
        entries = logs(batch, path.parent.parent.name, path.parent.name)
        assert entries[0].graph_before.objects == []
        for previous, current in zip(entries, entries[1:]):
            assert current.graph_before == previous.graph_after
        for entry in entries:
            assert (REPO_ROOT / entry.render_path).read_bytes().startswith(b"\x89PNG")
            magic, version, length = struct.unpack("<4sII", (REPO_ROOT / entry.glb_path).read_bytes()[:12])
            assert (magic, version, length) == (b"glTF", 2, (REPO_ROOT / entry.glb_path).stat().st_size)
            assert (entry.vlm_feedback is None) is not entry.verification_enabled
    assert json.loads((batch / "batch.json").read_text())["mode"] == "mock"


def test_generation_is_deterministic(batch, tmp_path):
    again = generate(tmp_path)
    for name in ("t1_a0.png", "t1_a0.glb"):
        assert (again / "verified/S09" / name).read_bytes() == (batch / "verified/S09" / name).read_bytes()
```

## `src/eval_web/tests/test_runner.py`
```py
import dataclasses
import json
from pathlib import Path

import pytest

from src.contracts import VLMFeedback
from src.eval_web.__main__ import main
from src.eval_web.benchmark.batch_files import drop_run, read_status
from src.eval_web.benchmark.metrics import build_report, read_log
from src.eval_web.benchmark.mock_pipeline import mock_pipeline
from src.eval_web.benchmark.runner import (MAX_CONSECUTIVE_FAILURES, prepare_batch, run_batch,
                                           run_id_for, select_scenes)
from src.eval_web.benchmark.schema import load_dataset
from src.eval_web.vlm.judge import SKIPPED_PREFIX

QUIET = lambda _line: None  # noqa: E731


def run(tmp_path, pipeline=None, scenes=("S01",), name="b", **kwargs):
    batch = tmp_path / name
    kwargs.setdefault("progress", QUIET)
    result = run_batch(pipeline or mock_pipeline(), batch, select_scenes(list(scenes)), **kwargs)
    return batch, result


def rows(batch, mode, scene, repeat=1):
    runs = read_log(batch / mode / scene / "log.jsonl", mode)
    return runs.get(run_id_for(scene, mode, repeat), [])


def counting(pipeline, **names):
    """Copia della pipeline con le funzioni indicate avvolte da un contatore."""
    calls = {n: [] for n in names}
    wrapped = {}
    for name in names:
        inner = getattr(pipeline, name)
        def fn(*args, _inner=inner, _name=name, **kw):
            calls[_name].append(args)
            return _inner(*args, **kw)
        wrapped[name] = fn
    return dataclasses.replace(pipeline, **wrapped), calls


def test_commands_are_unique_per_scene():
    # la pipeline finta riconosce il turno dal testo del comando
    for scene in load_dataset().scenes:
        commands = [t.command for t in scene.turns]
        assert len(commands) == len(set(commands)), scene.scene_id


@pytest.fixture(scope="module")
def full(tmp_path_factory):
    batch, result = run(tmp_path_factory.mktemp("full"), scenes=(), name="full")
    return batch, result


def test_full_mock_batch(full):
    batch, result = full
    assert (result.done, result.failed, result.aborted) == (60, 0, False)
    report = build_report(batch)
    assert report["batch"]["mode"] == "mock"
    summary = report["summary"]
    assert summary["baseline"]["incomplete"] == summary["verified"]["incomplete"] == 0
    assert summary["verified"]["relations"]["satisfied"] > summary["baseline"]["relations"]["satisfied"]
    paired = report["paired"]
    assert paired["recovered"] == ["S04", "S09", "S12", "S17", "S20", "S22", "S26"]
    assert paired["worsened"] == ["S07"]
    assert paired["both_failed"] == ["S15", "S28"]


def test_logs_are_valid_and_paths_relative(full):
    batch, _ = full
    for mode in ("baseline", "verified"):
        for log in sorted((batch / mode).glob("*/log.jsonl")):
            for runs in read_log(log, mode).values():
                for row in runs:
                    for path in (row.render_path, row.glb_path):
                        assert path and "\\" not in path and not Path(path).is_absolute()
                    assert (row.graph_after is not None) and row.graph_before is not None
                    assert (row.vlm_feedback is not None) == (mode == "verified")


def test_baseline_never_verifies_and_makes_one_attempt_per_turn(tmp_path):
    pipeline, calls = counting(mock_pipeline(), verify_render=1)
    batch, _ = run(tmp_path, pipeline, scenes=("S21",), modes=("baseline",))
    assert calls["verify_render"] == []
    assert [(r.turn, r.attempt) for r in rows(batch, "baseline", "S21")] == [(1, 0), (2, 0), (3, 0)]


def test_verified_corrects_and_stops_on_valid(tmp_path):
    batch, _ = run(tmp_path, scenes=("S04",), modes=("verified",))
    final = [r for r in rows(batch, "verified", "S04") if r.turn == 1]
    assert [r.attempt for r in final] == [0, 1]
    assert final[0].vlm_feedback.is_valid is False and final[1].vlm_feedback.is_valid is True
    assert final[1].graph_before == final[0].graph_after       # correzione sul grafo CORRENTE
    assert final[1].plan.actions and final[1].plan.actions[0].op == "move_relative"


def feedback_pipeline(make_feedback):
    """Pipeline in cui il VLM boccia sempre, con il feedback costruito da make_feedback(n)."""
    state = {"n": 0}
    base = mock_pipeline()

    def verify(png, command, graph):
        state["n"] += 1
        return make_feedback(state["n"])
    return dataclasses.replace(base, verify_render=verify), state


def test_identical_feedback_stops_the_loop(tmp_path):
    pipeline, _ = feedback_pipeline(lambda n: VLMFeedback(is_valid=False, failed_relations=["a on_top_of b"]))
    batch, _ = run(tmp_path, pipeline, scenes=("S01",), modes=("verified",), max_corrections=2)
    assert [r.attempt for r in rows(batch, "verified", "S01") if r.turn == 1] == [0, 1]


def test_changing_feedback_uses_all_corrections(tmp_path):
    pipeline, _ = feedback_pipeline(lambda n: VLMFeedback(is_valid=False, failed_relations=[f"a on_top_of b{n}"]))
    batch, _ = run(tmp_path, pipeline, scenes=("S01",), modes=("verified",), max_corrections=2)
    assert [r.attempt for r in rows(batch, "verified", "S01") if r.turn == 1] == [0, 1, 2]


def test_planner_receives_previous_feedback(tmp_path):
    pipeline, calls = counting(mock_pipeline(), plan_from_voice=3)
    run(tmp_path, pipeline, scenes=("S04",), modes=("verified",))
    first, second = calls["plan_from_voice"][-2:]           # turno finale: a0 e a1
    assert first[2] is None and second[2] is not None and second[2].is_valid is False


def test_session_reset_before_every_run(tmp_path):
    seen = []
    pipeline = dataclasses.replace(mock_pipeline(), reset_scene=seen.append)
    run(tmp_path, pipeline, scenes=("S01", "S02"), repeats=2)
    assert seen == ["S01"] * 4 + ["S02"] * 4


def test_render_failure_marks_run_failed_and_batch_continues(tmp_path):
    base = mock_pipeline()

    def render(graph, out, tag):
        if graph.scene_id == "S01":
            raise RuntimeError("blender morto")
        return base.render_scene(graph, out, tag)
    batch, result = run(tmp_path, dataclasses.replace(base, render_scene=render),
                        scenes=("S01", "S02"), modes=("baseline",))
    assert (result.done, result.failed, result.aborted) == (1, 1, False)
    status = read_status(batch / "baseline" / "status.jsonl")
    assert status["S01-base-r1"]["status"] == "failed" and "blender morto" in status["S01-base-r1"]["reason"]
    assert rows(batch, "baseline", "S01")[-1].graph_after is None
    report = build_report(batch)
    assert report["summary"]["baseline"]["incomplete"] == 1


def test_failure_in_last_correction_is_not_counted_as_complete(tmp_path):
    base = mock_pipeline()

    def render(graph, out, tag):
        if tag == "t1_a1":
            raise RuntimeError("crash")
        return base.render_scene(graph, out, tag)
    batch, result = run(tmp_path, dataclasses.replace(base, render_scene=render),
                        scenes=("S04",), modes=("verified",))
    assert result.failed == 1
    assert build_report(batch)["summary"]["verified"]["incomplete"] == 1


def test_batch_stops_after_consecutive_failures(tmp_path):
    def boom(*_args):
        raise RuntimeError("llm spento")
    batch, result = run(tmp_path, dataclasses.replace(mock_pipeline(), plan_from_voice=boom),
                        scenes=(), modes=("baseline",))
    assert result.aborted and result.failed == MAX_CONSECUTIVE_FAILURES and result.done == 0
    assert not (batch / "baseline" / "S04").exists()


def test_vlm_unavailable_marks_verified_run_failed(tmp_path):
    skipped = VLMFeedback(is_valid=True, fix_suggestion=f"{SKIPPED_PREFIX}: timeout")
    pipeline = dataclasses.replace(mock_pipeline(), verify_render=lambda *_a: skipped)
    batch, result = run(tmp_path, pipeline, scenes=("S01",))
    assert (result.done, result.failed) == (1, 1)               # baseline ok, verified fallita
    status = read_status(batch / "verified" / "status.jsonl")["S01-ver-r1"]
    assert status["status"] == "failed" and "VLM" in status["reason"]
    assert len(rows(batch, "verified", "S01")) == 1             # la riga e' stata comunque scritta
    # il log sembra completo (render riuscito) ma l'esito 'failed' lo rende incompleto
    assert rows(batch, "verified", "S01")[-1].graph_after is not None
    assert build_report(batch)["summary"]["verified"]["incomplete"] == 1


def test_resume_after_interruption_has_no_duplicates(tmp_path):
    base = mock_pipeline()
    state = {"s09": 0}

    def verify(png, command, graph):
        if graph.scene_id == "S09":
            state["s09"] += 1
            if state["s09"] == 2:                                # dopo il tentativo 0 di S09, in verified
                raise KeyboardInterrupt
        return base.verify_render(png, command, graph)
    interrupted = dataclasses.replace(base, verify_render=verify)
    with pytest.raises(KeyboardInterrupt):
        run(tmp_path, interrupted, scenes=("S01", "S09"))
    batch = tmp_path / "b"
    assert read_status(batch / "verified" / "status.jsonl").keys() == {"S01-ver-r1"}
    stale = batch / "verified" / "S09" / "r1" / "vecchio.png"
    stale.parent.mkdir(parents=True, exist_ok=True)
    stale.write_bytes(b"x")

    counted, calls = counting(base, plan_from_voice=3)
    _, result = run(tmp_path, counted, scenes=("S01", "S09"), resume=True)
    assert (result.done, result.skipped, result.failed) == (1, 3, 0)
    assert not stale.exists()
    for mode in ("baseline", "verified"):
        for scene in ("S01", "S09"):
            keys = [(r.turn, r.attempt) for r in rows(batch, mode, scene)]
            assert len(keys) == len(set(keys)) > 0
    lines = (batch / "verified" / "S09" / "log.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(lines) == len(rows(batch, "verified", "S09")) == 2      # a0 + a1, nessuna riga vecchia
    assert build_report(batch)["summary"]["verified"]["incomplete"] == 0
    # S01 era gia' completa in entrambe le modalita': non viene ripianificata
    assert not any(args[1].scene_id == "S01" for args in calls["plan_from_voice"])


def test_drop_run_removes_only_that_run_and_broken_lines(tmp_path):
    log = tmp_path / "log.jsonl"
    log.write_text('{"run_id": "A", "x": 1}\n{"run_id": "B", "x": 2}\n{"run_id": "A", "x"', encoding="utf-8")
    assert drop_run(log, "A") == 2
    assert [json.loads(l)["run_id"] for l in log.read_text(encoding="utf-8").splitlines()] == ["B"]


def test_prepare_batch_rules(tmp_path):
    pipeline = mock_pipeline()
    batch = tmp_path / "x"
    with pytest.raises(ValueError, match="non trovato"):
        prepare_batch(batch, pipeline, None, resume=True)
    assert prepare_batch(batch, pipeline, 1, resume=False) == 1
    with pytest.raises(ValueError, match="esiste gia"):
        prepare_batch(batch, pipeline, None, resume=False)
    assert prepare_batch(batch, pipeline, None, resume=True) == 1
    with pytest.raises(ValueError, match="diverso"):
        prepare_batch(batch, pipeline, 2, resume=True)
    other = tmp_path / "y"
    other.mkdir()
    (other / "file.txt").write_text("x")
    with pytest.raises(ValueError, match="non e' vuota"):
        prepare_batch(other, pipeline, None, resume=False)


def test_resume_refuses_changed_models(tmp_path):
    batch = tmp_path / "m"
    with_model = dataclasses.replace(mock_pipeline(), info={"vlm_model": "qwen"})
    prepare_batch(batch, with_model, None, resume=False)
    changed = dataclasses.replace(mock_pipeline(), info={"vlm_model": "llama"})
    with pytest.raises(ValueError, match="gli stessi modelli"):
        prepare_batch(batch, changed, None, resume=True)


def test_select_scenes_validates_ids():
    assert [s.scene_id for s in select_scenes(["S09", "S01"])] == ["S01", "S09"]
    with pytest.raises(ValueError, match="S99"):
        select_scenes(["S99"])


def test_cli_run_resume_and_eval(tmp_path, capsys):
    out = ["--out", str(tmp_path), "--batch-id", "cli"]
    assert main(["bench", "run", "--pipeline", "mock", "--scenes", "s01,S09", *out]) == 0
    assert main(["bench", "run", "--pipeline", "mock", "--scenes", "S01", *out]) == 1   # esiste gia'
    assert main(["bench", "run", "--pipeline", "mock", "--scenes", "S01,S09", "--resume", *out]) == 0
    assert "saltate 4" in capsys.readouterr().out
    assert main(["bench", "eval", str(tmp_path / "cli")]) == 0
    assert (tmp_path / ".gitignore").exists()
    with pytest.raises(SystemExit):
        main(["bench", "run", "--pipeline", "mock", "--resume"])                      # manca --batch-id
```

## `src/eval_web/tests/test_session.py`
```py
import pytest

from src.contracts import Action, RunLog, SceneActionPlan, SceneGraph, SceneObject, VLMFeedback
from src.eval_web.benchmark.runner import Pipeline
from src.eval_web.fixtures.mock_data import write_glb, write_png
from src.eval_web.paths import REPO_ROOT
from src.eval_web.session import Recorder, record_session
from src.eval_web.site.build_site import build_site
from src.eval_web.site.deliverable import Check, check_files, demo_sessions
from src.eval_web.vlm.judge import SKIPPED_PREFIX


def fake_pipeline(resets=None, verdict=VLMFeedback(is_valid=True)):
    """Aggiunge un oggetto per comando; "rompi" fa fallire il render."""
    seen = []

    def plan(command, graph, feedback=None):
        seen.append(command)
        return SceneActionPlan(transcript=command, actions=[
            Action(op="add_object", object_id=f"o{len(graph.objects) + 1}_01", description=command)])

    def apply(graph, plan_, resolver):
        g = graph.model_copy(deep=True)
        a = plan_.actions[0]
        g.objects.append(SceneObject(id=a.object_id, description=a.description, bbox_size=(1, 1, 1)))
        return g

    def render(graph, out_dir, tag):
        if graph.objects[-1].description == "rompi":
            raise RuntimeError("Blender non risponde")
        out_dir.mkdir(parents=True, exist_ok=True)
        png, glb = out_dir / f"{tag}.png", out_dir / f"{tag}.glb"
        write_png(png, graph)
        write_glb(glb, graph)
        return graph, png, glb

    pipeline = Pipeline("real", plan, apply, render, lambda d: None, lambda *a: verdict,
                        reset_scene=(resets if resets is not None else []).append)
    return pipeline, seen


def recorder(tmp_path, pipeline, **kwargs):
    kwargs.setdefault("progress", lambda _: None)
    return Recorder(pipeline, tmp_path / "sessions", "demo1", **kwargs)


def rows(rec):
    return [RunLog.model_validate_json(x) for x in rec.log_path.read_text(encoding="utf-8").splitlines()]


def test_text_and_voice_turns_build_one_session(tmp_path):
    wav = tmp_path / "comando.wav"
    wav.write_bytes(b"RIFF finto")
    resets = []
    pipeline, seen = fake_pipeline(resets)
    rec = recorder(tmp_path, pipeline, transcribe=lambda path: "  una lampada ")
    assert record_session(rec, ["una scrivania", str(wav)], progress=lambda _: None) == 0
    first, second = rows(rec)
    assert resets == ["demo1"] and seen == ["una scrivania", "una lampada"]
    assert (first.turn, second.turn) == (1, 2) and first.run_id == second.run_id == "demo1"
    assert first.audio_path is None and (REPO_ROOT / second.audio_path).read_bytes() == b"RIFF finto"
    assert second.user_command == "una lampada" and second.graph_before == first.graph_after
    assert first.render_path != second.render_path

    check = Check()
    assert demo_sessions([rec.folder], check) == {"demo1"}
    check_files([rec.folder], check)
    assert check.errors == []
    assert build_site([rec.folder], tmp_path / "site") == 1
    assert len(list((tmp_path / "site" / "assets").glob("*.wav"))) == 1


@pytest.mark.parametrize("command, verdict", [
    ("rompi", VLMFeedback(is_valid=True)),
    ("sedia", VLMFeedback(is_valid=True, fix_suggestion=f"{SKIPPED_PREFIX}: spento")),
])
def test_failed_turn_is_not_saved(tmp_path, command, verdict):
    pipeline, _ = fake_pipeline(verdict=verdict)
    rec = recorder(tmp_path, pipeline)
    assert record_session(rec, [command, "mai eseguito"], progress=lambda _: None) == 2
    assert rec.turns == 0 and not rec.log_path.exists() and rec.graph == SceneGraph(scene_id="demo1")
    assert not (rec.folder / "turn.jsonl").exists()


def test_interactive_mode_goes_on_after_errors(tmp_path):
    pipeline, seen = fake_pipeline()
    rec = recorder(tmp_path, pipeline, transcribe=lambda path: "tazza")
    answers = iter(["rompi", "manca.wav", "", "libro", "fine"])

    def record(path, seconds):
        path.write_bytes(b"RIFF")
        return path

    assert record_session(rec, [], 3, ask=lambda _: next(answers), record=record,
                          progress=lambda _: None) == 0
    assert seen == ["rompi", "tazza", "libro"] and rec.turns == 2
    assert [r.turn for r in rows(rec)] == [1, 2]
    assert sorted(p.name for p in (rec.folder / "audio").iterdir()) == ["t1.wav"]


def test_name_is_checked_and_never_overwritten(tmp_path):
    pipeline, _ = fake_pipeline()
    with pytest.raises(ValueError, match="solo lettere"):
        Recorder(pipeline, tmp_path, "../fuori")
    recorder(tmp_path, pipeline).run("una scrivania")
    with pytest.raises(ValueError, match="esiste gia'"):
        recorder(tmp_path, pipeline)
```

## `src/eval_web/tests/test_site.py`
```py
import json
import re

import pytest

from src.eval_web import __main__ as cli
from src.eval_web.site.dashboard import clip_metrics

# stesso formato di src/asset_pipeline/metrics/metrics.json (export_metrics.py del Modulo C)
MODULE_C = {"baseline": {"recall@1": 0.78, "recall@5": 0.9},
            "finetuned": {"recall@1": 0.84, "recall@5": 0.9},
            "loss_curve": [{"epoch": 0, "train": None, "val": 0.19},
                           {"epoch": 1, "train": 0.56, "val": 0.18}],
            "threshold": 0.25}


def payload(path):
    """window.X = {...};  ->  dict"""
    return json.loads(path.read_text(encoding="utf-8").split("=", 1)[1].strip().rstrip(";"))


@pytest.fixture(scope="module")
def site(tmp_path_factory):
    """I comandi del README per il sito di prova, in cartelle temporanee."""
    tmp = tmp_path_factory.mktemp("readme")
    batch, out = tmp / "runs" / "mock", tmp / "site"
    clip = tmp / "metrics.json"
    clip.write_text(json.dumps(MODULE_C), encoding="utf-8")
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(cli, "load_dotenv", lambda: None)     # il .env dell'utente non entra nei test
        assert cli.main(["mock-logs", "--out", str(tmp / "runs")]) == 0
        assert cli.main(["bench", "eval", str(batch)]) == 0
        assert cli.main(["site", "--bench", str(batch), "--clip-metrics", str(clip),
                         "--out", str(out)]) == 0
    return out


def test_mock_site_is_complete(site):
    data = payload(site / "data" / "sessions.js")
    assert data["mock"] is True and len(data["sessions"]) == 60
    for session in data["sessions"]:
        for turn in session["turns"]:
            assert all((site / a["render"]).is_file() for a in turn["attempts"])
            assert (site / "data" / "glb" / f"{turn['view']['glb']}.js").is_file()
    bench = payload(site / "data" / "bench.js")
    assert bench["benchmark"]["mock"] is True
    assert bench["clip"]["recall"]["fine_tuned"] == {"R@1": 0.84, "R@5": 0.9}


def test_pages_work_from_file(site):
    """Niente rete, niente fetch, niente moduli ES: la cartella si apre con un doppio clic."""
    for page in ("index.html", "viewer.html", "benchmark.html"):
        html = (site / page).read_text(encoding="utf-8")
        assert 'type="module"' not in html and "http" not in html
        for ref in re.findall(r'(?:src|href)="([^"#]+)"', html):
            assert (site / ref).is_file(), f"{page}: manca {ref}"
    for script in ("sessions.js", "viewer.js", "benchmark.js"):
        assert "fetch(" not in (site / script).read_text(encoding="utf-8")


@pytest.mark.parametrize("content", [
    None, "non json", "{}",
    json.dumps({**MODULE_C, "baseline": {}}),
    json.dumps({**MODULE_C, "loss_curve": [1]}),
])
def test_unusable_clip_metrics_are_skipped(tmp_path, content):
    path = tmp_path / "metrics.json"
    if content is not None:
        path.write_text(content, encoding="utf-8")
    assert clip_metrics(path) is None
```

## `src/eval_web/vlm/__init__.py`
```py

```

## `src/eval_web/vlm/calibration.py`
```py
"""Calibrazione del giudice VLM su render con verita' nota.

Classe positiva = "ERRORE": precision = quanti allarmi del VLM sono veri,
recall = quanti errori reali il VLM riesce a vedere.
"""
from __future__ import annotations

from pathlib import Path
from typing import Callable, Optional

from pydantic import Field, model_validator

from ...contracts import Contract, Relation, SceneGraph
from ..paths import MODULE_DIR
from .judge import Chat, collect_checks, evaluate_render

CALIBRATION_DIR = MODULE_DIR / "fixtures" / "calibration"


class TruthRelation(Contract):
    subject: str
    relation: Relation
    target: str
    holds: bool


class CaseTruth(Contract):
    relations: list[TruthRelation] = Field(default_factory=list)
    missing_ids: list[str] = Field(default_factory=list)     # nel grafo ma non nel render
    missing_names: list[str] = Field(default_factory=list)   # richiesti ma nemmeno nel grafo

    @property
    def is_valid(self) -> bool:
        return (all(r.holds for r in self.relations)
                and not self.missing_ids and not self.missing_names)


class CalibrationCase(Contract):
    case_id: str
    image: str
    user_prompt: str
    graph: SceneGraph
    truth: CaseTruth

    @model_validator(mode="after")
    def _truth_matches_graph(self):
        declared = {c.label for c in collect_checks(self.graph)}
        labelled = {f"{r.subject} {r.relation} {r.target}" for r in self.truth.relations}
        if declared != labelled:
            raise ValueError(f"{self.case_id}: relazioni del grafo e verita' non coincidono")
        return self


class CalibrationSet(Contract):
    cases: list[CalibrationCase]


def _scores(tp: int, fp: int, fn: int, tn: int) -> dict:
    precision = tp / (tp + fp) if tp + fp else None
    recall = tp / (tp + fn) if tp + fn else None
    f1 = 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else None
    total = tp + fp + fn + tn
    return {"tp": tp, "fp": fp, "fn": fn, "tn": tn, "precision": precision, "recall": recall,
            "f1": f1, "accuracy": (tp + tn) / total if total else None}


def _cell(truth_error: bool, predicted_error: bool) -> int:
    """Indice nella matrice [tp, fp, fn, tn]."""
    return (0 if truth_error else 1) if predicted_error else (2 if truth_error else 3)


def run_calibration(path: Path, chat: Optional[Chat] = None,
                    progress: Callable[[str], None] = lambda _: None) -> dict:
    path = Path(path)
    cases = CalibrationSet.model_validate_json(path.read_text(encoding="utf-8")).cases
    relations, scenes = [0, 0, 0, 0], [0, 0, 0, 0]
    missing_expected = missing_found = false_missing = unclear = 0
    rows = []

    for case in cases:
        outcome = evaluate_render(path.parent / case.image, case.user_prompt, case.graph, chat=chat)
        fb, truth = outcome.feedback, case.truth
        row = {"case_id": case.case_id, "status": outcome.status, "expected_valid": truth.is_valid,
               "is_valid": fb.is_valid, "missing_objects": fb.missing_objects,
               "failed_relations": fb.failed_relations, "duration_s": outcome.duration_s,
               "error": outcome.error}
        if outcome.status == "ok":
            row["verdicts"] = [r.model_dump() for r in outcome.judgement.relations]
            unclear += sum(r.verdict == "unclear" for r in outcome.judgement.relations)
            scenes[_cell(not truth.is_valid, not fb.is_valid)] += 1

            flagged_ids = set(fb.missing_objects)
            for r in truth.relations:
                if r.subject in truth.missing_ids or r.target in truth.missing_ids:
                    continue        # errore di presenza, non di relazione
                label = f"{r.subject} {r.relation} {r.target}"
                flagged = label in fb.failed_relations or bool({r.subject, r.target} & flagged_ids)
                relations[_cell(not r.holds, flagged)] += 1

            # oggetti mancanti: per id (nel grafo) o per nome principale (fuori dal grafo)
            unmatched = list(fb.missing_objects)
            for expected in truth.missing_ids + truth.missing_names:
                missing_expected += 1
                head = expected.split()[-1]
                hit = next((m for m in unmatched if m == expected or head in m.split()), None)
                if hit is not None:
                    unmatched.remove(hit)
                    missing_found += 1
            false_missing += len(unmatched)
        rows.append(row)
        mark = "n/d" if outcome.status != "ok" else ("OK " if fb.is_valid == truth.is_valid else "ERR")
        progress(f"{case.case_id} {mark} atteso_valido={truth.is_valid} vlm_valido={fb.is_valid} "
                 f"{outcome.duration_s:.1f}s {outcome.error[:100]}")
        if outcome.status != "ok" and len(rows) == 1:
            progress("VLM non disponibile al primo caso: calibrazione interrotta.")
            break

    return {
        "n_cases": len(cases),
        "n_evaluated": sum(r["status"] == "ok" for r in rows),
        "relations": _scores(*relations),
        "scene_validity": _scores(*scenes),
        "missing_objects": {"expected": missing_expected, "found": missing_found,
                            "false_alarms": false_missing},
        "unclear_verdicts": unclear,
        "cases": rows,
    }
```

## `src/eval_web/vlm/calibration_blender.py`
```py
"""Genera il set di calibrazione del giudice VLM (render + calibration.json).

Gira DENTRO Blender (o con il modulo `bpy`), quindi usa solo stdlib e bpy:
    blender --background --python-exit-code 1 --python calibration_blender.py -- OUT_DIR
    python calibration_blender.py OUT_DIR --engine cycles      (con `pip install bpy`)
La verita' e' nota per costruzione: le posizioni sono scritte a mano qui sotto.
"""
import json
import math
import sys
from pathlib import Path

import bpy
from mathutils import Matrix, Vector

# oggetto: (descrizione, colore RGBA, bbox_size)
SHAPES = {
    "table": ("wooden table", (0.36, 0.20, 0.08, 1), (1.2, 0.8, 0.75)),
    "cube": ("red cube", (0.75, 0.03, 0.02, 1), (0.30, 0.30, 0.30)),
    "sphere": ("blue sphere", (0.02, 0.10, 0.75, 1), (0.32, 0.32, 0.32)),
    "cylinder": ("green cylinder", (0.02, 0.45, 0.05, 1), (0.22, 0.22, 0.45)),
    "cone": ("yellow cone", (0.90, 0.65, 0.01, 1), (0.32, 0.32, 0.40)),
}
TARGET = (0.0, 0.0, 0.6)
RADIUS, HEIGHT, FOCAL = 4.0, 2.2, 35.0
ON, NEXT, LEFT, RIGHT, FRONT, BEHIND = (
    "on_top_of", "next_to", "left_of", "right_of", "in_front_of", "behind")


def case(cid, prompt, objects, relations, orbit=0, hidden=(), missing_names=()):
    """objects: {nome: (x, y, z base)}; relations: [(soggetto, relazione, target, vero?)]."""
    return dict(cid=cid, prompt=prompt, objects=objects, relations=relations, orbit=orbit,
                hidden=list(hidden), missing_names=list(missing_names))


T0 = (0, 0, 0)
CASES = [
    case("c01", "Un cubo rosso sopra il tavolo di legno.", {"table": T0, "cube": (0, 0, .75)},
         [("cube", ON, "table", True)]),
    case("c02", "Un cubo rosso sopra il tavolo di legno.", {"table": (-.3, 0, 0), "cube": (.85, -.2, 0)},
         [("cube", ON, "table", False)]),
    case("c03", "Una sfera blu a sinistra del cubo rosso.", {"sphere": (-.7, 0, 0), "cube": (.5, 0, 0)},
         [("sphere", LEFT, "cube", True)]),
    case("c04", "Una sfera blu a sinistra del cubo rosso.", {"sphere": (.7, 0, 0), "cube": (-.5, 0, 0)},
         [("sphere", LEFT, "cube", False)]),
    case("c05", "Un cilindro verde a destra del tavolo e una sfera blu a sinistra del tavolo.",
         {"table": T0, "cylinder": (1.0, 0, 0), "sphere": (-1.0, 0, 0)},
         [("cylinder", RIGHT, "table", True), ("sphere", LEFT, "table", True)]),
    case("c06", "Il cilindro verde dietro il tavolo, il cubo rosso sopra il tavolo.",
         {"table": T0, "cylinder": (.2, -.85, 0), "cube": (0, 0, .75)},
         [("cylinder", BEHIND, "table", False), ("cube", ON, "table", True)]),
    case("c07", "Il cubo rosso a sinistra della sfera blu.", {"cube": (-.7, -.35, 0), "sphere": (.5, .35, 0)},
         [("cube", LEFT, "sphere", True)], orbit=90),
    case("c08", "La sfera blu a sinistra del cubo rosso.", {"cube": (-.7, -.35, 0), "sphere": (.5, .35, 0)},
         [("sphere", LEFT, "cube", False)], orbit=90),
    case("c09", "Il cubo rosso a sinistra della sfera blu.", {"cube": (-.6, 0, 0), "sphere": (.6, 0, 0)},
         [("cube", LEFT, "sphere", True)], orbit=180),
    case("c10", "Il cilindro verde davanti al cubo rosso.", {"cylinder": (.25, -.6, 0), "cube": (-.25, .4, 0)},
         [("cylinder", FRONT, "cube", True)], orbit=180),
    case("c11", "Il cilindro verde davanti al cubo rosso.", {"cylinder": (-.25, .6, 0), "cube": (.25, -.4, 0)},
         [("cylinder", FRONT, "cube", False)], orbit=180),
    case("c12", "Il cubo rosso a destra della sfera blu.", {"cube": (.7, .1, 0), "sphere": (-.5, -.1, 0)},
         [("cube", RIGHT, "sphere", True)], orbit=45),
    case("c13", "Un cilindro verde vicino al cubo rosso.", {"cube": (-.2, 0, 0), "cylinder": (.2, 0, 0)},
         [("cylinder", NEXT, "cube", True)]),
    case("c14", "Un cilindro verde vicino al cubo rosso.", {"cube": (-1.4, .4, 0), "cylinder": (1.4, -.4, 0)},
         [("cylinder", NEXT, "cube", False)]),
    case("c15", "Un cubo rosso sopra il tavolo di legno.", {"table": T0, "cube": (0, 0, .75)},
         [("cube", ON, "table", False)], hidden=["cube"]),
    case("c16", "Un tavolo di legno con sopra un cono giallo.", {"table": T0}, [],
         missing_names=["yellow cone"]),
    case("c17", "Un cono giallo sul tavolo e una sfera blu dietro al tavolo.",
         {"table": T0, "cone": (.25, 0, .75), "sphere": (.85, .9, 0)},
         [("cone", ON, "table", True), ("sphere", BEHIND, "table", True)]),
    case("c18", "Un cubo rosso sopra il tavolo di legno.", {"table": T0, "cube": (0, -.1, 0)},
         [("cube", ON, "table", False)]),
    case("c19", "La sfera blu a destra del cubo rosso.", {"sphere": (-.6, 0, 0), "cube": (.6, 0, 0)},
         [("sphere", RIGHT, "cube", False)], orbit=45),
]


def camera_position(orbit_deg):
    a = math.radians(-90 + orbit_deg)
    return (round(RADIUS * math.cos(a), 4), round(RADIUS * math.sin(a), 4), HEIGHT)


def material(name, rgba, roughness=0.6):
    mat = bpy.data.materials.new(name)
    if mat.node_tree is None:
        mat.use_nodes = True
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    bsdf.inputs["Base Color"].default_value = rgba
    bsdf.inputs["Roughness"].default_value = roughness
    return mat


def box(size, location, mat):
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=location)
    obj = bpy.context.active_object
    obj.data.transform(Matrix.Diagonal((*size, 1.0)))
    obj.data.materials.append(mat)


def build_shape(name, pos):
    desc, color, (w, d, h) = SHAPES[name]
    mat = material(name, color)
    x, y, z = pos
    if name == "table":
        box((w, d, 0.06), (x, y, z + h - 0.03), mat)
        for sx in (-1, 1):
            for sy in (-1, 1):
                box((0.07, 0.07, h - 0.06), (x + sx * (w / 2 - 0.06), y + sy * (d / 2 - 0.06), z + (h - 0.06) / 2), mat)
        return
    if name == "cube":
        box((w, d, h), (x, y, z + h / 2), mat)
        return
    if name == "sphere":
        bpy.ops.mesh.primitive_uv_sphere_add(radius=w / 2, location=(x, y, z + h / 2))
        bpy.ops.object.shade_smooth()
    elif name == "cylinder":
        bpy.ops.mesh.primitive_cylinder_add(radius=w / 2, depth=h, location=(x, y, z + h / 2))
    else:
        bpy.ops.mesh.primitive_cone_add(radius1=w / 2, depth=h, location=(x, y, z + h / 2))
    bpy.context.active_object.data.materials.append(mat)


def build_environment(cam_pos, engine):
    scene = bpy.context.scene
    bpy.ops.mesh.primitive_plane_add(size=12.0)
    bpy.context.active_object.data.materials.append(material("floor", (0.55, 0.53, 0.50, 1), 0.85))

    sun = bpy.data.lights.new("sun", "SUN")
    sun.energy = 3.0
    sun_obj = bpy.data.objects.new("sun", sun)
    scene.collection.objects.link(sun_obj)
    sun_obj.rotation_euler = (math.radians(40), math.radians(25), 0)

    world = bpy.data.worlds.new("world")
    if world.node_tree is None:
        world.use_nodes = True
    background = world.node_tree.nodes.get("Background")
    background.inputs["Color"].default_value = (0.5, 0.55, 0.65, 1)
    background.inputs["Strength"].default_value = 0.6
    scene.world = world

    camera = bpy.data.cameras.new("camera")
    camera.lens = FOCAL
    cam = bpy.data.objects.new("camera", camera)
    scene.collection.objects.link(cam)
    cam.location = cam_pos
    cam.rotation_euler = (Vector(TARGET) - Vector(cam_pos)).to_track_quat("-Z", "Y").to_euler()
    scene.camera = cam

    scene.render.resolution_x, scene.render.resolution_y = 800, 600
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB"
    scene.render.image_settings.compression = 90
    if engine == "cycles":
        scene.render.engine = "CYCLES"
        scene.cycles.samples = 24
        scene.cycles.use_denoising = True


def scene_graph(c, cam_pos):
    def oid(name):
        return f"{name}_01"

    objects = []
    for name, pos in c["objects"].items():
        desc, _, size = SHAPES[name]
        objects.append({
            "id": oid(name), "description": desc, "position": list(pos), "bbox_size": list(size),
            "spatial_relations": [{"relation": r, "target_id": oid(t)}
                                  for s, r, t, _ in c["relations"] if s == name],
        })
    return {"scene_id": c["cid"], "camera_position": list(cam_pos), "camera_target": list(TARGET),
            "camera_focal_mm": FOCAL, "objects": objects}


def main():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else sys.argv[1:]
    out_dir = Path(argv[0]).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    engine = argv[argv.index("--engine") + 1] if "--engine" in argv else "eevee"
    only = argv[argv.index("--only") + 1].split(",") if "--only" in argv else None

    manifest = []
    for c in CASES:
        cam_pos = camera_position(c["orbit"])
        manifest.append({
            "case_id": c["cid"], "image": f"{c['cid']}.png", "user_prompt": c["prompt"],
            "graph": scene_graph(c, cam_pos),
            "truth": {
                "relations": [{"subject": f"{s}_01", "relation": r, "target": f"{t}_01", "holds": ok}
                              for s, r, t, ok in c["relations"]],
                "missing_ids": [f"{n}_01" for n in c["hidden"]],
                "missing_names": c["missing_names"],
            },
        })
        if only and c["cid"] not in only:
            continue
        bpy.ops.wm.read_factory_settings(use_empty=True)
        build_environment(cam_pos, engine)
        for name, pos in c["objects"].items():
            if name not in c["hidden"]:
                build_shape(name, pos)
        bpy.context.scene.render.filepath = str(out_dir / f"{c['cid']}.png")
        bpy.ops.render.render(write_still=True)

    (out_dir / "calibration.json").write_text(
        json.dumps({"cases": manifest}, indent=1, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
```

## `src/eval_web/vlm/camera_geometry.py`
```py
"""Traduce le relazioni dagli assi del MONDO a cio' che si vede nell'immagine.

contracts.py definisce destra=+X, sinistra=-X, davanti=-Y, dietro=+Y; il VLM
pero' vede il render: con la camera ruotata "left_of" puo' apparire a destra,
piu' vicino o piu' lontano. Il calcolo e' deterministico, non lo si chiede al VLM.
"""
from __future__ import annotations

import math

from ...contracts import Relation, Vec3

WORLD_DIRECTION: dict[str, tuple[float, float]] = {
    "left_of": (-1.0, 0.0),
    "right_of": (1.0, 0.0),
    "in_front_of": (0.0, -1.0),
    "behind": (0.0, 1.0),
}
_DIAGONAL_MIN = 0.5          # entrambe le componenti > 0.5: vista a ~30-60 gradi
_TOP_DOWN_DEG = 70.0         # oltre questa elevazione la profondita' si legge in verticale


def camera_axes(position: Vec3, target: Vec3) -> tuple[tuple[float, float], tuple[float, float], float]:
    """-> (avanti_xy, destra_xy, elevazione in gradi) della camera."""
    dx, dy = target[0] - position[0], target[1] - position[1]
    horizontal = math.hypot(dx, dy)
    elevation = math.degrees(math.atan2(position[2] - target[2], horizontal))
    # camera perfettamente zenitale: Blender tiene +Y verso l'alto dell'immagine
    forward = (dx / horizontal, dy / horizontal) if horizontal > 1e-6 else (0.0, 1.0)
    return forward, (forward[1], -forward[0]), elevation


def describe_relation(relation: Relation, subject: str, target: str,
                      position: Vec3, camera_target: Vec3) -> str:
    """Affermazione in inglese da verificare sull'immagine."""
    if relation == "on_top_of":
        return (f"{subject} rests on top of {target}: it is supported by its upper surface, "
                "not beside it and not on the floor")
    if relation == "next_to":
        return (f"{subject} is beside {target} and close to it, on the same supporting surface "
                "(neither one is stacked on the other)")

    forward, right, elevation = camera_axes(position, camera_target)
    d = WORLD_DIRECTION[relation]
    across = d[0] * right[0] + d[1] * right[1]
    depth = d[0] * forward[0] + d[1] * forward[1]
    side = "RIGHT" if across > 0 else "LEFT"
    if elevation >= _TOP_DOWN_DEG:
        deep = "HIGHER in the image than" if depth > 0 else "LOWER in the image than"
    else:
        deep = "FARTHER from the camera than" if depth > 0 else "CLOSER to the camera than"

    if min(abs(across), abs(depth)) > _DIAGONAL_MIN:
        return (f"seen in the image, {subject} is diagonally placed: to the {side} of {target} "
                f"and also {deep} {target}")
    if abs(across) >= abs(depth):
        return f"seen in the image, {subject} is to the {side} of {target}"
    return f"{subject} is {deep} {target}"
```

## `src/eval_web/vlm/judge.py`
```py
"""Giudice VLM: chiamata al modello e conversione in VLMFeedback.

Configurazione (.env, tutte facoltative):
  VLM_MODEL             modello con visione (default: LLM_MODEL). Deve leggere immagini!
  VLM_TIMEOUT_S         secondi per tentativo (default 240)
  VLM_REASONING_EFFORT  default "none" (disattiva il thinking su Ollama); vuoto = non inviato
  VLM_UNCLEAR_POLICY    "pass" (default) o "fail"
  VLM_MIN_INTERVAL_S    pausa minima tra due chiamate (default 0; utile con le API gratuite)
"""
from __future__ import annotations

import base64
import logging
import os
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Literal, Optional

from ...contracts import Relation, SceneGraph, SceneObject, VLMFeedback
from .camera_geometry import describe_relation
from .prompts import build_messages
from .schemas import VLMJudgement

log = logging.getLogger(__name__)

# Se il VLM non risponde, verify_render non blocca la pipeline (is_valid=True) ma lo
# dichiara in fix_suggestion: i log del benchmark non vanno confusi con verifiche riuscite.
SKIPPED_PREFIX = "VERIFICATION_SKIPPED"
MAX_RETRIES = 2                       # risposta illeggibile o errore sconosciuto
RETRY_WAITS_S = (5, 10, 15, 25, 35)   # attese per errori transitori: rete, 408, 429, 5xx
MAX_WAIT_S = 60.0                     # tetto a un eventuale header retry-after
MAX_FIX_CHARS = 600
MAX_EXTRA_OBJECTS = 5

Chat = Callable[[list[dict], float], str]

_last_call_end: Optional[float] = None   # per VLM_MIN_INTERVAL_S

_AUDIO_SUFFIXES = (".wav", ".mp3", ".m4a", ".flac", ".ogg")
_REMOVAL = re.compile(r"\b(rimuov\w*|togli\w*|elimin\w*|cancell\w*|leva|remove\w*|delete\w*)\b", re.I)
_NOT_OBJECTS = {"room", "scene", "floor", "wall", "ground", "background", "image", "camera", "lens",
                "light", "lighting", "sunlight", "shadow", "study", "bedroom", "office"}


@dataclass(frozen=True)
class Check:
    check_id: str
    subject_id: str
    relation: Relation
    target_id: str

    @property
    def label(self) -> str:
        return f"{self.subject_id} {self.relation} {self.target_id}"


@dataclass
class JudgeOutcome:
    status: Literal["ok", "unavailable"]
    feedback: VLMFeedback
    judgement: Optional[VLMJudgement] = None
    error: str = ""
    duration_s: float = 0.0


def collect_checks(graph: SceneGraph) -> list[Check]:
    """Relazioni dichiarate nel grafo (target esistente, senza duplicati)."""
    ids = {o.id for o in graph.objects}
    seen: set[tuple[str, str, str]] = set()
    checks: list[Check] = []
    for obj in graph.objects:
        for rel in obj.spatial_relations:
            key = (obj.id, rel.relation, rel.target_id)
            if rel.target_id not in ids or rel.target_id == obj.id or key in seen:
                continue
            seen.add(key)
            checks.append(Check(f"R{len(checks) + 1}", *key))
    return checks


def _name(obj: SceneObject) -> str:
    return f"{obj.id} ({obj.description})"


def messages_for(image_url: str, user_prompt: str, graph: SceneGraph,
                 checks: list[Check]) -> list[dict]:
    by_id = {o.id: o for o in graph.objects}
    statements = [
        (c.check_id, describe_relation(c.relation, _name(by_id[c.subject_id]),
                                       _name(by_id[c.target_id]),
                                       graph.camera_position, graph.camera_target))
        for c in checks
    ]
    return build_messages(image_url, user_prompt,
                          [(o.id, o.description) for o in graph.objects], statements)


def image_data_url(path: Path) -> str:
    data = Path(path).read_bytes()
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        mime = "image/png"
    elif data.startswith(b"\xff\xd8\xff"):
        mime = "image/jpeg"
    else:
        raise ValueError(f"{path}: non e' un PNG o JPEG")
    return f"data:{mime};base64,{base64.b64encode(data).decode('ascii')}"


def model_name() -> str:
    from ...llm_client import MODEL
    return os.getenv("VLM_MODEL") or MODEL


def _pace() -> None:
    """Distanzia le chiamate reali per non superare il limite di richieste al minuto."""
    if _last_call_end is None:
        return
    gap = float(os.getenv("VLM_MIN_INTERVAL_S", "0")) - (time.monotonic() - _last_call_end)
    if gap > 0:
        time.sleep(gap)


def _default_chat(messages: list[dict], temperature: float) -> str:
    _pace()
    try:
        return _request(messages, temperature)
    finally:
        global _last_call_end
        _last_call_end = time.monotonic()


def _request(messages: list[dict], temperature: float) -> str:
    """Usa il client condiviso (llm_client.client), con timeout e retry gestiti qui."""
    from openai import BadRequestError

    from ...llm_client import client

    api = client.with_options(timeout=float(os.getenv("VLM_TIMEOUT_S", "240")), max_retries=0)
    request = dict(
        model=model_name(), temperature=temperature, messages=messages,
        response_format={"type": "json_schema",
                         "json_schema": {"name": VLMJudgement.__name__,
                                         "schema": VLMJudgement.model_json_schema()}},
    )
    effort = os.getenv("VLM_REASONING_EFFORT", "none")
    if not effort:
        response = api.chat.completions.create(**request)
    else:
        try:
            response = api.chat.completions.create(**request,
                                                   extra_body={"reasoning_effort": effort})
        except BadRequestError as exc:
            if "reasoning" not in str(exc).lower() and "think" not in str(exc).lower():
                raise
            response = api.chat.completions.create(**request)  # provider senza il parametro
    return response.choices[0].message.content or ""


def parse_judgement(raw: str) -> VLMJudgement:
    """Tollera blocchi <think>, fence markdown e caratteri spuri attorno al JSON."""
    text = re.sub(r"<think>.*?</think>", "", raw, flags=re.S)
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end < start:
        raise ValueError(f"nessun JSON nella risposta: {raw[:120]!r}")
    return VLMJudgement.model_validate_json(text[start:end + 1])


def _is_fatal(exc: Exception) -> bool:
    """Errori che un nuovo tentativo non risolve (modello inesistente, chiave errata...)."""
    status = getattr(exc, "status_code", None)
    return isinstance(status, int) and 400 <= status < 500 and status not in (408, 429)


def _is_transient(exc: Exception) -> bool:
    """Errori che di solito passano aspettando (limite di richieste, server occupato, rete)."""
    from openai import APIConnectionError   # include APITimeoutError

    status = getattr(exc, "status_code", None)
    return (isinstance(exc, APIConnectionError)
            or (isinstance(status, int) and (status in (408, 429) or status >= 500)))


def _retry_delay(exc: Exception, wait: float) -> float:
    """L'attesa prevista, o quella chiesta dal server (retry-after) se piu' lunga."""
    response = getattr(exc, "response", None)
    header = response.headers.get("retry-after") if response is not None else None
    try:
        asked = float(header or 0)
    except ValueError:      # retry-after in formato data
        asked = 0.0
    return min(max(wait, asked), MAX_WAIT_S)


def _ask(chat: Chat, messages: list[dict]) -> VLMJudgement:
    """Chiama il VLM finche' risponde bene o i tentativi finiscono (in quel caso solleva)."""
    waits = iter(RETRY_WAITS_S)
    bad_answers = attempt = 0
    while True:
        attempt += 1
        try:
            # temperatura crescente solo per risposte illeggibili: a 0 si ripeterebbero identiche
            return parse_judgement(chat(messages, 0.2 * bad_answers))
        except Exception as exc:
            log.warning("VLM, tentativo %d fallito: %s: %s", attempt, type(exc).__name__, exc)
            if _is_fatal(exc):
                raise
            if _is_transient(exc):
                wait = next(waits, None)
                if wait is None:
                    raise
                delay = _retry_delay(exc, wait)
                log.warning("Errore transitorio: nuovo tentativo tra %.0f s", delay)
            else:
                bad_answers += 1
                if bad_answers > MAX_RETRIES:
                    raise
                delay = 1.0
            time.sleep(delay)


def _head_noun(text: str) -> str:
    """Nome principale di una descrizione inglese: "lamp with a shade" -> "lamp"."""
    head = re.split(r"\b(?:with|of|for|in|on|and)\b|,", text.lower())[0]
    words = re.findall(r"[a-z]+", head)
    return words[-1] if words else ""


def _singular(word: str) -> str:
    return word[:-1] if word.endswith("s") and not word.endswith("ss") else word


def _extra_objects(names: list[str], graph: SceneGraph, user_prompt: str) -> list[str]:
    """Oggetti richiesti ma assenti anche dal grafo (dimenticati dal pianificatore)."""
    if _REMOVAL.search(user_prompt):   # "togli la sedia": l'assenza e' voluta
        return []
    known = {_singular(_head_noun(o.description)) for o in graph.objects}
    known |= {_singular(_head_noun(o.id.replace("_", " "))) for o in graph.objects}
    result: list[str] = []
    for raw in names:
        name = " ".join(raw.lower().split())
        head = _head_noun(name)
        forms = {head, _singular(head)}
        if head and not forms & _NOT_OBJECTS and _singular(head) not in known and name not in result:
            result.append(name)
    return result[:MAX_EXTRA_OBJECTS]


def _fix_suggestion(graph: SceneGraph, hidden: list[str], extra: list[str],
                    failed: list[tuple[Check, str]]) -> str:
    by_id = {o.id: o for o in graph.objects}
    lines = [f"Requested object '{n}' is missing from the scene graph: add it with add_object."
             for n in extra]
    lines += [f"Object {_name(by_id[i])} is already in the graph but not visible: reposition it with "
              "move_relative or widen the view with set_camera camera_distance_factor 1.4. "
              "Do not add it again." for i in hidden]
    done: set[str] = set()
    for check, reason in failed:
        if check.subject_id in done:
            continue
        done.add(check.subject_id)
        broken = "; ".join(c.label for c, _ in failed if c.subject_id == check.subject_id)
        # move_relative SOSTITUISCE le relazioni: vanno rimandate tutte
        keep = ", ".join(f"{r.relation} {r.target_id}" for r in by_id[check.subject_id].spatial_relations)
        why = f" ({reason.strip()[:80]})" if reason.strip() else ""
        lines.append(f"Not satisfied: {broken}{why}. Use move_relative on {check.subject_id} "
                     f"with all its relations: [{keep}].")
    text = ""
    for line in lines:
        candidate = f"{text} {line}".strip()
        if len(candidate) > MAX_FIX_CHARS:
            break
        text = candidate
    return text or (lines[0][:MAX_FIX_CHARS] if lines else "")


def build_feedback(graph: SceneGraph, checks: list[Check], judgement: VLMJudgement,
                   user_prompt: str, unclear_policy: Optional[str] = None) -> VLMFeedback:
    """Funzione pura: verdetti del VLM -> VLMFeedback del contratto."""
    policy = unclear_policy or os.getenv("VLM_UNCLEAR_POLICY", "pass")
    rejected = {"no", "unclear"} if policy == "fail" else {"no"}

    visibility = {o.object_id: o.visibility for o in judgement.objects}
    hidden = [o.id for o in graph.objects if visibility.get(o.id) == "not_visible"]
    verdicts = {r.check_id.strip().upper(): r for r in judgement.relations}
    failed = [(c, verdicts[c.check_id].reason) for c in checks
              if c.check_id in verdicts and verdicts[c.check_id].verdict in rejected
              # se un estremo non si vede il problema e' gia' segnalato come oggetto mancante
              and c.subject_id not in hidden and c.target_id not in hidden]
    extra = _extra_objects(judgement.requested_objects_not_seen, graph, user_prompt)

    return VLMFeedback(
        is_valid=not (hidden or extra or failed),
        missing_objects=hidden + extra,
        failed_relations=[c.label for c, _ in failed],
        fix_suggestion=_fix_suggestion(graph, hidden, extra, failed),
    )


def evaluate_render(render_path: Path, user_prompt: str, graph: SceneGraph,
                    chat: Optional[Chat] = None) -> JudgeOutcome:
    """Come verify_render, ma riporta anche stato, verdetti grezzi e tempi. Non solleva."""
    started = time.monotonic()
    try:
        # main.py passa il comando grezzo: se e' un file audio il testo non e' disponibile
        prompt = "" if user_prompt.strip().lower().endswith(_AUDIO_SUFFIXES) else user_prompt
        checks = collect_checks(graph)
        messages = messages_for(image_data_url(render_path), prompt, graph, checks)
        judgement = _ask(chat or _default_chat, messages)
        return JudgeOutcome("ok", build_feedback(graph, checks, judgement, prompt),
                            judgement, duration_s=round(time.monotonic() - started, 2))
    except Exception as exc:  # VLM irraggiungibile, render mancante, client non configurato...
        error = f"{type(exc).__name__}: {exc}"

    log.error("Verifica saltata: %s", error)
    note = f"{SKIPPED_PREFIX}: {error}"[:MAX_FIX_CHARS]
    return JudgeOutcome("unavailable", VLMFeedback(is_valid=True, fix_suggestion=note),
                        error=error, duration_s=round(time.monotonic() - started, 2))
```

## `src/eval_web/vlm/prompts.py`
```py
"""Costruzione dei messaggi per il VLM. Non contiene mai la ground-truth del benchmark."""
from __future__ import annotations

SYSTEM_PROMPT = """You are a strict visual inspector of a rendered 3D scene.
Judge ONLY what is actually visible in the image. Do not assume the request was fulfilled.

The image is a 3D render with simple lighting. Objects may be low-poly or placeholder shapes.
Object ids are NOT written in the image: recognise each object from its description.

Answer with JSON:
- scene_description: one short sentence about what you see.
- objects: one entry per listed object_id with visibility = visible | partial | not_visible.
- relations: one entry per check_id with a short reason, then verdict = yes | no | unclear.
  Use "no" only when the image clearly contradicts the statement, "unclear" when you cannot tell.
- requested_objects_not_seen: physical objects that the user request asks to add, place or
  have in the scene, that are NOT in the object list and NOT visible. Write each name in
  ENGLISH, translating it if the request is in another language (e.g. "sedia" -> "chair").
  Never include objects the request asks to remove. Never include the camera, lens, lighting,
  colours, materials, the room, walls or floor. Usually this list is empty.

Do not judge lighting, materials, colours, camera height or focal length."""


def build_messages(image_url: str, user_prompt: str, objects: list[tuple[str, str]],
                   statements: list[tuple[str, str]]) -> list[dict]:
    """objects: (id, description); statements: (check_id, affermazione)."""
    object_lines = "\n".join(f"- {i}: {d}" for i, d in objects) or "- (none)"
    check_lines = "\n".join(f"- {c}: {s}" for c, s in statements) or "- (none)"
    text = (f"User request (may be in Italian): \"{user_prompt or '(not available)'}\"\n\n"
            f"Objects in the scene (object_id: description):\n{object_lines}\n\n"
            f"Statements to verify (check_id: statement):\n{check_lines}")
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": image_url}},
            {"type": "text", "text": text},
        ]},
    ]
```

## `src/eval_web/vlm/schemas.py`
```py
"""Schema INTERNO della risposta del VLM (non fa parte di contracts.py).

L'ordine dei campi conta: con l'output vincolato il modello li genera in
sequenza, quindi descrive e motiva PRIMA di emettere il verdetto.
"""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, field_validator


def _normalize(value):
    return value.strip().lower().replace(" ", "_") if isinstance(value, str) else value


class ObjectCheck(BaseModel):
    object_id: str
    visibility: Literal["visible", "partial", "not_visible"]

    _norm = field_validator("visibility", mode="before")(_normalize)


class RelationCheck(BaseModel):
    check_id: str
    reason: str
    verdict: Literal["yes", "no", "unclear"]

    _norm = field_validator("verdict", mode="before")(_normalize)


class VLMJudgement(BaseModel):
    scene_description: str
    objects: list[ObjectCheck]
    relations: list[RelationCheck]
    requested_objects_not_seen: list[str]
```
