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
    p.add_argument("--mic", type=float, nargs="?", const=10.0,
                   help="secondi registrati dal microfono premendo Invio (default 10)")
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
