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
from pathlib import Path

from dotenv import load_dotenv

from ..contracts import SceneGraph
from .paths import MODULE_DIR, REPO_ROOT, self_ignored_dir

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
    p.add_argument("--out", type=Path, default=REPO_ROOT / "data" / "calibration" / "results.json")
    p.set_defaults(run=_calibrate)

    bench = sub.add_parser("bench", help="benchmark sulle 30 scene").add_subparsers(
        dest="bench_command", required=True)
    p = bench.add_parser("eval", help="calcola le metriche dai log di un batch")
    p.add_argument("batch", type=Path, help="cartella con baseline/ e verified/")
    p.add_argument("--out", type=Path, help="default: <batch>/results.json")
    p.add_argument("--scene", help="mostra il dettaglio di una scena (es. S09), senza scrivere file")
    p.set_defaults(run=_bench_eval)

    args = parser.parse_args(argv)
    if args.command == "verify" and not args.case and None in (args.image, args.graph, args.prompt):
        parser.error("verify richiede --case oppure --image, --graph e --prompt")
    return args.run(args)


if __name__ == "__main__":
    sys.exit(main())
