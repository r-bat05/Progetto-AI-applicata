"""Modulo 3 - Passo 12a: test del Modulo 3 su 30 descrizioni.

Sezioni (sempre in quest'ordine): core (30 file + cache), timing (tempi), failures
(fallimenti simulati). Ogni sezione e' un modulo step12_<nome>.py con una funzione
run(report, args, ctx); se il modulo non c'e' ancora la sezione e' saltata (SKIP).
Scrive data/asset_pipeline/step12_report.json. Codice di uscita 0 se non ci sono errori.

Uso (dalla radice del repository):
    uv run python -m src.asset_pipeline.checks.step12_run
    uv run python -m src.asset_pipeline.checks.step12_run --sections core
    uv run python -m src.asset_pipeline.checks.step12_run --allow-mock --cold-download 0
"""
import argparse
import importlib
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path

from src.asset_pipeline.checks.step12_common import (DESCRIPTIONS_PATH, EXPECTED_COUNT, REPORT_PATH,
                                              Report, env_info, git_commit, load_descriptions,
                                              write_report)

SECTION_ORDER = ("core", "timing", "failures")
log = logging.getLogger(__name__)


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Passo 12a: test del Modulo 3 (30 descrizioni).")
    parser.add_argument("--descriptions", type=Path, default=None, metavar="FILE",
                        help=f"lista `descrizione | intento` (default {DESCRIPTIONS_PATH.name})")
    parser.add_argument("--sections", nargs="+", choices=SECTION_ORDER,
                        default=list(SECTION_ORDER), help="sezioni da eseguire (default: tutte)")
    parser.add_argument("--allow-mock", action="store_true",
                        help="un mock tra le descrizioni diventa un avviso invece di un errore")
    parser.add_argument("--cold-download", type=int, default=2, metavar="N",
                        help="asset Poly Haven da scaricare a freddo nel timing (0 = salta)")
    parser.add_argument("--report", type=Path, default=REPORT_PATH, metavar="PATH",
                        help="report JSON (default data/asset_pipeline/step12_report.json)")
    args = parser.parse_args(argv)
    if args.cold_download < 0:
        parser.error("--cold-download non puo' essere negativo")
    return args


def _load_section(name: str):
    """Modulo step12_<name>, oppure None se non esiste ancora."""
    module_name = f"src.asset_pipeline.checks.step12_{name}"
    try:
        return importlib.import_module(module_name)
    except ModuleNotFoundError as exc:
        if exc.name == module_name:
            return None
        raise


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(message)s")

    custom = args.descriptions is not None
    path = args.descriptions if custom else DESCRIPTIONS_PATH
    try:
        descriptions = load_descriptions(path, expected_count=None if custom else EXPECTED_COUNT)
    except (OSError, ValueError) as exc:
        print(f"Lista delle descrizioni non valida ({path}):\n{exc}")
        return 1

    report = Report()
    ctx: dict = {"descriptions": descriptions}
    payload: dict = {"generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                     "git_commit": git_commit(),
                     "env": env_info(len(descriptions))}
    print(f"Passo 12a - commit {payload['git_commit']}, {len(descriptions)} descrizioni, "
          f"cuda={payload['env']['cuda']}, soglia={payload['env']['threshold']}")

    for name in SECTION_ORDER:
        if name not in args.sections:
            continue
        module = _load_section(name)
        if module is None:
            report.skip(name, "-", f"modulo step12_{name}.py non ancora presente")
            continue
        try:
            payload[name] = module.run(report, args, ctx)
            ctx[name] = payload[name]
        except Exception as exc:  # noqa: BLE001 - una sezione rotta non ferma le altre
            log.exception("sezione %s fallita", name)
            report.fail(name, "eccezione", f"{type(exc).__name__}: {exc}")

    payload["info"] = report.info_data
    payload["summary"] = report.summary()
    try:
        write_report(payload, args.report)
        print(f"Report JSON: {args.report}")
    except OSError as exc:
        print(f"Report JSON non scritto: {exc}")
    print(report.final_line())
    return 0 if report.n_errors == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
