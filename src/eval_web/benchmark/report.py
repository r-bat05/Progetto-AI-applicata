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
