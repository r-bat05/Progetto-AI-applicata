"""Modulo 3 - Passo 13: esporta metrics.json per il Membro 4 e per la relazione.

Legge i risultati gia' calcolati (passi 6, 7 e 8), controlla che vengano dallo stesso
catalogo, dagli stessi pesi e dalla stessa soglia e scrive metrics.json in
src/asset_pipeline/ (su Git, a differenza di data/). Accanto copia threshold.svg.
Non ricalcola nulla e non modifica i file in data/.

Formato di metrics.json:
    baseline, finetuned  recall@1 e recall@5 (da 0 a 1) sulle query di test scritte a mano
    loss_curve           loss di train e validazione per epoca (0 = zero-shot)
    threshold            soglia di confidenza di config.py
    examples             query di test in cui il primo risultato passa da sbagliato a
                         giusto ("improved") o da giusto a sbagliato ("worsened")
    details              tutti gli split, metriche della soglia e parametri del training

Uso (dalla radice del repository, dopo evaluate --baseline, --finetuned e --threshold):
    uv run python -m src.asset_pipeline.export_metrics
    uv run python -m src.asset_pipeline.export_metrics --train-log PERCORSO/train_log.json
"""
import argparse
import json
import sys
from pathlib import Path

from src.asset_pipeline import config
from src.asset_pipeline.generate_common import _write_atomic

EVAL_SPLIT = "test"       # numeri finali: mai usato per scegliere epoca o soglia
EVAL_SOURCE = "queries"   # query scritte a mano: l'uso reale
TRAINING_KEYS = ("variant", "lr", "batch_size", "epochs", "seed", "device")


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def check_inputs(baseline: dict, finetuned: dict, threshold: dict, log: dict,
                 best_epoch: int) -> list[str]:
    """Elenco delle incoerenze tra i file (vuoto se si possono esportare)."""
    errors: list[str] = []
    for name, data in (("baseline_metrics", baseline), ("finetuned_metrics", finetuned),
                       ("threshold_metrics", threshold), ("train_log", log)):
        if data["catalog_fingerprint"] != config.EVAL_CATALOG_FINGERPRINT:
            errors.append(f"{name}: catalogo {data['catalog_fingerprint']} invece di "
                          f"{config.EVAL_CATALOG_FINGERPRINT}")

    model = (config.CLIP_MODEL_NAME, config.CLIP_PRETRAINED, config.SPLIT_SEED)
    for name, report in (("baseline_metrics", baseline), ("finetuned_metrics", finetuned)):
        if (report["model_name"], report["pretrained"], report["split_seed"]) != model:
            errors.append(f"{name}: modello o seed dello split diversi da config.py")
    if baseline.get("weights") is not None:   # le prime baseline non hanno il campo
        errors.append("baseline_metrics non e' zero-shot: rifai evaluate --baseline")
    if finetuned["weights"] is None:
        errors.append("finetuned_metrics e' zero-shot: rifai evaluate --finetuned")
    if ((threshold["threshold"], threshold["weights_tag"])
            != (config.THRESHOLD, config.THRESHOLD_WEIGHTS_TAG)):
        errors.append("threshold_metrics non corrisponde a config.py: rifai "
                      "evaluate --threshold e aggiorna config.py")

    history = {entry["epoch"]: entry for entry in log["history"]}
    if sorted(history) != list(range(log["epochs"] + 1)):
        errors.append("train_log: training incompleto")
    # La validazione salvata da evaluate deve coincidere con quella dell'epoca nel log:
    # cosi' si scoprono file rimasti da un'altra run (epoca 0 = zero-shot)
    for name, report, epoch in (("baseline_metrics", baseline, 0),
                                ("finetuned_metrics", finetuned, best_epoch)):
        if epoch not in history or history[epoch]["metrics"] != report["metrics"]["val"]:
            errors.append(f"{name} non corrisponde all'epoca {epoch} del train_log")

    cases = [[(case["text"], case["relevant_ids"])
              for case in report["details"][EVAL_SPLIT][EVAL_SOURCE]]
             for report in (baseline, finetuned)]
    if cases[0] != cases[1]:
        errors.append("query diverse tra baseline e finetuned: rifai le due valutazioni")
    return errors


def changed_examples(baseline_cases: list[dict], finetuned_cases: list[dict]) -> list[dict]:
    """Query in cui il primo risultato cambia esito: prima i miglioramenti."""
    examples = []
    for base, tuned in zip(baseline_cases, finetuned_cases):
        base_top1, tuned_top1 = base["top"][0][0], tuned["top"][0][0]
        tuned_ok = tuned_top1 in base["relevant_ids"]
        if (base_top1 in base["relevant_ids"]) != tuned_ok:
            examples.append({"query": base["text"], "baseline_top1": base_top1,
                             "finetuned_top1": tuned_top1,
                             "outcome": "improved" if tuned_ok else "worsened",
                             "relevant_ids": base["relevant_ids"]})
    return sorted(examples, key=lambda example: example["outcome"])   # ordine stabile


def build_report(baseline: dict, finetuned: dict, threshold: dict, log: dict,
                 best_epoch: int) -> dict:
    """Contenuto di metrics.json. ValueError se i file non sono coerenti."""
    errors = check_inputs(baseline, finetuned, threshold, log, best_epoch)
    if errors:
        raise ValueError("risultati non coerenti:\n  - " + "\n  - ".join(errors))

    def headline(report: dict) -> dict:
        values = report["metrics"][EVAL_SPLIT][EVAL_SOURCE]
        return {f"recall@{k}": values[f"recall@{k}"] for k in config.RECALL_KS}

    baseline_cases = baseline["details"][EVAL_SPLIT][EVAL_SOURCE]
    return {
        "baseline": headline(baseline),
        "finetuned": headline(finetuned),
        "loss_curve": [{key: entry[key] for key in ("epoch", "train", "val")}
                       for entry in log["history"]],
        "threshold": threshold["threshold"],
        "examples": changed_examples(baseline_cases,
                                     finetuned["details"][EVAL_SPLIT][EVAL_SOURCE]),
        "details": {
            "headline": {"split": EVAL_SPLIT, "source": EVAL_SOURCE, "n": len(baseline_cases)},
            "recall": {"baseline": baseline["metrics"], "finetuned": finetuned["metrics"]},
            "threshold_metrics": threshold["metrics"],
            "weights_tag": threshold["weights_tag"],
            "training": {key: log[key] for key in TRAINING_KEYS} | {"best_epoch": best_epoch},
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Esporta metrics.json (passo 13).")
    parser.add_argument("--train-log", type=Path,
                        help="train_log.json della run dei pesi attivi "
                             "(default: checkpoints/<run>/train_log.json)")
    args = parser.parse_args()

    if not config.WEIGHTS_PATH.is_file():
        print(f"Pesi mancanti: {config.WEIGHTS_PATH}")
        return 1
    import torch  # import locali: lenti, servono solo qui
    from src.asset_pipeline.retrieve import weights_tag

    tag = weights_tag()
    if tag != config.THRESHOLD_WEIGHTS_TAG:
        print(f"Pesi attivi {tag}, soglia calcolata per {config.THRESHOLD_WEIGHTS_TAG}: "
              "usa i pesi giusti oppure rifai evaluate --finetuned e --threshold")
        return 1
    weights = torch.load(config.WEIGHTS_PATH, map_location="cpu", weights_only=True)

    paths = {
        "baseline": config.BASELINE_METRICS_PATH,
        "finetuned": config.FINETUNED_METRICS_PATH,
        "threshold": config.THRESHOLD_METRICS_PATH,
        "log": args.train_log or config.CHECKPOINTS_DIR / weights["run"] / "train_log.json",
    }
    missing = [str(path) for path in paths.values() if not path.is_file()]
    if missing:
        print("File mancanti:\n  " + "\n  ".join(missing))
        return 1

    try:
        data = {name: _read_json(path) for name, path in paths.items()}
        if data["log"]["run"] != weights["run"]:
            raise ValueError(f"train_log della run {data['log']['run']}, "
                             f"pesi della run {weights['run']}")
        report = build_report(data["baseline"], data["finetuned"], data["threshold"],
                              data["log"], weights["epoch"])
    except KeyError as exc:
        print(f"Campo mancante in un file dei risultati: {exc}")
        return 1
    except ValueError as exc:   # comprende JSON non valido
        print(exc)
        return 1

    text = json.dumps(report, indent=2, ensure_ascii=False) + "\n"
    _write_atomic(config.METRICS_EXPORT_PATH, text.encode("utf-8"))
    print(f"Scritto {config.METRICS_EXPORT_PATH}")
    if config.THRESHOLD_PLOT_PATH.is_file():
        _write_atomic(config.THRESHOLD_PLOT_EXPORT_PATH,
                      config.THRESHOLD_PLOT_PATH.read_bytes())
        print(f"Copiato {config.THRESHOLD_PLOT_EXPORT_PATH}")
    else:
        print(f"ATTENZIONE: manca {config.THRESHOLD_PLOT_PATH} (rifai evaluate --threshold)")

    for name in ("baseline", "finetuned"):
        print(f"  {name:<10}" + "  ".join(f"{key} {value:.1%}"
                                          for key, value in report[name].items()))
    outcomes = [example["outcome"] for example in report["examples"]]
    print(f"  epoca migliore {weights['epoch']}, soglia {report['threshold']}, esempi: "
          f"{outcomes.count('improved')} migliorati, {outcomes.count('worsened')} peggiorati")
    return 0


if __name__ == "__main__":
    sys.exit(main())
