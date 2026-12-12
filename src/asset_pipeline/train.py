"""Modulo 3 - Passo 7: fine-tuning di CLIP sulle coppie miniatura/testo di Poly Haven.

Uso (dalla radice del repository, dopo i passi 3 e 4):
    uv run python -m src.asset_pipeline.train                  # proiezioni + logit_scale
    uv run python -m src.asset_pipeline.train --last-block     # + ultimo blocco dei due encoder
    uv run python -m src.asset_pipeline.train --lr 5e-5 --epochs 10
    uv run python -m src.asset_pipeline.train --output-dir /content/drive/MyDrive/c4   # Colab

Ogni epoca salva un checkpoint (solo i pesi addestrati) e aggiorna train_log.json.
L'epoca migliore si sceglie solo sulla validazione; il test si misura a parte
con "evaluate --finetuned".
"""
import argparse
import json
import math
import random
import sys
from collections.abc import Callable
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from src.asset_pipeline import config
from src.asset_pipeline.dataset import AssetDataset, group_key, load_splits
from src.asset_pipeline.download import load_catalog
from src.asset_pipeline.evaluate import catalog_fingerprint, evaluate_model
from src.asset_pipeline.retrieve import build_index, load_clip

# Testi di validazione usati per scegliere l'epoca: query a mano (uso reale)
# e asset di val, mai visti in training (generalizzazione)
SELECTION_SOURCES = ("queries", "groups")


# --- Dati -------------------------------------------------------------------

class GroupedDataset(Dataset):
    """AssetDataset con in piu' l'indice del gruppo di varianti di ogni asset."""

    def __init__(self, catalog: dict[str, dict], asset_ids: list[str],
                 preprocess: Callable, *, random_text: bool) -> None:
        self.pairs = AssetDataset(catalog, asset_ids, preprocess,
                                  random_text=random_text)
        keys = [group_key(catalog[asset_id]["name"]) for asset_id in asset_ids]
        index = {key: n for n, key in enumerate(sorted(set(keys)))}
        self.groups = [index[key] for key in keys]

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, i: int) -> tuple[torch.Tensor, str, int]:
        pixels, text = self.pairs[i]
        return pixels, text, self.groups[i]


# --- Modello e loss ---------------------------------------------------------

def unfreeze(model: torch.nn.Module,
             last_block: bool) -> dict[str, torch.nn.Parameter]:
    """Congela tutto tranne i parametri da addestrare e li restituisce per nome."""
    prefixes = ["visual.proj", "text_projection", "logit_scale"]
    if last_block:
        visual_last = len(model.visual.transformer.resblocks) - 1
        text_last = len(model.transformer.resblocks) - 1
        prefixes += [f"visual.transformer.resblocks.{visual_last}", "visual.ln_post",
                     f"transformer.resblocks.{text_last}", "ln_final"]

    model.requires_grad_(False)
    trainable: dict[str, torch.nn.Parameter] = {}
    for prefix in prefixes:
        found = {name: param for name, param in model.named_parameters()
                 if name == prefix or name.startswith(prefix + ".")}
        if not found:   # mai addestrare in silenzio meno del previsto
            raise RuntimeError(
                f"Nessun parametro '{prefix}' in {config.CLIP_MODEL_NAME}")
        trainable |= found
    for param in trainable.values():
        param.requires_grad_(True)
    return trainable


def contrastive_loss(logit_scale: torch.Tensor, images: torch.Tensor,
                     texts: torch.Tensor, groups: torch.Tensor) -> torch.Tensor:
    """InfoNCE simmetrica su embedding normalizzati.

    Le varianti dello stesso gruppo presenti nel batch hanno testi quasi uguali:
    non vanno usate come negativi l'una dell'altra.
    """
    logits = logit_scale.exp() * images @ texts.T
    same_group = groups[:, None] == groups[None, :]
    same_group.fill_diagonal_(False)   # la diagonale e' la coppia corretta
    logits = logits.masked_fill(same_group, float("-inf"))
    labels = torch.arange(len(images), device=logits.device)
    return (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels)) / 2


def run_epoch(model: torch.nn.Module, tokenizer: Callable, loader: DataLoader,
              device: str, optimizer: torch.optim.Optimizer | None = None) -> float:
    """Loss media per coppia. Con optimizer addestra, senza misura soltanto.

    Il modello resta in eval: ViT-B/32 non ha dropout ne' batch norm.
    """
    total, count = 0.0, 0
    with torch.set_grad_enabled(optimizer is not None):
        for pixels, texts, groups in loader:
            images = F.normalize(model.encode_image(pixels.to(device)), dim=-1)
            tokens = tokenizer(list(texts)).to(device)
            captions = F.normalize(model.encode_text(tokens), dim=-1)
            loss = contrastive_loss(model.logit_scale, images, captions,
                                    groups.to(device))
            if optimizer is not None:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                with torch.no_grad():   # limite usato da CLIP: scala <= 100
                    model.logit_scale.clamp_(0.0, math.log(100.0))
            total += loss.item() * len(texts)
            count += len(texts)
    return total / count


def selection_score(metrics: dict) -> tuple[float, float]:
    """(Recall@5, Recall@1) di validazione, medie su SELECTION_SOURCES."""
    return tuple(
        sum(metrics[source][f"recall@{k}"] for source in SELECTION_SOURCES)
        / len(SELECTION_SOURCES)
        for k in sorted(config.RECALL_KS, reverse=True))


# --- Salvataggio ------------------------------------------------------------

def save_atomic(data: dict, path: Path) -> None:
    """torch.save senza lasciare file a meta' con il nome finale."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    torch.save(data, tmp)
    tmp.replace(path)


def promote(checkpoint: dict) -> bool:
    """Rende attivi i pesi, a meno che quelli gia' attivi siano uguali o migliori."""
    if config.WEIGHTS_PATH.exists():
        current = torch.load(config.WEIGHTS_PATH, map_location="cpu",
                             weights_only=True)
        same_catalog = (current["catalog_fingerprint"]
                        == checkpoint["catalog_fingerprint"])
        if same_catalog and tuple(current["score"]) >= tuple(checkpoint["score"]):
            return False
    save_atomic(checkpoint, config.WEIGHTS_PATH)
    return True


# --- Training ---------------------------------------------------------------

def train(args: argparse.Namespace) -> int:
    random.seed(config.TRAIN_SEED)        # scelta dei testi
    torch.manual_seed(config.TRAIN_SEED)  # ordine dei batch

    catalog = load_catalog()
    splits = load_splits(catalog)
    fingerprint = catalog_fingerprint(catalog)
    device = config.get_device()

    variant = "last_block" if args.last_block else "proj"
    run_name = f"{variant}_lr{args.lr:g}_bs{args.batch_size}"
    run_dir = args.output_dir / run_name
    run_dir.mkdir(parents=True, exist_ok=True)

    # Si parte sempre dai pesi zero-shot, mai da un fine-tuning precedente
    model, preprocess, tokenizer = load_clip(device)
    trainable = unfreeze(model, args.last_block)

    train_data = GroupedDataset(catalog, splits["train"], preprocess, random_text=True)
    val_data = GroupedDataset(catalog, splits["val"], preprocess, random_text=False)
    if not 2 <= args.batch_size <= len(train_data):
        print(f"--batch-size deve essere tra 2 e {len(train_data)}")
        return 1
    train_loader = DataLoader(train_data, batch_size=args.batch_size,
                              shuffle=True, drop_last=True)
    val_loader = DataLoader(val_data, batch_size=args.batch_size)

    # Weight decay solo sulle matrici, non su logit_scale, bias e layer norm
    optimizer = torch.optim.AdamW(
        [{"params": [p for p in trainable.values() if p.ndim >= 2],
          "weight_decay": config.TRAIN_WEIGHT_DECAY},
         {"params": [p for p in trainable.values() if p.ndim < 2],
          "weight_decay": 0.0}],
        lr=args.lr)

    def validate() -> tuple[float, dict]:
        loss = run_epoch(model, tokenizer, val_loader, device)
        metrics, _ = evaluate_model(model, preprocess, tokenizer, device,
                                    catalog, splits=("val",))
        return loss, metrics["val"]

    history: list[dict] = []

    def record(epoch: int, train_loss: float | None,
               val_loss: float, metrics: dict) -> None:
        history.append({"epoch": epoch, "train": train_loss, "val": val_loss,
                        "metrics": metrics})
        log = {"run": run_name, "variant": variant, "lr": args.lr,
               "batch_size": args.batch_size, "epochs": args.epochs,
               "seed": config.TRAIN_SEED, "device": device,
               "catalog_fingerprint": fingerprint, "history": history}
        (run_dir / "train_log.json").write_text(json.dumps(log, indent=2),
                                                encoding="utf-8")
        train_text = "  -  " if train_loss is None else f"{train_loss:.3f}"
        recalls = "  ".join(f"{source} R@5 {metrics[source]['recall@5']:.1%}"
                            for source in SELECTION_SOURCES)
        print(f"epoca {epoch:>2}/{args.epochs}  loss train {train_text}  "
              f"val {val_loss:.3f}  {recalls}")

    print(f"Run {run_name} (device: {device}): {len(train_data)} asset di train, "
          f"{sum(p.numel() for p in trainable.values()):,} parametri addestrabili")

    val_loss, metrics = validate()   # epoca 0: riferimento zero-shot
    zero_shot_score = selection_score(metrics)
    record(0, None, val_loss, metrics)

    best: dict | None = None
    best_key: tuple = ()
    for epoch in range(1, args.epochs + 1):
        train_loss = run_epoch(model, tokenizer, train_loader, device, optimizer)
        val_loss, metrics = validate()
        score = selection_score(metrics)

        checkpoint = {
            "model_name": config.CLIP_MODEL_NAME,
            "pretrained": config.CLIP_PRETRAINED,
            "catalog_fingerprint": fingerprint,
            "run": run_name,
            "epoch": epoch,
            "score": list(score),
            "state": {name: param.detach().cpu().clone()
                      for name, param in trainable.items()},
        }
        save_atomic(checkpoint, run_dir / f"epoch_{epoch:02d}.pt")
        record(epoch, train_loss, val_loss, metrics)

        key = (*score, -val_loss)   # a parita' di Recall vince la loss piu' bassa
        if best is None or key > best_key:
            best, best_key = checkpoint, key
            save_atomic(best, run_dir / "best.pt")

    best_score = tuple(best["score"])
    print(f"\nEpoca migliore: {best['epoch']}  ({run_dir / 'best.pt'})")
    print(f"Validazione R@5 / R@1: zero-shot {zero_shot_score[0]:.1%} / "
          f"{zero_shot_score[1]:.1%}, fine-tuned {best_score[0]:.1%} / "
          f"{best_score[1]:.1%}")

    if best_score <= zero_shot_score:
        print("Nessun miglioramento: i pesi NON vengono attivati. Per le metriche:\n"
              f"  uv run python -m src.asset_pipeline.evaluate --finetuned "
              f"\"{run_dir / 'best.pt'}\"")
        return 0
    if not promote(best):
        print(f"I pesi gia' attivi sono uguali o migliori: {config.WEIGHTS_PATH} "
              "resta invariato.")
        return 0

    print(f"Pesi attivati: {config.WEIGHTS_PATH}")
    del model, optimizer, trainable   # libera memoria prima di reindicizzare
    count = build_index(catalog)
    print(f"Indice ricreato: {config.INDEX_PATH} ({count} asset)\n"
          "Numeri finali: uv run python -m src.asset_pipeline.evaluate --finetuned")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Fine-tuning di CLIP sul catalogo.")
    parser.add_argument("--epochs", type=int, default=config.TRAIN_EPOCHS)
    parser.add_argument("--batch-size", type=int, default=config.TRAIN_BATCH_SIZE)
    parser.add_argument("--lr", type=float, default=config.TRAIN_LR)
    parser.add_argument("--last-block", action="store_true",
                        help="sblocca anche l'ultimo blocco dei due encoder")
    parser.add_argument("--output-dir", type=Path, default=config.CHECKPOINTS_DIR,
                        help="cartella di checkpoint e log")
    args = parser.parse_args()
    if args.epochs < 1 or args.lr <= 0:
        parser.error("--epochs deve essere almeno 1 e --lr positivo")
    return train(args)


if __name__ == "__main__":
    sys.exit(main())
