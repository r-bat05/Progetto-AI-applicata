"""Modulo 3 - Passo 10: generazione di asset con TripoSR (testo -> immagine -> mesh -> .glb).

Questo file contiene l'API (from_text, generate_batch), lo strumento filter_missing
e la riga di comando.
Il resto e' nei moduli helper, che non importano mai generate:
    generate_common.py    chiavi, percorsi, prompt, scrittura atomica, dimensioni
    generate_mesh.py      orientamento, pulizia, scala, pivot, export (solo CPU)
    generate_gpu.py       SD-Turbo, rembg, TripoSR, pipeline
    generate_selftest.py  controlli senza GPU
I moduli pesanti (torch, diffusers, rembg, tsr) si importano solo dentro le funzioni.

Output finale:  assets_cache/triposr/<chiave>.glb
Intermedi:      data/asset_pipeline/generated/<chiave>/

Uso (dalla radice del repository):
    uv run python -m src.asset_pipeline.generate --dry-run "a wooden desk lamp" "The Bean Bag"
    uv run python -m src.asset_pipeline.generate --orient-only mesh_grezza.ply prova_orient.glb
    uv run python -m src.asset_pipeline.generate --from-mesh mesh_grezza.ply "a bean bag"
    uv run python -m src.asset_pipeline.generate --selftest
    uv run python -m src.asset_pipeline.generate --filter-missing   (serve l'indice CLIP)
    uv run python -m src.asset_pipeline.generate --image-only "a bean bag"   (opzionale, GPU/Colab)
    uv run python -m src.asset_pipeline.generate --raw-only "a bean bag"     (opzionale, GPU/Colab)
    uv run python -m src.asset_pipeline.generate "a bean bag" "a ceramic mug"
    uv run python -m src.asset_pipeline.generate --file oggetti.txt --force

Il progetto non dipende da Colab: senza GPU CUDA locale (o senza pre-generazione
manuale su Colab) la pipeline usa automaticamente il fallback cloud (generate_cloud.py
con HF_TOKEN in .env); un asset gia' in cache si ottiene istantaneamente anche offline.
"""
import argparse
import os
import sys
from pathlib import Path

import trimesh

from src.asset_pipeline import config
from src.asset_pipeline.generate_common import (_display_path, _relative, _write_atomic,
                                                build_prompt, flat_slab_for,
                                                generated_path, is_forced_generate, make_key,
                                                normalize_description, seed_from_key,
                                                size_for, work_dir)
from src.asset_pipeline.helper_generate.generate_gpu import (_add_tsr_path, _detach, _load_sd,
                                             _new_rembg_session, _preprocess,
                                             _require_cuda, _run_pipeline,
                                             _text_to_images)
from src.asset_pipeline.helper_generate.generate_mesh import (_from_raw_mesh_info, _orient, build_flat_glb,
                                              from_raw_mesh, normalize_mesh)
from src.asset_pipeline.helper_generate.generate_selftest import selftest

# Nomi pubblici: chi importava da generate continua a funzionare
__all__ = ["build_prompt", "filter_missing", "from_raw_mesh", "from_text", "generate_batch", "generated_path",
           "main", "make_key", "normalize_description", "normalize_mesh", "seed_from_key",
           "selftest", "size_for", "work_dir"]


# --- 1. API: from_text, generate_batch


def generate_batch(descriptions, force: bool = False) -> dict[str, Path | Exception]:
    """Genera i .glb di piu' descrizioni caricando ogni modello una sola volta.

    Restituisce {descrizione normalizzata: percorso relativo del .glb oppure
    Exception}, nell'ordine di ingresso (una descrizione non valida ha come chiave
    il testo originale). Le descrizioni gia' in cache vengono saltate, salvo force.
    RuntimeError se serve generare e mancano GPU o dipendenze.
    """
    results: dict = {}
    pending: list[str] = []
    for text in descriptions:
        try:
            normalized = normalize_description(text)
        except ValueError as exc:
            results[str(text)] = _detach(exc)
            continue
        if normalized in results:                        # duplicato
            continue
        target = generated_path(normalized)
        if target.is_file() and not force:
            results[normalized] = _display_path(target)
            print(f"in cache  : {results[normalized].as_posix()}")
        else:
            results[normalized] = None                   # tiene il posto nell'ordine
            pending.append(normalized)
    # Oggetti piatti (tappeti): lastra procedurale, senza GPU ne' TripoSR
    flat = [text for text in pending if flat_slab_for(text) is not None]
    for text in flat:
        try:
            results[text] = build_flat_glb(text)
            print(f"lastra    : {results[text].as_posix()}  (oggetto piatto, senza TripoSR)")
        except Exception as exc:  # noqa: BLE001 - un errore non ferma gli altri oggetti
            results[text] = _detach(exc)
    gpu_pending = [text for text in pending if text not in flat]
    if gpu_pending:
        try:
            results.update(_run_pipeline(gpu_pending))
        except RuntimeError as gpu_exc:
            if os.getenv("DISABLE_CLOUD_3D") == "1":
                for text in gpu_pending:
                    results[text] = _detach(gpu_exc)
            else:
                from src.asset_pipeline.helper_generate.generate_cloud import generate_cloud_glb
                for text in gpu_pending:
                    try:
                        results[text] = generate_cloud_glb(text)
                        print(f"cloud 3D  : {results[text].as_posix()}")
                    except Exception as cloud_exc:  # noqa: BLE001
                        results[text] = _detach(cloud_exc)
    return results


def from_text(description: str, force: bool = False) -> Path:
    """Descrizione -> percorso relativo del .glb (come convert.from_polyhaven).

    Se il .glb e' in cache (e non force) risponde senza importare torch. Altrimenti
    genera (gli oggetti piatti, come i tappeti, senza GPU) e in caso di problemi solleva
    un'eccezione: il mock e' compito di resolve_asset (passo 11).
    """
    normalized = normalize_description(description)
    target = generated_path(normalized)
    if target.is_file() and not force:
        return _display_path(target)
    outcome = generate_batch([normalized], force=force)[normalized]
    if isinstance(outcome, Exception):
        raise outcome
    return outcome


# --- 2. Strumenti: filter-missing


def filter_missing(input_path: Path = config.SCENE_OBJECTS_PATH,
                   output_path: Path = config.MISSING_OBJECTS_PATH) -> list[str]:
    """Scrive in output_path le descrizioni che Poly Haven non copre.

    Stessa regola di resolve_asset: score CLIP top-1 >= THRESHOLD -> Poly Haven,
    altrimenti TripoSR; le descrizioni in config.FORCE_GENERATE vanno a TripoSR comunque.
    Sovrascrive output_path, anche se non manca nulla.
    Restituisce le descrizioni mancanti. Solleva un'eccezione se il file di
    ingresso, la soglia, i pesi o l'indice non sono utilizzabili.
    """
    descriptions = list(dict.fromkeys(
        normalize_description(text) for text in _read_descriptions(input_path)))
    if not descriptions:
        raise ValueError(f"nessuna descrizione in {input_path}")
    if config.THRESHOLD is None:
        raise ValueError("THRESHOLD non impostata in config.py: esegui evaluate --threshold")

    from src.asset_pipeline import retrieve      # import locale: carica torch e open_clip

    tag = retrieve.weights_tag()
    if tag != config.THRESHOLD_WEIGHTS_TAG:
        raise ValueError(f"la soglia vale per i pesi {config.THRESHOLD_WEIGHTS_TAG}, "
                         f"quelli attivi sono {tag}: controlla {config.WEIGHTS_PATH}")

    missing: list[str] = []
    cached = 0
    rows = []
    for description in descriptions:
        asset_id, score = retrieve.search(description, k=1)[0]
        source = "Poly Haven"
        if score < config.THRESHOLD:
            source = "TripoSR"
        elif is_forced_generate(description):
            source = "TripoSR (forzato)"
        if source != "Poly Haven":
            missing.append(description)
            if generated_path(description).is_file():
                cached += 1
                source += " (in cache)"
        rows.append(f"{ascii(description[:40]):<42} {asset_id[:32]:<32} {score:.4f}  {source}")

    print(f"Soglia: {config.THRESHOLD:.6f}")
    print(f"{'descrizione':<42} {'asset piu vicino':<32} {'score':<6}  esito")
    print("\n".join(rows))

    lines = ["# Generato da generate --filter-missing", *missing]
    _write_atomic(Path(output_path), ("\n".join(lines) + "\n").encode("utf-8"))
    print(f"\nMancanti: {len(missing)} su {len(descriptions)}, gia' in cache: {cached}")
    print(f"Scritto  : {_display_path(output_path).as_posix()}")
    return missing


# --- 3. CLI


def _print_dry_run(text: str) -> None:
    """Stampa tutto cio' che la descrizione determina, senza generare nulla."""
    key = make_key(text)
    mode, meters = size_for(text)
    print(f"descrizione : {normalize_description(text)!a}")
    print(f"chiave      : {key}")
    print(f"prompt      : {build_prompt(text)!a}")
    print(f"seed        : {seed_from_key(key)}")
    print(f"dimensione  : {mode} {meters:g} m")
    print(f"forzato     : {'si, sempre TripoSR' if is_forced_generate(text) else 'no'}")
    print(f"forma       : {'lastra piatta, senza TripoSR' if flat_slab_for(text) else 'TripoSR'}")
    print(f"glb         : {_relative(generated_path(text)).as_posix()}")
    print(f"lavoro      : {_relative(work_dir(text)).as_posix()}")
    print()


def _run_orient_only(mesh_arg: str, out_arg: str) -> int:
    """Carica una mesh grezza, la orienta ed esporta .glb (senza scala ne' pivot)."""
    mesh_path, out_path = Path(mesh_arg), Path(out_arg)
    if out_path.suffix.lower() != ".glb":
        print(f"ERRORE il file di uscita deve finire con .glb: {out_arg!a}")
        return 1
    try:
        mesh = trimesh.load(mesh_path, force="mesh")
        if not isinstance(mesh, trimesh.Trimesh) or len(mesh.faces) == 0:
            raise ValueError("il file non contiene una mesh con facce")
        oriented = _orient(mesh)
        _write_atomic(out_path, oriented.export(file_type="glb"))
    except (OSError, ValueError) as exc:
        print(f"ERRORE {exc}")
        return 1
    print(f"orientata : {out_path}")
    print(f"estensioni: {oriented.extents.round(4).tolist()}  (x, y, z in metri/unita' del file)")
    return 0


def _run_from_mesh(mesh_arg: str, description: str) -> int:
    """Mesh grezza -> .glb normalizzato in assets_cache/triposr/ (sovrascrive)."""
    try:
        path, info = _from_raw_mesh_info(mesh_arg, description)
    except (OSError, ValueError) as exc:
        print(f"ERRORE {exc}")
        return 1
    print(f"glb       : {path.as_posix()}")
    print(f"misura    : {info['size_mode']} {info['size_m']:g} m")
    print(f"estensioni: {info['extents_m']}  (x, y, z in metri)")
    print(f"facce     : {info['faces']}")
    return 0


def _run_image_only(descriptions: list[str]) -> int:
    """Testo -> immagine -> sfondo rimosso: salva image.png e input.png.

    Prima tutte le immagini, poi lo sfondo: se la seconda fase non parte (TripoSR o
    rembg mancanti) le image.png restano comunque disponibili.
    """
    try:
        _require_cuda()
        pipe = _load_sd()
    except ImportError as exc:
        print(f"ERRORE modulo mancante: {exc} (pip install diffusers transformers accelerate)")
        return 1
    except (RuntimeError, OSError) as exc:
        print(f"ERRORE {exc}")
        return 1
    images, errors = _text_to_images(pipe, descriptions)
    for normalized in images:
        # un input.png di un run precedente non corrisponderebbe alla nuova immagine
        (work_dir(normalized) / "input.png").unlink(missing_ok=True)
        print(f"immagine  : {_display_path(work_dir(normalized) / 'image.png').as_posix()}")
    if not images:
        print(f"\nImmagini: 0 ok, {len(errors)} errori")
        return 1

    try:
        _add_tsr_path()
        session = _new_rembg_session()
    except Exception as exc:  # noqa: BLE001 - anche il download del modello puo' fallire
        print(f"ERRORE sfondo non rimosso: {type(exc).__name__}: {exc}")
        return 1

    prepared, failed = 0, len(errors)
    for normalized, image in images.items():
        target = work_dir(normalized) / "input.png"
        try:
            _preprocess(image, session, target)
        except Exception as exc:  # noqa: BLE001 - un errore per oggetto non ferma gli altri
            failed += 1
            print(f"ERRORE {normalized[:40]!a}: {type(exc).__name__}: {exc}")
            continue
        prepared += 1
        print(f"input     : {_display_path(target).as_posix()}")
    print(f"\nImmagini: {len(images)} ok, input: {prepared} ok, errori: {failed}")
    return 0 if prepared and not failed else 1


def _read_descriptions(path_arg: str) -> list[str]:
    """Una descrizione per riga; ignora le righe vuote e quelle che iniziano con #."""
    # utf-8-sig: toglie il BOM che Blocco note e PowerShell possono aggiungere
    lines = Path(path_arg).read_text(encoding="utf-8-sig").splitlines()
    return [line.strip() for line in lines
            if line.strip() and not line.strip().startswith("#")]


def _print_outcomes(results: dict) -> int:
    """Riepilogo di un batch; restituisce l'exit code."""
    failed = {name: out for name, out in results.items() if isinstance(out, Exception)}
    print()
    for name, exc in failed.items():
        print(f"ERRORE {name[:40]!a}: {type(exc).__name__}: {exc}")
    print(f"Totale: {len(results) - len(failed)} ok, {len(failed)} errori")
    return 0 if results and not failed else 1


def _run_generate(descriptions: list[str], force: bool, raw_only: bool) -> int:
    """Generazione completa (.glb) oppure solo mesh grezze (--raw-only)."""
    try:
        if raw_only:
            valid = dict.fromkeys(normalize_description(text) for text in descriptions)
            results = _run_pipeline(list(valid), normalize=False)
        else:
            results = generate_batch(descriptions, force=force)
    except Exception as exc:  # noqa: BLE001 - GPU/moduli mancanti o download fallito
        print(f"ERRORE {type(exc).__name__}: {exc}")
        return 1
    return _print_outcomes(results)


def _run_filter_missing(input_arg: str) -> int:
    """filter_missing con errori leggibili (senza traceback)."""
    try:
        filter_missing(Path(input_arg))
    except Exception as exc:  # noqa: BLE001 - file, pesi, indice o moduli mancanti
        print(f"ERRORE {type(exc).__name__}: {exc}")
        return 1
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Generazione di asset 3D con TripoSR (passo 10).")
    parser.add_argument("descrizioni", nargs="*", help="descrizioni in inglese")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true",
                      help="stampa chiave, prompt, seed, dimensione e percorsi senza generare nulla")
    mode.add_argument("--orient-only", nargs=2, metavar=("MESH", "OUT_GLB"),
                      help="orienta una mesh grezza (.ply/.obj/.glb) ed esporta .glb, senza scala/pivot")
    mode.add_argument("--from-mesh", metavar="MESH",
                      help="mesh grezza di TripoSR -> .glb normalizzato in assets_cache/triposr/ "
                           "(serve una descrizione)")
    mode.add_argument("--selftest", action="store_true",
                      help="controlli su orientamento, pulizia, scala e pivot (senza GPU)")
    mode.add_argument("--image-only", action="store_true",
                      help="testo -> immagine -> sfondo rimosso (serve GPU CUDA e TripoSR): "
                           "salva image.png e input.png")
    mode.add_argument("--raw-only", action="store_true",
                      help="testo -> mesh_raw.ply senza normalizzazione (serve GPU CUDA)")
    mode.add_argument("--filter-missing", nargs="?", metavar="FILE",
                      const=str(config.SCENE_OBJECTS_PATH),
                      help="scrive in missing_objects.txt le descrizioni sotto soglia "
                           "(default: scene_objects.txt)")
    parser.add_argument("--file", metavar="PATH",
                        help="file con una descrizione per riga (# per i commenti)")
    parser.add_argument("--force", action="store_true",
                        help="rigenera anche se il .glb e' gia' in cache")
    args = parser.parse_args(argv)

    if args.filter_missing is not None:
        if args.descrizioni or args.file or args.force:
            parser.error("--filter-missing non si usa con descrizioni, --file o --force")
        return _run_filter_missing(args.filter_missing)

    if args.force and (args.dry_run or args.orient_only or args.from_mesh
                       or args.selftest or args.image_only or args.raw_only):
        parser.error("--force vale solo per la generazione completa")
    if args.file:
        if args.orient_only or args.from_mesh or args.selftest:
            parser.error("--file non si usa con --orient-only, --from-mesh e --selftest")
        try:
            args.descrizioni += _read_descriptions(args.file)
        except (OSError, ValueError) as exc:          # ValueError: file non UTF-8
            print(f"ERRORE lettura di {args.file!a}: {exc}")
            return 1

    if args.selftest:
        if args.descrizioni:
            parser.error("--selftest non accetta descrizioni")
        return 0 if selftest() else 1

    if args.orient_only:
        if args.descrizioni:
            parser.error("--orient-only non accetta descrizioni")
        return _run_orient_only(*args.orient_only)

    if args.from_mesh:
        if len(args.descrizioni) != 1:
            parser.error("--from-mesh richiede esattamente una descrizione")
        return _run_from_mesh(args.from_mesh, args.descrizioni[0])

    if args.image_only:
        if not args.descrizioni:
            parser.error("--image-only richiede almeno una descrizione")
        return _run_image_only(args.descrizioni)

    if not args.descrizioni:
        parser.error("indica almeno una descrizione (come argomento o con --file)")
    if not args.dry_run:
        return _run_generate(args.descrizioni, args.force, args.raw_only)

    status = 0
    for text in args.descrizioni:
        try:
            _print_dry_run(text)
        except ValueError as exc:
            print(f"ERRORE {text[:40]!a}: {exc}\n")
            status = 1
    return status


if __name__ == "__main__":
    sys.exit(main())