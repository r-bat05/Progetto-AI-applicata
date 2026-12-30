"""Modulo 3 - Passo 10: backend GPU (SD-Turbo -> rembg -> TripoSR).

torch, diffusers, rembg, PIL e tsr si importano solo dentro le funzioni: il file
si puo' importare anche nell'ambiente uv senza GPU.

Non si lancia direttamente. Si usa solo se si vuole eseguire TripoSR in locale su PC
NVIDIA o pre-generare a mano su Colab (opzionale: senza GPU CUDA il progetto usa
automaticamente generate_cloud.py con HF_TOKEN in .env):
    uv run python -m src.asset_pipeline.generate "a bean bag"
"""
import gc
import importlib.metadata
import importlib.util
import io
import json
import sys
import time
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import trimesh

from src.asset_pipeline import config
from src.asset_pipeline.generate_common import (_display_path, _write_atomic, build_prompt,
                                                generated_path, make_key,
                                                normalize_description, seed_from_key,
                                                work_dir)
from src.asset_pipeline.helper_generate.generate_mesh import normalize_mesh
if TYPE_CHECKING:  # solo per i tipi: PIL non si importa a livello di modulo
    from PIL import Image


# --- GPU e memoria


def _require_cuda() -> None:
    """RuntimeError con messaggio chiaro se manca torch o la GPU CUDA."""
    try:
        import torch
    except ImportError as exc:
        raise RuntimeError("torch non e' installato: usa generate_cloud.py con HF_TOKEN in .env "
                           "oppure pre-genera a mano su Colab/PC NVIDIA con --file"
                           ) from exc
    if not torch.cuda.is_available():
        raise RuntimeError("TripoSR locale richiede una GPU CUDA (altrimenti il fallback cloud usa HF_TOKEN, "
                           "oppure puoi pre-generare a mano con --file su Colab)")


def _require_backend() -> None:
    """RuntimeError se manca qualcosa per generare: GPU, moduli, repo TripoSR.

    Si controlla tutto PRIMA di caricare i modelli, per non scoprirlo dopo minuti.
    """
    _require_cuda()
    modules = ("diffusers", "transformers", "huggingface_hub", "rembg", "onnxruntime",
               "omegaconf", "einops", "imageio", "torchmcubes")
    missing = [name for name in modules if importlib.util.find_spec(name) is None]
    if missing:
        raise RuntimeError(f"moduli mancanti: {', '.join(missing)} "
                           "(vedi le celle di installazione per Colab)")
    # TripoSR carica i pesi con load_state_dict: da transformers 5 i layer del ViT
    # hanno altri nomi e il caricamento fallirebbe
    version = importlib.metadata.version("transformers")
    if int(version.split(".")[0]) >= 5:
        raise RuntimeError(f"transformers {version} non e' compatibile con TripoSR: "
                           'pip install "transformers<5" "diffusers<0.40" "huggingface-hub<1.0"')
    _add_tsr_path()


def _detach(exc: Exception) -> Exception:
    """Stacca traceback ed eccezioni concatenate da un errore che verra' conservato.

    Il traceback tiene vivi i frame, e quindi i tensori sulla GPU che referenziano:
    senza questo, dopo un OutOfMemoryError la memoria non si libera.
    """
    exc.__context__ = None
    exc.__cause__ = None
    return exc.with_traceback(None)


def _free_gpu() -> None:
    """Restituisce la memoria GPU non piu' usata.

    I riferimenti ai modelli vanno azzerati PRIMA dal chiamante (del / None).
    """
    gc.collect()
    import torch

    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()


def _log_vram(label: str) -> None:
    """Stampa la VRAM occupata dai tensori di PyTorch."""
    import torch

    if torch.cuda.is_available():
        print(f"VRAM      : {torch.cuda.memory_allocated() / 1024**3:.2f} GB ({label})")


# --- Testo -> immagine (SD-Turbo)


def _load_sd():
    """Carica SD-Turbo in fp16 sulla GPU (da chiamare una volta per batch)."""
    import torch
    from diffusers import AutoPipelineForText2Image

    pipe = AutoPipelineForText2Image.from_pretrained(
        config.SD_MODEL_ID, torch_dtype=torch.float16, variant="fp16")
    pipe = pipe.to("cuda")
    pipe.set_progress_bar_config(disable=True)
    return pipe


def _save_image(image: "Image.Image", path: Path) -> None:
    """Salva un'immagine PNG in modo atomico (riusa _write_atomic)."""
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    _write_atomic(path, buffer.getvalue())


def _text_to_images(pipe, descriptions, timings: dict[str, float] | None = None
                    ) -> tuple[dict[str, "Image.Image"], dict[str, Exception]]:
    """Descrizioni -> immagini con SD-Turbo; salva work_dir/image.png per ciascuna.

    Seed deterministico dalla chiave. Un'immagine fallita non ferma le altre: l'errore
    viene stampato e raccolto. Restituisce (immagini, errori), entrambi indicizzati
    dalla descrizione normalizzata (o dal testo originale se non e' normalizzabile).
    Se timings e' dato, ci scrive i secondi impiegati per ogni immagine.
    """
    import torch

    images: dict[str, "Image.Image"] = {}
    errors: dict[str, Exception] = {}
    for text in dict.fromkeys(descriptions):          # senza duplicati, ordine mantenuto
        label = str(text)
        out_of_memory = False
        try:
            normalized = normalize_description(text)
            label = normalized
            if normalized in images:                  # duplicato dopo la normalizzazione
                continue
            seed = seed_from_key(make_key(normalized))
            generator = torch.Generator("cuda").manual_seed(seed)
            start = time.perf_counter()
            image = pipe(prompt=build_prompt(normalized),
                         num_inference_steps=config.SD_STEPS,
                         guidance_scale=config.SD_GUIDANCE,
                         height=config.SD_IMAGE_SIZE,
                         width=config.SD_IMAGE_SIZE,
                         generator=generator).images[0]
            if timings is not None:
                timings[normalized] = time.perf_counter() - start
            _save_image(image, work_dir(normalized) / "image.png")
            images[normalized] = image
        except Exception as exc:  # noqa: BLE001 - un errore per oggetto non ferma il batch
            out_of_memory = isinstance(exc, torch.cuda.OutOfMemoryError)
            print(f"ERRORE {label[:40]!a}: {type(exc).__name__}: {exc}")
            errors[label] = _detach(exc)
        if out_of_memory:        # fuori dall'except: qui il traceback non esiste piu'
            _free_gpu()
    return images, errors


# --- Rimozione dello sfondo (rembg)


def _add_tsr_path() -> None:
    """Rende importabile il pacchetto tsr della repo TripoSR (aggiunto una sola volta)."""
    root = config.TRIPOSR_DIR.resolve()
    if not (root / "tsr").is_dir():
        raise RuntimeError(f"TripoSR non trovato in {root.as_posix()!a}: clona TripoSR in "
                           "third_party/TripoSR (o imposta la variabile TRIPOSR_DIR)")
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))


def _new_rembg_session():
    """Sessione rembg: da creare una volta per batch (al primo uso scarica il modello).

    I moduli si controllano prima dell'import: senza onnxruntime alcune versioni di
    rembg chiudono il processo invece di sollevare ImportError.
    """
    missing = [name for name in ("rembg", "onnxruntime")
               if importlib.util.find_spec(name) is None]
    if missing:
        raise RuntimeError(f"moduli mancanti: {', '.join(missing)} "
                           "(pip install rembg onnxruntime)")
    import rembg

    return rembg.new_session(config.REMBG_MODEL_ID)


def _preprocess(image: "Image.Image", rembg_session,
                out_path: Path | None = None) -> "Image.Image":
    """Immagine di SD-Turbo -> input di TripoSR (stessi passaggi di run.py).

    Rimuove lo sfondo, inquadra l'oggetto con TRIPOSR_FOREGROUND_RATIO e compone su
    grigio 0.5. Se out_path e' dato salva il PNG. ValueError se rembg non trova nulla.
    """
    _add_tsr_path()
    from PIL import Image
    from tsr.utils import remove_background, resize_foreground

    # convert("RGB") scarta un eventuale alpha: lo sfondo viene sempre ricalcolato
    cutout = remove_background(image.convert("RGB"), rembg_session).convert("RGBA")
    box = cutout.getchannel("A").getbbox()
    if box is None or box[2] - box[0] < 2 or box[3] - box[1] < 2:
        raise ValueError("rembg non ha trovato l'oggetto (nessun primo piano)")
    framed = resize_foreground(cutout, config.TRIPOSR_FOREGROUND_RATIO)

    rgba = np.asarray(framed, dtype=np.float32) / 255.0
    alpha = rgba[:, :, 3:4]
    rgb = rgba[:, :, :3] * alpha + (1.0 - alpha) * 0.5
    result = Image.fromarray((rgb * 255.0).astype(np.uint8))
    if out_path is not None:
        _save_image(result, out_path)
    return result


# --- Immagine -> mesh (TripoSR)


def _load_triposr():
    """Carica TripoSR sulla GPU (da chiamare una volta per batch)."""
    _add_tsr_path()
    from tsr.system import TSR

    model = TSR.from_pretrained(config.TRIPOSR_MODEL_ID,
                                config_name="config.yaml", weight_name="model.ckpt")
    model.renderer.set_chunk_size(config.TRIPOSR_CHUNK_SIZE)
    model.to("cuda")
    model.eval()
    return model


def _image_to_mesh(model, image: "Image.Image") -> trimesh.Trimesh:
    """Immagine preparata -> mesh grezza (sistema TripoSR) con colori per vertice."""
    import torch

    with torch.no_grad():
        scene_codes = model([image], device="cuda")
        mesh = model.extract_mesh(scene_codes, True,     # True = colori per vertice
                                  resolution=config.TRIPOSR_MC_RESOLUTION)[0]
    if len(mesh.faces) == 0:
        raise ValueError("TripoSR ha prodotto una mesh vuota")
    return mesh


# --- Pipeline a due fasi


def _write_meta(folder: Path, meta: dict) -> None:
    """Salva meta.json (parametri e tempi della generazione) nella cartella di lavoro."""
    _write_atomic(folder / "meta.json", json.dumps(meta, indent=2).encode("utf-8"))


def _run_pipeline(descriptions: list[str], normalize: bool = True
                  ) -> dict[str, Path | Exception]:
    """Esegue le due fasi su descrizioni gia' normalizzate e senza duplicati.

    Fase 1: tutte le immagini con SD-Turbo, poi il modello viene scaricato dalla GPU.
    Fase 2: rembg -> TripoSR -> (se normalize) .glb; con normalize=False si ferma a
    mesh_raw.ply. Gli errori del singolo oggetto finiscono nel risultato; quelli di
    caricamento dei modelli si propagano, perche' riguardano tutto il batch.
    """
    _require_backend()
    import torch

    results: dict[str, Path | Exception] = {}
    image_times: dict[str, float] = {}

    # Fase 1: testo -> immagine
    _log_vram("prima di SD-Turbo")
    pipe = _load_sd()
    _log_vram("SD-Turbo caricato")
    images, image_errors = _text_to_images(pipe, descriptions, image_times)
    results.update(image_errors)
    del pipe
    _free_gpu()
    _log_vram("SD-Turbo scaricato")
    if not images:
        return results

    # gli intermedi di un run precedente non corrispondono alla nuova immagine
    for normalized in images:
        for name in ("input.png", "mesh_raw.ply", "meta.json"):
            (work_dir(normalized) / name).unlink(missing_ok=True)

    # Fase 2: immagine -> mesh -> .glb
    session = _new_rembg_session()
    model = _load_triposr()
    _log_vram("TripoSR caricato")
    for normalized, image in images.items():
        folder = work_dir(normalized)
        out_of_memory = False
        try:
            torch.cuda.reset_peak_memory_stats()
            start = time.perf_counter()
            prepared = _preprocess(image, session, folder / "input.png")
            rembg_done = time.perf_counter()
            mesh = _image_to_mesh(model, prepared)
            mesh_done = time.perf_counter()
            raw_path = folder / "mesh_raw.ply"
            _write_atomic(raw_path, mesh.export(file_type="ply"))

            key = make_key(normalized)
            meta = {
                "description": normalized,
                "prompt": build_prompt(normalized),
                "seed": seed_from_key(key),
                "t_image_s": round(image_times[normalized], 3),
                "t_rembg_s": round(rembg_done - start, 3),
                "t_triposr_s": round(mesh_done - rembg_done, 3),
                "vram_peak_gb": round(torch.cuda.max_memory_allocated() / 1024**3, 3),
                "raw_faces": int(len(mesh.faces)),
            }
            output = raw_path
            if normalize:
                output = generated_path(normalized)
                before = time.perf_counter()
                meta.update(normalize_mesh(mesh, normalized, output))
                meta["t_normalize_s"] = round(time.perf_counter() - before, 3)
            _write_meta(folder, meta)
            results[normalized] = _display_path(output)
            print(f"generato  : {_display_path(output).as_posix()} "
                  f"(TripoSR {meta['t_triposr_s']:.1f} s, picco {meta['vram_peak_gb']:.2f} GB)")
        except Exception as exc:  # noqa: BLE001 - un errore per oggetto non ferma il batch
            out_of_memory = isinstance(exc, torch.cuda.OutOfMemoryError)
            print(f"ERRORE {normalized[:40]!a}: {type(exc).__name__}: {exc}")
            results[normalized] = _detach(exc)
        if out_of_memory:
            _free_gpu()

    del model
    _free_gpu()
    _log_vram("TripoSR scaricato")
    return results
