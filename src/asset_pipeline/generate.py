"""Modulo 3 - Passo 10: generazione di asset con TripoSR (testo -> immagine -> mesh -> .glb).

Il file ha due anime:
- CPU (ambiente uv, Windows): chiavi, percorsi, scala e pivot della mesh, selftest,
  lettura della cache. Non importa nulla di pesante.
- GPU (Colab T4 o PC NVIDIA): SD-Turbo -> rembg -> TripoSR. I moduli pesanti
  (torch, diffusers, rembg, tsr) si importano solo dentro le funzioni.

Output finale:  assets_cache/triposr/<chiave>.glb
Intermedi:      data/asset_pipeline/generated/<chiave>/

Uso (dalla radice del repository):
    uv run python -m src.asset_pipeline.generate --dry-run "a wooden desk lamp" "The Bean Bag"
    uv run python -m src.asset_pipeline.generate --orient-only mesh_grezza.ply prova_orient.glb
    uv run python -m src.asset_pipeline.generate --from-mesh mesh_grezza.ply "a bean bag"
    uv run python -m src.asset_pipeline.generate --selftest
    uv run python -m src.asset_pipeline.generate --image-only "a bean bag"   (GPU: Colab)
    uv run python -m src.asset_pipeline.generate --raw-only "a bean bag"     (GPU: Colab)
    uv run python -m src.asset_pipeline.generate "a bean bag" "a ceramic mug"
    uv run python -m src.asset_pipeline.generate --file oggetti.txt --force

La generazione vera richiede una GPU; un asset gia' in cache si ottiene anche senza.
"""
import argparse
import gc
import hashlib
import importlib.metadata
import importlib.util
import io
import json
import os
import re
import sys
import tempfile
import time
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import trimesh

from src.asset_pipeline import config
if TYPE_CHECKING:  # solo per i tipi: PIL non si importa a livello di modulo
    from PIL import Image

MAX_DESCRIPTION_CHARS = 200
_SLUG_CHARS = 40

# Matrice 4x4 TripoSR (Z-up) -> glTF (Y-up): (x, y, z) -> (-y, z, -x).
# Equivale a to_gradio_3d_orientation di TripoSR (rot. -90 gradi su X, poi +90 su Y).
_TSR_TO_GLTF = np.array([[0.0, -1.0, 0.0, 0.0],
                         [0.0, 0.0, 1.0, 0.0],
                         [-1.0, 0.0, 0.0, 0.0],
                         [0.0, 0.0, 0.0, 1.0]])


# --- 1. Chiavi, percorsi, prompt

def normalize_description(text: str) -> str:
    """Descrizione normalizzata: minuscola, spazi ripuliti.

    ValueError se e' vuota o supera MAX_DESCRIPTION_CHARS.
    """
    if not isinstance(text, str):
        raise ValueError("la descrizione deve essere una stringa")
    normalized = " ".join(text.lower().split())
    if not normalized:
        raise ValueError("descrizione vuota")
    if len(normalized) > MAX_DESCRIPTION_CHARS:
        raise ValueError(f"descrizione troppo lunga ({len(normalized)} caratteri, "
                         f"massimo {MAX_DESCRIPTION_CHARS})")
    return normalized


def _strip_article(text: str) -> str:
    """Toglie l'articolo iniziale ("a ", "an ", "the "): evita "a single a desk"."""
    return re.sub(r"^(?:a|an|the)\s+", "", text)


def make_key(description: str) -> str:
    """Chiave stabile: <slug>_<sha1[:8]> della descrizione normalizzata."""
    normalized = normalize_description(description)
    digest = hashlib.sha1(normalized.encode("utf-8")).hexdigest()
    slug = re.sub(r"[^a-z0-9]+", "_", normalized).strip("_")[:_SLUG_CHARS].strip("_")
    return f"{slug or 'object'}_{digest[:8]}"


def generated_path(description: str) -> Path:
    """Percorso assoluto del .glb pronto (esiste solo dopo la generazione)."""
    return config.GENERATED_GLB_DIR / f"{make_key(description)}.glb"


def work_dir(description: str) -> Path:
    """Cartella assoluta dei file intermedi (image.png, mesh_raw.ply, meta.json)."""
    return config.GENERATED_WORK_DIR / make_key(description)


def build_prompt(description: str) -> str:
    """Prompt per il generatore di immagini, dalla descrizione senza articolo."""
    subject = _strip_article(normalize_description(description))
    return config.GEN_PROMPT_TEMPLATE.format(description=subject)


def seed_from_key(key: str) -> int:
    """Seed deterministico: gli 8 caratteri hex finali della chiave (lo sha1)."""
    return int(key[-8:], 16)


def _relative(path: Path) -> Path:
    """Percorso relativo alla radice del repository (come vuole contracts.py)."""
    return Path(path).resolve().relative_to(config.REPO_ROOT)


def _write_atomic(path: Path, data: bytes) -> None:
    """Scrive in un file temporaneo nella stessa cartella e poi lo rinomina.

    Mai un file a meta' con il nome finale. Crea le cartelle mancanti.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=path.name + ".", suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
        os.replace(tmp_name, path)
    except BaseException:
        Path(tmp_name).unlink(missing_ok=True)
        raise


# --- 2. Dimensioni tipiche

def size_for(description: str) -> tuple[str, float]:
    """Misura obiettivo (modo, metri) dalla tabella config.TYPICAL_SIZE_M.

    Cerca ogni parola chiave (anche al plurale: +s / +es) come parola intera nella
    descrizione normalizzata; vince la chiave piu' lunga ("side table" batte "table").
    Nessuna corrispondenza -> config.DEFAULT_SIZE_M.
    """
    normalized = normalize_description(description)
    for key in sorted(config.TYPICAL_SIZE_M, key=len, reverse=True):
        if re.search(rf"\b{re.escape(key)}(?:s|es)?\b", normalized):
            return config.TYPICAL_SIZE_M[key]
    return config.DEFAULT_SIZE_M


# --- 3. Normalizzazione della mesh (solo CPU)

def _orient(mesh: trimesh.Trimesh) -> trimesh.Trimesh:
    """Copia della mesh dal sistema di TripoSR (Z-up) a quello glTF (Y-up, fronte +Z).

    Dopo la matrice applica TRIPOSR_YAW_DEG gradi attorno a Y (saltata se 0).
    Non modifica l'oggetto in ingresso.
    """
    oriented = mesh.copy()
    oriented.apply_transform(_TSR_TO_GLTF)
    if config.TRIPOSR_YAW_DEG:
        yaw = trimesh.transformations.rotation_matrix(
            np.deg2rad(config.TRIPOSR_YAW_DEG), [0.0, 1.0, 0.0])
        oriented.apply_transform(yaw)
    return oriented


def _vertex_components(edges: np.ndarray, n_vertices: int) -> np.ndarray:
    """Etichetta di componente connessa per ogni vertice (solo numpy, senza scipy).

    Propagazione del minimo con "pointer jumping": ogni etichetta e' l'indice del
    vertice piu' basso del proprio componente. Termina perche' le etichette
    possono solo diminuire.
    """
    labels = np.arange(n_vertices)
    if len(edges) == 0:
        return labels
    a, b = edges[:, 0], edges[:, 1]
    while True:
        low = np.minimum(labels[a], labels[b])
        new = labels.copy()
        np.minimum.at(new, labels[a], low)
        np.minimum.at(new, labels[b], low)
        while True:                      # appiattisce le catene di etichette
            jumped = new[new]
            if np.array_equal(jumped, new):
                break
            new = jumped
        if np.array_equal(new, labels):
            return labels
        labels = new


def _clean(mesh: trimesh.Trimesh) -> trimesh.Trimesh:
    """Toglie i frammenti staccati, tenendo i colori per vertice.

    Un componente connesso resta se ha almeno MESH_MIN_COMPONENT_RATIO x le facce
    del componente piu' grande. ValueError se non resta geometria.
    """
    faces = np.asarray(mesh.faces)
    if len(faces) == 0:
        raise ValueError("mesh senza facce")
    edges = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    labels = _vertex_components(edges, len(mesh.vertices))
    face_labels = labels[faces[:, 0]]            # i tre vertici di una faccia sono nello stesso componente
    sizes = np.bincount(face_labels, minlength=len(mesh.vertices))
    keep = sizes >= config.MESH_MIN_COMPONENT_RATIO * sizes.max()
    face_mask = keep[face_labels]

    cleaned = mesh.copy()
    cleaned.update_faces(face_mask)
    cleaned.remove_unreferenced_vertices()
    if len(cleaned.faces) == 0 or len(cleaned.vertices) == 0:
        raise ValueError("nessuna geometria dopo la pulizia")
    return cleaned


def _scale_to_target(mesh: trimesh.Trimesh,
                     description: str) -> tuple[trimesh.Trimesh, tuple[str, float]]:
    """Scala uniforme: altezza (estensione Y) o lato piu' lungo = metri della tabella.

    Da chiamare DOPO _orient (l'altezza e' l'asse Y). Restituisce (mesh, (modo, metri)).
    """
    mode, meters = size_for(description)
    if mode not in ("height", "longest"):
        raise ValueError(f"modo di misura sconosciuto: {mode!r}")
    extents = np.asarray(mesh.extents, dtype=float)
    measure = float(extents[1]) if mode == "height" else float(extents.max())
    if measure < 1e-6:
        raise ValueError(f"mesh degenere: {mode} = {measure:g}")
    scaled = mesh.copy()
    scaled.apply_scale(meters / measure)
    return scaled, (mode, meters)


def _pivot(mesh: trimesh.Trimesh) -> trimesh.Trimesh:
    """Copia con la base a Y=0 e il centro della base su X=Z=0 (formula di convert.py)."""
    pivoted = mesh.copy()
    (min_x, min_y, min_z), (max_x, _, max_z) = pivoted.bounds
    pivoted.apply_translation((-(min_x + max_x) / 2, -min_y, -(min_z + max_z) / 2))
    return pivoted


def _measure(extents, mode: str) -> float:
    """Misura di riferimento delle estensioni: altezza (Y) o lato piu' lungo."""
    extents = np.asarray(extents, dtype=float)
    return float(extents[1]) if mode == "height" else float(extents.max())


def _scene_bounds(data: bytes) -> np.ndarray:
    """Riapre un .glb in memoria e restituisce i limiti [[min x,y,z], [max x,y,z]]."""
    scene = trimesh.load(io.BytesIO(data), file_type="glb", force="scene")
    bounds = scene.bounds
    if bounds is None:
        raise ValueError("il .glb non contiene geometria")
    bounds = np.asarray(bounds, dtype=float)
    if not np.all(np.isfinite(bounds)):
        raise ValueError("il .glb contiene coordinate non valide")
    return bounds


def _check_glb(data: bytes, expected: tuple[str, float]) -> None:
    """Riapre il .glb e verifica pivot e misura. ValueError se qualcosa non torna.

    expected = (modo, metri). Tolleranze: GEN_PIVOT_TOLERANCE_M (metri) per base e
    centro, GEN_SIZE_TOLERANCE (relativa) per la misura.
    """
    low, high = _scene_bounds(data)
    tol = config.GEN_PIVOT_TOLERANCE_M
    base = float(low[1])
    center_x = float((low[0] + high[0]) / 2)
    center_z = float((low[2] + high[2]) / 2)
    if abs(base) > tol:
        raise ValueError(f"base a Y={base:g} m, attesa 0")
    if abs(center_x) > tol or abs(center_z) > tol:
        raise ValueError(f"centro non sull'origine: X={center_x:g}, Z={center_z:g}")
    mode, meters = expected
    measure = _measure(high - low, mode)
    if abs(measure - meters) > config.GEN_SIZE_TOLERANCE * meters:
        raise ValueError(f"{mode} = {measure:g} m, attesa {meters:g} m")


def normalize_mesh(mesh: trimesh.Trimesh, description: str, out_path: Path) -> dict:
    """Mesh grezza di TripoSR -> .glb pronto (metri, Y-up, base a Y=0, centrata).

    Ordine fisso: _clean -> _orient -> _scale_to_target -> _pivot -> export.
    Il .glb viene prima esportato in memoria e controllato: se il controllo
    fallisce (ValueError) non viene scritto nulla. Sovrascrive out_path.
    Restituisce {"size_mode", "size_m", "extents_m", "faces"}.
    """
    if not isinstance(mesh, trimesh.Trimesh):
        raise ValueError("serve una trimesh.Trimesh")
    cleaned = _clean(mesh)
    oriented = _orient(cleaned)
    scaled, target = _scale_to_target(oriented, description)
    final = _pivot(scaled)
    data = final.export(file_type="glb")
    _check_glb(data, target)
    _write_atomic(Path(out_path), data)
    return {
        "size_mode": target[0],
        "size_m": float(target[1]),
        "extents_m": [round(float(v), 6) for v in final.extents],
        "faces": int(len(final.faces)),
    }


def _load_raw_mesh(mesh_path) -> trimesh.Trimesh:
    """Carica una mesh grezza (.ply/.obj/.glb) come unica Trimesh con facce."""
    mesh = trimesh.load(Path(mesh_path), force="mesh")
    if not isinstance(mesh, trimesh.Trimesh) or len(mesh.faces) == 0:
        raise ValueError("il file non contiene una mesh con facce")
    return mesh


def _display_path(path: Path) -> Path:
    """Relativo alla radice se il file e' nel repository, altrimenti assoluto."""
    resolved = Path(path).resolve()
    try:
        return resolved.relative_to(config.REPO_ROOT)
    except ValueError:
        return resolved


def _from_raw_mesh_info(mesh_path, description: str,
                        out_path: Path | None = None) -> tuple[Path, dict]:
    """Come from_raw_mesh, ma restituisce anche il dizionario di normalize_mesh."""
    target = Path(out_path) if out_path is not None else generated_path(description)
    info = normalize_mesh(_load_raw_mesh(mesh_path), description, target)
    return _display_path(target), info


def from_raw_mesh(mesh_path, description: str, out_path: Path | None = None) -> Path:
    """Mesh grezza (.ply/.obj/.glb, sistema TripoSR) -> .glb normalizzato.

    out_path di default: generated_path(description) (sovrascrive se esiste).
    Restituisce il percorso relativo alla radice (assoluto solo se out_path e'
    fuori dal repository).
    """
    return _from_raw_mesh_info(mesh_path, description, out_path)[0]


# --- 4. Backend GPU: SD-Turbo, rembg, TripoSR
def _require_cuda() -> None:
    """RuntimeError con messaggio chiaro se manca torch o la GPU CUDA."""
    try:
        import torch
    except ImportError as exc:
        raise RuntimeError("torch non e' installato: la generazione si fa su Colab o su un PC "
                           "NVIDIA con un ambiente separato (pre-genera con --file su Colab)"
                           ) from exc
    if not torch.cuda.is_available():
        raise RuntimeError("TripoSR richiede una GPU CUDA: pre-genera con --file su Colab")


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


# --- 5. API: from_text, generate_batch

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
    if pending:
        results.update(_run_pipeline(pending))
    return results


def from_text(description: str, force: bool = False) -> Path:
    """Descrizione -> percorso relativo del .glb (come convert.from_polyhaven).

    Se il .glb e' in cache (e non force) risponde senza importare torch. Altrimenti
    genera, e in caso di problemi solleva un'eccezione: il mock e' compito di
    resolve_asset (passo 11).
    """
    normalized = normalize_description(description)
    target = generated_path(normalized)
    if target.is_file() and not force:
        return _display_path(target)
    outcome = generate_batch([normalized], force=force)[normalized]
    if isinstance(outcome, Exception):
        raise outcome
    return outcome


# --- 6. Strumenti: selftest, filter-missing

# Estensioni (x, y, z) del corpo della mesh sintetica, senza il frammento
_SYNTH_BODY_EXTENTS = (0.4, 0.7, 1.2)

def _synthetic_raw_mesh() -> tuple[trimesh.Trimesh, int]:
    """Mesh sintetica nel sistema TripoSR (Z-up): asimmetrica, fuori dall'origine.

    Corpo: parallelepipedo 0.4 x 0.7 x 1.2 (x, y, z), suddiviso 4 volte (3072 facce),
    centrato in (5, -3, 2). Piu' un cubetto staccato di 12 facce (0,4% del corpo,
    sotto la soglia MESH_MIN_COMPONENT_RATIO) che _clean deve eliminare.
    Restituisce (mesh, facce del corpo).
    """
    body = trimesh.creation.box(extents=_SYNTH_BODY_EXTENTS)
    for _ in range(4):
        body = body.subdivide()
    body.apply_translation((5.0, -3.0, 2.0))
    fragment = trimesh.creation.box(extents=(0.02, 0.02, 0.02))
    fragment.apply_translation((9.0, 8.0, 7.0))
    return trimesh.util.concatenate([body, fragment]), int(len(body.faces))


def selftest() -> bool:
    """Controlli senza GPU su orientamento, pulizia, scala, pivot ed export.

    Scrive solo in una cartella temporanea. Restituisce True se tutto e' OK.
    """
    results: list[bool] = []

    def check(label: str, ok: bool, detail: str = "") -> None:
        results.append(bool(ok))
        suffix = f"  [{detail}]" if detail else ""
        print(f"{'OK    ' if ok else 'ERRORE'} {label}{suffix}")

    try:
        raw, body_faces = _synthetic_raw_mesh()
        raw_extents = np.asarray(raw.extents, dtype=float)       # x, y, z grezzi
        bounds_before = np.array(raw.bounds)
        description = "a desk lamp"

        # Orientamento
        oriented = _orient(raw)
        o_ext = np.asarray(oriented.extents, dtype=float)
        check("orientamento: estensione Y = estensione Z grezza",
              np.isclose(o_ext[1], raw_extents[2], atol=1e-9),
              f"{o_ext[1]:.4f} vs {raw_extents[2]:.4f}")
        if config.TRIPOSR_YAW_DEG == 0:
            check("orientamento: X = Y grezza, Z = X grezza",
                  np.allclose(o_ext, [raw_extents[1], raw_extents[2], raw_extents[0]], atol=1e-9),
                  f"{o_ext.round(4).tolist()}")
        else:
            print("SALTATO orientamento X/Z: TRIPOSR_YAW_DEG diverso da 0")
        check("orientamento: mesh in ingresso non modificata",
              np.allclose(raw.bounds, bounds_before))

        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            out = Path(tmp) / "selftest.glb"
            info = normalize_mesh(raw, description, out)
            data = out.read_bytes()
            low, high = _scene_bounds(data)
            extents = high - low

            # Scala
            mode, meters = size_for(description)
            check(f"misura finale = tabella ({mode} {meters:g} m)",
                  abs(_measure(extents, mode) - meters) < 1e-4,
                  f"{_measure(extents, mode):.5f}")
            # Pivot
            check("base a Y=0", abs(low[1]) < 1e-4, f"{low[1]:.6f}")
            check("centro X/Z = 0",
                  abs((low[0] + high[0]) / 2) < 1e-4 and abs((low[2] + high[2]) / 2) < 1e-4,
                  f"{(low[0] + high[0]) / 2:.6f}, {(low[2] + high[2]) / 2:.6f}")
            # Pulizia
            check("frammento staccato rimosso", info["faces"] == body_faces,
                  f"facce {info['faces']} vs corpo {body_faces}")
            # Estensioni complete del .glb riaperto
            # Attese calcolate sul corpo: il frammento e' stato tolto da _clean
            body = np.asarray(_SYNTH_BODY_EXTENTS, dtype=float)
            measure_body = float(body[2]) if mode == "height" else float(body.max())
            expected = np.array([body[1], body[2], body[0]]) * (meters / measure_body)
            axes = slice(None) if config.TRIPOSR_YAW_DEG == 0 else slice(1, 2)
            check(".glb riaperto: estensioni attese",
                  np.allclose(extents[axes], expected[axes], atol=1e-4),
                  f"{extents.round(4).tolist()} vs {expected.round(4).tolist()}")
            # Determinismo / sovrascrittura
            normalize_mesh(raw, description, out)
            check("secondo run (sovrascrittura) identico", out.read_bytes() == data)

            # Modo "longest"
            rug_mode, rug_m = size_for("a wool rug")
            out_rug = Path(tmp) / "selftest_rug.glb"
            normalize_mesh(raw, "a wool rug", out_rug)
            low_r, high_r = _scene_bounds(out_rug.read_bytes())
            check(f"misura finale = tabella (rug: {rug_mode} {rug_m:g} m)",
                  abs(_measure(high_r - low_r, rug_mode) - rug_m) < 1e-4,
                  f"{_measure(high_r - low_r, rug_mode):.5f}")

        # Il controllo deve rifiutare un .glb non centrato
        scaled, target = _scale_to_target(_orient(_clean(raw)), description)
        try:
            _check_glb(scaled.export(file_type="glb"), target)
            rejected = False
        except ValueError:
            rejected = True
        check("_check_glb rifiuta un pivot sbagliato", rejected)

        # size_for
        cases = [("floor lamp", config.TYPICAL_SIZE_M["floor lamp"]),
                 ("a side table", config.TYPICAL_SIZE_M["side table"]),
                 ("a wool rug", config.TYPICAL_SIZE_M["rug"]),
                 ("a strange gadget", config.DEFAULT_SIZE_M)]
        for text, wanted in cases:
            got = size_for(text)
            check(f"size_for({text!a})", got == wanted, f"{got[0]} {got[1]:g}")
    except Exception as exc:  # errore imprevisto: il selftest fallisce, non crasha
        print(f"ERRORE imprevisto: {type(exc).__name__}: {exc}")
        return False

    errors = results.count(False)
    print(f"\nSelftest: {len(results)} controlli, {errors} errori")
    return errors == 0


# --- 7. CLI

def _print_dry_run(text: str) -> None:
    """Stampa tutto cio' che la descrizione determina, senza generare nulla."""
    key = make_key(text)
    mode, meters = size_for(text)
    print(f"descrizione : {normalize_description(text)!a}")
    print(f"chiave      : {key}")
    print(f"prompt      : {build_prompt(text)!a}")
    print(f"seed        : {seed_from_key(key)}")
    print(f"dimensione  : {mode} {meters:g} m")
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
    parser.add_argument("--file", metavar="PATH",
                        help="file con una descrizione per riga (# per i commenti)")
    parser.add_argument("--force", action="store_true",
                        help="rigenera anche se il .glb e' gia' in cache")
    args = parser.parse_args(argv)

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