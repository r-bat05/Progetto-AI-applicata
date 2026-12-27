# Report operativo - Passo 10: generazione con TripoSR (`generate.py`)

Uso: allegarlo nelle chat di esecuzione. Un blocco (A-D) per chat; dentro un blocco, un punto alla volta.

## 0. Regole di esecuzione (ogni chat)

- Se il link della repo non e' nel messaggio: chiederlo e non eseguire nulla.
- Repo: https://github.com/r-bat05/Progetto-AI-applicata, branch `modulo_3__asset_pipeline`. Se non accessibile: fermarsi e segnalarlo.
- Prima di scrivere codice: chiedere "mandare struttura cartelle del progetto con ls -r, in modo da scriverlo perfettamente." (se non allegato nella chat). Poi chiedere i file aggiornati.
- Consegna: file intero se le modifiche sono sostanziali, altrimenti spezzoni con posizione precisa (dopo quale riga/funzione). Stessi nomi dei file esistenti.
- Stile del repo: docstring di modulo in italiano con "Uso (dalla radice del repository)", `from src.asset_pipeline import config`, import assoluti, `uv run python -m src.asset_pipeline.<modulo>`, apostrofo come `e'` nelle stringhe (console Windows), nessun carattere non ASCII nei `print`.
- Per OGNI punto: oltre al codice completo, consegnare la **soluzione temporanea** indicata, cosi' se la chat si interrompe il punto e' gia' utilizzabile.
- Non modificare: `src/contracts.py`, `src/interfaces.py`, `src/llm_client.py`, `pyproject.toml`, `convert.py`, cartelle degli altri moduli.
- I moduli `generate*.py` NON devono importare: `contracts`, `api`, `retrieve`, `download`, `convert`, `torch`, `diffusers`, `rembg`, `tsr` a livello di modulo (solo dentro le funzioni). Top-level ammessi: stdlib, `numpy`, `trimesh`, `config` e gli altri `generate_*`. Gli helper non importano mai `generate.py`.

## 1. Stato di partenza (da `ls -r`)

- Windows, PowerShell, Python 3.11 (pycache `cpython-311`), uv.
- Radice: `C:\Users\ricca\Desktop\Progetto-AI-applicata`.
- `src/asset_pipeline/`: `__init__.py` (25 B), `api.py` (stub), `config.py`, `convert.py`, `dataset.py`, `download.py`, `evaluate.py`, `eval_queries.json`, `retrieve.py`, `train.py`, `modulo3_scaletta.md`, `prove_terminale.bat`, `cose_da_sistemare_altri_moduli.md`.
- **Non esistono ancora**: `src/asset_pipeline/generate.py`, `assets_cache/triposr/`, `third_party/`, `data/asset_pipeline/generated/`.
- `assets_cache/polyhaven/`: 9 `.glb` (ArmChair_01, ceramic_vase_02, desk_lamp_arm_01, gallinera_chair, metal_office_desk, painted_wooden_shelves, potted_plant_01, Sofa_01, wall_clock).
- `data/asset_pipeline/`: `checkpoints/`, `models/`, `thumbnails/`, `baseline_metrics.json`, `catalog.json`, `clip_finetuned.pt`, `eval_review.html`, `finetuned_metrics.json`, `index.pt`, `splits.json`, `threshold.svg`, `threshold_metrics.json`.
- `mocks/dummy_asset.glb` presente.
- `.gitignore` contiene gia' `/data/` e `/assets_cache/`.
- `config.py` ha gia': `REPO_ROOT`, `DATA_DIR`, `CACHE_DIR`, `THRESHOLD = 0.253958`, `THRESHOLD_WEIGHTS_TAG`, `MOCK_MESH_PATH`, `POLYHAVEN_GLB_DIR`, `get_device()`. Oggi importa solo `pathlib`.
- Funzioni esistenti da usare: `retrieve.search(query, k=1) -> [(asset_id, score)]`.

## 2. Decisioni gia' prese (non rimetterle in discussione)

- Due ambienti: generazione GPU su Colab T4 (o WSL/PC NVIDIA con venv separato); tutto il resto nell'ambiente uv. TripoSR NON si installa in uv (pin `trimesh==4.0.5`, `Pillow==10.1.0`, `transformers==4.35.0`; `torchmcubes` da compilare).
- TripoSR usato via API Python (`tsr.system.TSR`), non via `run.py`.
- `generate.py` (API e CLI) piu' quattro helper `generate_*.py`, con import pesanti lazy (sezione 3).
- Prompt con "front view" (non "three-quarter view"): configurabile in `config.py`.
- Output finale: `assets_cache/triposr/<chiave>.glb`; intermedi in `data/asset_pipeline/generated/<chiave>/`.
- `assets_cache/` resta in `.gitignore`: gli asset pre-generati si condividono con zip su Drive.
- `from_text` sollevera' eccezioni: il fallback sul mock e' del passo 11 (`resolve_asset`).
- Senza GPU: `from_text` serve solo dalla cache; la cache va preparata in anticipo (pre-generazione, P13).

## 3. Layout dei moduli `generate*.py`

| File | Contenuto | Dipende da |
|---|---|---|
| `generate.py` | `generate_batch`, `from_text`, CLI | tutti gli helper |
| `generate_common.py` | chiavi, percorsi, prompt, seed, scrittura atomica, `size_for` | solo `config` |
| `generate_mesh.py` | orientamento, pulizia, scala, pivot, controllo, export (solo CPU) | common |
| `generate_gpu.py` | SD-Turbo, rembg, TripoSR, pipeline a due fasi | common, mesh |
| `generate_selftest.py` | selftest | common, mesh |

Corrispondenza con le sezioni citate in P1-P12: 1 e 2 -> `generate_common.py`; 3 -> `generate_mesh.py`; 4 -> `generate_gpu.py`; 5 e 7 -> `generate.py`; 6 -> `generate_selftest.py`.

Regole: gli helper non importano mai `generate.py` (import circolare); le librerie pesanti si importano solo dentro le funzioni; `from_text` e `generated_path` restano importabili da `generate`.

## 4. Blocchi di consegna

| Blocco | Punti | Risultato |
|---|---|---|
| A | P1-P3 | config pronto, chiavi/prompt/tabella dimensioni, `--dry-run` |
| B | P4-P7 | normalizzazione mesh completa + `--selftest` + `--from-mesh` (tutto provabile senza GPU) |
| C | P8-P12 | catena GPU completa + API `from_text` / `generate_batch` |
| D | P13-P15 | pre-generazione su Colab, controllo Blender, documentazione |

---

## BLOCCO A

### P1 - `config.py` e `.gitignore`

**Da fare**
- `config.py`: aggiungere `import os` accanto a `from pathlib import Path`.
- Aggiungere in fondo (prima di `get_device`) la sezione `# Generazione con TripoSR (passo 10)` con:
  - `THIRD_PARTY_DIR = REPO_ROOT / "third_party"`
  - `TRIPOSR_DIR = Path(os.environ.get("TRIPOSR_DIR", THIRD_PARTY_DIR / "TripoSR"))`
  - `GENERATED_GLB_DIR = CACHE_DIR / "triposr"`
  - `GENERATED_WORK_DIR = DATA_DIR / "generated"`
  - `SCENE_OBJECTS_PATH = Path(__file__).resolve().parent / "scene_objects.txt"` (input: descrizioni delle scene)
  - `MISSING_OBJECTS_PATH = Path(__file__).resolve().parent / "missing_objects.txt"` (output del filtro)
  - `SD_MODEL_ID = "stabilityai/sd-turbo"`, `SD_IMAGE_SIZE = 512`, `SD_STEPS = 1`, `SD_GUIDANCE = 0.0`
  - `GEN_PROMPT_TEMPLATE = "a single {description}, full object, centered, front view, plain white background"`
  - `TRIPOSR_MODEL_ID = "stabilityai/TripoSR"`, `TRIPOSR_CHUNK_SIZE = 8192`, `TRIPOSR_MC_RESOLUTION = 256`, `TRIPOSR_FOREGROUND_RATIO = 0.85`
  - `TRIPOSR_YAW_DEG = 0.0` (correzione del fronte dopo il controllo in Blender)
  - `MESH_MIN_COMPONENT_RATIO = 0.01`
  - `GEN_PIVOT_TOLERANCE_M = 1e-3`, `GEN_SIZE_TOLERANCE = 0.01`
  - `DEFAULT_SIZE_M = ("height", 0.5)`
  - `TYPICAL_SIZE_M: dict[str, tuple[str, float]]` (vedi P3)
- `.gitignore`: aggiungere in fondo `/third_party/`.

**Soluzione temporanea da consegnare**: lo spezzone completo di `config.py` (con `import os` e posizione) + la riga di `.gitignore`.

**Test utente**
```
uv run python -c "from src.asset_pipeline import config; print(config.GENERATED_GLB_DIR, config.TRIPOSR_DIR)"
```

### P2 - Chiavi, percorsi, prompt (sezione 1 di `generate.py`)

**Da fare**
- `normalize_description(text) -> str`: strip, lowercase, spazi multipli -> uno; `ValueError` se vuota o > 200 caratteri.
- `_strip_article(text) -> str`: toglie "a ", "an ", "the " iniziali (evita "a single a wooden desk").
- `make_key(description) -> str`: `<slug>_<sha1[:8]>`; slug = normalizzata con `[^a-z0-9]+` -> `_`, tagliata a 40 caratteri; sha1 sulla descrizione normalizzata.
- `generated_path(description) -> Path`: `config.GENERATED_GLB_DIR / f"{key}.glb"` (assoluto).
- `work_dir(description) -> Path`: `config.GENERATED_WORK_DIR / key`.
- `build_prompt(description) -> str`: `config.GEN_PROMPT_TEMPLATE.format(description=...)` sulla descrizione senza articolo.
- `seed_from_key(key) -> int`: dai primi 8 caratteri hex dello sha1 (deterministico).
- `_relative(path) -> Path`: `path.relative_to(config.REPO_ROOT)`.
- `_write_atomic(path, data: bytes)`: file temporaneo nella stessa cartella + `os.replace`; crea le cartelle (non importare da `download`).

**Soluzione temporanea da consegnare**: `generate.py` **intero** con docstring, import, sezione 1 e un `main()` con solo `--dry-run` (stampa chiave, prompt, seed, percorso `.glb`, percorso lavoro).

**Test utente**
```
uv run python -m src.asset_pipeline.generate --dry-run "a wooden desk lamp" "The Bean Bag"
```
Stesso input due volte -> stessa chiave.

### P3 - Tabella dimensioni tipiche (sezione 2 + `TYPICAL_SIZE_M`)

**Da fare**
- `TYPICAL_SIZE_M` in `config.py`: `parola chiave -> ("height" | "longest", metri)`. Valori di partenza:
  - height: `desk lamp` 0.45, `floor lamp` 1.5, `lamp` 0.45, `chair` 0.9, `armchair` 0.85, `office chair` 1.0, `stool` 0.45, `sofa` 0.85, `couch` 0.85, `bed` 0.55, `desk` 0.75, `table` 0.75, `side table` 0.5, `coffee table` 0.45, `bookshelf` 1.8, `shelf` 1.2, `shelves` 1.2, `wardrobe` 2.0, `cabinet` 0.9, `drawer` 0.8, `bean bag` 0.7, `plant` 0.6, `vase` 0.35, `mug` 0.10, `cup` 0.10, `bottle` 0.28, `monitor` 0.4, `laptop` 0.25, `books` 0.25, `book` 0.25, `trash can` 0.5, `basket` 0.4, `candle` 0.12
  - longest: `rug` 2.0, `carpet` 2.0, `painting` 0.8, `picture frame` 0.3, `poster` 0.7, `clock` 0.3, `mirror` 0.8, `keyboard` 0.45, `pillow` 0.45, `cushion` 0.45
- `size_for(description) -> tuple[str, float]` in `generate.py`: regex `\b<chiave>(?:s|es)?\b` sulla descrizione normalizzata; vince la chiave piu' lunga (ordinare per lunghezza decrescente); nessuna corrispondenza -> `config.DEFAULT_SIZE_M`.
- Estendere `--dry-run` per stampare anche `(modo, metri)`.

**Soluzione temporanea da consegnare**: spezzone `config.py` (tabella) + sezione 2 di `generate.py` + `--dry-run` aggiornato (file intero).

**Test utente**
```
uv run python -m src.asset_pipeline.generate --dry-run "floor lamp" "a side table" "a wool rug" "a strange gadget"
```
Attesi: `floor lamp` 1.5 height, `side table` 0.5 height (non `table`), `rug` 2.0 longest, `gadget` default 0.5 height.

---

## BLOCCO B

### P4 - Orientamento (sezione 3, `_orient`)

**Da fare**
- `_orient(mesh) -> trimesh.Trimesh`: applica a una copia la matrice 4x4 TripoSR (Z-up) -> glTF (Y-up), (x, y, z) -> (-y, z, -x):
  ```
  [[ 0, -1,  0, 0],
   [ 0,  0,  1, 0],
   [-1,  0,  0, 0],
   [ 0,  0,  0, 1]]
  ```
  (equivale a `to_gradio_3d_orientation` di TripoSR: rot. -90 gradi su X, poi +90 gradi su Y).
- Poi rotazione di `config.TRIPOSR_YAW_DEG` gradi attorno a Y (`trimesh.transformations.rotation_matrix`), saltata se 0.
- Non modificare l'oggetto in ingresso.

**Soluzione temporanea da consegnare**: sezione 3a di `generate.py` + CLI minimo `--orient-only MESH OUT.glb` (carica una mesh grezza, orienta, esporta senza scala/pivot) per vedere l'orientamento in Blender.

**Test utente**: `uv run python -m src.asset_pipeline.generate --orient-only mesh_grezza.ply prova_orient.glb` e import in Blender (dopo aver generato una mesh su Colab; fino ad allora basta il selftest di P7).

### P5 - Pulizia e scala (sezione 3, `_clean`, `_scale_to_target`)

**Da fare**
- `_clean(mesh)`: `mesh.split(only_watertight=False)`; tiene i componenti con facce >= `config.MESH_MIN_COMPONENT_RATIO` x facce del componente piu' grande; `trimesh.util.concatenate`; `remove_unreferenced_vertices()`; mantiene i colori per vertice; `ValueError` se non resta geometria.
- `_scale_to_target(mesh, description) -> (mesh, (modo, metri))`: dopo l'orientamento, altezza = estensione Y, "longest" = estensione massima; fattore = metri / misura; `ValueError` se misura < 1e-6; scala uniforme.

**Soluzione temporanea da consegnare**: sezioni 3b di `generate.py` (spezzoni con posizione, subito dopo `_orient`).

**Test utente**: coperto dal selftest di P7.

### P6 - Pivot, export e controllo (sezione 3, `normalize_mesh`, `_check_glb`)

**Da fare**
- `_pivot(mesh)`: traslazione `(-(min_x+max_x)/2, -min_y, -(min_z+max_z)/2)` (stessa formula di `convert.py`).
- `normalize_mesh(mesh, description, out_path) -> dict`: ordine fisso `_clean -> _orient -> _scale_to_target -> _pivot -> export`. Export `.glb` in memoria (`file_type="glb"`), `_check_glb(data, expected)`, poi `_write_atomic`. Restituisce `{"size_mode", "size_m", "extents_m", "faces"}`.
- `_check_glb`: riapre con `trimesh.load(io.BytesIO(data), file_type="glb", force="scene")`; errore se base Y != 0 o centro X/Z != 0 oltre `config.GEN_PIVOT_TOLERANCE_M`, o se la misura obiettivo differisce oltre `config.GEN_SIZE_TOLERANCE`. Nulla viene salvato se il controllo fallisce.
- `from_raw_mesh(mesh_path, description, out_path=None) -> Path`: carica `.ply/.obj/.glb` con `trimesh.load(force="mesh")`, chiama `normalize_mesh`; `out_path` default `generated_path(description)`; restituisce il percorso relativo.

**Soluzione temporanea da consegnare**: sezione 3c di `generate.py` (spezzoni con posizione) + CLI `--from-mesh MESH "descrizione"` (usa `from_raw_mesh`, stampa percorso e dimensioni).

**Test utente**: `uv run python -m src.asset_pipeline.generate --from-mesh mesh_grezza.ply "a bean bag"`.

### P7 - Selftest senza GPU (sezione 6, `selftest`)

**Da fare**
- `selftest() -> bool`: costruisce una mesh sintetica nel sistema di TripoSR (Z-up), asimmetrica: parallelepipedo con estensioni distinte in x, y, z, traslato fuori dall'origine, piu' un frammento minuscolo staccato (deve essere eliminato).
- Controlli stampati uno per uno con `OK/ERRORE`: estensione Y dopo l'orientamento = estensione Z grezza; altezza finale = metri della tabella; base a Y=0; centro X/Z = 0; frammento rimosso; `.glb` riaperto = valori attesi; secondo run con `--force` identico; `size_for` su 4 descrizioni di P3.
- Exit code 1 se un controllo fallisce.
- CLI: `--selftest`.

**Soluzione temporanea da consegnare**: `generate.py` **intero** a fine blocco B (sezioni 1, 2, 3, 6 + CLI con `--dry-run`, `--orient-only`, `--from-mesh`, `--selftest`).

**Test utente**: `uv run python -m src.asset_pipeline.generate --selftest` -> tutti OK; file di prova in cartella temporanea, non in `assets_cache/`.

---

## BLOCCO C

### P8 - Testo -> immagine con SD-Turbo (sezione 4)

**Da fare**
- `_require_cuda()`: `RuntimeError` con messaggio chiaro se `torch.cuda.is_available()` e' False ("TripoSR richiede una GPU CUDA: pre-genera con --file su Colab").
- `_load_sd()`: `diffusers.AutoPipelineForText2Image.from_pretrained(config.SD_MODEL_ID, torch_dtype=torch.float16, variant="fp16").to("cuda")`.
- `_text_to_images(descriptions) -> dict[str, PIL.Image]`: per ogni descrizione `pipe(prompt, num_inference_steps=config.SD_STEPS, guidance_scale=config.SD_GUIDANCE, height/width=config.SD_IMAGE_SIZE, generator=torch.Generator("cuda").manual_seed(seed))`; salva `work_dir/image.png`.
- Un'immagine fallita non ferma le altre (errore registrato per descrizione).

**Soluzione temporanea da consegnare**: sezione 4a di `generate.py` + CLI `--image-only "descrizione"` (salva solo `image.png`, utile per giudicare il prompt su Colab).

**Test utente (Colab)**: `!python -m src.asset_pipeline.generate --image-only "a bean bag"` e controllo a occhio di `data/asset_pipeline/generated/<chiave>/image.png`.

### P9 - Rimozione sfondo (sezione 4)

**Da fare**
- `_add_tsr_path()`: aggiunge `config.TRIPOSR_DIR` a `sys.path` (una volta); `RuntimeError` se la cartella o `tsr/` non esiste ("clona TripoSR in third_party/TripoSR").
- `_preprocess(image, rembg_session) -> PIL.Image`: `tsr.utils.remove_background(image, session)`, `tsr.utils.resize_foreground(image, config.TRIPOSR_FOREGROUND_RATIO)`, composizione su grigio 0.5 (stessa formula di `run.py`: `rgb*alpha + (1-alpha)*0.5`); salva `work_dir/input.png`.
- `rembg.new_session()` creata una volta per batch.

**Soluzione temporanea da consegnare**: sezione 4b + CLI `--image-only` esteso: dopo `image.png` salva anche `input.png`.

**Test utente (Colab)**: `input.png` con oggetto centrato su sfondo grigio.

### P10 - Liberare la memoria (sezione 4)

**Da fare**
- `_free_gpu(*names)`: `gc.collect()` + `torch.cuda.empty_cache()` (+ `torch.cuda.ipc_collect()`), i riferimenti ai modelli vengono azzerati dal chiamante con `del`.
- Struttura del batch a fasi: fase 1 tutte le immagini (SD caricato una volta), `del pipe` + `_free_gpu`; fase 2 TripoSR caricato una volta per tutti gli oggetti.
- Dopo `torch.cuda.OutOfMemoryError` su un oggetto: `_free_gpu`, errore registrato, si passa al successivo.
- Log a console della VRAM usata (`torch.cuda.memory_allocated`) prima/dopo ogni fase.

**Soluzione temporanea da consegnare**: `_free_gpu` + scheletro di `generate_batch` con le due fasi (fase 2 ancora con segnaposto `NotImplementedError` fino a P11), file intero.

### P11 - TripoSR (sezione 4)

**Da fare**
- `_load_triposr()`: `TSR.from_pretrained(config.TRIPOSR_MODEL_ID, config_name="config.yaml", weight_name="model.ckpt")`, `model.renderer.set_chunk_size(config.TRIPOSR_CHUNK_SIZE)`, `.to("cuda")`.
- `_image_to_mesh(model, image) -> trimesh.Trimesh`: `with torch.no_grad(): scene_codes = model([image], device="cuda")`; `model.extract_mesh(scene_codes, True, resolution=config.TRIPOSR_MC_RESOLUTION)[0]` (colori per vertice).
- Salva la mesh grezza in `work_dir/mesh_raw.ply`.
- `meta.json` in `work_dir`: descrizione, prompt, seed, modo/metri, durate (`t_image_s`, `t_triposr_s`, `t_normalize_s`), facce, estensioni finali. Contenuto:

```json
{
  "description": "a bean bag",
  "prompt": "a single bean bag, full object, centered, front view, plain white background",
  "seed": 3326541042,
  "t_image_s": 1.289,
  "t_rembg_s": 1.929,
  "t_triposr_s": 3.932,
  "vram_peak_gb": 4.145,
  "raw_faces": 150563,
  "size_mode": "height",
  "size_m": 0.7,
  "extents_m": [
    0.722828,
    0.7,
    0.429636
  ],
  "faces": 150563,
  "t_normalize_s": 0.337
}
==> data/asset_pipeline/generated/a_ceramic_mug_02e1f73b/meta.json <==
{
  "description": "a ceramic mug",
  "prompt": "a single ceramic mug, full object, centered, front view, plain white background",
  "seed": 48363323,
  "t_image_s": 0.261,
  "t_rembg_s": 1.463,
  "t_triposr_s": 3.25,
  "vram_peak_gb": 4.147,
  "raw_faces": 211512,
  "size_mode": "height",
  "size_m": 0.1,
  "extents_m": [
    0.093486,
    0.1,
    0.093606
  ],
  "faces": 211112,
  "t_normalize_s": 0.472
}
==> data/asset_pipeline/generated/a_rubber_plant_in_a_pot_8b7cd762/meta.json <==
{
  "description": "a rubber plant in a pot",
  "prompt": "a single rubber plant in a pot, full object, centered, front view, plain white background",
  "seed": 2340214626,
  "t_image_s": 0.264,
  "t_rembg_s": 1.335,
  "t_triposr_s": 4.395,
  "vram_peak_gb": 4.148,
  "raw_faces": 239632,
  "size_mode": "height",
  "size_m": 0.6,
  "extents_m": [
    0.562794,
    0.6,
    0.528519
  ],
  "faces": 237517,
  "t_normalize_s": 0.508
}
```


**Soluzione temporanea da consegnare**: sezione 4c di `generate.py` + CLI `--raw-only "descrizione"` (SD -> rembg -> TripoSR -> `mesh_raw.ply`, senza normalizzazione), per scaricare da Colab le mesh grezze e provarle in locale con `--from-mesh`.

**Test utente (Colab)**: `mesh_raw.ply` scaricabile, `meta.json` con i tempi.

### P12 - API: `from_text` e `generate_batch` (sezione 5)

**Da fare**
- `generate_batch(descriptions, force=False) -> dict[str, Path | Exception]`: chiave = descrizione normalizzata; salta quelle gia' in cache (salvo `force`); fasi P10; per ogni oggetto: `_preprocess` -> `_image_to_mesh` -> `normalize_mesh` -> `.glb` in `config.GENERATED_GLB_DIR`; errori per oggetto raccolti, non propagati; restituisce percorsi relativi.
- `from_text(description, force=False) -> Path` (relativo alla radice, come `convert.from_polyhaven`):
  1. `normalize_description` (errore se vuota);
  2. se `generated_path` esiste e non `force` -> restituisce il percorso relativo senza importare torch;
  3. altrimenti `_require_cuda()` e verifica di `diffusers`, `rembg`, `tsr` (`importlib.util.find_spec`), con messaggio che indica cosa manca;
  4. `generate_batch([description], force)`; se l'esito e' un'eccezione la solleva.
- Nessun mock qui; nessun import di `contracts`.
- CLI: positional `descrizioni...`, `--file PATH` (una per riga, ignora righe vuote e `#`, senza duplicati), `--force`.

**Soluzione temporanea da consegnare**: `generate.py` **intero** a fine blocco C (tutte le sezioni 1-7 tranne `--filter-missing`).

**Test utente**
```
# Colab
!python -m src.asset_pipeline.generate "a bean bag" "a ceramic mug" "a rubber plant in a pot"
# locale senza GPU, dopo aver copiato i .glb
uv run python -c "from src.asset_pipeline.generate import from_text; print(from_text('a bean bag'))"
uv run python -c "from src.asset_pipeline.generate import from_text; from_text('a never generated chair')"
```
L'ultima deve sollevare `RuntimeError` con messaggio chiaro, senza crash di import.

---

## BLOCCO D

### P13 - Pre-generazione degli oggetti mancanti (`generate.py` + Colab)

**Da fare**
- File `src/asset_pipeline/scene_objects.txt` (tracciato in Git): una descrizione inglese per riga, `#` per i commenti; l'utente lo riempie con gli oggetti delle 30 scene (dal benchmark del Membro 4 o a mano). Consegnare una versione iniziale con 10-15 esempi plausibili (scrivania, lampada, tappeto, pouf, tazza, pianta, ecc.).
- `filter_missing(input_path, output_path) -> list[str]` + CLI `--filter-missing [FILE]` (default `config.SCENE_OBJECTS_PATH`): per ogni descrizione `retrieve.search(desc, k=1)[0]` (import lazy), confronto con `config.THRESHOLD` (errore chiaro se `None`); stampa tabella `descrizione | asset piu' vicino | score | Poly Haven / TripoSR`; scrive su `config.MISSING_OBJECTS_PATH` solo quelle sotto soglia; stampa quante sono gia' in cache.
- Posizione: `generate.py`, nuova sezione `# --- Strumenti: filter-missing` subito prima della CLI (`retrieve` importato solo dentro la funzione). Gli helper non cambiano.
- Celle Colab da consegnare (testo pronto da incollare):
  1. `!git clone -b modulo_3__asset_pipeline https://github.com/r-bat05/Progetto-AI-applicata.git` + `%cd Progetto-AI-applicata`
  2. `!git clone https://github.com/VAST-AI-Research/TripoSR.git third_party/TripoSR`
  3. `!pip install trimesh pillow numpy omegaconf einops transformers diffusers accelerate rembg onnxruntime huggingface-hub xatlas moderngl` e `!pip install git+https://github.com/tatsy/torchmcubes.git` (senza pin; se compaiono conflitti di versione, consegnare i pin corretti)
  4. caricare `missing_objects.txt` in `src/asset_pipeline/` e lanciare `!python -m src.asset_pipeline.generate --file src/asset_pipeline/missing_objects.txt`
  5. `!zip -r triposr_assets.zip assets_cache/triposr data/asset_pipeline/generated` e download
- Procedura locale: scompattare lo zip nella radice del repo (finiscono in `assets_cache/triposr/` e `data/asset_pipeline/generated/`).

**Soluzione temporanea da consegnare**: `generate.py` **intero** finale + `scene_objects.txt` iniziale + le 5 celle Colab. Se la chat si interrompe prima di `--filter-missing`: consegnare comunque le celle Colab con `--file` su un `missing_objects.txt` scritto a mano.

**Test utente**
```
uv run python -m src.asset_pipeline.generate --filter-missing
```
poi Colab, poi di nuovo in locale `from_text` su ogni riga di `missing_objects.txt` (deve restituire il percorso dalla cache).

### P14 - Controllo in Blender e correzioni

**Da fare (l'utente)**: importare in Blender (File > Import > glTF 2.0) 3 `.glb` da `assets_cache/triposr/` e controllare:
- base sul pavimento, oggetto centrato sull'origine;
- fronte: in Blender il fronte glTF +Z diventa -Y; annotare di quanti gradi e' sfasato;
- dimensioni plausibili rispetto alla tabella;
- colori per vertice visibili (Material Preview);
- fori o parti mancanti sul lato non visibile.

**Da fare (Claude), in base al report dell'utente**
- Fronte sfasato: consegnare il nuovo `TRIPOSR_YAW_DEG` (spezzone `config.py`) e, se serve, un'ulteriore voce nella tabella per oggetti simmetrici.
- Fronte instabile tra oggetti: confronto "front view" vs "three-quarter view" (cambio di `GEN_PROMPT_TEMPLATE`) e relativo spezzone.
- Colori invisibili in Blender: consegnare la correzione di export (materiale PBR bianco esplicito in `normalize_mesh`, file `generate_mesh.py`) oppure la variante con texture (`--bake-texture` di TripoSR, richiede `xatlas` e `moderngl`).
- Dimensioni errate: correzione dei valori in `TYPICAL_SIZE_M`.

**Soluzione temporanea da consegnare**: ogni correzione come spezzone isolato con posizione precisa (`config.py` o il file `generate*.py` interessato), applicabile senza rigenerare tutto il file; dopo la correzione: `--force` sui `.glb` interessati.

### P15 - Documentazione e consegna del passo

**Da fare**
- `prove_terminale.bat`: aggiungere in fondo il blocco `REM passo 10` con: `--dry-run`, `--selftest`, `--from-mesh`, `--filter-missing`, `from_text` dalla cache, test senza GPU (eccezione pulita), note Colab (celle e zip), commenti `REM` in italiano nello stile del file.
- `modulo3_scaletta.md`: paragrafo `**Cosa e' stato fatto nel passo 10**` (stesso formato dei passi 7-9: cosa e' stato fatto, `**Limiti:**`, `**File:**`), con i numeri reali forniti dall'utente: oggetti generati, tempo medio per oggetto (`meta.json`), VRAM, yaw scelto, risultato del controllo in Blender. Limiti da riportare: lato non visibile ricostruito a stima, colori per vertice, orientamento dipendente dall'immagine, scala da tabella, generazione dal vivo non garantita senza GPU.
- `cose_da_sistemare_altri_moduli.md`: voce per il Membro 1: i `.glb` di TripoSR sono in metri, Y-up, base a Y=0, con colori per vertice (non texture), il materiale non va sovrascritto.
- Rimandati al passo 13 (non fare ora): README (comandi `uv run`, Colab, crediti SD-Turbo/TripoSR/Poly Haven e licenze), `metrics.json`.

**Soluzione temporanea da consegnare**: i tre spezzoni separati (uno per file), indipendenti tra loro.

**Contratto verso il passo 11 (da non rompere)**
- `generate.from_text(description: str, force: bool = False) -> Path` relativo alla radice, con `/` dopo `.as_posix()`.
- Solleva eccezioni; non salva mai il mock; non importa `contracts`.
- `config.GENERATED_GLB_DIR` e `generate.generated_path()` riusabili da `cache.py`.

## 5. Checklist finale del passo 10

- [ ] `--dry-run` e `--selftest` OK in locale (Windows, senza GPU)
- [ ] `--from-mesh` su una mesh grezza da Colab: base a Y=0, altezza da tabella
- [ ] 3 oggetti generati su Colab con tempi in `meta.json`
- [ ] `from_text` dalla cache in locale, senza torch
- [ ] `from_text` senza cache e senza GPU: `RuntimeError` pulita
- [ ] `missing_objects.txt` prodotto da `--filter-missing`; tutti gli oggetti pre-generati
- [ ] Controllo in Blender di 3 asset (fronte, scala, colori)
- [ ] `prove_terminale.bat`, scaletta e `cose_da_sistemare_altri_moduli.md` aggiornati
- [ ] Commit: `generate.py`, `generate_common.py`, `generate_mesh.py`, `generate_gpu.py`, `generate_selftest.py`, `config.py`, `.gitignore`, `scene_objects.txt`, `missing_objects.txt`, `prove_terminale.bat`, `modulo3_scaletta.md`, `cose_da_sistemare_altri_moduli.md`
