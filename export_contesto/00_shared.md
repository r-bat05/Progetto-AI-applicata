## `.env.example`
```text
# Copiare in .env (NON committare .env)
LLM_BASE_URL=http://localhost:11434/v1
LLM_API_KEY=ollama
LLM_MODEL=qwen3:1.7b
BLENDER_HOST=localhost
BLENDER_PORT=9876
```

## `.gitignore`
```text
# Byte-compiled / optimized / DLL files
__pycache__/
*.py[codz]
*$py.class

# C extensions
*.so

# Distribution / packaging
.Python
build/
develop-eggs/
dist/
downloads/
eggs/
.eggs/
lib/
lib64/
parts/
sdist/
var/
wheels/
share/python-wheels/
*.egg-info/
.installed.cfg
*.egg
MANIFEST

# PyInstaller
#   Usually these files are written by a python script from a template
#   before PyInstaller builds the exe, so as to inject date/other infos into it.
*.manifest
*.spec

# Installer logs
pip-log.txt
pip-delete-this-directory.txt

# Unit test / coverage reports
htmlcov/
.tox/
.nox/
.coverage
.coverage.*
.cache
nosetests.xml
coverage.xml
*.cover
*.py.cover
*.lcov
.hypothesis/
.pytest_cache/
cover/

# Translations
*.mo
*.pot

# Django stuff:
*.log
local_settings.py
db.sqlite3
db.sqlite3-journal

# Flask stuff:
instance/
.webassets-cache

# Scrapy stuff:
.scrapy

# Sphinx documentation
docs/_build/

# PyBuilder
.pybuilder/
target/

# Jupyter Notebook
.ipynb_checkpoints

# IPython
profile_default/
ipython_config.py

# pyenv
#   For a library or package, you might want to ignore these files since the code is
#   intended to run in multiple environments; otherwise, check them in:
# .python-version

# pipenv
#   According to pypa/pipenv#598, it is recommended to include Pipfile.lock in version control.
#   However, in case of collaboration, if having platform-specific dependencies or dependencies
#   having no cross-platform support, pipenv may install dependencies that don't work, or not
#   install all needed dependencies.
# Pipfile.lock

# uv
#   Similar to Pipfile.lock, it is generally recommended to include uv.lock in version control.
#   This is especially recommended for binary packages to ensure reproducibility, and is more
#   commonly ignored for libraries.
# uv.lock

# poetry
#   Similar to Pipfile.lock, it is generally recommended to include poetry.lock in version control.
#   This is especially recommended for binary packages to ensure reproducibility, and is more
#   commonly ignored for libraries.
#   https://python-poetry.org/docs/basic-usage/#commit-your-poetrylock-file-to-version-control
# poetry.lock
# poetry.toml

# pdm
#   Similar to Pipfile.lock, it is generally recommended to include pdm.lock in version control.
#   pdm recommends including project-wide configuration in pdm.toml, but excluding .pdm-python.
#   https://pdm-project.org/en/latest/usage/project/#working-with-version-control
# pdm.lock
# pdm.toml
.pdm-python
.pdm-build/

# pixi
#   Similar to Pipfile.lock, it is generally recommended to include pixi.lock in version control.
# pixi.lock
#   Pixi creates a virtual environment in the .pixi directory, just like venv module creates one
#   in the .venv directory. It is recommended not to include this directory in version control.
.pixi/*
!.pixi/config.toml

# PEP 582; used by e.g. github.com/David-OConnor/pyflow and github.com/pdm-project/pdm
__pypackages__/

# Celery stuff
celerybeat-schedule*
celerybeat.pid

# Redis
*.rdb
*.aof
*.pid

# RabbitMQ
mnesia/
rabbitmq/
rabbitmq-data/

# ActiveMQ
activemq-data/

# SageMath parsed files
*.sage.py

# Environments
.env
.envrc
.venv
env/
venv/
ENV/
env.bak/
venv.bak/

# Conda environments
conda-meta/

# Spyder project settings
.spyderproject
.spyproject

# Rope project settings
.ropeproject

# mkdocs/Zensical documentation
/site

# mypy
.mypy_cache/
.dmypy.json
dmypy.json

# Pyre type checker
.pyre/

# pytype static type analyzer
.pytype/

# Cython debug symbols
cython_debug/

# PyCharm
#   JetBrains specific template is maintained in a separate JetBrains.gitignore that can
#   be found at https://github.com/github/gitignore/blob/main/Global/JetBrains.gitignore
#   and can be added to the global gitignore or merged into this file.  For a more nuclear
#   option (not recommended) you can uncomment the following to ignore the entire idea folder.
# .idea/

# Abstra
#   Abstra is an AI-powered process automation framework.
#   Ignore directories containing user credentials, local state, and settings.
#   Learn more at https://abstra.io/docs
.abstra/

# Visual Studio Code
#   Visual Studio Code specific template is maintained in a separate VisualStudioCode.gitignore that
#   can be found at https://github.com/github/gitignore/blob/main/Global/VisualStudioCode.gitignore
#   and can be added to the global gitignore or merged into this file. However, if you prefer, you
#   could uncomment the following to ignore the entire vscode folder
# .vscode/
# Temporary file for partial code execution
tempCodeRunnerFile.py

# Ruff stuff:
.ruff_cache/

# PyPI configuration file
.pypirc

# Marimo
marimo/_static/
marimo/_lsp/
__marimo__/

# Streamlit
.streamlit/secrets.toml

# Modulo 3: dati, pesi e asset generati
/data/
/assets_cache/

/third_party/

# Cartelle 
*.zip
```

## `esporta_progetto.py`
````py
from pathlib import Path

CARTELLE_IGNORATE = {
    ".git", ".venv", "__pycache__", ".mypy_cache",
    ".pytest_cache", "assets_cache", "outputs", "node_modules"
}
ESTENSIONI_INCLUSE = {".py", ".toml", ".json", ".md", ".yaml", ".yml"}
FILE_SPECIFICI = {".env.example", ".gitignore"}
OUTPUT_FILE = Path("contesto_progetto.md")


def genera_albero(root: Path) -> str:
    righe = [f"{root.name}/"]
    for path in sorted(root.rglob("*")):
        if any(parte in CARTELLE_IGNORATE for parte in path.parts):
            continue
        profondita = len(path.relative_to(root).parts)
        rientro = "    " * (profondita - 1) + "├── "
        nome = f"{path.name}/" if path.is_dir() else path.name
        righe.append(f"{rientro}{nome}")
    return "\n".join(righe)


def main() -> None:
    root = Path.cwd()
    sezioni = [
        "# Struttura del Repository\n",
        "```text\n" + genera_albero(root) + "\n```\n",
        "# Contenuto dei File\n",
    ]

    for path in sorted(root.rglob("*")):
        if not path.is_file() or path == OUTPUT_FILE or path.name == "esporta_progetto.py":
            continue
        if any(parte in CARTELLE_IGNORATE for parte in path.parts):
            continue
        if path.suffix not in ESTENSIONI_INCLUSE and path.name not in FILE_SPECIFICI:
            continue

        rel_path = path.relative_to(root).as_posix()
        linguaggio = path.suffix.lstrip(".") or "text"
        contenuto = path.read_text(encoding="utf-8", errors="replace")

        sezioni.append(f"## File: `{rel_path}`\n```{linguaggio}\n{contenuto}\n```\n")

    OUTPUT_FILE.write_text("\n".join(sezioni), encoding="utf-8")
    print(f"Creato {OUTPUT_FILE} con successo!")


if __name__ == "__main__":
    main()
````

## `main.py`
```py
"""Orchestratore leggero: collega i 4 moduli tramite le interfacce.
Uso:  uv run python main.py "sposta la lampada a sinistra"
"""
import json, sys, time, uuid
from pathlib import Path
from src.contracts import RunLog, SceneGraph
from src.blender_engine.api import apply_plan, render_scene
from src.voice_agent.api import plan_from_voice
from src.asset_pipeline.api import resolve_asset
from src.eval_web.api import verify_render

MAX_ATTEMPTS = 3


def run_turn(graph: SceneGraph, command: str, run_id: str, turn: int,
             use_vlm: bool = True) -> tuple[SceneGraph, RunLog]:
    t0, feedback, before = time.time(), None, graph
    for attempt in range(MAX_ATTEMPTS if use_vlm else 1):
        plan = plan_from_voice(command, graph, feedback)
        new_graph = apply_plan(graph, plan, resolve_asset)
        new_graph, png, glb = render_scene(new_graph)
        feedback = verify_render(png, command, new_graph) if use_vlm else None
        graph = new_graph
        if feedback is None or feedback.is_valid:
            break
    log = RunLog(run_id=run_id, turn=turn, user_command=command, plan=plan,
                 graph_before=before, graph_after=graph, render_path=str(png),
                 glb_path=str(glb), vlm_feedback=feedback, attempt=attempt,
                 duration_s=round(time.time() - t0, 2))
    return graph, log


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "sposta la lampada a sinistra"
    g = SceneGraph.model_validate_json(Path("mocks/sample_scene_graph.json").read_text())
    rid = uuid.uuid4().hex[:8]
    g, log = run_turn(g, cmd, rid, 1)
    out = Path("runs") / f"{rid}_turn1.json"
    out.write_text(log.model_dump_json(indent=2))
    print(f"OK end-to-end (stub). Log: {out}")
```

## `mocks/_generate.py`
```py
"""Rigenera i mock: uv run python mocks/_generate.py"""
import json
import struct
import sys
import zlib
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.contracts import SceneGraph, SceneObject, SpatialRelation, VLMFeedback

M = Path(__file__).resolve().parent
MESH = "mocks/dummy_asset.glb"   # relativo alla radice, con "/"
SIDE = 0.3                       # lato del cubo in metri
HALF = SIDE / 2

# Scena Blender: Z verso l'alto, position = centro della base (vedi contracts.py)
g = SceneGraph(scene_id="demo_study", objects=[
    SceneObject(id="desk_01", description="wooden desk", mesh_path=MESH,
                position=(0.0, 0.0, 0.0), scale=2.5, bbox_size=(0.75, 0.75, 0.75)),
    SceneObject(id="lamp_01", description="vintage brass desk lamp", mesh_path=MESH,
                position=(0.2, 0.0, 0.75), scale=1.0, bbox_size=(SIDE, SIDE, SIDE),
                spatial_relations=[SpatialRelation(relation="on_top_of", target_id="desk_01")]),
])
(M / "sample_scene_graph.json").write_text(g.model_dump_json(indent=2), encoding="utf-8")

feedback = VLMFeedback(
    is_valid=False, failed_relations=["lamp_01 on_top_of desk_01"],
    fix_suggestion="La lampada non e' sopra la scrivania: alzarla sulla superficie.")
(M / "sample_vlm_feedback.json").write_text(feedback.model_dump_json(indent=2), encoding="utf-8")

# Cubo glb minimale: Y verso l'alto nel file, origine al centro della base (Y da 0 a SIDE)
pos = [(-HALF, 0.0, -HALF), (HALF, 0.0, -HALF), (HALF, SIDE, -HALF), (-HALF, SIDE, -HALF),
       (-HALF, 0.0, HALF), (HALF, 0.0, HALF), (HALF, SIDE, HALF), (-HALF, SIDE, HALF)]
idx = [0,2,1,0,3,2, 4,5,6,4,6,7, 0,1,5,0,5,4, 2,3,7,2,7,6, 1,2,6,1,6,5, 3,0,4,3,4,7]
b = b"".join(struct.pack("<3f", *p) for p in pos) + struct.pack("<36H", *idx)
js = json.dumps({"asset": {"version": "2.0"}, "scene": 0, "scenes": [{"nodes": [0]}], "nodes": [{"mesh": 0}],
  "meshes": [{"primitives": [{"attributes": {"POSITION": 0}, "indices": 1}]}],
  "accessors": [{"bufferView": 0, "componentType": 5126, "count": 8, "type": "VEC3",
                 "min": [-HALF, 0.0, -HALF], "max": [HALF, SIDE, HALF]},
                {"bufferView": 1, "componentType": 5123, "count": 36, "type": "SCALAR"}],
  "bufferViews": [{"buffer": 0, "byteOffset": 0, "byteLength": 96, "target": 34962},
                  {"buffer": 0, "byteOffset": 96, "byteLength": 72, "target": 34963}],
  "buffers": [{"byteLength": len(b)}]}).encode()
js += b" " * (-len(js) % 4)
glb = struct.pack("<III", 0x46546C67, 2, 12 + 8 + len(js) + 8 + len(b)) \
    + struct.pack("<II", len(js), 0x4E4F534A) + js + struct.pack("<II", len(b), 0x004E4942) + b
(M / "dummy_asset.glb").write_bytes(glb)

# png di prova (gradiente)
w, h = 320, 180
raw = b"".join(b"\x00" + bytes(v for x in range(w) for v in (x * 255 // w, y * 255 // h, 140)) for y in range(h))


def chunk(t: bytes, d: bytes) -> bytes:
    return struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d))


(M / "sample_render.png").write_bytes(
    b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
    + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b""))
print("mock generati")
```

## `mocks/sample_scene_graph.json`
```json
{
  "scene_id": "demo_study",
  "lighting_preset": "morning_sun",
  "camera_position": [
    0.0,
    -4.0,
    2.0
  ],
  "camera_target": [
    0.0,
    0.0,
    0.8
  ],
  "camera_focal_mm": 35.0,
  "flythrough_keyframes": [],
  "objects": [
    {
      "id": "desk_01",
      "description": "wooden desk",
      "mesh_path": "mocks/dummy_asset.glb",
      "position": [
        0.0,
        0.0,
        0.0
      ],
      "rotation_deg": [
        0.0,
        0.0,
        0.0
      ],
      "scale": 2.5,
      "material_preset": null,
      "bbox_size": [
        0.75,
        0.75,
        0.75
      ],
      "spatial_relations": []
    },
    {
      "id": "lamp_01",
      "description": "vintage brass desk lamp",
      "mesh_path": "mocks/dummy_asset.glb",
      "position": [
        0.2,
        0.0,
        0.75
      ],
      "rotation_deg": [
        0.0,
        0.0,
        0.0
      ],
      "scale": 1.0,
      "material_preset": null,
      "bbox_size": [
        0.3,
        0.3,
        0.3
      ],
      "spatial_relations": [
        {
          "relation": "on_top_of",
          "target_id": "desk_01",
          "offset_m": 0.05
        }
      ]
    }
  ]
}
```

## `mocks/sample_vlm_feedback.json`
```json
{
  "is_valid": false,
  "missing_objects": [],
  "failed_relations": [
    "lamp_01 on_top_of desk_01"
  ],
  "fix_suggestion": "La lampada non e' sopra la scrivania: alzarla sulla superficie."
}
```

## `pyproject.toml`
```toml
[project]
name = "progetto-ai-applicata"
version = "0.1.0"
description = "C4 - Costruire scene 3D parlando"
requires-python = ">=3.10"
dependencies = [
    "pydantic>=2.6",
    "openai>=1.40",
    "python-dotenv>=1.0",
    "torch>=2.14.1",
    "open-clip-torch>=4.3.0",
    "pillow>=12.3.0",
    "numpy>=2.2.6",
    "requests>=2.34.2",
    "trimesh>=5.2.4",
]

[project.optional-dependencies]
voice = ["faster-whisper>=1.0", "av<19", "sounddevice>=0.4"]

[dependency-groups]
dev = ["pytest>=8"]

[tool.pytest.ini_options]
pythonpath = ["."]
```

## `README.md`
````md
# Progetto C4 - Costruire scene 3D parlando

Assistente vocale per Blender: si descrive una scena a voce, poi la si modifica ("sposta la lampada a sinistra"). Un LLM aggiorna un grafo di scena, gli asset arrivano da Poly Haven (CLIP) o da TripoSR, e un VLM controlla il render e fa correggere gli errori.

## Setup comune

```bash
uv sync
cp .env.example .env
ollama pull qwen3-vl:8b
uv run python main.py "sposta la lampada a sinistra"   # test end-to-end con gli stub
```

## Struttura della directory

```
progetto-c4/
├── pyproject.toml          # Gestito con uv
├── .env.example            # Variabili d'ambiente (copiare in .env)
├── README.md
├── main.py                 # Orchestratore leggero (chiama le 4 interfacce)
├── mocks/                  # Dati finti condivisi
├── runs/                   # Log delle esecuzioni (JSON)
└── src/
    ├── contracts.py        # [COMUNE] Schemi Pydantic condivisi
    ├── interfaces.py       # [COMUNE] Firme funzioni dei 4 moduli
    ├── llm_client.py       # [COMUNE] Client OpenAI-compatibile condiviso
    ├── blender_engine/     # Modulo 1 (A)
    ├── voice_agent/        # Modulo 2 (B)
    ├── asset_pipeline/     # Modulo 3 (C)
    └── eval_web/           # Modulo 4 (D)
```


## Regole

- `src/contracts.py`, `src/interfaces.py`, `src/llm_client.py` sono **[BLOCCATI]**: si cambiano solo dopo accordo nel gruppo.
- Ognuno lavora SOLO nella propria cartella e deve esporre le funzioni di `src/interfaces.py` in `api.py`.
  - Membro 1: `src/blender_engine/` - Membro 2: `src/voice_agent/`
  - Membro 3: `src/asset_pipeline/` - Membro 4: `src/eval_web/`
- Import sempre assoluti dal root: `from src.contracts import SceneGraph`.
- Convenzioni d'oro: Z in alto, metri, rotazioni in gradi.
- `uv run python mocks/_generate.py` rigenera i mock.

## `src/contracts.py`

Definisce con **Pydantic** la forma esatta dei dati che i 4 moduli si scambiano, così nessuno inventa formati diversi (es. `pos: [1,2,0]` contro `location: {x,y,z}`).

- `SceneGraph` / `SceneObject`: la scena (oggetti, posizioni, luci, camera) e le relazioni spaziali (`on_top_of`, `next_to`, `left_of`...).
- `SceneActionPlan`: le modifiche decise dall'LLM. L'LLM esprime **relazioni**, non coordinate: la quota esatta la calcola Blender dalle bounding box.
- `AssetResult`: l'asset trovato (CLIP) o generato (TripoSR).
- `VLMFeedback`: la critica del VLM sul render.
- `RunLog`: il log di ogni iterazione, che alimenta le pagine HTML.

Vantaggi: Codex scrive il proprio modulo rispettando le classi, Ollama risponde sempre con JSON valido, e i log si salvano con `.model_dump_json()`.

## `mocks/`

Dati finti ma validi, per testare il proprio codice dal Giorno 1 senza aspettare gli altri.

- `sample_scene_graph.json`: scena con scrivania e lampada (Membri 1 e 2).
- `sample_vlm_feedback.json`: finto errore del VLM, "la lampada non è sopra la scrivania" (Membri 2 e 4).
- `dummy_asset.glb`: un cubo 3D (Membri 1 e 3).
- `sample_render.png`: screenshot di prova per il VLM e le pagine HTML (Membro 4).

## Altri file condivisi

- `src/interfaces.py`: le firme ufficiali delle funzioni di ogni modulo.
- `src/llm_client.py`: client OpenAI-compatibile (Ollama o free tier cloud, si cambia da `.env`).
- `main.py`: orchestratore che collega i 4 moduli; si sostituiscono gli stub uno alla volta.


## Asset 3D (Modulo 3)

Modelli di [Poly Haven](https://polyhaven.com) (CC0). Powered by Poly Haven.

`resolve_asset(description)` riceve una descrizione **in inglese** e restituisce un `.glb`: cerca nel catalogo con CLIP ViT-B/32 fine-tuned, sotto la soglia di confidenza genera l'oggetto con TripoSR e, se qualcosa fallisce, restituisce il cubo di prova. I comandi si lanciano dalla radice del repository (PowerShell).

### Pesi, catalogo e primo avvio

I pesi non sono in Git. Dalla Release [modulo3-v1](https://github.com/r-bat05/Progetto-AI-applicata/releases/tag/modulo3-v1) scaricare nella radice del repository `modulo3_pesi.zip` (pesi fine-tuned, catalogo di 522 modelli, log del training), poi:

```powershell
uv sync
Expand-Archive modulo3_pesi.zip -DestinationPath data\asset_pipeline -Force
uv run python -m src.asset_pipeline.download    # miniature (il catalogo c'è già)
uv run python -m src.asset_pipeline.retrieve    # indice CLIP
uv run python -m src.asset_pipeline.api "wooden desk" "a wool rug"
```

Non usare `download --refresh`: un catalogo più recente cambia split, indice e risultati. Senza i pesi la ricerca usa CLIP zero-shot, per cui la soglia non è calibrata.

Senza GPU, gli oggetti sotto soglia (tappeti esclusi) si ottengono solo se già generati. Quelli dei test sono in `modulo3_triposr.zip`, nella stessa Release:

```powershell
Expand-Archive modulo3_triposr.zip -DestinationPath assets_cache -Force
```

### Valutazione

```powershell
uv run python -m src.asset_pipeline.evaluate --baseline    # CLIP zero-shot
uv run python -m src.asset_pipeline.evaluate --finetuned   # CLIP fine-tuned
uv run python -m src.asset_pipeline.evaluate --threshold   # soglia (serve l'indice)
uv run python -m src.asset_pipeline.export_metrics --train-log data\asset_pipeline\train_log.json
```

L'ultimo comando scrive `metrics.json` e `threshold.svg` in `src/asset_pipeline/metrics/`. Sul PC che ha fatto il training `--train-log` non serve.

| 50 query di test scritte a mano | Recall@1 | Recall@5 |
|---|---|---|
| zero-shot | 78,0% | 90,0% |
| fine-tuned | 84,0% | 90,0% |

La soglia è 0,253958 (`THRESHOLD` in `config.py`).

### Training (facoltativo: i pesi sono nella Release)

```powershell
uv run python -m src.asset_pipeline.train
```

Parte sempre da CLIP zero-shot e salva i checkpoint in `data/asset_pipeline/checkpoints/<run>/`. L'epoca migliore diventa attiva solo se supera in validazione i pesi già presenti: per rifare il training da zero, spostare prima `clip_finetuned.pt`. Con pesi nuovi vanno rifatti `evaluate --finetuned` e `--threshold`, copiati in `config.py` i due valori stampati e rilanciato `export_metrics` (senza `--train-log`).

### Generazione con TripoSR (GPU NVIDIA)

TripoSR non è tra le dipendenze di `uv` (versioni incompatibili). Su Colab con GPU T4, un comando per cella:

```
!git clone -b modulo_3__asset_pipeline https://github.com/r-bat05/Progetto-AI-applicata.git
%cd Progetto-AI-applicata
!git clone https://github.com/VAST-AI-Research/TripoSR.git third_party/TripoSR
!pip install -q trimesh omegaconf einops imageio rembg onnxruntime accelerate "transformers<5" "diffusers<0.40" "huggingface-hub<1.0"
!pip install -q scikit-build-core pybind11
!pip install -q --no-build-isolation git+https://github.com/tatsy/torchmcubes.git
!python -m src.asset_pipeline.generate --file src/asset_pipeline/inputs/missing_objects.txt
!python -m src.asset_pipeline.generate --file src/asset_pipeline/checks/step12_colab_objects.txt
!zip -qr triposr_assets.zip assets_cache/triposr data/asset_pipeline/generated
from google.colab import files; files.download("triposr_assets.zip")
```

Poi, nella radice del repository locale: `Expand-Archive triposr_assets.zip -DestinationPath . -Force`. Per un oggetto singolo: `python -m src.asset_pipeline.generate "a bean bag"`.

### Test

```powershell
uv run python -m src.asset_pipeline.generate --selftest    # senza GPU
uv run python -m src.asset_pipeline.checks.step12_run             # 30 descrizioni, atteso 0 errori
```

Senza i `.glb` di TripoSR e senza GPU, aggiungere `--allow-mock` a `step12_run`. L'integrazione con il Modulo 1 (`step12_integration`) richiede Blender: i comandi sono in `src/asset_pipeline/checks/prove_terminale.bat`.
````

## `src/__init__.py`
```py

```

## `src/contracts.py`
```py
"""CONTRATTI CONDIVISI - [BLOCCATO]: modificare solo previo accordo di gruppo.
Ammesse solo aggiunte di campi opzionali: mai rinominare o rimuovere.

Unico vocabolario dei dati scambiati tra i 4 moduli.

CONVENZIONI
- Unita' in metri, Z verso l'alto (scena Blender), rotazioni in GRADI.
- Assi: destra = +X, sinistra = -X, davanti = -Y, dietro = +Y
  (riferiti al mondo, NON alla posizione corrente della camera).
- Origine oggetti (pivot): centro della base inferiore (bottom-center della bbox).
- Percorsi: relativi alla radice del repository, con "/".
"""
from __future__ import annotations # per usare Vec3 = tuple[float, float, float] senza import TYPE_CHECKING

from typing import Literal, Optional # per i campi opzionali e per i Literal

# Cos'è pydantic:
# pydantic è una libreria Python per la validazione dei dati e la gestione dei modelli di dati.
# Ad esempio, puoi definire una classe che rappresenta un oggetto con determinati attributi e tipi di dati, e pydantic si occuperà di verificare che i dati forniti siano conformi a tali specifiche.
from pydantic import BaseModel, ConfigDict, Field, model_validator

Vec3 = tuple[float, float, float] # vettore 3D (x, y, z) per posizioni, rotazioni, dimensioni. In metri e gradi.

# Definiamo alcuni tipi letterali per rappresentare relazioni spaziali, preset di volo, preset di illuminazione e preset di materiali.
Relation = Literal["on_top_of", "next_to", "left_of", "right_of", "in_front_of", "behind"]
FlythroughPreset = Literal["orbit", "dolly_in", "pan_left", "pan_right"]
LightingPreset = Literal["morning_sun", "midday", "evening_warm", "night", "studio"]
MaterialPreset = Literal["oak_wood", "walnut_wood", "brushed_brass",
                         "black_metal", "white_plastic", "gray_fabric", "glass"]

# Definiamo una classe base Contract che eredita da BaseModel di pydantic. Questa classe serve come base per tutti i modelli di dati condivisi tra i moduli. La configurazione extra="forbid" indica che qualsiasi campo sconosciuto nei dati genererà un errore.
class Contract(BaseModel):
    """Base comune: i campi sconosciuti generano errore."""
    model_config = ConfigDict(extra="forbid") #Invece di incollare model_config = ConfigDict(extra="forbid") dentro ogni singola classe del file (SpatialRelation, SceneObject, CameraKeyframe, SceneGraph, Action), lo scrivi una volta sola in Contract e fai ereditare tutte le altre da Contract


class SpatialRelation(Contract):
    relation: Relation
    target_id: str                            # es. "desk_01"
    offset_m: float = 0.05                    # margine; ignorato per on_top_of


class SceneObject(Contract):
    id: str                                   # es. "lamp_01", id dell'oggetto nella scena, scelto dal Modulo B
    description: str                          # in INGLESE, usata da CLIP/TripoSR
    mesh_path: Optional[str] = None           # .glb trovato o generato (str perché è un percorso relativo, non un file aperto)
    position: Vec3 = (0.0, 0.0, 0.0)
    rotation_deg: Vec3 = (0.0, 0.0, 0.0)      # la rotazione serve solo per il rendering
    scale: float = Field(1.0, gt=0)           # fattore di scala uniforme (1.0 = dimensioni originali), Field serve per validare che sia >0
    material_preset: Optional[MaterialPreset] = None  # None = materiale originale
    bbox_size: Optional[Vec3] = None          # dimensioni reali (scritte dal Modulo A) della scatola di delimitazione (bounding box) dell'oggetto, in metri. None = non noto.
    spatial_relations: list[SpatialRelation] = Field(default_factory=list)  # relazioni spaziali con altri oggetti della scena (es. "lamp_01 on_top_of desk_01"). La lista può essere vuota se non ci sono relazioni, Field(default_factory=list) serve per inizializzare la lista vuota di default.
    
    # # Validazione: gli id degli oggetti devono essere univoci, @model_validator(mode="after") (che è una funzione che viene da pydantic) indica che questa funzione viene eseguita dopo la validazione dei campi del modello. La funzione _unique_ids() controlla se ci sono duplicati negli identificatori degli oggetti nella scena. Se vengono trovati duplicati, viene sollevata un'eccezione ValueError con un messaggio appropriato.
    # @model_validator(mode="after")
    # def _unique_ids(self):
    #     ids = [o.id for o in self.objects]
    #     if len(ids) != len(set(ids)): # Se la lunghezza della lista degli id è diversa dalla lunghezza del set degli id (che rimuove i duplicati), significa che ci sono duplicati.
    #         raise ValueError("Gli id degli oggetti devono essere univoci.")
    #     return self


class CameraKeyframe(Contract): # classe per rappresentare un fotogramma chiave della telecamera in una scena 3D
    frame: int # numero del fotogramma chiave (frame) nella sequenza temporale della scena
    position: Vec3 # posizione della telecamera nello spazio 3D, rappresentata come una tupla di tre valori (x, y, z) in metri
    target: Vec3 # punto verso cui la telecamera è rivolta, rappresentato come una tupla di tre valori (x, y, z) in metri
    focal_mm: float = Field(35.0, gt=0) # lunghezza focale della telecamera in millimetri, con un valore predefinito di 35.0 mm e vincolo che deve essere maggiore di 0


class SceneGraph(Contract):
    scene_id: str # identificatore univoco della scena, utile per distinguere tra diverse scene o progetti
    lighting_preset: LightingPreset = "morning_sun"
    camera_position: Vec3 = (0.0, -4.0, 2.0) # posizione della telecamera nello spazio 3D, rappresentata come una tupla di tre valori (x, y, z) in metri
    camera_target: Vec3 = (0.0, 0.0, 0.8) # punto verso cui la telecamera è rivolta, rappresentato come una tupla di tre valori (x, y, z) in metri
    camera_focal_mm: float = Field(35.0, gt=0) # lunghezza focale della telecamera in millimetri, con un valore predefinito di 35.0 mm e vincolo che deve essere maggiore di 0
    flythrough_keyframes: list[CameraKeyframe] = Field(default_factory=list) # lista di fotogrammi chiave della telecamera per creare un'animazione di volo attraverso la scena. Ogni fotogramma chiave contiene informazioni sulla posizione della telecamera, il punto verso cui è rivolta e la lunghezza focale. La lista può essere vuota se non ci sono fotogrammi chiave, Field(default_factory=list) serve per inizializzare la lista vuota di default.
    objects: list[SceneObject] = Field(default_factory=list) # lista di SceneObject presenti nella scena. Ogni oggetto contiene informazioni come l'identificatore univoco, la descrizione, il percorso del modello 3D, la posizione, la rotazione, la scala, il preset del materiale e le relazioni spaziali con altri oggetti. La lista può essere vuota se non ci sono oggetti nella scena, Field(default_factory=list) serve per inizializzare la lista vuota di default.

    # Validazione: gli id degli oggetti devono essere univoci, @model_validator(mode="after") (che è una funzione che viene da pydantic) indica che questa funzione viene eseguita dopo la validazione dei campi del modello. La funzione _unique_ids() controlla se ci sono duplicati negli identificatori degli oggetti nella scena. Se vengono trovati duplicati, viene sollevata un'eccezione ValueError con un messaggio appropriato.
    @model_validator(mode="after")
    def _unique_ids(self):
        ids = [o.id for o in self.objects]
        if len(ids) != len(set(ids)): # Se la lunghezza della lista degli id è diversa dalla lunghezza del set degli id (che rimuove i duplicati), significa che ci sono duplicati.
            raise ValueError("id degli oggetti duplicati")
        return self


class Action(Contract): # classe per rappresentare un'azione da eseguire su un oggetto nella scena 3D. Ogni azione può essere di diversi tipi, come aggiungere un oggetto, rimuovere un oggetto, spostare un oggetto, trasformare un oggetto, impostare il materiale di un oggetto, impostare l'illuminazione della scena, impostare la telecamera o animare la telecamera.
    """Campi usati da ciascuna op (* = obbligatorio):

    add_object       object_id*, description*, relations, material_preset
    remove_object    object_id*
    move_relative    object_id*, relations*  (sostituiscono quelle esistenti)
    transform_object object_id*, position_delta, rotation_delta_deg, scale_factor
    set_material     object_id*, material_preset*
    set_light        lighting_preset*
    set_camera       camera_focal_mm, camera_height_delta,
                     camera_distance_factor, camera_orbit_deg
    animate_camera   flythrough_preset*

    object_id in add_object e' scelto dal Modulo B (es. "lamp_01"), cosi'
    le azioni successive dello stesso piano possono riferirsi all'oggetto.
    position_delta mantiene la relazione on_top_of e rimuove le altre.
    """
    op: Literal[
        "add_object",
        "remove_object",
        "move_relative",
        "transform_object",
        "set_material",
        "set_light",
        "set_camera",
        "animate_camera",
    ]
    object_id: Optional[str] = None
    description: Optional[str] = None         # in INGLESE
    relations: list[SpatialRelation] = Field(default_factory=list)
    position_delta: Optional[Vec3] = None     # metri, assi del mondo
    rotation_delta_deg: Optional[Vec3] = None
    scale_factor: Optional[float] = Field(None, gt=0)
    material_preset: Optional[MaterialPreset] = None
    lighting_preset: Optional[LightingPreset] = None
    camera_focal_mm: Optional[float] = Field(None, gt=0)
    camera_height_delta: Optional[float] = None       # metri, positivo = piu' alta
    camera_distance_factor: Optional[float] = Field(None, gt=0)  # <1 = piu' vicina
    camera_orbit_deg: Optional[float] = None  # attorno al target, positivo = antiorario dall'alto
    flythrough_preset: Optional[FlythroughPreset] = None

    # Validazione: alcuni campi sono obbligatori per ciascun tipo di azione, @model_validator(mode="after") (che è una funzione che viene da pydantic) indica che questa funzione viene eseguita dopo la validazione dei campi del modello. La funzione _required_fields() controlla se i campi obbligatori per il tipo di azione specificato sono presenti. Se mancano campi obbligatori, viene sollevata un'eccezione ValueError con un messaggio appropriato.
    @model_validator(mode="after")
    def _required_fields(self):
        required = {
            "add_object": ("object_id", "description"),
            "remove_object": ("object_id",),
            "move_relative": ("object_id", "relations"),
            "transform_object": ("object_id",),
            "set_material": ("object_id", "material_preset"),
            "set_light": ("lighting_preset",),
            "set_camera": (),
            "animate_camera": ("flythrough_preset",),
        }
        missing = [f for f in required[self.op] if not getattr(self, f)]
        if missing:
            raise ValueError(f"{self.op}: campi mancanti {missing}")
        return self

'''
Gli if e il raise ValueError dentro ci sono comunque (non te li risparmia). 
Quello che ti risparmia @model_validator è il lavoro di agganciarli a mano: 
in una classe Pydantic non scrivi un normale __init__ 
(ci pensa già BaseModel a costruire l'oggetto e leggere i JSON), 
e non vuoi dover ricordare a tutti i moduli di chiamare grafo.controlla() prima di usarlo. 
Il decoratore @model_validator dice semplicemente a Pydantic: 
«esegui automaticamente questo controllo ogni volta che nasce un'istanza di questa classe».

Pydantic controlla già da solo ogni campo preso singolarmente: per esempio scale: 
float = Field(1.0, gt=0) blocca subito una scala negativa, e Literal[...] impedisce stringhe inventate. 
Non può però capire da solo regole che coinvolgono più campi insieme o un'intera lista; 
lì serve @model_validator(mode="after").

Quel mode="after" significa: prima lascia che Pydantic trasformi e controlli ogni singolo campo; 
dopo, sull'oggetto ormai costruito (self), fai gli ultimi controlli incrociati e restituiscilo con return self.
'''

class SceneActionPlan(Contract): # semplice classe che racchiude una lista di azioni da eseguire su una scena 3D. Ogni azione è rappresentata da un'istanza della classe Action, che contiene informazioni sul tipo di azione e sui parametri necessari per eseguirla.
    transcript: str = ""
    actions: list[Action]


class AssetResult(Contract):
    """Risultato del Modulo C.

    mesh_path: .glb in metri, dimensioni plausibili, origine al centro della
      base. Nel file e' Y-up (standard glTF) con il fronte verso +Z; Blender
      lo converte in Z-up con il fronte verso -Y.
    similarity_score: miglior punteggio nel catalogo, anche se si usa TripoSR.
    Se tutto fallisce: cubo di prova, source="mock", score 0.0, senza eccezioni.
    """
    mesh_path: str # percorso relativo del file .glb generato o trovato dal Modulo C, che rappresenta l'oggetto nella scena 3D. Il file .glb è in metri, con dimensioni plausibili e l'origine al centro della base dell'oggetto. Nel file .glb, l'asse Y è verso l'alto (Y-up), con il fronte dell'oggetto verso l'asse +Z. Quando il file viene importato in Blender, viene convertito in Z-up, con il fronte dell'oggetto verso l'asse -Y.
    source: Literal["polyhaven_clip", "triposr", "mock"] # "mock" = cubo di prova, senza eccezioni
    similarity_score: float # punteggio di similarità tra l'oggetto richiesto e quello trovato nel catalogo, anche se si utilizza TripoSR. Il punteggio è un valore numerico che indica quanto l'oggetto trovato sia simile a quello richiesto. Un punteggio più alto indica una maggiore somiglianza.
    metadata: dict = Field(default_factory=dict) # dizionario opzionale per memorizzare informazioni aggiuntive sull'oggetto, come il nome del modello, l'autore, la licenza, ecc. Il dizionario può essere vuoto se non ci sono informazioni aggiuntive, Field(default_factory=dict) serve per inizializzare il dizionario vuoto di default.


class VLMFeedback(Contract): # Il VLM è un modello di linguaggio visivo che fornisce feedback sulla validità della scena generata. La classe VLMFeedback rappresenta il feedback fornito dal VLM, indicando se la scena è valida o meno, quali oggetti mancano e quali relazioni spaziali non sono state rispettate. Inoltre, può fornire suggerimenti su come correggere eventuali problemi nella scena.
    is_valid: bool # indica se la scena generata è valida o meno, in base al feedback del VLM. Se is_valid è True, significa che la scena soddisfa i requisiti e le relazioni spaziali specificate. Se is_valid è False, significa che ci sono problemi nella scena che devono essere risolti.
    missing_objects: list[str] = Field(default_factory=list)
    failed_relations: list[str] = Field(default_factory=list)
    fix_suggestion: str = "" # suggerimenti su come correggere eventuali problemi nella scena, forniti dal VLM. Il campo fix_suggestion può contenere istruzioni su come aggiungere oggetti mancanti, modificare le relazioni spaziali o apportare altre modifiche necessarie per rendere la scena valida. Se non ci sono suggerimenti specifici, il campo può essere una stringa vuota.



class RunLog(Contract): # La classe RunLog rappresenta una singola iterazione della pipeline, utilizzata dalle pagine HTML (Modulo D).
    """Una iterazione della pipeline: usata dalle pagine HTML (Modulo D)."""
    run_id: str
    turn: int
    user_command: str
    verification_enabled: bool = True         # benchmark con/senza ciclo VLM
    audio_path: Optional[str] = None
    plan: Optional[SceneActionPlan] = None
    graph_before: Optional[SceneGraph] = None
    graph_after: Optional[SceneGraph] = None
    render_path: Optional[str] = None
    glb_path: Optional[str] = None
    assets: list[AssetResult] = Field(default_factory=list)
    vlm_feedback: Optional[VLMFeedback] = None
    attempt: int = 0
    duration_s: float = 0.0
```

## `src/interfaces.py`
```py
"""FIRME UFFICIALI dei 4 moduli - [BLOCCATO].
Ogni membro puo' scrivere quello che vuole nella propria cartella,
purche' esponga ESATTAMENTE queste funzioni (nel file api.py del modulo).
"""

# api.py espone funzioni semplici con questi nomi e parametri, senza self

from pathlib import Path # libreria standard di Python per la gestione dei percorsi dei file e delle directory in modo indipendente dal sistema operativo.
from typing import Callable, Optional, Protocol, Union # 
from .contracts import (AssetResult, SceneActionPlan, SceneGraph, VLMFeedback)

AssetResolver = Callable[[str], AssetResult] # Leggendo la riga pezzo per pezzo, significa «chiamo AssetResolver qualsiasi funzione che accetta una stringa e restituisce un AssetResult»

'''
Callable (importato da typing): indica un oggetto "chiamabile" con le parentesi tonde, quindi di fatto una funzione.

[str]: le parentesi quadre interne elencano i tipi degli argomenti in ingresso — qui ce n'è uno solo, una stringa (la descrizione dell'oggetto, es. "wooden desk").

AssetResult: il tipo del valore restituito dalla funzione, cioè il modello Pydantic che contiene il percorso del file .glb (mesh_path), la sorgente usata e lo score di similarità.
'''

class BlenderEngine(Protocol):          # Membro 1  -> src/blender_engine/api.py
    # definiamo una classe che rappresenta un protocollo per un motore di rendering basato su Blender. Un protocollo è una sorta di interfaccia che specifica quali metodi e attributi una classe deve implementare per essere considerata conforme al protocollo.
    # in questo caso, il protocollo BlenderEngine richiede che una classe implementi due metodi: apply_plan e render_scene.
    def apply_plan(self, graph: SceneGraph, plan: SceneActionPlan, resolver: AssetResolver) -> SceneGraph: ...
    def render_scene(self, graph: SceneGraph, output_dir: Path, tag: str = "step") -> tuple[SceneGraph, Path, Path]: """-> (grafo con bbox reali, output_dir/f'{tag}.png', output_dir/f'{tag}.glb')"""


class VoiceAgent(Protocol):             # Membro 2  -> src/voice_agent/api.py
    def plan_from_voice(self, command: Union[Path, str], graph: SceneGraph,
                        feedback: Optional[VLMFeedback] = None) -> SceneActionPlan:
        """command: path .wav oppure testo gia' trascritto"""


class AssetPipeline(Protocol):          # Membro 3  -> src/asset_pipeline/api.py
    def resolve_asset(self, description: str) -> AssetResult: ...


class Verifier(Protocol):               # Membro 4  -> src/eval_web/api.py
    def verify_render(self, render_path: Path, user_prompt: str,
                      graph: SceneGraph) -> VLMFeedback: ...
```

## `src/llm_client.py`
```py
"""Client LLM/VLM unico, OpenAI-compatibile - [BLOCCATO].
Per cambiare provider (Ollama / Google AI Studio / Groq / OpenRouter) basta .env.
"""
import base64
import os
from pathlib import Path
from typing import Optional, Type, TypeVar
from dotenv import load_dotenv
from openai import OpenAI
from pydantic import BaseModel

load_dotenv()
client = OpenAI(
    base_url=os.getenv("LLM_BASE_URL", "http://localhost:11434/v1"),
    api_key=os.getenv("LLM_API_KEY", "ollama"),
)
MODEL = os.getenv("LLM_MODEL", "qwen3-vl:8b")
VLM_MODEL = os.getenv("VLM_MODEL", MODEL)
T = TypeVar("T", bound=BaseModel)


def image_to_data_url(image_path: Path) -> str:
    """Converte un'immagine locale (es. render.png) in data URL base64 per il VLM."""
    b64 = base64.b64encode(image_path.read_bytes()).decode("utf-8")
    return f"data:image/png;base64,{b64}"


def structured_chat(
    messages: list[dict],
    schema: Type[T],
    temperature: float = 0.0,
    model: Optional[str] = None,
) -> T:
    """Chiama il modello forzando un JSON conforme a `schema` (Pydantic)."""
    r = client.chat.completions.create(
        model=model or MODEL,
        temperature=temperature,
        messages=messages,
        response_format={
            "type": "json_schema",
            "json_schema": {
                "name": schema.__name__,
                "schema": schema.model_json_schema(),
            },
        },
    )
    return schema.model_validate_json(r.choices[0].message.content)
```
