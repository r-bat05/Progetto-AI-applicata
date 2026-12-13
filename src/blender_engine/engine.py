import os
import subprocess
from pathlib import Path
from ..contracts import SceneGraph

BLENDER_BIN = os.getenv(
    "BLENDER_PATH",
    r"C:\Program Files\Blender Foundation\Blender 5.3\blender.exe",
)
WORKER_SCRIPT = Path(__file__).with_name("worker.py").resolve()


def render_scene(
    graph: SceneGraph,
    output_dir: Path = Path("outputs/latest"),
    tag: str = "step",
) -> tuple[SceneGraph, Path, Path]:
    repo_root = Path.cwd().resolve()
    output_dir = output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    # Salva i percorsi relativi originali per mantenere pulito il SceneGraph restituito
    original_paths = {obj.id: obj.mesh_path for obj in graph.objects}

    payload = graph.model_dump(mode="json")
    for obj_dict in payload["objects"]:
        mp = obj_dict.get("mesh_path")
        if mp and not Path(mp).is_absolute():
            obj_dict["mesh_path"] = str((repo_root / mp).resolve())

    import json
    input_json = output_dir / f"{tag}_input.json"
    input_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    cmd = [
        BLENDER_BIN,
        "--background",
        "--python",
        str(WORKER_SCRIPT),
        "--",
        str(input_json),
        str(output_dir),
        tag,
    ]
    subprocess.run(cmd, check=True)

    updated_json = output_dir / f"{tag}_updated.json"
    updated_data = json.loads(updated_json.read_text(encoding="utf-8"))
    for obj_dict in updated_data["objects"]:
        if obj_dict["id"] in original_paths:
            obj_dict["mesh_path"] = original_paths[obj_dict["id"]]

    updated_graph = SceneGraph.model_validate(updated_data)
    return updated_graph, output_dir / f"{tag}.png", output_dir / f"{tag}.glb"

# ==============================================================================
# RESOCONTO RIASSUNTIVO — src/blender_engine/engine.py
# ==============================================================================
#
# IN BREVE:
# `engine.py` è il ponte (launcher) tra l'ambiente Python principale del
# progetto (`.venv`) e l'interprete Python interno di Blender (`bpy`).
#
# COSA FA IN 3 PUNTI:
# 1. Serializza lo stato della scena: salva l'oggetto `SceneGraph` su disco in
#    formato JSON (`input_graph.json`) perché Blender è un eseguibile esterno
#    e non può ricevere oggetti Python direttamente in memoria.
# 2. Avvia Blender in background: lancia un sottoprocesso headless (`--background`)
#    che esegue `worker.py` passandogli i percorsi di input e output tramite CLI.
# 3. Ricarica e valida i risultati: al termine di Blender, legge
#    `updated_graph.json` (con le posizioni 3D calcolate), lo ri-valida con
#    Pydantic e restituisce `(updated_graph, render.png, scene.glb)`.
#
# PERCHÉ È STRUTTURATO COSÌ:
# Isola completamente la gestione del processo esterno, le variabili d'ambiente
# (`BLENDER_BIN`) e la serializzazione su disco dal resto dell'applicazione,
# permettendo ad `api.py` (e agli script di test) di trattare Blender come una
# semplice funzione Python sincrona.
#
# ==============================================================================
# SPIEGAZIONE DETTAGLIATA RIGA PER RIGA
# ==============================================================================
#
# ------------------------------------------------------------------------------
# 1. IMPORTAZIONI E CONFIGURAZIONE INIZIALE
# ------------------------------------------------------------------------------
# - `os`: modulo standard usato per leggere le variabili d'ambiente tramite
#   `os.getenv()`.
# - `subprocess`: modulo standard per avviare l'eseguibile di Blender come
#   processo esterno e attenderne il completamento.
# - `Path` (da `pathlib`): gestisce i percorsi di file e directory in modo
#   indipendente dal sistema operativo (Windows, Linux, macOS).
# - `load_dotenv` (da `dotenv`): carica le variabili definite nel file `.env`
#   nella root del progetto (es. `BLENDER_BIN`), rendendole disponibili in
#   `os.environ`.
# - `SceneGraph` (da `src.contracts`): modello Pydantic che definisce lo schema
#   ufficiale della scena 3D condiviso tra tutti i moduli.
#
# - `load_dotenv()`:
#   Viene invocata all'importazione del modulo per caricare subito le variabili
#   del file `.env` prima di qualsiasi chiamata a `render_scene`.
#
# - `WORKER_SCRIPT = Path(__file__).parent / "worker.py"`:
#   Ricava dinamicamente il percorso assoluto di `worker.py` partendo dalla
#   cartella in cui si trova `engine.py` (`__file__`), evitando errori dovuti
#   alla directory corrente da cui viene lanciato il programma.
#
# ------------------------------------------------------------------------------
# 2. FUNZIONE `render_scene(graph, output_dir) -> tuple[SceneGraph, Path, Path]`
# ------------------------------------------------------------------------------
# Parametri:
# - `graph: SceneGraph` -> Lo stato logico della scena da costruire in 3D.
# - `output_dir: Path = Path("outputs/latest")` -> Cartella in cui salvare
#   i JSON di scambio e gli artefatti prodotti. Il valore di default rende la
#   firma compatibile sia con `main.py` (`render_scene(graph)`) sia con i test
#   su cartelle dedicate (es. `outputs/test_run`).
#
# Valore di ritorno:
# - Restituisce una tupla composta da:
#     1. `updated_graph` (`SceneGraph` con le posizioni e dimensioni reali
#        calcolate da Blender);
#     2. `Path` al render 2D (`render.png`);
#     3. `Path` al modello 3D esportato (`scene.glb`).
#
# Funzionamento dettagliato:
#
# 1. `output_dir = output_dir.resolve()`
#    Converte `output_dir` in un percorso assoluto canonico. È fondamentale
#    perché Blender viene avviato come processo separato e potrebbe avere una
#    working directory diversa rispetto allo script chiamante.
#
# 2. `output_dir.mkdir(parents=True, exist_ok=True)`
#    Crea la cartella di output (e le eventuali sottocartelle mancanti) senza
#    sollevare errori se la directory esiste già.
#
# 3. `input_json = output_dir / "input_graph.json"`
#    `input_json.write_text(graph.model_dump_json(indent=2), encoding="utf-8")`
#    Serializza lo `SceneGraph` in JSON indentato e lo salva su disco. Funge
#    sia da file di ingresso per `worker.py` sia da copia di debug dello stato
#    prima dell'elaborazione 3D.
#
# 4. `blender_bin = os.getenv("BLENDER_BIN", "blender")`
#    Legge il percorso dell'eseguibile di Blender dalla variabile `BLENDER_BIN`
#    (necessaria ad esempio su Windows quando Blender non è nel PATH); se non
#    è definita, usa il comando standard `"blender"`.
#
# 5. `cmd = [blender_bin, "--background", "--python", str(WORKER_SCRIPT), "--", str(input_json), str(output_dir)]`
#    Costruisce la lista di argomenti da passare al sistema operativo:
#    - `blender_bin`: eseguibile di Blender da avviare.
#    - `--background`: modalità headless senza finestra grafica (consumo
#      minimo di RAM e avvio più rapido).
#    - `--python str(WORKER_SCRIPT)`: indica a Blender di eseguire `worker.py`
#      usando il proprio interprete Python interno (con accesso a `bpy`).
#    - `--`: separatore standard di Blender; tutto ciò che segue viene ignorato
#      dai flag di Blender e passato direttamente a `sys.argv` di `worker.py`.
#    - `str(input_json)` e `str(output_dir)`: i due argomenti posizionali letti
#      da `worker.py` per sapere quale JSON caricare e dove salvare gli output.
#
# 6. `subprocess.run(cmd, check=True)`
#    Avvia il comando e blocca l'esecuzione finché Blender non ha terminato.
#    L'opzione `check=True` solleva automaticamente `subprocess.CalledProcessError`
#    se Blender esce con un codice di errore (exit code diverso da 0).
#
# 7. `updated_graph = SceneGraph.model_validate_json((output_dir / "updated_graph.json").read_text(encoding="utf-8"))`
#    Al termine di Blender, legge `updated_graph.json` scritto da `worker.py`
#    e lo ri-valida tramite Pydantic per verificare che lo schema dati sia
#    rimasto integro.
#
# 8. `return updated_graph, output_dir / "render.png", output_dir / "scene.glb"`
#    Restituisce al chiamante lo `SceneGraph` aggiornato insieme ai percorsi
#    dell'immagine renderizzata e della scena 3D esportata.
# ==============================================================================