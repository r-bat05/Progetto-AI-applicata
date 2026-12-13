import os
import subprocess
from pathlib import Path
from dotenv import load_dotenv
from src.contracts import SceneGraph

load_dotenv()

WORKER_SCRIPT = Path(__file__).parent / "worker.py"


def render_scene(
    graph: SceneGraph, output_dir: Path = Path("outputs/latest")
) -> tuple[SceneGraph, Path, Path]:
    output_dir = output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    input_json = output_dir / "input_graph.json"
    input_json.write_text(graph.model_dump_json(indent=2), encoding="utf-8")

    blender_bin = os.getenv("BLENDER_BIN", "blender")
    cmd = [
        blender_bin,
        "--background",
        "--python",
        str(WORKER_SCRIPT),
        "--",
        str(input_json),
        str(output_dir),
    ]
    subprocess.run(cmd, check=True)

    updated_graph = SceneGraph.model_validate_json(
        (output_dir / "updated_graph.json").read_text(encoding="utf-8")
    )
    return updated_graph, output_dir / "render.png", output_dir / "scene.glb"

# ==============================================================================
# SPIEGAZIONE DETTAGLIATA DI src/blender_engine/engine.py
# ==============================================================================
#
# RUOLO DEL FILE NELL'ARCHITETTURA:
# Questo file funge da ponte (launcher) tra l'ambiente Python principale del
# progetto (.venv) e l'interprete Python interno di Blender (`bpy`). Poiché
# Blender gira come eseguibile separato e non può ricevere direttamente oggetti
# Python in memoria, `engine.py` serializza lo stato della scena su disco
# (`input_graph.json`), lancia Blender in modalità headless tramite `subprocess`,
# attende il completamento di `worker.py` e ricarica il risultato aggiornato.
#
# ------------------------------------------------------------------------------
# 1. IMPORTAZIONI E CONFIGURAZIONE INIZIALE
# ------------------------------------------------------------------------------
# - `os`: usato per leggere le variabili d'ambiente tramite `os.getenv()`.
# - `subprocess`: modulo standard Python per avviare processi esterni (in
#   questo caso l'eseguibile di Blender) e attenderne la terminazione.
# - `Path` (da `pathlib`): gestisce i percorsi dei file in modo portabile tra
#   sistemi operativi diversi (Windows, Linux, macOS).
# - `load_dotenv` (da `dotenv`): carica le variabili definite nel file `.env`
#   nella root del progetto (es. `BLENDER_BIN`), rendendole accessibili a `os`.
# - `SceneGraph` (da `src.contracts`): modello Pydantic che definisce lo schema
#   ufficiale della scena 3D (oggetti, luci, camera e relazioni spaziali).
#
# - `load_dotenv()`:
#   Eseguita all'importazione del modulo, popola `os.environ` con le chiavi
#   presenti in `.env` prima che `render_scene` venga chiamata.
#
# - `WORKER_SCRIPT = Path(__file__).parent / "worker.py"`:
#   Calcola dinamicamente il percorso assoluto di `worker.py` partendo dalla
#   cartella in cui risiede `engine.py` (`__file__`), evitando errori legati
#   alla directory corrente da cui viene lanciato il programma.
#
# ------------------------------------------------------------------------------
# 2. FUNZIONE `render_scene(graph, output_dir) -> tuple[SceneGraph, Path, Path]`
# ------------------------------------------------------------------------------
# Parametri:
# - `graph: SceneGraph` -> Lo stato della scena da costruire e renderizzare.
# - `output_dir: Path = Path("outputs/latest")` -> Cartella in cui salvare
#   tutti i file di scambio e gli artefatti prodotti; ha un valore di default
#   per permettere sia chiamate semplici (`render_scene(graph)`) sia test
#   su cartelle dedicate (es. `outputs/test_run`).
#
# Valore di ritorno:
# - Restituisce una tupla composta da:
#     1. `updated_graph` (`SceneGraph` con le posizioni e bounding box reali
#        calcolate da Blender);
#     2. `Path` al file immagine `render.png`;
#     3. `Path` al modello 3D esportato `scene.glb`.
#
# Funzionamento riga per riga:
#
# 1. `output_dir = output_dir.resolve()`
#    Converte `output_dir` in un percorso assoluto canonico. Questo è
#    fondamentale perché Blender verrà avviato come processo esterno e potrebbe
#    avere una working directory diversa rispetto allo script chiamante.
#
# 2. `output_dir.mkdir(parents=True, exist_ok=True)`
#    Crea la cartella di output (e le eventuali cartelle intermedie mancanti)
#    senza sollevare errori se la directory esiste già.
#
# 3. `input_json = output_dir / "input_graph.json"`
#    `input_json.write_text(graph.model_dump_json(indent=2), encoding="utf-8")`
#    Serializza l'oggetto Pydantic `SceneGraph` in formato JSON formattato e
#    lo salva su disco. Questo file serve sia come input per `worker.py` sia
#    come copia di debug dello stato prima dell'elaborazione 3D.
#
# 4. `blender_bin = os.getenv("BLENDER_BIN", "blender")`
#    Recupera il percorso dell'eseguibile di Blender dalla variabile d'ambiente
#    `BLENDER_BIN` (utile su Windows quando Blender non è nel PATH di sistema);
#    se non è impostata, usa il comando generico `"blender"`.
#
# 5. `cmd = [blender_bin, "--background", "--python", str(WORKER_SCRIPT), "--", str(input_json), str(output_dir)]`
#    Costruisce la lista di argomenti per il lancio da riga di comando:
#    - `blender_bin`: l'eseguibile di Blender da avviare.
#    - `--background`: esegue Blender in modalità headless (senza interfaccia
#      grafica, riducendo consumo di RAM e tempi di avvio).
#    - `--python str(WORKER_SCRIPT)`: indica a Blender di eseguire lo script
#      `worker.py` usando il proprio interprete Python interno (con accesso a `bpy`).
#    - `--`: separatore standard di Blender; tutto ciò che segue questo simbolo
#      viene ignorato dai flag di Blender e passato direttamente a `sys.argv`
#      dello script `worker.py`.
#    - `str(input_json)` e `str(output_dir)`: i due argomenti posizionali letti
#      da `worker.py` per sapere quale JSON caricare e dove salvare gli output.
#
# 6. `subprocess.run(cmd, check=True)`
#    Esegue il comando e blocca l'esecuzione di `engine.py` finché Blender non
#    ha terminato il rendering e l'export. Il parametro `check=True` fa sì che
#    venga sollevata automaticamente un'eccezione (`subprocess.CalledProcessError`)
#    se Blender termina con un codice di errore (exit code != 0).
#
# 7. `updated_graph = SceneGraph.model_validate_json((output_dir / "updated_graph.json").read_text(encoding="utf-8"))`
#    Al termine di Blender, legge il file `updated_graph.json` scritto da
#    `worker.py` (contenente le coordinate aggiornate dopo la risoluzione delle
#    relazioni spaziali e il calcolo delle bounding box) e lo ri-valida tramite
#    Pydantic per garantire che lo schema dei dati sia rimasto integro.
#
# 8. `return updated_graph, output_dir / "render.png", output_dir / "scene.glb"`
#    Restituisce al chiamante (`api.py` o `test_local.py`) lo `SceneGraph`
#    aggiornato insieme ai percorsi del render 2D e della scena 3D esportata.
# ==============================================================================