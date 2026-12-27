import os
import subprocess
from pathlib import Path
from dotenv import load_dotenv
from ..contracts import SceneGraph

load_dotenv()  # altrimenti BLENDER_PATH scritto nel .env viene ignorato

BLENDER_BIN = os.getenv(
    "BLENDER_PATH",
    r"C:\Program Files\Blender Foundation\Blender 5.3\blender.exe",
)
WORKER_SCRIPT = Path(__file__).with_name("worker.py").resolve()

# Cos'è il rendering? In questo contesto, il rendering è il processo di generazione di un'immagine 2D (PNG) o di un file 3D (GLB) a partire dal grafo della scena 3D. Il rendering calcola le posizioni reali degli oggetti, le luci, le ombre e le texture, producendo un output visivo che rappresenta la scena come apparirebbe in un ambiente reale.
# Per fare il rendering abbiamo bisogno di avviare Blender in un sottoprocesso separato, perché il rendering è un'operazione pesante e richiede l'accesso alle librerie di Blender. La funzione render_scene() si occupa di avviare questo processo e restituire i risultati.
def render_scene(
    graph: SceneGraph, # preso in input da apply_plan() in api.py, contiene la rappresentazione logica della scena 3D aggiornata con le azioni del piano. Non contiene ancora le posizioni reali degli oggetti, che saranno calcolate da Blender durante il rendering.
    output_dir: Path = Path("outputs/latest"), # cartella in cui salvare i file di output generati da Blender, come il PNG renderizzato e il GLB della scena. Il valore di default è "outputs/latest", ma può essere sovrascritto per test o esecuzioni multiple.
    tag: str = "step", # tag opzionale per distinguere i file di output generati in diverse fasi del processo. Ad esempio, si possono avere "step1", "step2", ecc. per salvare i risultati intermedi. È solo un nome di file e non influisce sul contenuto della scena.
) -> tuple[SceneGraph, Path, Path]:
    repo_root = Path.cwd().resolve() # ricava il percorso assoluto della cartella di lavoro corrente (cwd) e lo risolve in un percorso canonico. Questo è utile per costruire percorsi assoluti dei file di input e output, evitando problemi legati a percorsi relativi o simbolici.
    output_dir = output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True) # crea la cartella di output (e le eventuali sottocartelle mancanti) senza sollevare errori se la directory esiste già. In questo modo, Blender può scrivere i file di output senza problemi.

    original_paths = {obj.id: obj.mesh_path for obj in graph.objects} # crea un dizionario che mappa gli ID degli oggetti presenti nel grafo della scena ai loro percorsi originali dei file .glb. Questo è utile per ripristinare i percorsi originali dopo il rendering, poiché Blender potrebbe modificare i percorsi durante l'elaborazione.

    payload = graph.model_dump(mode="json") # serializza il grafo della scena in un dizionario JSON-like (payload) che può essere facilmente scritto su disco e letto da Blender. Questo payload contiene tutte le informazioni necessarie per ricostruire la scena 3D in Blender, comprese le proprietà degli oggetti, le relazioni spaziali e i percorsi dei file .glb.
    for obj_dict in payload["objects"]: # itera su tutti gli oggetti presenti nel payload della scena e verifica se il percorso del file .glb (mesh_path) è relativo. Se lo è, lo converte in un percorso assoluto risolvendo il percorso relativo rispetto alla cartella radice del repository (repo_root). In questo modo, Blender riceve percorsi assoluti dei file .glb, evitando problemi di risoluzione dei percorsi durante il rendering.
        mp = obj_dict.get("mesh_path")
        if mp and not Path(mp).is_absolute():
            obj_dict["mesh_path"] = str((repo_root / mp).resolve())

    import json
    input_json = output_dir / f"{tag}_input.json" # crea un percorso per il file JSON di input che sarà scritto nella cartella di output. Il nome del file include il tag specificato, ad esempio "step_input.json", per distinguere i file di input generati in diverse fasi del processo.
    input_json.write_text(json.dumps(payload, indent=2), encoding="utf-8") # scrive il payload serializzato in formato JSON nel file di input. Il parametro indent=2 rende il JSON leggibile con un'indentazione di 2 spazi, facilitando il debug e la verifica del contenuto del file.

    cmd = [
        BLENDER_BIN,
        "--background",
        "--python-exit-code",
        "1", # senza, un errore del worker esce con codice 0 e non viene intercettato da subprocess.run(). Serve a far capire a worker.py che deve eseguire il rendering della scena. In pratica, è un flag che indica al worker di procedere con l'elaborazione.
        "--python",
        str(WORKER_SCRIPT), # indica a Blender di eseguire lo script worker.py utilizzando il proprio interprete Python interno. Questo script contiene la logica per leggere il file JSON di input, ricostruire la scena 3D, calcolare le posizioni reali degli oggetti e scrivere i file di output (PNG e GLB).
        "--",
        str(input_json), # passa il percorso del file JSON di input come argomento a worker.py, che sarà eseguito all'interno di Blender. Worker.py leggerà questo file per ricostruire la scena 3D e calcolare le posizioni reali degli oggetti.
        str(output_dir), # passa il percorso della cartella di output come argomento a worker.py, che sarà eseguito all'interno di Blender. Worker.py scriverà i file di output (PNG e GLB) in questa cartella.
        tag,
    ]
    subprocess.run(cmd, check=True)

    # adesso che Blender ha terminato l'elaborazione, leggiamo il file JSON aggiornato generato da worker.py, che contiene le posizioni reali degli oggetti calcolate durante il rendering. Ripristiniamo i percorsi originali dei file .glb per garantire che il grafo della scena aggiornato mantenga i riferimenti corretti agli asset originali.
    updated_json = output_dir / f"{tag}_updated.json"
    updated_data = json.loads(updated_json.read_text(encoding="utf-8"))
    for obj_dict in updated_data["objects"]:
        if obj_dict["id"] in original_paths:
            obj_dict["mesh_path"] = original_paths[obj_dict["id"]]

    updated_graph = SceneGraph.model_validate(updated_data) # model_validate() (fornito da Pydantic) ricostruisce un oggetto SceneGraph a partire dal dizionario aggiornato (updated_data) letto dal file JSON generato da Blender. Questo oggetto contiene le posizioni reali degli oggetti calcolate durante il rendering, insieme alle altre proprietà della scena.
    return updated_graph, output_dir / f"{tag}.png", output_dir / f"{tag}.glb" # rispettivamente restituisce il grafo aggiornato con le posizioni reali degli oggetti, il percorso del file PNG renderizzato e il percorso del file GLB della scena. Questi valori possono essere utilizzati dal chiamante per ulteriori elaborazioni o visualizzazioni della scena 3D.
# il png sarà poi letto dal VLM per la valutazione della qualità del rendering rispetto al prompt dell'utente, mentre il glb può essere scaricato o visualizzato in un visualizzatore 3D.
