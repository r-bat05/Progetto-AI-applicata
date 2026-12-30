## `src/blender_engine/__init__.py`
```py

```

## `src/blender_engine/api.py`
```py
import math
from pathlib import Path
from ..contracts import ( # importiamo i modelli Pydantic definiti in contracts.py, che rappresentano le strutture dati condivise tra i moduli del progetto.
    CameraKeyframe,
    FlythroughPreset,
    SceneActionPlan,
    SceneGraph,
    SceneObject,
    Vec3,
)
from ..interfaces import AssetResolver # importiamo il tipo AssetResolver definito in interfaces.py, che rappresenta la firma della funzione di risoluzione degli asset 3D.
from .engine import render_scene as _render_scene

# Ricorda: il resolver è fornito dal modulo C (asset_pipeline) e viene passato come callback dal main.py. Non è definito qui, ma viene usato per ottenere i percorsi dei file .glb degli oggetti da aggiungere alla scena.
# Il resolver viene passato ad apply_plan() dal file main.py

def _build_flythrough_keyframes( # genera una lista di keyframe per la telecamera in base alla posizione iniziale, al target, alla lunghezza focale e al preset di movimento specificato. I keyframe rappresentano le posizioni della telecamera in momenti specifici durante l'animazione.
    cam_pos: Vec3, cam_target: Vec3, focal_mm: float, preset: FlythroughPreset
) -> list[CameraKeyframe]:
    num_frames = 60
    px, py, pz = cam_pos
    tx, ty, tz = cam_target
    dx, dy = px - tx, py - ty
    radius = max(math.hypot(dx, dy), 1.5)
    start_angle = math.atan2(dy, dx)
    keyframes: list[CameraKeyframe] = []

    for frame in range(1, num_frames + 1):
        t = (frame - 1) / (num_frames - 1)
        if preset == "orbit":
            angle = start_angle + t * 2.0 * math.pi
            pos = (tx + radius * math.cos(angle), ty + radius * math.sin(angle), pz)
        elif preset == "dolly_in":
            factor = 1.0 - 0.45 * t
            pos = (tx + dx * factor, ty + dy * factor, pz + (tz - pz) * 0.25 * t)
        elif preset == "pan_left":
            angle = start_angle - math.radians(35.0) * t
            pos = (tx + radius * math.cos(angle), ty + radius * math.sin(angle), pz)
        else:  # pan_right
            angle = start_angle + math.radians(35.0) * t
            pos = (tx + radius * math.cos(angle), ty + radius * math.sin(angle), pz)

        keyframes.append(
            CameraKeyframe(
                frame=frame,
                position=(round(pos[0], 4), round(pos[1], 4), round(pos[2], 4)),
                target=cam_target,
                focal_mm=focal_mm,
            )
        )
    return keyframes


def apply_plan( # prende il grafo della scena e il piano di azioni, e restituisce un nuovo grafo aggiornato in memoria senza avviare Blender. Per grafo qui si intende la rappresentazione logica della scena 3D, che contiene informazioni sugli oggetti, le loro posizioni, le relazioni spaziali e altre proprietà.
    graph: SceneGraph, plan: SceneActionPlan, resolver: AssetResolver
) -> SceneGraph:
    g = graph.model_copy(deep=True) # crea una copia profonda del grafo della scena, in modo da non modificare l'originale. Questo permette di confrontare lo stato della scena prima e dopo l'applicazione del piano di azioni.

    for a in plan.actions: # itera su tutte le azioni atomiche presenti nel piano, gestendo tutte le operazioni previste da contracts.py. Ogni azione rappresenta un'operazione specifica da eseguire sulla scena, come aggiungere o rimuovere oggetti, spostare oggetti, modificare materiali, impostare luci o telecamere.
        if a.op == "add_object" and a.object_id and a.description:
            asset = resolver(a.description) # il resolver è una funzione che prende una descrizione testuale dell'oggetto e restituisce un AssetResult contenente il percorso del file .glb (mesh_path), la sorgente usata e lo score di similarità. In questo modo, il Modulo A può ottenere il modello 3D corrispondente alla descrizione fornita dall'utente.
            g.objects = [o for o in g.objects if o.id != a.object_id] # garantisce l'idempotenza rimuovendo eventuali oggetti preesistenti con lo stesso id prima di inserire il nuovo SceneObject aggiornato. In questo modo, se l'utente richiede di aggiungere un oggetto con lo stesso id più volte, il grafo della scena non conterrà duplicati.
            g.objects.append( # aggiunge un nuovo oggetto alla scena con le proprietà specificate dall'azione. Il nuovo oggetto viene creato come istanza di SceneObject, che contiene l'id, la descrizione, il percorso del file .glb, il preset del materiale e le relazioni spaziali opzionali.
                SceneObject(
                    id=a.object_id,
                    description=a.description,
                    mesh_path=asset.mesh_path,
                    material_preset=a.material_preset,
                    spatial_relations=list(a.relations),
                )
            )

        elif a.op == "remove_object" and a.object_id:
            g.objects = [o for o in g.objects if o.id != a.object_id] # rimuove l'oggetto il cui id corrisponde a a.object_id dalla lista degli oggetti della scena. In questo modo, l'oggetto viene eliminato dalla scena e non sarà più presente nel grafo aggiornato.
            for obj in g.objects: # itera su tutti gli oggetti rimanenti nella scena e rimuove eventuali relazioni spaziali che coinvolgono l'oggetto appena rimosso. In questo modo, il grafo della scena rimane coerente e non contiene riferimenti a oggetti inesistenti.
                obj.spatial_relations = [
                    r for r in obj.spatial_relations if r.target_id != a.object_id
                ]

        elif a.op == "move_relative" and a.object_id:
            for obj in g.objects: # cerca l'oggetto già presente nella scena il cui id corrisponde a a.object_id e aggiorna la sua spatial_relation. In questo modo, l'oggetto viene spostato rispetto a un altro oggetto target specificato dall'azione, senza modificare direttamente le coordinate dell'oggetto. Sarà poi worker.py in Blender a ricalcolare le nuove coordinate (x, y, z) usando le bounding box reali degli oggetti coinvolti nella relazione spaziale.
                if obj.id == a.object_id:
                    obj.spatial_relations = list(a.relations)
                    break

        elif a.op == "transform_object" and a.object_id: # gestisce le trasformazioni di un oggetto esistente nella scena, come spostamento, rotazione e scala. L'azione specifica quali trasformazioni applicare all'oggetto identificato da a.object_id.
            for obj in g.objects: # itera su tutti gli oggetti nella scena e cerca l'oggetto il cui id corrisponde a a.object_id. Una volta trovato, applica le trasformazioni specificate nell'azione, aggiornando le proprietà position, rotation_deg e scale dell'oggetto. Le trasformazioni vengono applicate in modo incrementale, sommando i delta alle coordinate esistenti dell'oggetto.
                if obj.id == a.object_id:
                    if a.position_delta is not None:
                        px, py, pz = obj.position
                        dx, dy, dz = a.position_delta
                        obj.position = (round(px + dx, 4), round(py + dy, 4), round(pz + dz, 4))
                        # Come da contratto: position_delta mantiene on_top_of e rimuove le altre
                        obj.spatial_relations = [
                            r for r in obj.spatial_relations if r.relation == "on_top_of"
                        ]
                    if a.rotation_delta_deg is not None:
                        rx, ry, rz = obj.rotation_deg
                        drx, dry, drz = a.rotation_delta_deg
                        obj.rotation_deg = (
                            round(rx + drx, 4),
                            round(ry + dry, 4),
                            round(rz + drz, 4),
                        )
                    if a.scale_factor is not None:
                        obj.scale = round(obj.scale * a.scale_factor, 4)
                    break

        elif a.op == "set_material" and a.object_id and a.material_preset:
            for obj in g.objects:
                if obj.id == a.object_id:
                    obj.material_preset = a.material_preset
                    break

        elif a.op == "set_light" and a.lighting_preset:
            g.lighting_preset = a.lighting_preset

        elif a.op == "set_camera":
            if a.camera_focal_mm is not None:
                g.camera_focal_mm = a.camera_focal_mm
            cx, cy, cz = g.camera_position
            tx, ty, tz = g.camera_target
            if a.camera_height_delta is not None:
                cz = max(0.2, cz + a.camera_height_delta)
            if a.camera_distance_factor is not None:
                cx = tx + (cx - tx) * a.camera_distance_factor
                cy = ty + (cy - ty) * a.camera_distance_factor
                cz = max(0.2, tz + (cz - tz) * a.camera_distance_factor)
            if a.camera_orbit_deg is not None:
                rad = math.radians(a.camera_orbit_deg)
                dx, dy = cx - tx, cy - ty
                cx = tx + dx * math.cos(rad) - dy * math.sin(rad)
                cy = ty + dx * math.sin(rad) + dy * math.cos(rad)
            g.camera_position = (round(cx, 4), round(cy, 4), round(cz, 4))

        elif a.op == "animate_camera" and a.flythrough_preset:
            g.flythrough_keyframes = _build_flythrough_keyframes(
                g.camera_position, g.camera_target, g.camera_focal_mm, a.flythrough_preset
            )

    return g


# Cos'è il rendering? In questo contesto, il rendering è il processo di generazione di un'immagine 2D (PNG) o di un file 3D (GLB) a partire dal grafo della scena 3D. Il rendering calcola le posizioni reali degli oggetti, le luci, le ombre e le texture, producendo un output visivo che rappresenta la scena come apparirebbe in un ambiente reale.
# Per fare il rendering abbiamo bisogno di avviare Blender in un sottoprocesso separato, perché il rendering è un'operazione pesante e richiede l'accesso alle librerie di Blender. La funzione render_scene() si occupa di avviare questo processo e restituire i risultati.
def render_scene( # prende il grafo della scena aggiornato e avvia il rendering in Blender, restituendo un nuovo grafo con le bounding box reali calcolate, il percorso del file PNG renderizzato e il percorso del file GLB della scena. Il rendering viene eseguito in un sottoprocesso separato, quindi questa funzione può richiedere più tempo rispetto ad apply_plan.
    graph: SceneGraph,
    output_dir: Path = Path("outputs/latest"),
    tag: str = "step",
) -> tuple[SceneGraph, Path, Path]:
    return _render_scene(graph, output_dir, tag)
```

## `src/blender_engine/engine.py`
```py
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
```

## `src/blender_engine/test_local.py`
```py
from pathlib import Path
from src.contracts import (
    Action,
    AssetResult,
    SceneActionPlan,
    SceneGraph,
    SceneObject,
    SpatialRelation,
)
from src.blender_engine.api import apply_plan, render_scene


def dummy_resolver(description: str) -> AssetResult:
    return AssetResult(
        mesh_path="mocks/dummy_asset.glb",
        source="polyhaven_clip",
        similarity_score=0.95,
    )


def main():
    # Costruiamo il SceneGraph di partenza direttamente con i nuovi contratti
    # (mocks/sample_scene_graph.json su main usa ancora il vecchio campo singolare)
    graph = SceneGraph(
        scene_id="demo_study",
        lighting_preset="morning_sun",
        camera_position=(3.0, -3.0, 2.0),
        camera_target=(0.0, 0.0, 0.8),
        camera_focal_mm=35.0,
        objects=[
            SceneObject(
                id="desk_01",
                description="wooden desk",
                mesh_path=None,
                position=(0.0, 0.0, 0.0),
                scale=1.0,
            ),
            SceneObject(
                id="lamp_01",
                description="vintage brass desk lamp",
                mesh_path=None,
                position=(0.0, 0.0, 0.0),
                scale=1.0,
                spatial_relations=[
                    SpatialRelation(relation="on_top_of", target_id="desk_01")
                ],
            ),
        ],
    )

    plan = SceneActionPlan(
        transcript="Aggiungi una pianta a destra della scrivania, imposta legno di noce e animazione orbit",
        actions=[
            Action(
                op="set_material",
                object_id="desk_01",
                material_preset="walnut_wood",
            ),
            Action(
                op="add_object",
                object_id="plant_01",
                description="green potted plant",
                material_preset="gray_fabric",
                relations=[
                    SpatialRelation(relation="right_of", target_id="desk_01", offset_m=0.1)
                ],
            ),
            Action(
                op="animate_camera",
                flythrough_preset="orbit",
            ),
        ],
    )

    planned_graph = apply_plan(graph, plan, dummy_resolver)
    updated_graph, png, glb = render_scene(
        planned_graph, Path("outputs/test_run"), tag="test"
    )

    print("Render creato:", png)
    print("GLB creato:", glb)
    print("Keyframe flythrough generati:", len(updated_graph.flythrough_keyframes))
    for obj in updated_graph.objects:
        print(f"- {obj.id}: pos={obj.position}, bbox_size={obj.bbox_size}")


if __name__ == "__main__":
    main()
```

## `src/blender_engine/worker.py`
```py
import json # per leggere/scrivere JSON
import math # per convertire gradi in radianti
import sys # per leggere gli argomenti da riga di comando
from pathlib import Path # per gestire i percorsi dei file in modo indipendente dal sistema operativo
import bpy # blender python
from mathutils import Matrix, Vector # ci serve per calcolare le bounding box degli oggetti nella scena 3D, i vettori come vedremo avranno 3 dimensioni
# Matrix invece serve per calcolare la trasformazione di un oggetto nello spazio 3D, ad esempio per applicare rotazioni o traslazioni.

# questi sono i preset dei materiali base che vengono assegnati agli oggetti in base alla loro descrizione o al preset specificato. Ogni preset contiene un colore RGBA, un valore di roughness e un valore di metallic.
MATERIAL_PRESETS = {
    "oak_wood": ((0.55, 0.36, 0.18, 1.0), 0.65, 0.0),
    "walnut_wood": ((0.24, 0.13, 0.07, 1.0), 0.60, 0.0),
    "brushed_brass": ((0.82, 0.66, 0.28, 1.0), 0.30, 0.88),
    "black_metal": ((0.08, 0.08, 0.09, 1.0), 0.35, 0.85),
    "white_plastic": ((0.90, 0.90, 0.90, 1.0), 0.40, 0.0),
    "gray_fabric": ((0.42, 0.43, 0.45, 1.0), 0.90, 0.0),
    "glass": ((0.75, 0.88, 0.96, 1.0), 0.08, 0.0),
}


def get_world_bbox(obj) -> tuple[Vector, Vector]: # calcola la bounding box dell'oggetto `obj` nel sistema di coordinate del mondo. Restituisce una tupla contenente due vettori: il minimo (min_v) e il massimo (max_v) della bounding box.
    bpy.context.view_layer.update()
    corners = [obj.matrix_world @ Vector(corner) for corner in obj.bound_box]
    min_v = Vector((min(c.x for c in corners), min(c.y for c in corners), min(c.z for c in corners))) # 3 dimensioni
    max_v = Vector((max(c.x for c in corners), max(c.y for c in corners), max(c.z for c in corners)))
    return min_v, max_v


def create_material(name: str, rgba: tuple[float, float, float, float], roughness: float = 0.5, metallic: float = 0.0): # crea un materiale in Blender con il nome specificato, il colore RGBA, il valore di roughness e il valore di metallic. Restituisce l'oggetto materiale creato.
    mat = bpy.data.materials.new(name=name) # crea un nuovo materiale con il nome specificato. Se il materiale esiste già, viene sovrascritto. Come si vede stiamo usando bpy.
    if mat.node_tree is None:
        mat.use_nodes = True
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    if bsdf:
        bsdf.inputs["Base Color"].default_value = rgba
        bsdf.inputs["Roughness"].default_value = roughness
        bsdf.inputs["Metallic"].default_value = metallic
    return mat # oggetto di bpy


def assign_material(obj, spec: dict): # assegna un materiale all'oggetto `obj` in base alle specifiche fornite nel dizionario `spec`. Se è presente un preset di materiale, viene utilizzato; altrimenti, viene assegnato un materiale base in base alla descrizione dell'oggetto.
    if not hasattr(obj, "data") or obj.data is None:
        return

    preset = spec.get("material_preset")
    if preset and preset in MATERIAL_PRESETS:
        rgba, roughness, metallic = MATERIAL_PRESETS[preset]
        obj.data.materials.clear()
        obj.data.materials.append(create_material(f"Mat_{spec['id']}_{preset}", rgba, roughness, metallic))
        return

    # Se material_preset e' None, conserva i materiali originali del .glb;
    # assegna un materiale base solo alle mesh primitive senza materiali
    if len(obj.data.materials) > 0:
        return

    desc = spec.get("description", "").lower()
    if "lamp" in desc or "brass" in desc:
        rgba, r, m = MATERIAL_PRESETS["brushed_brass"]
    elif "desk" in desc or "table" in desc or "wood" in desc:
        rgba, r, m = MATERIAL_PRESETS["oak_wood"]
    else:
        rgba, r, m = (0.72, 0.72, 0.72, 1.0), 0.60, 0.0
    obj.data.materials.append(create_material(f"Mat_{spec['id']}", rgba, r, m))


def create_floor(): # crea un piano di pavimento nella scena 3D iniziale con dimensioni specificate e lo posiziona all'origine. Assegna un materiale al pavimento per simulare un aspetto realistico.
    bpy.ops.mesh.primitive_plane_add(size=12.0, location=(0.0, 0.0, 0.0))
    floor = bpy.context.active_object
    floor.name = "SceneFloor"
    floor.data.materials.append(create_material("Mat_Floor", (0.78, 0.76, 0.72, 1.0), roughness=0.85, metallic=0.0))


def load_and_normalize_glb(mesh_path: str, scale_factor: float): # carica un file GLB nella scena 3D, normalizza la scala e il pivot dell'oggetto, rimuove eventuali luci o camere incluse nel file e restituisce l'oggetto principale importato. Se il file non contiene mesh, crea un cubo segnaposto.
    before = set(bpy.data.objects)
    bpy.ops.import_scene.gltf(filepath=mesh_path) # importa il file GLB specificato nella scena 3D di Blender. Tutti gli oggetti importati vengono aggiunti alla scena corrente.
    imported = [o for o in bpy.data.objects if o not in before] # crea una lista di oggetti importati confrontando gli oggetti presenti nella scena prima e dopo l'importazione. In questo modo, possiamo identificare quali oggetti sono stati aggiunti dalla funzione di importazione.

    mesh_objs = [o for o in imported if o.type == "MESH"] # filtra gli oggetti importati per ottenere solo quelli di tipo "MESH", che rappresentano le mesh 3D effettive. Questi oggetti saranno quelli su cui verranno applicate le trasformazioni e le normalizzazioni.
    other_objs = [o for o in imported if o.type != "MESH"] # filtra gli oggetti importati per ottenere quelli che non sono di tipo "MESH", come luci, camere o nodi EMPTY. Questi oggetti verranno rimossi dalla scena, poiché non sono necessari per la rappresentazione della mesh principale.

    if not mesh_objs: # se non ci sono mesh importate, crea un cubo segnaposto nella scena e restituisce l'oggetto cubo. Questo garantisce che ci sia sempre almeno un oggetto nella scena, anche se il file GLB non conteneva mesh valide.
        for o in other_objs: # rimuove eventuali oggetti non mesh importati dalla scena, come luci o camere, per evitare conflitti o oggetti indesiderati nella scena finale.
            bpy.data.objects.remove(o, do_unlink=True)
        bpy.ops.mesh.primitive_cube_add(size=1.0)
        return bpy.context.active_object

    # Sgancia le mesh da eventuali nodi EMPTY genitori mantenendo posizione/scala nel mondo
    bpy.ops.object.select_all(action="DESELECT")
    for m in mesh_objs:
        m.select_set(True)
    bpy.context.view_layer.objects.active = mesh_objs[0]
    bpy.ops.object.parent_clear(type="CLEAR_KEEP_TRANSFORM")

    # Rimuove luci, camere o empty inclusi dentro il .glb
    for o in other_objs:
        bpy.data.objects.remove(o, do_unlink=True)

    # Unisce tutte le sotto-parti in un'unica mesh
    if len(mesh_objs) > 1:
        bpy.ops.object.join()
    obj = bpy.context.active_object

    # Mantiene le dimensioni reali in metri del .glb, applicando solo scale_factor
    if abs(scale_factor - 1.0) > 1e-6:
        obj.scale = (
            obj.scale.x * scale_factor,
            obj.scale.y * scale_factor,
            obj.scale.z * scale_factor,
        )

    # Allinea il centro della base all'origine (0, 0, 0) e consolida la geometria
    min_v, max_v = get_world_bbox(obj)
    cx = (min_v.x + max_v.x) / 2.0
    cy = (min_v.y + max_v.y) / 2.0
    bz = min_v.z
    obj.location = (obj.location.x - cx, obj.location.y - cy, obj.location.z - bz)

    bpy.ops.object.select_all(action="DESELECT")
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
    return obj


def import_or_create_object(spec: dict): # importa un oggetto nella scena 3D in base alle specifiche fornite nel dizionario `spec`. Se è presente un percorso di mesh valido, importa il file GLB; altrimenti, crea un cubo segnaposto. Applica la scala, la rotazione e la posizione specificate, assegna un materiale e restituisce l'oggetto creato o importato.
    mesh_path = spec.get("mesh_path")
    s = float(spec.get("scale", 1.0))

    if mesh_path and Path(mesh_path).exists():
        obj = load_and_normalize_glb(mesh_path, s)
    else:
        bpy.ops.mesh.primitive_cube_add(size=1.0)
        obj = bpy.context.active_object
        obj.data.transform(Matrix.Translation((0.0, 0.0, 0.5))) # sposta il cubo in modo che la base sia a z=0.0, invece che al centro dell'oggetto (z=0.5)
        desc = spec.get("description", "").lower()
        if "lamp" in desc:
            obj.scale = (0.25 * s, 0.25 * s, 0.4 * s)
        elif "desk" in desc or "table" in desc:
            obj.scale = (1.6 * s, 0.8 * s, 0.75 * s)
        else:
            obj.scale = (0.5 * s, 0.5 * s, 0.5 * s)

    obj.name = spec["id"]
    assign_material(obj, spec)

    # Applica la rotazione specificata nel dizionario `spec`
    rx, ry, rz = spec.get("rotation_deg", [0.0, 0.0, 0.0])
    obj.rotation_mode = "XYZ"
    obj.rotation_euler = (math.radians(rx), math.radians(ry), math.radians(rz))

    px, py, pz = spec.get("position", [0.0, 0.0, 0.0])
    obj.location = (px, py, pz)

    # Allinea la base dell'oggetto alla quota z (0.0 se non specificata)
    min_v, _ = get_world_bbox(obj)
    obj.location.z += max(0.0, pz) - min_v.z
    return obj


def resolve_relations(objects_map: dict, specs: list[dict]): # risolve le relazioni spaziali tra gli oggetti nella scena 3D in base alle specifiche fornite nel dizionario `specs`. Per ogni oggetto, verifica se ci sono relazioni definite e calcola la posizione dell'oggetto rispetto al target specificato. Le relazioni supportate includono "on_top_of", "left_of", "right_of", "next_to", "in_front_of" e "behind". La funzione aggiorna le posizioni degli oggetti nella scena in base alle relazioni definite.
    for spec in specs:
        relations = spec.get("spatial_relations") or []
        if not relations:
            continue
        obj = objects_map[spec["id"]]
        # Tolto px, py: prima venivano ri-sommati come offset e facevano derivare l'oggetto
        # Controlla se l'oggetto poggia su un supporto valido (es. una scrivania)
        has_support = any(
            r["relation"] == "on_top_of" and r["target_id"] in objects_map
            for r in relations
        )

        # Esegue prima "on_top_of" (fissa la quota d'appoggio) e poi le relazioni laterali
        for rel in sorted(relations, key=lambda r: r["relation"] != "on_top_of"):
            target = objects_map.get(rel["target_id"])
            if not target:
                continue

            t_min, t_max = get_world_bbox(target)
            o_min, o_max = get_world_bbox(obj)
            offset = float(rel.get("offset_m", 0.05))
            kind = rel["relation"]

            # Convenzioni assi contracts.py: +X destra, -X sinistra, -Y davanti, +Y dietro, +Z alto
            if kind == "on_top_of":
                # Centra su X/Y solo se l'oggetto è fuori dal piano del target; altrimenti tiene la sua X/Y
                inside = t_min.x <= obj.location.x <= t_max.x and t_min.y <= obj.location.y <= t_max.y
                if not inside:
                    obj.location.x = (t_min.x + t_max.x) / 2.0
                    obj.location.y = (t_min.y + t_max.y) / 2.0
                obj.location.z += t_max.z - o_min.z
                continue  # passa alla relazione successiva senza entrare nel blocco laterale

            # Relazioni laterali: se non c'è un "on_top_of", porta l'oggetto alla stessa altezza del target
            if not has_support:
                obj.location.z += t_min.z - o_min.z

            # Nota: qui è "if" (non più "elif"), perché "on_top_of" fa già "continue"
            if kind == "left_of":
                obj.location.x += (t_min.x - offset) - o_max.x
            elif kind == "right_of" or kind == "next_to":
                obj.location.x += (t_max.x + offset) - o_min.x
            elif kind == "in_front_of":
                obj.location.y += (t_min.y - offset) - o_max.y
            elif kind == "behind":
                obj.location.y += (t_max.y + offset) - o_min.y

def setup_lighting(preset: str): # imposta l'illuminazione della scena 3D in base al preset specificato. Crea una luce principale di tipo "SUN" e un mondo con uno sfondo colorato. I preset disponibili includono "morning_sun", "midday", "evening_warm", "night" e "studio". Ogni preset definisce l'energia della luce, il colore della luce solare, il colore dello sfondo e la forza dello sfondo.
    l_data = bpy.data.lights.new(name="MainLight", type="SUN")
    presets = {
        "morning_sun": (3.5, (1.0, 0.92, 0.80), (0.20, 0.25, 0.32), 0.65),
        "midday": (4.5, (1.0, 0.99, 0.96), (0.30, 0.36, 0.45), 0.85),
        "evening_warm": (2.4, (1.0, 0.72, 0.45), (0.16, 0.12, 0.18), 0.50),
        "night": (1.0, (0.55, 0.68, 1.0), (0.04, 0.06, 0.12), 0.30),
        "studio": (4.0, (1.0, 1.0, 1.0), (0.28, 0.28, 0.28), 0.85),
    }
    energy, sun_color, bg_color, bg_strength = presets.get(preset, presets["morning_sun"])
    l_data.energy = energy
    l_data.color = sun_color

    l_obj = bpy.data.objects.new(name="MainLight", object_data=l_data)
    bpy.context.collection.objects.link(l_obj)
    l_obj.location = (4.0, -3.0, 5.0)
    direction = Vector((0.0, 0.0, 0.0)) - l_obj.location
    l_obj.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()

    world = bpy.data.worlds.new("SceneWorld")
    bpy.context.scene.world = world
    if world.node_tree:
        bg = world.node_tree.nodes.get("Background")
        if bg:
            bg.inputs["Color"].default_value = (*bg_color, 1.0)
            bg.inputs["Strength"].default_value = bg_strength


def setup_camera_and_flythrough(cam_obj, cam_data, graph: dict): # imposta la posizione, l'orientamento e il percorso della telecamera nella scena 3D in base alle specifiche fornite nel dizionario `graph`. La funzione legge la posizione della telecamera, il punto di destinazione e la lunghezza focale dal grafo della scena. Se sono presenti keyframe per il flythrough, li applica alla telecamera, creando un'animazione della telecamera lungo il percorso definito dai keyframe.
    scene = bpy.context.scene
    cp = graph.get("camera_position", [0.0, -4.0, 2.0])
    ct = graph.get("camera_target", [0.0, 0.0, 0.8])
    focal = float(graph.get("camera_focal_mm", 35.0))

    cp_vec = Vector((cp[0], cp[1], cp[2]))
    ct_vec = Vector((ct[0], ct[1], ct[2]))
    cam_obj.location = cp_vec
    cam_data.lens = focal
    prev_euler = (ct_vec - cp_vec).to_track_quat("-Z", "Y").to_euler()
    cam_obj.rotation_euler = prev_euler

    keyframes = graph.get("flythrough_keyframes") or []
    if not keyframes:
        return

    scene.render.fps = 24
    scene.frame_start = min(int(k["frame"]) for k in keyframes)
    scene.frame_end = max(int(k["frame"]) for k in keyframes)

    for kf in keyframes:
        frame = int(kf["frame"])
        k_pos = Vector(kf["position"])
        k_tgt = Vector(kf["target"])
        cam_obj.location = k_pos
        cam_data.lens = float(kf.get("focal_mm", focal))
        euler = (k_tgt - k_pos).to_track_quat("-Z", "Y").to_euler("XYZ", prev_euler)
        cam_obj.rotation_euler = euler
        prev_euler = euler

        cam_obj.keyframe_insert(data_path="location", frame=frame)
        cam_obj.keyframe_insert(data_path="rotation_euler", frame=frame)
        cam_data.keyframe_insert(data_path="lens", frame=frame)

    scene.frame_set(scene.frame_start)


def main(): # funzione principale che viene eseguita quando lo script viene eseguito come programma autonomo. Legge gli argomenti da riga di comando, carica il grafo della scena da un file JSON, crea la scena 3D in Blender, importa o crea gli oggetti, risolve le relazioni spaziali tra gli oggetti, imposta l'illuminazione e la telecamera, esegue il rendering della scena e salva i risultati (immagine PNG, file GLB e JSON aggiornato) nella directory di output specificata.
    argv = sys.argv[sys.argv.index("--") + 1 :]
    input_json = Path(argv[0])
    out_dir = Path(argv[1])
    tag = argv[2] if len(argv) > 2 else "step"
    out_dir.mkdir(parents=True, exist_ok=True)

    graph = json.loads(input_json.read_text(encoding="utf-8"))
    bpy.ops.wm.read_factory_settings(use_empty=True)

    create_floor()

    objects_map = {}
    for spec in graph["objects"]:
        objects_map[spec["id"]] = import_or_create_object(spec)
    resolve_relations(objects_map, graph["objects"])

    # Aggiorna position e bbox_size reali nel JSON di output
    for spec in graph["objects"]:
        obj = objects_map[spec["id"]]
        min_v, max_v = get_world_bbox(obj)
        size = max_v - min_v
        spec["position"] = [
            round(obj.location.x, 4),
            round(obj.location.y, 4),
            round(obj.location.z, 4),
        ]
        spec["bbox_size"] = [
            round(size.x, 4),
            round(size.y, 4),
            round(size.z, 4),
        ]

    setup_lighting(graph.get("lighting_preset", "morning_sun"))

    cam_data = bpy.data.cameras.new("MainCamera")
    cam_obj = bpy.data.objects.new("MainCamera", cam_data)
    bpy.context.collection.objects.link(cam_obj)
    bpy.context.scene.camera = cam_obj
    setup_camera_and_flythrough(cam_obj, cam_data, graph)

    png_path = out_dir / f"{tag}.png"
    glb_path = out_dir / f"{tag}.glb"
    updated_json_path = out_dir / f"{tag}_updated.json"

    scene = bpy.context.scene
    scene.render.resolution_x = 800
    scene.render.resolution_y = 600
    scene.render.filepath = str(png_path)
    bpy.ops.render.render(write_still=True)
    bpy.ops.export_scene.gltf(filepath=str(glb_path), export_format="GLB")
    updated_json_path.write_text(json.dumps(graph, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
```
