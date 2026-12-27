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