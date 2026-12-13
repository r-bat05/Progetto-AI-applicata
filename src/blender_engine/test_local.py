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

# ==============================================================================
# RESOCONTO RIASSUNTIVO — src/blender_engine/test_local.py
# ==============================================================================
#
# IN BREVE:
# `test_local.py` è uno script di test locale end-to-end (smoke test) per il
# Modulo A (`blender_engine`). Serve a verificare che l'intera pipeline di
# Blender (`apply_plan` + `render_scene` + `worker.py`) funzioni correttamente
# in isolamento, senza dipendere dagli altri moduli del team.
#
# COSA FA IN 3 PUNTI:
# 1. Simula gli input degli altri moduli: carica una scena iniziale finta da
#    `mocks/sample_scene_graph.json`, crea un `SceneActionPlan` hardcodato (come
#    se arrivasse dall'LLM del Modulo B) e definisce `dummy_resolver` (come se
#    arrivasse dal Modulo C).
# 2. Esegue il flusso completo del Modulo A: applica le modifiche logiche con
#    `apply_plan(...)` e lancia Blender headless con `render_scene(...)`
#    salvando i risultati nella cartella temporanea `outputs/test_run`.
# 3. Stampa un report di verifica: mostra a terminale i percorsi di `render.png`
#    e `scene.glb`, oltre a posizione finale e dimensioni (`bbox_size`) di
#    ogni oggetto nella scena.
#
# PERCHÉ È STRUTTURATO COSÌ:
# Permette di testare in pochi secondi l'importazione di file `.glb`, il
# calcolo delle bounding box, le relazioni spaziali, le luci e la camera
# senza dover caricare in VRAM Whisper, Ollama, CLIP o TripoSR.
#
# ==============================================================================
# SPIEGAZIONE DETTAGLIATA RIGA PER RIGA
# ==============================================================================
#
# ------------------------------------------------------------------------------
# 1. IMPORTAZIONI
# ------------------------------------------------------------------------------
# - `Path` (da `pathlib`): gestisce i percorsi di input/output in modo
#   portabile tra Windows, Linux e macOS.
# - `Action, AssetResult, SceneActionPlan, SceneGraph` (da `src.contracts`):
#   modelli Pydantic ufficiali usati per costruire i dati simulati degli altri
#   moduli e validare il JSON di partenza.
# - `apply_plan, render_scene` (da `src.blender_engine.api`): importa entrambe
#   le funzioni pubbliche del Modulo A per testarne l'integrazione completa.
#
# ------------------------------------------------------------------------------
# 2. FUNZIONE MOCK `dummy_resolver(description: str) -> AssetResult`
# ------------------------------------------------------------------------------
# Scopo:
# Simula la funzione `resolve_asset` del Modulo C (Asset Pipeline).
# - Rispetta esattamente la firma prevista dal contratto (`str -> AssetResult`),
#   ma ignora la descrizione ricevuta e restituisce sempre il modello 3D di
#   prova `mocks/dummy_asset.glb` con metadati fittizi (`source="polyhaven_clip"`,
#   `similarity_score=0.95`).
#
# ------------------------------------------------------------------------------
# 3. FUNZIONE `main()`
# ------------------------------------------------------------------------------
# Funzionamento dettagliato:
#
# 1. `mock_path = Path("mocks/sample_scene_graph.json")`
#    `graph = SceneGraph.model_validate_json(mock_path.read_text(encoding="utf-8"))`
#    Legge il file JSON di partenza (contenente una scena base, ad esempio
#    scrivania e lampada) e lo valida con Pydantic creando lo `SceneGraph`
#    iniziale.
#
# 2. `plan = SceneActionPlan(...)`
#    Costruisce manualmente un piano di 3 azioni atomiche per simulare un
#    comando vocale elaborato dal Modulo B (*"Aggiungi una pianta accanto alla
#    scrivania, alza un po' la camera e metti luce studio"*):
#    - `Action(op="add_object", object_id="plant_01", ...)`: aggiunge una
#      pianta (`plant_01`) posizionandola a destra (`right_of`) della
#      scrivania (`desk_01`).
#    - `Action(op="set_camera", camera_height_delta=0.4)`: alza la telecamera
#      di `0.4` metri lungo l'asse Z.
#    - `Action(op="set_light", lighting_preset="studio")`: cambia il preset
#      di illuminazione in `"studio"`.
#
# 3. `planned_graph = apply_plan(graph, plan, dummy_resolver)`
#    Esegue il primo step del Modulo A: applica le 3 azioni allo `SceneGraph`
#    in memoria e richiama `dummy_resolver` per associare `mocks/dummy_asset.glb`
#    alla nuova pianta `plant_01`.
#
# 4. `updated_graph, png, glb = render_scene(planned_graph, Path("outputs/test_run"))`
#    Esegue il secondo step del Modulo A: serializza `planned_graph`, avvia
#    Blender in background (`worker.py`), importa `dummy_asset.glb`, risolve
#    le relazioni spaziali tramite bounding box, salva `render.png` e
#    `scene.glb` dentro `outputs/test_run` (senza sporcare `outputs/latest`) e
#    restituisce lo `SceneGraph` aggiornato.
#
# 5. Blocco `print(...)` finale:
#    Stampa i percorsi dei file generati (`png` e `glb`) e cicla su tutti gli
#    oggetti di `updated_graph.objects` mostrando per ciascuno ID, coordinate
#    3D finali (`obj.position`) e dimensioni reali calcolate da Blender
#    (`obj.bbox_size`), permettendo di verificare numericamente che non ci
#    siano compenetrazioni.
#
# ------------------------------------------------------------------------------
# 4. ENTRY POINT `if __name__ == "__main__":`
# ------------------------------------------------------------------------------
# - Assicura che `main()` venga eseguito solo quando il file è lanciato
#   direttamente da terminale (`uv run python -m src.blender_engine.test_local`).
# ==============================================================================