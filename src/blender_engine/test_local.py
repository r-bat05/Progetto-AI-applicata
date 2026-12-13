from pathlib import Path
from src.contracts import Action, AssetResult, SceneActionPlan, SceneGraph
from src.blender_engine.api import apply_plan, render_scene


def dummy_resolver(description: str) -> AssetResult:
    """Simula il Modulo 3 restituendo il file dummy_asset.glb."""
    return AssetResult(
        mesh_path="mocks/dummy_asset.glb",
        source="polyhaven_clip",
        similarity_score=0.95,
    )


def main():
    mock_path = Path("mocks/sample_scene_graph.json")
    graph = SceneGraph.model_validate_json(mock_path.read_text(encoding="utf-8"))

    # Simula un piano di azioni arrivato dal Modulo 2 (LLM)
    plan = SceneActionPlan(
        transcript="Aggiungi una pianta accanto alla scrivania, alza un po' la camera e metti luce studio",
        actions=[
            Action(
                op="add_object",
                object_id="plant_01",
                description="green potted plant",
                relation="right_of",
                target_id="desk_01",
            ),
            Action(
                op="set_camera",
                camera_height_delta=0.4,
            ),
            Action(
                op="set_light",
                lighting_preset="studio",
            ),
        ],
    )

    # 1. Applica il piano logico al grafo
    planned_graph = apply_plan(graph, plan, dummy_resolver)

    # 2. Esegue il rendering 3D e calcola le bounding box in Blender
    updated_graph, png, glb = render_scene(planned_graph, Path("outputs/test_run"))

    print("Render creato:", png)
    print("GLB creato:", glb)
    for obj in updated_graph.objects:
        print(f"- {obj.id}: pos={obj.position}, bbox_size={obj.bbox_size}")


if __name__ == "__main__":
    main()