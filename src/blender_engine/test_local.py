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

