from pathlib import Path
from src.contracts import SceneGraph
from src.blender_engine.engine import render_scene


def main():
    mock_path = Path("mocks/sample_scene_graph.json")
    graph = SceneGraph.model_validate_json(mock_path.read_text(encoding="utf-8"))
    updated, png, glb = render_scene(graph, Path("outputs/test_run"))
    print("Render creato:", png)
    print("GLB creato:", glb)
    print("Lampada posizionata a:", updated.objects[1].position)


if __name__ == "__main__":
    main()