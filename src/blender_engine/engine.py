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