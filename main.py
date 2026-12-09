"""Orchestratore leggero: collega i 4 moduli tramite le interfacce.
Uso:  uv run python main.py "sposta la lampada a sinistra"
"""
import json, sys, time, uuid
from pathlib import Path
from src.contracts import RunLog, SceneGraph
from src.blender_engine.api import apply_plan, render_scene
from src.voice_agent.api import plan_from_voice
from src.asset_pipeline.api import resolve_asset
from src.eval_web.api import verify_render

MAX_ATTEMPTS = 3


def run_turn(graph: SceneGraph, command: str, run_id: str, turn: int,
             use_vlm: bool = True) -> tuple[SceneGraph, RunLog]:
    t0, feedback, before = time.time(), None, graph
    for attempt in range(MAX_ATTEMPTS if use_vlm else 1):
        plan = plan_from_voice(command, graph, feedback)
        new_graph = apply_plan(graph, plan, resolve_asset)
        new_graph, png, glb = render_scene(new_graph)
        feedback = verify_render(png, command, new_graph) if use_vlm else None
        graph = new_graph
        if feedback is None or feedback.is_valid:
            break
    log = RunLog(run_id=run_id, turn=turn, user_command=command, plan=plan,
                 graph_before=before, graph_after=graph, render_path=str(png),
                 glb_path=str(glb), vlm_feedback=feedback, attempt=attempt,
                 duration_s=round(time.time() - t0, 2))
    return graph, log


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "sposta la lampada a sinistra"
    g = SceneGraph.model_validate_json(Path("mocks/sample_scene_graph.json").read_text())
    rid = uuid.uuid4().hex[:8]
    g, log = run_turn(g, cmd, rid, 1)
    out = Path("runs") / f"{rid}_turn1.json"
    out.write_text(log.model_dump_json(indent=2))
    print(f"OK end-to-end (stub). Log: {out}")
