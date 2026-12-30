"""Prova interattiva dell'agente (senza Blender).
  uv run python -m src.voice_agent.cli                       # scrivi comandi
  uv run python -m src.voice_agent.cli --wav comando.wav
  uv run python -m src.voice_agent.cli --mic 10              # registra 10 s (uv sync --extra voice)
"""
import argparse
from pathlib import Path

from src.contracts import SceneGraph
from src.voice_agent.api import plan_from_voice


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", default="mocks/sample_scene_graph.json")
    ap.add_argument("--wav")
    ap.add_argument("--mic", type=float, nargs="?", const=10.0, help="secondi di registrazione (default 10)")
    args = ap.parse_args()
    graph = SceneGraph.model_validate_json(Path(args.scene).read_text())

    def run(cmd):
        try:
            plan = plan_from_voice(cmd, graph)
        except Exception as e:  # noqa: BLE001
            print(f"Errore: {e}\n(Ollama è acceso? `ollama serve`, modello scaricato?)")
            return
        print(f"> {plan.transcript}\n{plan.model_dump_json(indent=2, exclude_none=True)}")

    if args.wav:
        run(Path(args.wav))
    elif args.mic:
        from src.voice_agent.stt import record_wav
        print("Parla ora...")
        run(record_wav(Path("runs/_mic.wav"), args.mic))
    else:
        while True:
            try:
                cmd = input("comando (invio per uscire)> ").strip()
            except EOFError:
                break
            if not cmd:
                break
            run(cmd)


if __name__ == "__main__":
    main()
