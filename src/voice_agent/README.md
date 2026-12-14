# Modulo B - Interfaccia vocale e agente pianificatore (Membro 2)

Pipeline: audio -> `stt.py` (faster-whisper, CPU int8) -> `planner.py` (Ollama, JSON schema) -> `SceneActionPlan`.
Non apre mai Blender: legge il `SceneGraph` e decide come modificarlo.

| File | Cosa fa |
|---|---|
| `api.py` | `plan_from_voice(command, graph, feedback)`: funzione ufficiale. Accetta .wav o testo, tiene la memoria multi-turno per scena. |
| `planner.py` | Prompt, chiamata LLM, parsing, **normalizzazione** (id mancanti/duplicati, target dedotto), **validazione** (id esistenti, preset validi), retry con gli errori. |
| `prompts.py` | Prompt di sistema + `LIGHTING_PRESETS` (da allineare con il Membro 1). |
| `stt.py` | `transcribe()` e `record_wav()`. |
| `cli.py` | Prova interattiva senza Blender. |
| `benchmark.py` | Suite di 20 comandi: JSON validi e correttezza semantica. |

## Uso
```bash
uv sync --extra voice
ollama pull qwen3-vl:8b
uv run python -m src.voice_agent.cli                 # scrivi i comandi
uv run python -m src.voice_agent.cli --wav cmd.wav   # da audio
uv run python -m src.voice_agent.benchmark           # 20 comandi
uv run pytest                                        # test (senza Ollama)
```
Opzioni `.env`: `WHISPER_MODEL` (default `small`), `LLM_MODEL`, `LLM_BASE_URL`.
