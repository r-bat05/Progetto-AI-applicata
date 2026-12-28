# Modulo B - Interfaccia vocale e agente pianificatore

Pipeline: audio -> `stt.py` (faster-whisper, CPU int8) -> `planner.py` (Ollama, JSON schema) -> `SceneActionPlan`.
Non apre mai Blender: legge il `SceneGraph` e decide come modificarlo.

| File | Cosa fa |
|---|---|
| `api.py` | `plan_from_voice(command, graph, feedback)`: funzione ufficiale. Accetta .wav o testo, memoria multi-turno per scena. |
| `planner.py` | Prompt, chiamata LLM, estrazione JSON, **fix** delle azioni (relations, target mancante, id duplicati), **validazione** (contratto Pydantic + id esistenti + valori sensati), retry con gli errori. |
| `prompts.py` | Prompt di sistema. Relazioni, luci, materiali e flythrough sono **letti da `contracts.py`**: se il contratto cambia, il prompt si aggiorna da solo. |
| `stt.py` | `transcribe()` e `record_wav()`. |
| `cli.py` | Prova interattiva senza Blender. |
| `benchmark.py` | 28 comandi (IT/EN, tutte le 8 azioni): risposte ottenute, correttezza, latenza. |

## Uso
```bash
uv sync --extra voice
ollama pull qwen3-vl:8b
uv run pytest                                        # 15 test, senza Ollama
uv run python -m src.voice_agent.cli                 # scrivi i comandi
uv run python -m src.voice_agent.cli --wav cmd.wav   # da audio
uv run python -m src.voice_agent.benchmark           # 28 comandi
```
Opzioni `.env`: `WHISPER_MODEL` (default `small`), `LLM_MODEL`, `LLM_BASE_URL`.
