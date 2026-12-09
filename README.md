# Progetto C4 - Costruire scene 3D parlando

## Setup (uguale per tutti)
```bash
uv sync
cp .env.example .env
ollama pull qwen3-vl:8b
uv run python main.py "sposta la lampada a sinistra"   # test end-to-end con gli stub
```

## Regole
- `src/contracts.py`, `src/interfaces.py`, `src/llm_client.py` sono **[BLOCCATI]**: si cambiano solo dopo accordo nel gruppo.
- Ognuno lavora SOLO nella propria cartella e deve esporre le funzioni di `src/interfaces.py` in `api.py`.
  - Membro 1: `src/blender_engine/`  - Membro 2: `src/voice_agent/`
  - Membro 3: `src/asset_pipeline/`  - Membro 4: `src/eval_web/`
- Import sempre assoluti dal root: `from src.contracts import SceneGraph`.
- Colonne d'oro: Z in alto, metri, rotazioni in gradi.
- `uv run python mocks/_generate.py` rigenera i mock.
