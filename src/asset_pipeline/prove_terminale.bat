REM Installazione dipendenze
uv add torch open_clip_torch pillow numpy requests trimesh

REM Test di funzionamento
uv run python -c "from src.asset_pipeline.api import resolve_asset; print(resolve_asset('wooden desk'))"
uv run python -c "from src.asset_pipeline.config import get_device; print(get_device())"
uv run python -c "import trimesh; print(trimesh.load('mocks/dummy_asset.glb', force='scene').bounds)"
uv run python main.py "sposta la lampada a sinistra"

REM Generazione asset di test
uv run python mocks/_generate.py

REM Test di funzionamento delle librerie
uv run python -c "import torch, open_clip, PIL, numpy, requests, trimesh; print('ok')"

REM passo 3: scaricamento dataset da polyhaven
uv sync
uv run python -m src.asset_pipeline.download
