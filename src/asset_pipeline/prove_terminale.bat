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

REM passo 4: creazione dataset.py + criteri di splittaggio
uv run python -m src.asset_pipeline.dataset
uv run python -c "import open_clip; from src.asset_pipeline.dataset import *; c=load_catalog(); _,_,p=open_clip.create_model_and_transforms('ViT-B-32'); d=AssetDataset(c, load_splits(c)['train'], p, random_text=True); x,t=d[0]; print(len(d), x.shape, t)"

REM passo 5: controllo delle query di valutazione
uv run python -m src.asset_pipeline.evaluate --review

REM Passo 6: indice CLIP, ricerca e baseline
uv run python -m src.asset_pipeline.retrieve --refresh
uv run python -m src.asset_pipeline.retrieve "wooden chair"
uv run python -m src.asset_pipeline.evaluate --baseline

REM Passo 7: fine-tuning
uv run python -m src.asset_pipeline.train
uv run python -m src.asset_pipeline.train --lr 1e-4
uv run python -m src.asset_pipeline.train --last-block
uv run python -m src.asset_pipeline.evaluate --finetuned