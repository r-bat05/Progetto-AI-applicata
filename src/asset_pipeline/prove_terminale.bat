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

REM Passo 7: fine-tuning (training modello CLIP con creazione dei pesi)
REM OPZIONALE: se non si ha il ctaalogo polyHaven e le miniature, lanciare
uv run python -m src.asset_pipeline.download
REM OPZIONALE: se non si ha data/asset_pipeline/baseline_metrics.json, misura il Recall@1/@5 di CLIP senza fine-tuning e lo salva in baseline_metrics.json, come confronto.
uv run python -m src.asset_pipeline.evaluate --baseline
REM training (2 e 3 opzionali) + finetuning 
uv run python -m src.asset_pipeline.train
uv run python -m src.asset_pipeline.train --lr 1e-4
uv run python -m src.asset_pipeline.train --last-block
REM controllo che ci siano le epoche previste
Get-ChildItem data\asset_pipeline\checkpoints -Directory | ForEach-Object {
  $log = Get-Content (Join-Path $_.FullName "train_log.json") -Raw | ConvertFrom-Json
  "$($_.Name): $($log.history.Count) voci"
}
REM finetuning (no training, solo testing)
uv run python -m src.asset_pipeline.evaluate --finetuned
REM ricerca: cercando "sedia di legno" deve dare le miniature delle sedie
uv run python -m src.asset_pipeline.retrieve "wooden chair"



REM passo 8: settaggio di una soglia
REM comandi OPZIONALI: serve per avere in data/asset_pipeline catalog, thumbnails e clip_finetunend
uv sync
uv run python -m src.asset_pipeline.download
uv run python -m src.asset_pipeline.retrieve
REM calcolo della soglia --- I VALORI RESTITUITI VANNO MESSI IN config.py al posto del None (THRESHOLD e THRESHOLD_WEIGHTS_TAG)
REM restituisce 'config.py e' gia' aggiornato.'
uv run python -m src.asset_pipeline.evaluate --threshold


REM passo 9: da json si ottiene il .glb che è necessario per visualizzare l'img su Blender
REM genera .glb dell'asset sedia presente in thumbnails
uv run python -m src.asset_pipeline.convert ArmChair_01
REM conversione in .glb di 8 esempi
uv run python -m src.asset_pipeline.convert --search "wooden desk" "desk lamp" "wooden chair" "bookshelf" "sofa" "potted plant" "ceramic vase" "wall clock"
REM rilanciare il comando, non deve riscaricare i .glb -- non deve appesantire. Lanciare poi
REM deve stampare origine: cache (nessun download).
uv run python -m src.asset_pipeline.convert ArmChair_01
REM staccare internet e rilanciare uv run python -m src.asset_pipeline.convert ArmChair_01. deve funzionare
REM ricollegarsi a internet e fare la conversione
REM pivot (file .glb) per ogni file
uv run python -c "import glob, trimesh; [print(p, trimesh.load(p, force='scene').bounds.round(3).tolist()) for p in glob.glob('assets_cache/polyhaven/*.glb')]"
REM verificare che se di un asset ha già il .glb non deve rifare la conversione, ma usare la cache (asset/cache) in cui li ha salvati
uv run python -m src.asset_pipeline.convert ArmChair_01
