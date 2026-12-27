REM Prima riga in caso di doppio click accidentale sul file .bat, evita di avviare l'esecuzione dei comandi erroneamente
exit /b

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



REM passo 10
REM diviso in più punti
REM verifico che la generazione dei .glb dia le dimensioni corrette
REM Attesi: height 1.5, height 0.5 (non table), longest 2, height 0.5 (default).
uv run python -m src.asset_pipeline.generate --dry-run "floor lamp" "a side table" "a wool rug" "a strange gadget"
REM Sostantivo principale (taglio alla prima preposizione, poi ultima parola chiave). Attesi, in ordine: height 0.45, 0.45, 0.25, 0.35, 0.6, 0.25, 1.2
uv run python -m src.asset_pipeline.generate --dry-run "a table lamp" "a side table lamp" "a book on a table" "a vase with a plant" "a rubber plant in a pot" "a stack of books" "a built-in shelf"
REM Articolo, maiuscole e punteggiatura finale non cambiano la chiave. Atteso: tre volte la chiave bean_bag_ebf69b7f
uv run python -m src.asset_pipeline.generate --dry-run "bean bag" "The Bean Bag" "a bean bag."
REM verifico le mesh asimmetriche
uv run python -c "import trimesh; trimesh.creation.box(extents=(1,2,3)).export('prova.ply')"
uv run python -m src.asset_pipeline.generate --orient-only prova.ply prova_orient.glb
REM Atteso [2. 3. 1.] + generazione di un file di prova
uv run python -c "import trimesh; print(trimesh.load('prova_orient.glb', force='mesh').extents)"
REM verifica correttezza _clean. Risultato atteso:
REM input: facce 3084
REM pulito: facce 3072, con i vertici di input meno 8 (quelli del frammento)
REM colori: vertex con il numero di righe uguale ai vertici di pulito
REM input non modificato: facce 3084
REM scala: ('height', 0.5) [0.25, 0.5, 0.25]
uv run python -c "
import numpy as np, trimesh
from src.asset_pipeline.helper_generate import generate_mesh as g
big = trimesh.creation.box(extents=(1, 2, 1))
for _ in range(4):
    big = big.subdivide()
big.apply_translation((0, 1, 0))
small = trimesh.creation.box(extents=(0.01, 0.01, 0.01))
small.apply_translation((5, 0.005, 0))
m = trimesh.util.concatenate([big, small])
m.visual.vertex_colors = np.tile([255, 0, 0, 255], (len(m.vertices), 1)).astype(np.uint8)
print('input  : vertici', len(m.vertices), 'facce', len(m.faces))
c = g._clean(m)
print('pulito : vertici', len(c.vertices), 'facce', len(c.faces))
print('colori :', c.visual.kind, c.visual.vertex_colors.shape)
print('input non modificato: facce', len(m.faces))
s, info = g._scale_to_target(c, 'a side table')
print('scala  :', info, s.extents.round(4).tolist())
"



REM test sulla generazione di .glb
uv run python -m src.asset_pipeline.generate --selftest
uv run python -m src.asset_pipeline.generate --dry-run "a wooden desk lamp"
uv run python -m src.asset_pipeline.generate --orient-only prova.ply prova_orient.glb
REM Attesa: altezza 0.7 m e base a Y=0
REM descrizione di prova che non coincide con nessun asset reale (chiave selftest_box_ab9f5a72)
uv run python -m src.asset_pipeline.generate --from-mesh prova.ply "a selftest box"
REM elimina file di prova
Remove-Item assets_cache\triposr\selftest_box_ab9f5a72.glb
Remove-Item prova_orient.glb

REM Comandi di test locale e su Google Colab per generare asset con/senza GPU (punto P8 del passo 10)
REM comandi da lanciare in locale (senza GPU, deve stampare un errore pulito, senza traceback)
uv run python -m src.asset_pipeline.generate --image-only "a bean bag"
uv run python -m src.asset_pipeline.generate --selftest

REM comandi da lanciare sul colab, uno per ogni cella, prima di lanciare i comandi, impostare la GPU `Runtime > Cambia tipo di runtime > T4 GPU` 
REM (al termine dell'esecuzione, guarda a occhio data/asset_pipeline/generated/<chiave>/image.png, ci saranno 3 immagini generate)
!git clone -b modulo_3__asset_pipeline https://github.com/r-bat05/Progetto-AI-applicata.git
%cd Progetto-AI-applicata
!pip install -q trimesh pillow numpy diffusers transformers accelerate
!python -m src.asset_pipeline.generate --image-only "a bean bag" "a ceramic mug" "a wooden desk lamp"

REM comandi da lanciare in locale (punto P9 del passo 10):
REM esegue il self-test, controlla il caricamento dei moduli opzionali e genera un'immagine di prova;
REM output atteso: selftest tutto OK, poi [], poi un ERRORE pulito sulla GPU CUDA, senza traceback.
uv run python -m src.asset_pipeline.generate --selftest
uv run python -c "import sys, src.asset_pipeline.generate; print([m for m in ('torch','diffusers','rembg','tsr') if m in sys.modules])"
uv run python -m src.asset_pipeline.generate --image-only "a bean bag"

REM comandi da lanciare su un file colab (un comando per ogni cella) con GPU (punto P9 del passo 10):
!git clone -b modulo_3__asset_pipeline https://github.com/r-bat05/Progetto-AI-applicata.git
%cd Progetto-AI-applicata
!git clone https://github.com/VAST-AI-Research/TripoSR.git third_party/TripoSR
!pip install -q trimesh omegaconf einops imageio rembg onnxruntime diffusers transformers accelerate
!python -m src.asset_pipeline.generate --image-only "a bean bag" "a ceramic mug"


REM comandi da lanciare nella stessa sessione colab, dopo --image-only (punto P9 del passo 10)
REM mostra nel notebook tutte le immagini generate: incollare il codice in una nuova cella, NON va in nessun file del progetto
REM atteso: in input.png l'oggetto e' intero, centrato e su sfondo grigio uniforme (controllare gambe, manici e parti sottili)
from pathlib import Path
from PIL import Image
from IPython.display import display

for p in sorted(Path("data/asset_pipeline/generated").glob("*/*.png")):
    print(p)
    display(Image.open(p).resize((256, 256)))


REM diagnosi (OPZIONALE): solo se --image-only si blocca, si chiude con ^C o manca qualche input.png. Un comando per ogni cella
REM elenca i file creati: ogni cartella deve contenere image.png e input.png
!ls -lR data/asset_pipeline/generated
REM mostra la RAM disponibile e rielabora un solo oggetto (sostituire la descrizione con quella che fallisce)
REM dopo 10 minuti il processo viene fermato e faulthandler stampa il punto in cui si trovava
REM exit code: 0 ok, 1 errore gestito (leggere ERRORE), 124 bloccato, 137 terminato dal sistema (probabile RAM), 139 crash di libreria
!free -h
!timeout -s ABRT 600 python -u -X faulthandler -m src.asset_pipeline.generate --image-only "a ceramic mug"; echo "exit code: $?"


REM verifica della correzione di P9: modello rembg fissato a u2net (il predefinito delle nuove versioni, bria-rmbg, pesa circa 1 GB)
REM PRIMA: aggiungere REMBG_MODEL_ID = "u2net" in config.py, usare rembg.new_session(config.REMBG_MODEL_ID) in generate.py, poi commit e push
REM comandi su colab, un comando per ogni cella, nella cartella del progetto
!git pull
REM mostra i modelli rembg gia' scaricati (se c'e' bria-rmbg, lo hanno usato i run precedenti)
!ls -lhR ~/.rembg ~/.u2net 2>/dev/null
REM atteso: Immagini: 3 ok, input: 3 ok, errori: 0 ed exit code: 0
!timeout -s ABRT 600 python -u -X faulthandler -m src.asset_pipeline.generate --image-only "a bean bag" "a ceramic mug" "a rubber plant in a pot"; echo "exit code: $?"

REM Punti P10-P11-P12
REM Comandi da lanciare in locale (senza GPU, deve stampare un errore pulito, senza traceback)
uv run python -m src.asset_pipeline.generate --selftest
uv run python -m src.asset_pipeline.generate "a never generated chair"

REM Comandi da lanciare su un file colab (un blocco di comandi per ogni cella) con GPU (punto P9 del passo 10):
!git clone -b modulo_3__asset_pipeline https://github.com/r-bat05/Progetto-AI-applicata.git
%cd Progetto-AI-applicata
!git clone https://github.com/VAST-AI-Research/TripoSR.git third_party/TripoSR
REM ------------------------------------------------------------------------------
!pip install -q trimesh omegaconf einops imageio rembg onnxruntime accelerate "transformers<5" "diffusers<0.40" "huggingface-hub<1.0"
!pip install -q git+https://github.com/tatsy/torchmcubes.git
REM Potrebbero dare errore, non è un problema, continuare con gli altri comandi.
REM ------------------------------------------------------------------------------
!pip install -q cmake ninja pybind11 scikit-build-core
!pip install --no-build-isolation git+https://github.com/tatsy/torchmcubes.git
REM ------------------------------------------------------------------------------
!python -m src.asset_pipeline.generate --raw-only "a bean bag"
REM ------------------------------------------------------------------------------
!python -m src.asset_pipeline.generate "a bean bag" "a ceramic mug" "a rubber plant in a pot"
REM ------------------------------------------------------------------------------
!cat data/asset_pipeline/generated/*/meta.json
!zip -qr triposr_assets.zip assets_cache/triposr data/asset_pipeline/generated
from google.colab import files; files.download("triposr_assets.zip")

REM Punto P13 - Passo 10 - modulo 3
REM Comandi da lanciare in locale (output atteso: selftest `0 errori`, filter missing una riga per oggetto: `Poly Haven` se lo score è almeno 0.253958, 
REM altrimenti `TripoSR`); In fondo deve comparire Mancanti: N su 14, gia' in cache: 0.
uv run python -m src.asset_pipeline.generate --selftest
uv run python -m src.asset_pipeline.generate --filter-missing

REM Comandi da lanciare su un file colab (un comando per ogni cella) con GPU (punto P13) - output atteso `Totale: N ok, 0 errori`, 
REM dove N è il numero di oggetti mancanti:
REM -------------------------------------------------------------------------------------
!git clone -b modulo_3__asset_pipeline https://github.com/r-bat05/Progetto-AI-applicata.git
%cd Progetto-AI-applicata
!git clone https://github.com/VAST-AI-Research/TripoSR.git third_party/TripoSR
REM -------------------------------------------------------------------------------------
!pip install -q trimesh omegaconf einops imageio rembg onnxruntime accelerate "transformers<5" "diffusers<0.40" "huggingface-hub<1.0"
!pip install -q git+https://github.com/tatsy/torchmcubes.git
REM -------------------------------------------------------------------------------------
REM Se torchmcubes dà errore:
!pip install -q cmake ninja pybind11 scikit-build-core
!pip install --no-build-isolation git+https://github.com/tatsy/torchmcubes.git
REM -------------------------------------------------------------------------------------
!python -m src.asset_pipeline.generate --file src/asset_pipeline/inputs/missing_objects.txt
REM -------------------------------------------------------------------------------------
!zip -qr triposr_assets.zip assets_cache/triposr data/asset_pipeline/generated
from google.colab import files; files.download("triposr_assets.zip")

REM Di nuovo in locale, dopo aver inserito la .zip nella radice del progetto
Expand-Archive triposr_assets.zip -DestinationPath . -Force
uv run python -m src.asset_pipeline.generate --file src\asset_pipeline\inputs\missing_objects.txt


REM Punti P14-P15 - Passo 10 - modulo 3
REM Controllo in Blender e correzioni: dopo aver cambiato TRIPOSR_YAW_DEG o TYPICAL_SIZE_M si ricalcolano i .glb dalle mesh grezze (mesh_raw.ply), senza GPU e senza rigenerare
REM Salta le cartelle orfane (nome diverso da make_key(descrizione), es. a_bean_bag_c646fcf2): senza il controllo, due cartelle con la stessa chiave si sovrascriverebbero
REM Atteso: una riga assets_cache/triposr/<chiave>.glb per ogni cartella valida (5 con i dati attuali: bean_bag, ceramic_mug, computer_keyboard, office_chair, school_backpack)
uv run python -c "import glob, json; from pathlib import Path; from src.asset_pipeline.generate import from_raw_mesh; from src.asset_pipeline.generate_common import make_key; ms = [(Path(p).parent, json.load(open(p))['description']) for p in glob.glob('data/asset_pipeline/generated/*/meta.json')]; [print(from_raw_mesh(d / 'mesh_raw.ply', t).as_posix()) for d, t in ms if d.name == make_key(t)]"
REM Una tantum: elimina i 3 .glb di prova con la vecchia chiave (con articolo). Le cartelle in data/asset_pipeline/generated restano: i loro meta.json servono per le statistiche
Remove-Item assets_cache\triposr\a_bean_bag_c646fcf2.glb, assets_cache\triposr\a_ceramic_mug_02e1f73b.glb, assets_cache\triposr\a_rubber_plant_in_a_pot_8b7cd762.glb
REM Pivot di ogni .glb. Atteso: min Y = 0, centro X/Z = 0, altezza = valore della tabella (ora 5 file)
uv run python -c "import glob, trimesh; [print(p, trimesh.load(p, force='scene').bounds.round(3).tolist()) for p in glob.glob('assets_cache/triposr/*.glb')]"
REM Controlli senza GPU. Atteso: selftest 0 errori
uv run python -m src.asset_pipeline.generate --selftest
REM Dalla cache, senza torch. Atteso: assets_cache/triposr/bean_bag_ebf69b7f.glb
REM Le varianti con articolo o maiuscole devono dare lo stesso file (stessa riga, lista dei moduli pesanti vuota)
uv run python -c "import sys; from src.asset_pipeline.generate import from_text; print(from_text('a bean bag').as_posix()); print(from_text('The Bean Bag.').as_posix()); print([m for m in ('torch','diffusers','rembg','tsr') if m in sys.modules])"
uv run python -c "import sys; from src.asset_pipeline.generate import from_text; print(from_text('bean bag').as_posix()); print([m for m in ('torch','diffusers','rembg','tsr') if m in sys.modules])"
REM Senza cache e senza GPU. Atteso: RuntimeError con messaggio chiaro (GPU CUDA mancante), non un crash di import
uv run python -c "from src.asset_pipeline.generate import from_text; from_text('a never generated chair')"
REM Tempi e VRAM dei meta.json. Atteso (11 meta.json, compresa la prova TripoSR del tappeto; se l'ultima cifra differisce vale l'output): oggetti 11, medie t_image_s 0.78 (max 3.065), t_rembg_s 1.52, t_triposr_s 3.53 (max 4.212), t_normalize_s 0.35, vram_peak_gb 4.14 (max 4.148)
uv run python -c "import json,glob,statistics as s; m=[json.load(open(p)) for p in glob.glob('data/asset_pipeline/generated/*/meta.json')]; print('oggetti', len(m)); [print(k, 'media', round(s.mean(x[k] for x in m if k in x),2), 'max', max(x[k] for x in m if k in x)) for k in ('t_image_s','t_rembg_s','t_triposr_s','t_normalize_s','vram_peak_gb')]"


REM Oggetti forzati su TripoSR (config.FORCE_GENERATE): vintage brass desk lamp, wool rug, computer monitor
REM In locale. Atteso: 6 righe Poly Haven, 8 TripoSR (3 con "(forzato)"), In fondo: Mancanti: 8 su 14, gia' in cache: 5
uv run python -m src.asset_pipeline.generate --filter-missing
REM Poi commit e push (config.py, generate*.py, missing_objects.txt): Colab deve avere lo stesso codice
REM Su Colab, una cella per comando. Si generano solo i 3 nuovi (descrizioni a riga di comando, non --file): i 5 .glb gia' controllati in Blender non vengono rigenerati
!git clone -b modulo_3__asset_pipeline https://github.com/r-bat05/Progetto-AI-applicata.git
%cd Progetto-AI-applicata
!git clone https://github.com/VAST-AI-Research/TripoSR.git third_party/TripoSR
!pip install -q trimesh omegaconf einops imageio rembg onnxruntime accelerate "transformers<5" "diffusers<0.40" "huggingface-hub<1.0"
!pip install -q scikit-build-core pybind11
!pip install -q --no-build-isolation git+https://github.com/tatsy/torchmcubes.git
!python -m src.asset_pipeline.generate "vintage brass desk lamp" "wool rug" "computer monitor"
!zip -qr triposr_assets.zip assets_cache/triposr data/asset_pipeline/generated
from google.colab import files; files.download("triposr_assets.zip")
REM Atteso su Colab: Totale: 3 ok, 0 errori. In locale, nella radice del progetto (lo zip contiene solo i 3 nuovi)
Expand-Archive triposr_assets.zip -DestinationPath . -Force
REM Atteso: 8 righe, tutte da assets_cache/triposr/ (cache, senza torch)
uv run python -m src.asset_pipeline.generate --file src\asset_pipeline\inputs\missing_objects.txt
REM Pivot dei 3 nuovi .glb. Atteso: min Y = 0, centro X/Z = 0, altezza 0.45 (lampada), 0.4 (monitor); il tappeto cambia al comando successivo (lastra)
uv run python -c "import glob, trimesh; [print(p, trimesh.load(p, force='scene').bounds.round(3).tolist()) for p in glob.glob('assets_cache/triposr/*.glb')]"


REM Tappeto: TripoSR lo ricostruisce come muro verticale (2 m di altezza), ora e' una lastra procedurale, senza GPU
REM Sostituisce il .glb di TripoSR in cache (stessa chiave). Atteso: riga "lastra" con wool_rug_2a06a197.glb e Totale: 1 ok, 0 errori
uv run python -m src.asset_pipeline.generate --force "wool rug"
REM Atteso: [[-1.0, 0.0, -0.7], [1.0, 0.015, 0.7]]
uv run python -c "import trimesh; print(trimesh.load('assets_cache/triposr/wool_rug_2a06a197.glb', force='scene').bounds.round(3).tolist())"
REM Senza GPU, un tappeto mai generato si costruisce comunque. Atteso: riga "lastra" con red_carpet_5a4e5e5b.glb; poi si cancella
uv run python -m src.asset_pipeline.generate "a red carpet"
Remove-Item assets_cache\triposr\red_carpet_5a4e5e5b.glb
REM Selftest. Atteso: 34 controlli, 0 errori
uv run python -m src.asset_pipeline.generate --selftest

REM Passo 11: resolve_asset (cache + CLIP + Poly Haven / TripoSR, mock se fallisce)
REM Atteso: "wooden desk" -> polyhaven_clip; "a wool rug" -> triposr (lastra, senza GPU); cache: miss
uv run python -m src.asset_pipeline.api "wooden desk" "a wool rug"
REM Seconda chiamata uguale: stesso risultato con "cache": "hit"
uv run python -m src.asset_pipeline.api "wooden desk" "a wool rug"
REM Cache hit senza torch. Atteso: cache hit e lista moduli vuota
uv run python -c "import sys; from src.asset_pipeline.api import resolve_asset; r = resolve_asset('wooden desk'); print(r.source, r.metadata['cache']); print([m for m in ('torch','open_clip','diffusers','rembg','tsr') if m in sys.modules])"
REM Fallimento della ricerca (rete/indice assenti, simulato). Atteso: "mock 0.0 RuntimeError: rete assente". Sopra compare un traceback loggato: e' normale, il processo non crasha. Nessun file nuovo in assets_cache/results
uv run python -c "from unittest.mock import patch; patch('src.asset_pipeline.retrieve.search', side_effect=RuntimeError('rete assente')).start(); from src.asset_pipeline.api import resolve_asset; r = resolve_asset('a brand new test object'); print(r.source, r.similarity_score, r.metadata['error'])"
REM Score sotto soglia e nessuna GPU (simulato). Atteso: "mock 0.1 RuntimeError: ..." (GPU CUDA o torch mancante); catalog_score = 0.1
uv run python -c "from unittest.mock import patch; patch('src.asset_pipeline.retrieve.search', return_value=[('fake_id', 0.1)]).start(); from src.asset_pipeline.api import resolve_asset; r = resolve_asset('a never cached test chair'); print(r.source, r.metadata['catalog_score'], r.metadata['error'])"
REM Il mock non e' stato salvato. Atteso: nessun file test_object / test_chair (solo wooden_desk, wool_rug, never_generated_chair, bean_bag)
Get-ChildItem assets_cache\results
REM I percorsi sono relativi con "/" e il file esiste
uv run python -c "from pathlib import Path; from src.asset_pipeline.api import resolve_asset; r = resolve_asset('a bean bag'); print(r.mesh_path, Path(r.mesh_path).is_file())"

REM Passo 12a: test del Modulo 3 (30 descrizioni). Atteso: 0 errori (exit code 0)
uv run python -m src.asset_pipeline.checks.step12_run
REM Solo 30 file + cache
uv run python -m src.asset_pipeline.checks.step12_run --sections core
REM Solo fallimenti simulati (nessun download, nessuna GPU)
uv run python -m src.asset_pipeline.checks.step12_run --sections failures
REM Senza download a freddo
uv run python -m src.asset_pipeline.checks.step12_run --cold-download 0

REM Passo 12b: integrazione scrivania + lampada con il Modulo 1 (prima: commit, working tree pulito)
REM Senza il Modulo A. Atteso: SKIP P1 e P2, codice 2
uv run python -m src.asset_pipeline.checks.step12_integration
REM Sovrapposizione temporanea del Modulo A (mai git add -A finche' e' attiva)
git fetch origin
git checkout origin/feat/modulo-a-blender -- src/blender_engine
REM Solo se Blender non e' nel percorso predefinito
$env:BLENDER_PATH = "C:\Program Files\Blender Foundation\Blender 5.3\blender.exe"
REM Test. Atteso: 0 errori, codice 0
uv run python -m src.asset_pipeline.checks.step12_integration
REM Ripristino. Atteso: git status pulito
git reset -q HEAD -- src/blender_engine
git checkout -- src/blender_engine/api.py
git clean -fd src/blender_engine
git status -sb