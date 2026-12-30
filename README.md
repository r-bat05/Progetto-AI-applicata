# Progetto C4 - Costruire scene 3D parlando

Assistente vocale per Blender: si descrive una scena a voce, poi la si modifica ("sposta la lampada a sinistra"). Un LLM aggiorna un grafo di scena, gli asset arrivano da Poly Haven (CLIP) o da TripoSR, e un VLM controlla il render e fa correggere gli errori.

## Setup comune

```bash
uv sync --extra voice
cp .env.example .env
ollama pull qwen3-vl:8b
uv run python main.py "sposta la lampada a sinistra"   # test end-to-end con gli stub
```

## Modalità di esecuzione: Locale vs Cloud/Ibrida (`.env`)

Il progetto supporta **due modalità** intercambiabili modificando solo il file `.env`:

1. **Modalità 100% Locale (default in `.env.example`):**
   * **LLM / VLM:** Ollama in locale (`qwen3-vl:8b`), senza chiavi API esterne.
   * **STT (Whisper) e CLIP (Modulo 3):** girano su CPU (`0 VRAM`).
   * **Asset 3D:** usa Poly Haven + i `.glb` pre-generati in `assets_cache/triposr/` (con ricerca semantica CLIP anche per sinonimi/varianti).

2. **Modalità Cloud Veloce + Generazione 3D Live (consigliata per demo su portatili con poca VRAM):**
   * **LLM / VLM veloci:** se Ollama locale risulta lento, in `.env` puoi commentare il blocco Ollama e attivare Google AI Studio (`gemini-3.5-flash-lite`) con la tua `LLM_API_KEY`.
   * **Generazione nuovi `.glb` 3D dal vivo (senza Colab):** quando chiedi un oggetto nuovo non presente né su Poly Haven né nella cache locale, il Modulo 3 genera automaticamente il modello 3D nel cloud (`Pollinations.ai` + Hugging Face Space `TencentARC/InstantMesh`) e lo normalizza in metri/pivot.
   * **Token Hugging Face (`HF_TOKEN`):** crea un token **Read** su <https://huggingface.co/settings/tokens> e aggiungilo in `.env` (`HF_TOKEN=hf_...`). La creazione del token è gratuita, ma l'esecuzione su ZeroGPU ha una **quota gratuita giornaliera limitata** (senza token la quota anonima per IP si esaurisce quasi subito).

> **Perché evitare Colab durante la demo:** l'approccio con Colab è scomodo per una presentazione perché spezza il flusso in più passaggi manuali (andare su Colab -> generare -> scaricare lo zip -> estrarlo in locale -> rilanciare da terminale -> aprire il sito). Con `HF_TOKEN` + la ricerca semantica locale, invece, **parli -> la scena e i `.glb` vengono generati subito -> generi e apri `index.html`**.

### Flusso completo demo vocale -> sito HTML

```powershell
# 1. Registra e esegui i turni a voce (10 secondi di default per parlare)
uv run --extra voice python -m src.eval_web session --name demo_live --mic

# 2. Genera le pagine HTML della sessione e apri data/demo_site/index.html
uv run python -m src.eval_web site --runs data/sessions/demo_live --out data/demo_site
```

## Struttura della directory

```
progetto-c4/
├── pyproject.toml          # Gestito con uv
├── .env.example            # Variabili d'ambiente (copiare in .env)
├── README.md
├── main.py                 # Orchestratore leggero (chiama le 4 interfacce)
├── mocks/                  # Dati finti condivisi
├── runs/                   # Log delle esecuzioni (JSON)
└── src/
    ├── contracts.py        # [COMUNE] Schemi Pydantic condivisi
    ├── interfaces.py       # [COMUNE] Firme funzioni dei 4 moduli
    ├── llm_client.py       # [COMUNE] Client OpenAI-compatibile condiviso
    ├── blender_engine/     # Modulo 1 (A)
    ├── voice_agent/        # Modulo 2 (B)
    ├── asset_pipeline/     # Modulo 3 (C)
    └── eval_web/           # Modulo 4 (D)
```


## Regole

- `src/contracts.py`, `src/interfaces.py`, `src/llm_client.py` sono **[BLOCCATI]**: si cambiano solo dopo accordo nel gruppo.
- Ognuno lavora SOLO nella propria cartella e deve esporre le funzioni di `src/interfaces.py` in `api.py`.
  - Membro 1: `src/blender_engine/` - Membro 2: `src/voice_agent/`
  - Membro 3: `src/asset_pipeline/` - Membro 4: `src/eval_web/`
- Import sempre assoluti dal root: `from src.contracts import SceneGraph`.
- Convenzioni d'oro: Z in alto, metri, rotazioni in gradi.
- `uv run python mocks/_generate.py` rigenera i mock.

## `src/contracts.py`

Definisce con **Pydantic** la forma esatta dei dati che i 4 moduli si scambiano, così nessuno inventa formati diversi (es. `pos: [1,2,0]` contro `location: {x,y,z}`).

- `SceneGraph` / `SceneObject`: la scena (oggetti, posizioni, luci, camera) e le relazioni spaziali (`on_top_of`, `next_to`, `left_of`...).
- `SceneActionPlan`: le modifiche decise dall'LLM. L'LLM esprime **relazioni**, non coordinate: la quota esatta la calcola Blender dalle bounding box.
- `AssetResult`: l'asset trovato (CLIP) o generato (TripoSR).
- `VLMFeedback`: la critica del VLM sul render.
- `RunLog`: il log di ogni iterazione, che alimenta le pagine HTML.

Vantaggi: Codex scrive il proprio modulo rispettando le classi, Ollama risponde sempre con JSON valido, e i log si salvano con `.model_dump_json()`.

## `mocks/`

Dati finti ma validi, per testare il proprio codice dal Giorno 1 senza aspettare gli altri.

- `sample_scene_graph.json`: scena con scrivania e lampada (Membri 1 e 2).
- `sample_vlm_feedback.json`: finto errore del VLM, "la lampada non è sopra la scrivania" (Membri 2 e 4).
- `dummy_asset.glb`: un cubo 3D (Membri 1 e 3).
- `sample_render.png`: screenshot di prova per il VLM e le pagine HTML (Membro 4).

## Altri file condivisi

- `src/interfaces.py`: le firme ufficiali delle funzioni di ogni modulo.
- `src/llm_client.py`: client OpenAI-compatibile (Ollama o free tier cloud, si cambia da `.env`).
- `main.py`: orchestratore che collega i 4 moduli; si sostituiscono gli stub uno alla volta.


## Asset 3D (Modulo 3)

Modelli di [Poly Haven](https://polyhaven.com) (CC0). Powered by Poly Haven.

`resolve_asset(description)` riceve una descrizione **in inglese** e restituisce un `.glb`: cerca nel catalogo con CLIP ViT-B/32 fine-tuned, sotto la soglia di confidenza genera l'oggetto con TripoSR e, se qualcosa fallisce, restituisce il cubo di prova. I comandi si lanciano dalla radice del repository (PowerShell).

### Pesi, catalogo e primo avvio

I pesi non sono in Git. Dalla Release [modulo3-v1](https://github.com/r-bat05/Progetto-AI-applicata/releases/tag/modulo3-v1) scaricare nella radice del repository `modulo3_pesi.zip` (pesi fine-tuned, catalogo di 522 modelli, log del training), poi:

```powershell
uv sync
Expand-Archive modulo3_pesi.zip -DestinationPath data\asset_pipeline -Force
uv run python -m src.asset_pipeline.download    # miniature (il catalogo c'è già)
uv run python -m src.asset_pipeline.retrieve    # indice CLIP
uv run python -m src.asset_pipeline.api "wooden desk" "a wool rug"
```

Non usare `download --refresh`: un catalogo più recente cambia split, indice e risultati. Senza i pesi la ricerca usa CLIP zero-shot, per cui la soglia non è calibrata.

Senza GPU, gli oggetti sotto soglia (tappeti esclusi) si ottengono solo se già generati. Quelli dei test sono in `modulo3_triposr.zip`, nella stessa Release:

```powershell
Expand-Archive modulo3_triposr.zip -DestinationPath assets_cache -Force
```

### Valutazione

```powershell
uv run python -m src.asset_pipeline.evaluate --baseline    # CLIP zero-shot
uv run python -m src.asset_pipeline.evaluate --finetuned   # CLIP fine-tuned
uv run python -m src.asset_pipeline.evaluate --threshold   # soglia (serve l'indice)
uv run python -m src.asset_pipeline.export_metrics --train-log data\asset_pipeline\train_log.json
```

L'ultimo comando scrive `metrics.json` e `threshold.svg` in `src/asset_pipeline/metrics/`. Sul PC che ha fatto il training `--train-log` non serve.

| 50 query di test scritte a mano | Recall@1 | Recall@5 |
|---|---|---|
| zero-shot | 78,0% | 90,0% |
| fine-tuned | 84,0% | 90,0% |

La soglia è 0,253958 (`THRESHOLD` in `config.py`).

### Training (facoltativo: i pesi sono nella Release)

```powershell
uv run python -m src.asset_pipeline.train
```

Parte sempre da CLIP zero-shot e salva i checkpoint in `data/asset_pipeline/checkpoints/<run>/`. L'epoca migliore diventa attiva solo se supera in validazione i pesi già presenti: per rifare il training da zero, spostare prima `clip_finetuned.pt`. Con pesi nuovi vanno rifatti `evaluate --finetuned` e `--threshold`, copiati in `config.py` i due valori stampati e rilanciato `export_metrics` (senza `--train-log`).

### Generazione con TripoSR (GPU NVIDIA / Colab — opzionale)

> **Nota:** Colab **non è più necessario** per l'uso normale o per la demo dal vivo: se in locale non è disponibile TripoSR con CUDA, la pipeline usa automaticamente la generazione 3D cloud (`Pollinations.ai` + `TencentARC/InstantMesh` con `HF_TOKEN` in `.env`). Questa sezione resta solo come alternativa opzionale per pre-generare grandi batch di asset offline.

TripoSR non è tra le dipendenze di `uv` (versioni incompatibili). Su Colab con GPU T4, un comando per cella:

```
!git clone -b modulo_3__asset_pipeline https://github.com/r-bat05/Progetto-AI-applicata.git
%cd Progetto-AI-applicata
!git clone https://github.com/VAST-AI-Research/TripoSR.git third_party/TripoSR
!pip install -q trimesh omegaconf einops imageio rembg onnxruntime accelerate "transformers<5" "diffusers<0.40" "huggingface-hub<1.0"
!pip install -q scikit-build-core pybind11
!pip install -q --no-build-isolation git+https://github.com/tatsy/torchmcubes.git
!python -m src.asset_pipeline.generate --file src/asset_pipeline/inputs/missing_objects.txt
!python -m src.asset_pipeline.generate --file src/asset_pipeline/checks/step12_colab_objects.txt
!zip -qr triposr_assets.zip assets_cache/triposr data/asset_pipeline/generated
from google.colab import files; files.download("triposr_assets.zip")
```

Poi, nella radice del repository locale: `Expand-Archive triposr_assets.zip -DestinationPath . -Force`. Per un oggetto singolo: `python -m src.asset_pipeline.generate "a bean bag"`.

### Test

```powershell
uv run python -m src.asset_pipeline.generate --selftest    # senza GPU
uv run python -m src.asset_pipeline.checks.step12_run             # 30 descrizioni, atteso 0 errori
```

Senza i `.glb` di TripoSR e senza GPU, aggiungere `--allow-mock` a `step12_run`. L'integrazione con il Modulo 1 (`step12_integration`) richiede Blender: i comandi sono in `src/asset_pipeline/checks/prove_terminale.bat`.
