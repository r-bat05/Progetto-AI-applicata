# Progetto C4 - Costruire scene 3D parlando

Assistente vocale per Blender: si descrive una scena a voce, poi la si modifica ("sposta la lampada a sinistra"). Un LLM aggiorna un grafo di scena, gli asset arrivano da Poly Haven (CLIP) o da TripoSR, e un VLM controlla il render e fa correggere gli errori.

## Setup comune

```bash
uv sync
cp .env.example .env
ollama pull qwen3-vl:8b
uv run python main.py "sposta la lampada a sinistra"   # test end-to-end con gli stub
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


## Asset 3D

Modelli di [Poly Haven](https://polyhaven.com) (CC0). Powered by Poly Haven.

```bash
uv run python -m src.asset_pipeline.download   # catalogo e miniature (Modulo 3)
```