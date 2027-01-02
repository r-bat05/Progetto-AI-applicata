# Comandi per la presentazione in sede (e setup da zero)

Tutti i comandi vanno lanciati in **PowerShell** dalla radice del repository (`progettoIA`).

---

## 0. Setup iniziale (una tantum per chi clona il repo)

Questi passaggi servono a chi non ha ancora l'ambiente configurato in locale.

1. **Installa tutte le dipendenze Python (inclusa la voce):**
   ```powershell
   uv sync --extra voice
   ```
   *(Se usi anche script locali di ML/PyTorch del Modulo 3, usa `uv sync --extra voice --extra ml`.)*

2. **Crea il file `.env` partendo dal template:**
   ```powershell
   Copy-Item .env.example .env
   ```
   Poi apri `.env` e controlla:
   - `BLENDER_PATH`: assicurati che punti al tuo eseguibile di Blender locale.
   - Modalità AI (scegli Cloud o Locale al punto 1 sotto).
   - `HF_TOKEN` (consigliato per evitare limiti di quota nella generazione 3D in cloud).

3. **Scarica e prepara gli asset del Modulo 3 (non presenti su Git):**
   Le cartelle `data/asset_pipeline/` e `assets_cache/` non sono su GitHub perché pesanti e incluse in `.gitignore`.
   - Scarica i file zip dalla **GitHub Release `modulo3-v1`** (o dal pacchetto condiviso del gruppo) ed estraili mantenendo i percorsi:
     - `data/asset_pipeline/` (indice `index.pt` dei ~522 modelli Poly Haven e pesi CLIP fine-tuned)
     - `assets_cache/` (cache dei risultati e modelli `.glb` in `assets_cache/triposr/`)
   - *Nota:* se mancano questi file, il programma **non va in crash**: per gli oggetti mancanti userà il fallback cloud 3D (se abilitato e con Internet) oppure il cubo segnaposto `mocks/dummy_asset.glb`.

4. *(Opzionale)* **Verifica che `faster-whisper` e Blender funzionino:**
   - Al primo avvio vocale verrà scaricato in automatico il modello `faster-whisper-small` nella cache di Hugging Face.

---

## 1. Controllo iniziale (prima di iniziare la demo)

- **Modalità Cloud (consigliata in sede, con Internet):**
  Apri `.env`, commenta (con `#`) le righe di Ollama e decommenta il blocco di **Google AI Studio**:
  ```env
  LLM_BASE_URL=[https://generativelanguage.googleapis.com/v1beta/openai/](https://generativelanguage.googleapis.com/v1beta/openai/)
  LLM_API_KEY=LA_TUA_CHIAVE_AI_STUDIO
  LLM_MODEL=gemini-3.5-flash-lite
  VLM_MODEL=gemini-3.5-flash-lite
  HF_TOKEN=hf_IL_TUO_TOKEN_HUGGINGFACE
  ```
  *(Il token Hugging Face di sola lettura `Read` si crea gratis su `https://huggingface.co/settings/tokens` e serve per evitare l'errore di quota su `TencentARC/InstantMesh`.)*

- **Modalità 100% Locale / Offline (Ollama):**
  ```powershell
  ollama list                  # controlla i modelli installati
  ollama pull qwen3-vl:8b      # scarica il modello LLM+VLM se manca
  ollama serve                 # avvia Ollama (se non è già attivo in background)
  ```
  *(Nota: su GPU da 6 GB di VRAM `qwen3-vl:8b` è lento per via dell'offload su CPU; per andare più veloci in locale si può usare `qwen3-vl:4b` nel `.env`.)*

---

## 2. Demo dal vivo (parlare -> scena 3D -> verifica VLM)

- **Avvia la sessione vocale** (usa ogni volta un `--name` nuovo; premi **Invio** per registrare **10 secondi** dal microfono, oppure scrivi il comando a mano; scrivi `fine` per chiudere):
  ```powershell
  uv run --extra voice python -m src.eval_web session --name demo_sede --mic
  ```
- **Variante veloce senza verifica VLM** (un solo tentativo Blender per turno):
  ```powershell
  uv run --extra voice python -m src.eval_web session --name demo_veloce --mic --no-verify
  ```

---

## 3. Generare e aprire il sito HTML della demo

- **Genera il sito dalla sessione appena registrata:**
  ```powershell
  uv run python -m src.eval_web site --runs data/sessions/demo_sede --out data/demo_site
  ```
- **Apri il sito della demo nel browser:**
  ```powershell
  Start-Process data\demo_site\index.html
  ```
- **Apri il deliverable completo del gruppo** (già pronto con benchmark, calibrazione e viewer 3D):
  ```powershell
  Start-Process deliverable_html\index.html
  ```

---

## 4. Comandi di controllo / debug per singoli moduli

- **Modulo 1 (Blender):** verifica rapida locale del rendering:
  ```powershell
  uv run python -m src.blender_engine.test_local
  ```
- **Modulo 2 (Voce -> JSON senza Blender):** registra 10s e stampa il piano d'azioni JSON:
  ```powershell
  uv run --extra voice python -m src.voice_agent.cli --mic
  ```
- **Modulo 3 (Asset 3D):** testa la risoluzione di un oggetto (Poly Haven / cache semantica / cloud 3D):
  ```powershell
  uv run python -m src.asset_pipeline.api "wooden desk"
  ```
  *(Selftest completo del modulo generatore: `uv run python -m src.asset_pipeline.generate --selftest`.)*
- **Modulo 4 (VLM):** testa la verifica su uno dei casi di calibrazione:
  ```powershell
  uv run python -m src.eval_web verify --case c01
  ```
