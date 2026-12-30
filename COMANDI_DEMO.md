# Comandi per la presentazione in sede

Tutti i comandi vanno lanciati in **PowerShell** dalla radice del repository (`progettoIA`).

---

## 1. Controllo iniziale (prima di iniziare)

* **Verifica dipendenze audio** (una tantum):
  ```powershell
  uv sync --extra voice
  ```
* **Modalità Cloud (consigliata in sede, con Internet):** verifica che nel file `.env` siano attive le righe di **Google AI Studio** (`LLM_API_KEY`, `gemini-3.5-flash-lite`) e `HF_TOKEN`.
* **Modalità 100% Locale / Offline (Ollama):**
  ```powershell
  ollama list                  # controlla i modelli installati
  ollama pull qwen3-vl:8b      # scarica il modello LLM+VLM se manca
  ollama serve                 # avvia Ollama (se non è già attivo in background)
  ```

---

## 2. Demo dal vivo (parlare -> scena 3D -> verifica VLM)

* **Avvia la sessione vocale** (usa ogni volta un `--name` nuovo; premi **Invio** per registrare **10 secondi** dal microfono, oppure scrivi il comando a mano; scrivi `fine` per chiudere):
  ```powershell
  uv run --extra voice python -m src.eval_web session --name demo_sede --mic
  ```
* **Variante veloce senza verifica VLM** (un solo tentativo Blender per turno):
  ```powershell
  uv run --extra voice python -m src.eval_web session --name demo_veloce --mic --no-verify
  ```

---

## 3. Generare e aprire il sito HTML della demo

* **Genera il sito dalla sessione appena registrata:**
  ```powershell
  uv run python -m src.eval_web site --runs data/sessions/demo_sede --out data/demo_site
  ```
* **Apri il sito della demo nel browser:**
  ```powershell
  Start-Process data\demo_site\index.html
  ```
* **Apri il deliverable completo del gruppo** (già pronto con benchmark, calibrazione e viewer 3D):
  ```powershell
  Start-Process deliverable_html\index.html
  ```

---

## 4. Comandi di controllo / debug per singoli moduli

* **Modulo 1 (Blender):** verifica rapida locale del rendering:
  ```powershell
  uv run python -m src.blender_engine.test_local
  ```
* **Modulo 2 (Voce -> JSON senza Blender):** registra 10s e stampa il piano d'azioni JSON:
  ```powershell
  uv run --extra voice python -m src.voice_agent.cli --mic
  ```
* **Modulo 3 (Asset 3D):** testa la risoluzione di un oggetto (Poly Haven / cache / cloud 3D):
  ```powershell
  uv run python -m src.asset_pipeline.api "wooden desk"
  ```
* **Modulo 4 (VLM):** testa la verifica su uno dei casi di calibrazione:
  ```powershell
  uv run python -m src.eval_web verify --case c01
  ```
