Il branch `modulo-d-eval-web` su GitHub è ancora uguale a `main`, quindi **usa il nuovo `modulo_D_F1_F2.zip`**: aggiunge `verify --case` e `check-blender`.

**Rettifica:** il Modulo B non ha modificato i file bloccati, come avevo detto. È solo partito da un `main` vecchio. Ha però cambiato il modello in `.env.example` con uno solo testo.

Ho scritto i comandi per **PowerShell**, dalla radice del repo. Ho provato le operazioni su Linux con Blender come libreria (`bpy` 5.3.1), non su Windows, con `blender.exe` o con un modello vero. Metti i file scaricati in `Download`.

**1. Preparazione**

```
git fetch --all
git switch modulo-d-eval-web
git pull
Expand-Archive "$HOME\Downloads\modulo_D_F1_F2.zip" -DestinationPath . -Force
if (!(Test-Path .env)) { Copy-Item .env.example .env }
Add-Content .env "`nVLM_MODEL=qwen3-vl:8b"

```

**2. F1: dataset e dati finti**

```
uv run python -m src.eval_web check-dataset
uv run --with pytest python -m pytest src/eval_web/tests -q
uv run python -m src.eval_web mock-logs
ii data\mock_runs\mock\verified\S09\t1_a0.png
ii data\mock_runs\mock\verified\S09\t1_a1.png

```

* \[ \] Risultano 30 scene, 47 turni, 87 relazioni.

* \[ \] Passano 59 test.

* \[ \] Le due immagini differiscono (errore inserito apposta, poi corretto).

* \[ \] Avete riletto le frasi in `src\eval_web\benchmark\scenes_30.json`.

**3. F2: verificatore**

**Con VLM irraggiungibile**

```
$env:LLM_BASE_URL="http://127.0.0.1:1/v1"
uv run python -m src.eval_web verify --case c01
Remove-Item Env:LLM_BASE_URL

```

* \[ \] Compaiono `unavailable` e `VERIFICATION_SKIPPED`, senza crash.

**Con Ollama acceso**

```
ollama pull qwen3-vl:8b
"c01","c02","c09","c15","c16" | % { uv run python -m src.eval_web verify --case $_ }
uv run python -m src.eval_web calibrate

```

* \[ \] Lo stato è sempre `ok`.

* \[ \] c01 e c09 (camera girata di 180°) risultano validi.

* \[ \] c02 segnala la relazione, c15 il cubo mancante, c16 il cono mancante.

* \[ \] In `calibrate`, precision e recall sulle relazioni arrivano almeno all’80% (soglia indicativa mia).

**4. Commit**

```
git add src/eval_web
git commit -m "Modulo D: F1 + F2"
git push

```

**5. Integrazione (branch di prova, non fare push)**

```
git switch -c prova-integrazione
git merge origin/feat/modulo-a-blender --no-edit
git merge origin/modulo_3__asset_pipeline --no-edit   # 3 conflitti attesi
git checkout --theirs .gitignore mocks/_generate.py mocks/sample_scene_graph.json
Add-Content .gitignore "`noutputs/`ncontesto_progetto.md"
git add .gitignore mocks
git commit --no-edit
git merge origin/feature/moduloB --no-edit            # 2 conflitti attesi
git checkout --ours mocks/sample_scene_graph.json uv.lock
uv lock
git add mocks uv.lock
git commit --no-edit

```

Il primo `uv run` successivo scarica anche `torch`, che è pesante.

```
uv run --with pytest python -m pytest src/eval_web/tests src/tests -q
uv run python -m src.asset_pipeline.generate --selftest

```

* \[ \] Passano 74 test (D e B).

* \[ \] L’autotest di C riporta 34 controlli e 0 errori.

**6. Modulo A, prima e dopo la patch**

```
$env:BLENDER_PATH="C:\Program Files\Blender Foundation\Blender 5.3\blender.exe" # adatta il percorso
uv run python -m src.eval_web check-blender
git apply --ignore-whitespace "$HOME\Downloads\fix_modulo_A.patch"
uv run python -m src.eval_web check-blender
uv run python -m src.blender_engine.test_local

```

* \[ \] Prima della patch compaiono 4 `FAIL`.

* \[ \] Dopo la patch compaiono 4 `OK`.

**7. Pipeline completa**

```
uv run python main.py "sposta la lampada a sinistra"
ii outputs\latest\step.png
Get-ChildItem runs | Sort-Object LastWriteTime | Select-Object -Last 1 | Get-Content

```

* \[ \] Il log viene scritto e `vlm_feedback` non contiene `VERIFICATION_SKIPPED`.

Con un LLM simulato la catena arriva in fondo. Con il modello vero non è ancora stata provata.

**8. Pulizia**

```
git restore .
git switch modulo-d-eval-web
git clean -fdx outputs runs
git branch -D prova-integrazione

```

**Mandami** `data\calibration\results.json` e l’output di ogni passo che non torna. Al Membro 1 vanno la patch e `note_integrazione.md`.

Per le prossime fasi ho due appunti. In F3 il valutatore dovrà penalizzare gli oggetti sospesi, che il controllo «a sinistra di» non rileva. In F5 adatterò la dashboard al formato reale di `metrics.json` del Modulo C.