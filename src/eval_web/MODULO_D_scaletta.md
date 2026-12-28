# Modulo D — Critico Visivo VLM, Benchmark 30 scene & Pagine HTML dinamiche
**Membro 4 · Scaletta di implementazione (6 fasi)**

---

## 0. Decisioni di progetto (leggere prima di tutto)

| # | Decisione | Perché |
|---|-----------|--------|
| D1 | **Il verificatore in-loop usa solo il VLM** (`verify_render`), mentre **la metrica del benchmark è calcolata in modo oggettivo dal grafo di scena** (geometria su posizioni + `bbox_size`), non dal VLM. | Se il giudice del ciclo fosse anche il giudice del benchmark, la misura sarebbe circolare. Il VLM guida la correzione, la geometria misura il risultato. |
| D2 | **Il VLM non vede mai la ground-truth del benchmark.** Le relazioni da verificare sono quelle dichiarate nel grafo (`SceneObject.spatial_relations`) + la richiesta utente. | Altrimenti il ciclo "barerebbe" e il confronto con/senza VLM non avrebbe valore. |
| D3 | **Relazioni tradotte nel punto di vista della camera prima di interrogare il VLM.** Il contratto definisce sinistra/destra/davanti/dietro sugli assi del **mondo**, il VLM vede l'**immagine**: calcolo io, in modo deterministico, come appare ogni relazione dalla camera (`camera_position`/`camera_target`). | Elimina la fonte d'errore più grande dei VLM piccoli (sinistra/destra dopo un'orbita della camera). |
| D4 | **Schema interno del giudice separato da `contracts.py`.** Il VLM risponde con un JSON più ricco (verdetto per ogni oggetto/relazione), poi lo converto in `VLMFeedback` (invariato). | `contracts.py` è congelato; lo schema interno vive in `eval_web/` e nessun altro modulo lo vede. |
| D5 | **Pagine HTML 100% offline con doppio clic (`file://`).** Dati in file `.js` (non `fetch` di JSON), librerie in versione **UMD** copiate in locale, GLB incorporati in base64. | Chrome blocca `fetch`/moduli ES su `file://`. Verificato: esistono `model-viewer-umd.min.js` (v4.4.0) e `chart.umd.js` (Chart.js v4.6.3). |
| D6 | **Flythrough guidato dai `flythrough_keyframes` del grafo, non dall'animazione dentro il GLB.** | `<model-viewer>` ignora le camere/animazioni di camera del glTF. Converto i keyframe (Z-up metri → Y-up glTF) e muovo io la camera orbitale via JS. |
| D7 | **Nessuna nuova dipendenza runtime.** Solo `pydantic` e `openai` già presenti; pytest come dipendenza di sviluppo. PNG/GLB di prova generati in Python puro. | Meno attrito su `uv run`, meno rischi di incompatibilità tra i 4 PC. |
| D8 | **Runner con pipeline iniettabile** (`real` / `mock`). Il Modulo D non importa A, B, C a livello di modulo: li carica solo con `--pipeline real`. | Resta indipendente e testabile da solo, come richiesto. |
| D9 | **Valutazione separata dall'esecuzione** (`bench run` salva i log, `bench eval` calcola le metriche). | Le soglie geometriche si possono ritoccare senza rilanciare ore di pipeline. |

---

## 1. Vincoli ricavati dai file congelati

- **Firma da esporre** (`src/eval_web/api.py`): `verify_render(render_path: Path, user_prompt: str, graph: SceneGraph) -> VLMFeedback`. Nessuna altra firma pubblica obbligatoria.
- **`VLMFeedback`**: `is_valid`, `missing_objects: list[str]`, `failed_relations: list[str]`, `fix_suggestion: str`. Nessun campo extra (i `Contract` hanno `extra="forbid"`).
- **`RunLog`** è l'unità di log: una riga = **un tentativo** di un turno (`run_id`, `turn`, `attempt`, `verification_enabled`, `plan`, `graph_before/after`, `render_path`, `glb_path`, `assets`, `vlm_feedback`, `duration_s`). Le pagine HTML leggono questo e basta.
- **Assi mondo**: destra `+X`, sinistra `-X`, davanti `-Y`, dietro `+Y`; Z in alto; pivot = centro della base. Relazioni ammesse: `on_top_of, next_to, left_of, right_of, in_front_of, behind`.
- **Client**: `structured_chat(messages, schema, temperature, model)` con `VLM_MODEL` da `.env`; `image_to_data_url` (PNG). Ollama locale di default, cambio provider via `.env`.
- **Percorsi** nei log: relativi alla radice del repo, con `/`.
- `/data/` è in `.gitignore` → i log grezzi (PNG/GLB pesanti) vanno lì; la consegna (`deliverable_html/`) è in radice e **si committa**.

---

## 2. Struttura cartelle target (solo dentro `src/eval_web/` + 1 cartella in radice)

```
src/eval_web/
├── __init__.py
├── api.py                      # verify_render (firma congelata) – sostituisce lo stub
├── __main__.py                 # CLI unica: verify | calibrate | bench run | bench eval | site | mock-logs
├── vlm/
│   ├── schemas.py              # VLMJudgement (schema INTERNO, non in contracts)
│   ├── camera_geometry.py      # relazioni mondo -> come appaiono dalla camera
│   ├── prompts.py              # costruzione messaggi (system + user + immagine)
│   └── judge.py                # chiamata VLM, retry, mapping -> VLMFeedback
├── benchmark/
│   ├── schema.py               # BenchmarkScene, TurnSpec, ExpectedRelation, StateCheck
│   ├── scenes_30.json          # le 30 scene con ground-truth
│   ├── geometry_eval.py        # AABB dal grafo, test relazioni, collisioni
│   ├── metrics.py              # aggregazione con/senza VLM, per categoria
│   └── runner.py               # orchestrazione baseline vs verified, log RunLog
├── site/
│   ├── graph_diff.py           # diff SceneGraph before/after
│   ├── build_site.py           # log -> deliverable_html/
│   └── templates/              # HTML/CSS/JS statici (index, sessions, viewer, benchmark)
├── fixtures/                   # mock_logs, PNG/GLB di prova, calibration.json
└── tests/                      # pytest sulle funzioni pure

deliverable_html/               # (radice) output committato: apri index.html con doppio clic
data/runs/<batch_id>/...        # (radice, gitignored) log grezzi + render + glb
```
> I percorsi esatti saranno adattati al tuo `ls -R` (non so ancora se `mocks/` in radice esiste già; le fixture di D le tengo comunque dentro la mia cartella per non toccare file altrui).

---

## 3. Le 6 fasi

Ogni fase è consegnabile e verificabile da sola. Ordine consigliato F1 → F6; F5 può partire appena F1 ha prodotto i log finti.

### F1 — Dataset delle 30 scene, schema e fixture di prova
**Obiettivo:** avere la ground-truth e i dati finti da cui dipende tutto il resto.

**File:** `benchmark/schema.py`, `benchmark/scenes_30.json`, `fixtures/*`, comando `mock-logs`.

**Schema scena** (Pydantic, `extra="forbid"`):
```
BenchmarkScene: scene_id, category ("base"|"spatial"|"multiturn"), notes,
                objects: [{label, keywords[]}],
                turns: [{command (italiano), expect}]
expect (CUMULATIVO: tutto ciò che deve valere dopo quel turno):
   objects_present: [label]      objects_absent: [label]
   relations: [{subject, relation, target}]       # label, non id
   state: {lighting_preset?, camera_focal_mm?, camera_height: "lower"|"higher"?,
           materials: {label: preset}?}
```
- **Gli oggetti si agganciano per `keywords`** (cercate in `description`/`id` del grafo, minuscolo), perché gli `id` li sceglie il Modulo B. Regola del dataset v1: **nessuna categoria ripetuta in una scena** e keyword mai sottostringhe l'una dell'altra (es. non usare insieme "table" e "table lamp"). Un validatore lo controlla al caricamento.
- **Composizione (30 scene, ≥ 80 relazioni totali):**

| Categoria | Scene | Contenuto |
|---|---|---|
| `base` | 8 | 1 turno, 2–3 oggetti, 1–2 relazioni |
| `spatial` | 12 | 1 turno, 3–5 oggetti, 3–5 relazioni, catene (`on_top_of` su `on_top_of`), mix sinistra/destra/davanti/dietro, ~4 "trappole" linguistiche (es. "a sinistra della scrivania" dove il pianificatore può invertire) |
| `multiturn` | 10 | 2–3 turni: sposta, rimuovi, cambia materiale, luce, focale, camera più bassa/alta |

- Comandi **in italiano** (come li parlerete); in benchmark passano come testo (`plan_from_voice` accetta `str`), l'audio serve solo per le sessioni dimostrative.
- Gli oggetti sono mobili/oggetti comuni plausibili per il catalogo Poly Haven (il fallback TripoSR copre il resto).
- **Fixture:** `mock-logs` genera, in Python puro, `mock_logs.json` (JSONL di `RunLog` validi: sessioni con 1–3 tentativi, VLM valid/invalid, asset `polyhaven_clip`/`triposr`/`mock`, keyframe di flythrough), un `.glb` a cubo, PNG semplici e un `mock_benchmark` completo.

**Accettazione:** `python -m src.eval_web mock-logs` crea i file; ogni riga valida con `RunLog.model_validate_json`; il validatore del dataset passa (30 scene, conteggi per categoria, label/keyword coerenti, relazioni che puntano a label dichiarate).
**Tu verifichi:** rileggi le 30 scene e correggi le frasi/le relazioni che non ti convincono (la ground-truth è tua responsabilità scientifica).

---

### F2 — Verificatore VLM (`verify_render`)
**Obiettivo:** implementare la funzione ufficiale del modulo, robusta e misurabile.

**File:** `api.py`, `vlm/schemas.py`, `vlm/camera_geometry.py`, `vlm/prompts.py`, `vlm/judge.py`.

**Flusso di `verify_render`:**
1. **Relazioni attese** = unione di `obj.spatial_relations` di tutti gli oggetti del grafo (target già in forma `id`). Oggetti da controllare = tutti quelli del grafo.
2. **Traduzione camera** (`camera_geometry.py`, funzione pura): `forward = normalize((target − pos)_xy)`, `right = (fy, −fx, 0)` (con camera di default dà `+X`, coerente col contratto). Per ogni relazione prendo il vettore mondo (left_of → `−X`, right_of → `+X`, in_front_of → `−Y`, behind → `+Y`), calcolo `dot(d, right)` e `dot(d, forward)`: la componente dominante decide la frase ("a sinistra nell'immagine", "più vicino alla camera", ecc.). `on_top_of` / `next_to` non dipendono dalla camera.
3. **Prompt** (inglese, temperatura 0): immagine + richiesta utente + elenco `id → description` (con avviso: gli id non sono scritti nell'immagine) + una domanda per relazione, formulata già come la si vede dall'immagine.
4. **Schema interno `VLMJudgement`:** per oggetto `visibility ∈ {visible, partial, not_visible}`; per relazione `verdict ∈ {yes, no, unclear}` + `reason` breve; lista `requested_objects_not_seen` (nomi richiesti dall'utente che non compaiono nell'immagine).
5. **Mapping → `VLMFeedback`:**
   - `missing_objects` = id con `not_visible` + nomi di `requested_objects_not_seen`.
   - `failed_relations` = stringhe stabili `"<subject_id> <relation> <target_id>"` (parsabili dal Modulo B).
   - `is_valid` = nessun mancante e nessuna relazione fallita. `unclear` → trattato come **non fallita** (policy configurabile `UNCLEAR_POLICY`), per evitare cicli infiniti su ambiguità.
   - `fix_suggestion` = **template deterministico in inglese**, max ~600 caratteri, con id, motivo del VLM e operazione consigliata (`move_relative`, `add_object`, `set_camera`…). Es.: *"Relation 'lamp_01 on_top_of desk_01' not satisfied (lamp appears beside the desk). Reapply with move_relative on lamp_01."*
6. **Robustezza:** max 2 retry su JSON non valido/timeout; se il VLM resta irraggiungibile → **fail-open** (`is_valid=True`, nessuna eccezione, errore nei log del modulo) così la pipeline non si blocca.

**Calibrazione del giudice** (comando `calibrate`): legge `fixtures/calibration.json`, esegue il VLM e stampa precision/recall/F1 delle singole relazioni e dell'`is_valid`. Serve a scegliere modello e a dimostrare al professore che il giudice è affidabile.
> **Ti chiedo di preparare ~12–16 render di calibrazione** (cubi/cilindri in Blender o col Modulo A): metà con relazioni vere, metà false, almeno 2 con la camera ruotata di 90° e 180° (test della traduzione D3) e 1 a 45°. Ti darò io lo scheletro di `calibration.json` da compilare (file immagine, posa camera, oggetti, relazione, verità).

**Accettazione:** su un render di esempio ritorna un `VLMFeedback` valido senza eccezioni; la calibrazione gira e produce le metriche; con Ollama spento non crasha.
**Tu verifichi:** esegui `verify` su 3–4 immagini note e controlli che i verdetti siano sensati; lanci `calibrate` e mi riporti i numeri.

---

### F3 — Valutatore geometrico e metriche del benchmark
**Obiettivo:** misura oggettiva "quante relazioni spaziali sono soddisfatte".

**File:** `benchmark/geometry_eval.py`, `benchmark/metrics.py`.

- **AABB dal grafo:** centro XY = `position`, Z da `position.z` a `position.z + bbox_size.z` (pivot = base). Rotazione attorno a Z gestita (scambio x/y per ~90°, estensione ruotata per angoli intermedi). `bbox_size=None` → relazione "non valutabile" (conteggiata a parte: se frequente è un problema da segnalare al Modulo A).
- **Matching oggetti GT ↔ grafo** per keyword (vedi F1).
- **Regole relazioni** (tolleranze in un'unica dataclass `GeoTol`, modificabili):
  - `on_top_of`: base del soggetto ≈ cima del target (±0.05 m) **e** centro del soggetto dentro l'impronta XY del target.
  - `left_of/right_of/in_front_of/behind`: asse dominante dello scarto tra centri col segno giusto + nessuna compenetrazione volumetrica oltre 0.02 m.
  - `next_to`: distanza XY tra AABB ≤ 0.60 m, senza compenetrazione, non impilati.
- **Controlli di stato:** `lighting_preset`, `camera_focal_mm`, materiale per oggetto, camera più bassa/alta **rispetto al turno precedente**, oggetto rimosso.
- **Metriche (per scena e aggregate):**
  - **RSR** (*Relation Satisfaction Rate*) = relazioni soddisfatte / relazioni attese, **sul turno finale** → metrica principale richiesta dal progetto;
  - scene con **tutte** le relazioni soddisfatte (*scene success*);
  - presenza oggetti, controlli di stato, numero di collisioni, % asset `mock`;
  - tentativi medi, tempo medio, VLM chiamate;
  - confronto accoppiato per scena: **recuperate** (fallita senza VLM → ok con VLM), **peggiorate**, invariate; tutto ripartito per categoria.

**Accettazione:** test unitari (pytest) con grafi scritti a mano: ogni relazione ha un caso positivo e uno negativo, più rotazione 90°; le aggregazioni tornano su un benchmark finto con numeri noti.
**Tu verifichi:** controlli 3–4 casi a mano (carta e penna) e confermi che le regole di "sopra/vicino a" corrispondano a ciò che intendete.

---

### F4 — Runner del benchmark (senza vs con ciclo VLM)
**Obiettivo:** eseguire le 30 scene nelle due modalità producendo log `RunLog` completi.

**File:** `benchmark/runner.py` (+ comandi `bench run`, `bench eval`).

- **Pipeline iniettabile:** oggetto con `plan_from_voice`, `apply_plan`, `render_scene`, `resolve_asset`, `verify_render`. `--pipeline real` importa A/B/C in modo lazy; `--pipeline mock` usa implementazioni finte deterministiche (con errori iniettati) **solo per testare il runner**; i risultati mock sono marcati `mode: "mock"` e le pagine mostrano un banner "DATI DI PROVA".
- **Ciclo per turno:**
  ```
  attempt 0: plan_from_voice(comando, grafo_corrente, None) → apply_plan → render_scene
             → [solo modalità verified] verify_render(png, comando, grafo)
  se non valido e attempt < max_corrections: 
             plan_from_voice(comando, grafo_corrente, feedback) → apply_plan → render → verify …
  ```
  Una riga `RunLog` per tentativo; `resolve_asset` è avvolta per registrare gli `AssetResult` nel campo `assets`; `duration_s` misurato per tentativo.
- **Equità:** stesse scene, stessi comandi, stesso modello/temperatura; la baseline fa **un solo tentativo per turno**. Parametri: `--max-corrections` (default **2**, cioè fino a 3 render per turno), `--modes`, `--scenes S01,S07`, `--repeats` (default 1), `--resume`.
- **Convenzioni:** `run_id = "<scene_id>-<base|ver>-r<k>"`, tag render `t<turn>_a<attempt>`, output in `data/runs/<batch_id>/<mode>/<scene_id>/` (`log.jsonl`, PNG, GLB). Stop anticipato se il feedback è identico due volte di fila.
- **Resilienza:** log scritti e *flushati* dopo ogni tentativo; eccezione su una scena → registrata in `status.jsonl` (scena = fallita, motivo salvato) e si prosegue; `--resume` salta le coppie scena/modalità già complete.
- `bench eval` legge i log, applica F3 e scrive `results.json` (per scena + aggregati).

**Accettazione:** con `--pipeline mock` le 30 scene girano in entrambe le modalità, `results.json` ha RSR diverso tra le modalità e i log passano `RunLog`; interruzione a metà + `--resume` riprende senza duplicati.
**Tu verifichi:** lancio mock end-to-end; poi, appena A/B/C sono pronti, un primo giro `--pipeline real --scenes S01,S09,S21`.

---

### F5 — Generatore delle pagine HTML (consegna al posto dei video)
**Obiettivo:** `deliverable_html/index.html` da aprire con doppio clic, 3 pagine con la stessa barra di navigazione.

**File:** `site/graph_diff.py`, `site/build_site.py`, `site/templates/*`.

- **`build_site`**: valida ogni log con `RunLog`, copia PNG/WAV/GLB in `deliverable_html/assets/` con percorsi relativi, scrive `data/*.js` (`window.SESSIONS = …`), copia in `vendor/` le UMD di model-viewer e Chart.js (pinnate), incorpora in base64 solo i GLB delle sessioni scelte (avviso oltre ~8 MB). Opzioni: `--runs`, `--out`, `--sessions`, `--clip-metrics`, `--mock`.
- **Pagina 1 · Session Explorer:** elenco sessioni filtrabile; per ogni turno: comando/trascrizione + player audio (se `audio_path`), azioni del piano, **diff del grafo** (aggiunti/rimossi/spostati con Δ in metri, materiali, luce, camera), **badge asset** (`polyhaven_clip` / `triposr` / `mock` + `similarity_score`), serie di tentativi con render pre-verifica → feedback VLM (valido/mancanti/relazioni fallite/suggerimento) → render post-correzione; click per ingrandire.
- **Pagina 2 · Flythrough 3D Viewer:** `<model-viewer>` col GLB; pulsanti Play/Pausa/Reset, slider temporale, tabella dei keyframe; interpolazione fluida tra keyframe in JS. Conversione camera: Blender `(x,y,z)` → glTF `(x, z, −y)`; orbita da `θ = atan2(dx, dz)`, `φ = acos(dy/r)`, `r = |d|`; limiti di orbita allargati per non "clampare"; fps dei keyframe come costante (default 24, vedi domande aperte). Se il grafo non ha keyframe → messaggio chiaro e navigazione libera.
- **Pagina 3 · Benchmark Dashboard:** KPI (RSR con vs senza VLM, scene success, tempo, tentativi, scene recuperate/peggiorate), barre per categoria, istogramma dei tentativi, **tabella delle 30 scene filtrabile** con ispettore (relazioni attese ✔/✘ per modalità, render, feedback VLM), sezione **calibrazione del giudice VLM** (da F2) e sezione **PyTorch/CLIP** (loss curve + Recall@1/@5 zero-shot vs fine-tuned) letta da un JSON del Modulo C: se manca, mostra "non disponibile" senza rompersi.
- **Compatibilità:** niente `fetch`, niente moduli ES, nessuna CDN a runtime; testata su Chrome/Edge/Firefox.

**Accettazione:** con i dati mock `index.html` si apre da `file://` e le 3 pagine funzionano offline (copiando la cartella su un altro PC); nessun errore in console.
**Tu verifichi:** apri le pagine nei tuoi browser e mi segnali difetti grafici o di usabilità; confronti il primo keyframe del viewer con un render reale di Blender (verifica del sistema di coordinate).

---

### F6 — CLI unificata, test e packaging
**Obiettivo:** modulo consegnabile, riproducibile con `uv run`, spiegabile all'orale.

- `__main__.py` con sottocomandi: `verify`, `calibrate`, `mock-logs`, `bench run`, `bench eval`, `site`.
- **Test pytest** sulle funzioni pure: `camera_geometry`, `geometry_eval`, `metrics`, `graph_diff`, validatore dataset, mapping del giudice (con `structured_chat` simulata: policy `unclear`, fail-open, formato stringhe).
- Sezione README del Modulo D: comandi, flusso `bench run → bench eval → site`, interpretazione delle metriche e limiti noti (utile anche per la relazione di 4 pagine).
- Script/nota per rigenerare `deliverable_html/` dopo i run definitivi (Settimana 3).

**Accettazione:** `uv run pytest src/eval_web/tests` verde; da un clone pulito, i comandi del README producono il sito mock.

---

## 4. Come procediamo

1. Mi mandi `ls -R` aggiornato (richiesta in fondo).
2. Implemento **2–3 fasi alla volta**, partendo da **F1 + F2** (sono quelle che sbloccano tutto il resto e che puoi testare subito con Ollama).
3. Dopo ogni consegna mi riporti errori/risultati dei tuoi controlli manuali; correggo prima di passare oltre.
4. Ordine successivo: F3 → F4 → F5 → F6 (F5 anticipabile con i log mock).

---

## 5. Domande aperte (da chiarire con i compagni, non bloccano F1–F3)

| A chi | Domanda | Mia ipotesi di default |
|---|---|---|
| Membro 1 | `bbox_size` è già in metri **dopo scala** e allineata agli assi del mondo? Include la rotazione? | Sì, dimensioni finali; la rotazione la gestisco io (Z a 90° e angoli intermedi). |
| Membro 1 | `apply_plan` / `render_scene` ricostruiscono la scena dal grafo (stateless) o accumulano stato in Blender? Come si "azzera" tra una scena e l'altra? | Stateless; scena nuova = `SceneGraph` vuoto. Se è stateful serve un reset. |
| Membro 1 | Risoluzione e FPS fissi? | Render 1024×768 (o ≤1280 px), 24 fps, sensore 36 mm. |
| Membro 2 | Con `feedback`, `plan_from_voice` restituisce un piano **correttivo sul grafo corrente** (già modificato) o un piano completo sul grafo precedente? | Correttivo sul grafo corrente, stesso comando. |
| Membro 3 | Percorso e formato delle metriche CLIP per la dashboard. | `{"epochs":[{"epoch":1,"train_loss":..,"val_loss":..}], "recall":{"zero_shot":{"R@1":..,"R@5":..},"fine_tuned":{"R@1":..,"R@5":..}}}` in un unico JSON. |

---

## 6. Rischi e mitigazioni

| Rischio | Mitigazione |
|---|---|
| Il VLM 8B sbaglia sinistra/destra o "sopra" | D3 (traduzione camera), una domanda per relazione, calibrazione misurata; piano B documentato: etichette degli oggetti sovrapposte al render proiettando le posizioni 3D con i parametri camera (solo se la calibrazione lo giustifica). |
| Falsi positivi/negativi del VLM → il ciclo peggiora la scena | `unclear` non penalizza, stop su feedback ripetuto, metrica "scene peggiorate" riportata onestamente. |
| Il benchmark mostra poco miglioramento (baseline già alta) | È un risultato valido; per questo le scene `spatial` includono casi dove il pianificatore può sbagliare davvero. |
| Latenza VLM nei run da ~100–150 chiamate | Render ≤1280 px, `--resume`, log flushati, `--scenes` per prove parziali. |
| Ollama non risponde / JSON invalido | Retry + fail-open + errore registrato. |
| GLB troppo pesanti per base64 | Solo sessioni selezionate; avviso oltre soglia. |
| Frequenza o assi dei keyframe diversi da quelli previsti | Costanti isolate in un punto; verifica visiva col primo keyframe (F5). |
| Nome file `__init.py__` (nel messaggio) | Deve chiamarsi `__init__.py`; lo controllo nel `ls -R`. |

---

## 7. Cosa mi serve per iniziare a scrivere codice

1. **Output di `ls -R`** della radice del progetto (escludendo `.venv`, `__pycache__`, `data`).
2. I file aggiornati se qualcosa tra `contracts.py`, `interfaces.py`, `llm_client.py` o `pyproject.toml` è cambiato.
3. Tua conferma o correzione delle decisioni D1–D9 e delle ipotesi della tabella §5.
4. Indicazione di quali fasi implementare per prime (consiglio: **F1 + F2**).
