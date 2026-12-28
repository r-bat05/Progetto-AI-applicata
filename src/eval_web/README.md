# Modulo D: verifica VLM, benchmark e pagine HTML

Membro 4. Il modulo controlla il render con un VLM, misura le relazioni spaziali su 30 scene
e genera le pagine HTML che sostituiscono i video.

Tutti i comandi si lanciano dalla radice del repository.

## Sito di prova da un clone pulito

Non servono Blender, Ollama, `.env` o i moduli degli altri.

```bash
uv sync
uv run pytest src/eval_web/tests
uv run python -m src.eval_web check-dataset
uv run python -m src.eval_web mock-logs
uv run python -m src.eval_web bench eval data/mock_runs/mock
uv run python -m src.eval_web site --bench data/mock_runs/mock --out data/mock_site
```

Apri `data/mock_site/index.html` con un doppio clic. Il banner "DATI DI PROVA" avvisa che i numeri
sono finti: **non riportateli nella relazione**. Passate sempre `--out` con i dati di prova, perché
senza `--out` il comando `site` scrive in `deliverable_html/`.

## Comandi

Il prefisso è `uv run python -m src.eval_web`. Ogni comando accetta `--help`.

| Comando | Cosa fa | Richiede |
|---|---|---|
| `check-dataset` | Valida le 30 scene | niente |
| `mock-logs` | Genera log, PNG e GLB finti | niente |
| `verify --case c01` | Verifica un caso di calibrazione | VLM |
| `verify --image F --graph F --prompt "..."` | Verifica un render qualsiasi | VLM |
| `calibrate` | Precision e recall del VLM su 19 casi noti | VLM |
| `make-calibration` | Rigenera i 19 render | Blender |
| `check-blender` | Controlla il posizionamento del Modulo A | Modulo A, Blender |
| `bench run --pipeline real` o `mock` | Esegue le scene senza e con VLM | `real`: A, B, C, LLM, VLM, Blender |
| `bench eval <batch>` | Calcola le metriche dai log | niente |
| `site` | Genera le pagine da qualsiasi log | niente |
| `session --name demo1` | Registra una sessione a voce o a testo | A, B, C, LLM, VLM, Blender |
| `deliverable` | Rigenera `deliverable_html/` con controlli | batch reale completo |

### Configurazione (`.env` nella radice)

| Variabile | Significato | Default |
|---|---|---|
| `LLM_BASE_URL`, `LLM_API_KEY`, `LLM_MODEL` | Provider comune (`llm_client.py`) | Ollama locale |
| `VLM_MODEL` | Modello che legge le immagini | `LLM_MODEL` |
| `VLM_TIMEOUT_S` | Secondi per tentativo | 240 |
| `VLM_MIN_INTERVAL_S` | Pausa tra due chiamate (API con limiti) | 0 |
| `VLM_REASONING_EFFORT` | Thinking del modello; vuoto per non inviare il parametro | `none` |
| `VLM_UNCLEAR_POLICY` | `pass` o `fail` per i verdetti incerti | `pass` |
| `BLENDER_PATH` | Eseguibile di Blender | cercato nel sistema |

## Come funziona la verifica

`verify_render(render_path, user_prompt, graph)` manda al VLM il render, la richiesta e una domanda per
ogni relazione scritta nel grafo. Il codice traduce prima sinistra, destra, davanti e dietro dagli assi
del mondo al punto di vista della camera (`vlm/camera_geometry.py`). La risposta diventa un
`VLMFeedback` con oggetti mancanti, relazioni fallite e un suggerimento per il pianificatore.

Se il VLM non risponde, la funzione restituisce `is_valid=True` con un suggerimento che inizia per
`VERIFICATION_SKIPPED`. La pipeline prosegue; il benchmark segna invece l'esecuzione come fallita.

## Benchmark: `bench run`, `bench eval`, `site`

1. `bench run --pipeline real --batch-id finale` esegue le 30 scene in `baseline` (un tentativo per
   turno) e `verified` (fino a 2 correzioni). Scrive in `data/runs/finale/`. Per provare:
   `--scenes S01,S09`. Dopo un'interruzione: stesso `--batch-id` con `--resume`. Si ferma dopo 3
   esecuzioni fallite di fila.
2. `bench eval data/runs/finale` scrive `results.json`. Con `--scene S09` mostra i numeri di una scena.
3. `deliverable` o `site` genera le pagine.

Modelli, `VLM_UNCLEAR_POLICY` e numero di correzioni restano fissi per tutto il batch. Le soglie
geometriche stanno in `GeoTol` (`benchmark/geometry_eval.py`): decidetele prima del run finale.

### Come leggere le metriche

La geometria del grafo dà il voto, il VLM no.

| Metrica | Definizione |
|---|---|
| **RSR** (principale) | Relazioni soddisfatte / relazioni attese nel turno finale. Oggetti mancanti, ingombri assenti ed esecuzioni fallite restano nel denominatore |
| Scene con tutte le relazioni | Esecuzioni completate con tutte le relazioni finali soddisfatte |
| Scene del tutto corrette | Come sopra, più oggetti presenti o rimossi, luce, focale, camera e materiali |
| Compenetrazioni, sospesi | Difetti fisici contati a parte: non cambiano la RSR |
| Asset mock | Quota di asset sostituiti dal cubo di ripiego |
| Tentativi, secondi per turno | Il costo del ciclo; i secondi comprendono la chiamata al VLM |
| Recuperate, peggiorate | Scene che cambiano esito tra baseline e verified |
| McNemar esatto `p` | Test sulle sole scene discordanti; con 30 scene poche differenze non bastano per `p < 0.05` |
| Rilevamento errori del VLM | Precision e recall del VLM contro la geometria (classe positiva: scena sbagliata) |

Per categoria: `base` (8 scene), `spatial` (12), `multiturn` (10), più le 4 scene `trap` con frasi
insidiose. Riportate anche le scene peggiorate. Un miglioramento piccolo o nullo è un risultato valido.

## Registrare le sessioni a voce

Dopo l'unione dei branch:

```bash
uv run --extra voice python -m src.eval_web session --name demo1 --mic 6
```

Invio registra 6 secondi dal microfono. Potete anche scrivere il comando o trascinare un file audio nel
terminale; `fine` chiude. Con i comandi in riga (`session --name demo2 a.wav "camera più bassa"`)
esegue in ordine e si ferma al primo errore. Ogni turno salva audio, tentativi, render e modello 3D in
`data/sessions/<nome>/`. Un turno fallito non entra nel log e la scena resta quella di prima.
L'audio richiede `faster-whisper` (extra `voice` del Modulo B); Whisper scarica il modello al primo uso.

## Rigenerare `deliverable_html/` dopo i run definitivi

```bash
uv run python -m src.eval_web calibrate
uv run python -m src.eval_web deliverable --bench data/runs/finale --glb-sessions S21-ver-r1,S29-ver-r1
```

Aggiungete `--runs data/sessions/demo1 data/sessions/demo2`. Il comando rifiuta, senza scrivere nulla:

- un batch di prova o con esecuzioni mancanti;
- verifiche a cui il VLM non ha risposto;
- scene fallite, finché non aggiungete `--accept-failed` dopo aver letto i motivi;
- sessioni fatte con gli stub di `mocks/` o con render sovrascritti;
- file citati nei log ma assenti (cartella del batch o della sessione spostata).

`site` e `deliverable` leggono da soli `data/calibration/results.json` e
`src/asset_pipeline/metrics/metrics.json` (branch del Modulo C). Se uno manca, la sezione risulta
"Non disponibile" e `deliverable` lo segnala. Il modello 3D entra solo per le sessioni dimostrative e per quelle in
`--glb-sessions`, per non appesantire Git. Poi fate commit di `deliverable_html/`.

## Limiti noti

- **Relazione capita al contrario.** Il VLM controlla le relazioni scritte nel grafo. Se il
  pianificatore scrive "a destra" per un "a sinistra", il VLM conferma l'errore. La geometria lo conta.
- **Luce, materiali, camera.** Il VLM non li giudica; li misura solo il benchmark, dal grafo.
- **Baseline e verified sono esecuzioni separate.** L'LLM può rispondere in modo diverso anche a
  temperatura 0: usate `--repeats` per stimare quanto pesa.
- **Ingombri.** La geometria usa parallelepipedi allineati agli assi, non le mesh.
- **Sinonimi.** Un oggetto si riconosce dal nome principale della descrizione: un sinonimo assente
  dalle `keywords` di `scenes_30.json` conta come oggetto mancante.
- **Viewer 3D.** Assume 24 fps e sensore da 36 mm: confrontate il primo keyframe con un render di Blender.
- **Sessioni a voce.** Usate `session`, non `main.py`: quello salva solo l'ultimo tentativo, non conserva
  l'audio e sovrascrive il render. Se un turno fallisce, il Modulo B può comunque ricordarlo come detto.

## Struttura

```
api.py        verify_render
session.py    registratore delle sessioni
__main__.py   riga di comando
vlm/          prompt, camera, giudice, calibrazione
benchmark/    30 scene, geometria, metriche, runner, pipeline finta
site/         generatore delle pagine, consegna, template
fixtures/     dati finti e 19 render di calibrazione
tests/        uv run pytest src/eval_web/tests
```
