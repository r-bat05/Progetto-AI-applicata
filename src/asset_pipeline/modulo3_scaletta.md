# Modulo 3 (C): retrieval con CLIP e generazione con TripoSR

Guida operativa per scrivere il codice in `src/asset_pipeline/`.

## 0. Obiettivo e regole

Il modulo riceve una descrizione **in inglese** e restituisce un `.glb` pronto per Blender.

```python
# src/asset_pipeline/api.py  (funzione semplice, senza self)
from src.contracts import AssetResult

def resolve_asset(description: str) -> AssetResult: ...
```

Flusso:

```
descrizione -> cache? -> ricerca CLIP -> score >= soglia? -> Poly Haven -> .glb
                                             | no
                                             v
                                   immagine -> TripoSR -> .glb
        (se qualcosa fallisce -> cubo mock, senza eccezioni)
```

Regole da `contracts.py`:

| Campo | Regola |
|---|---|
| `mesh_path` | relativo alla radice del repository, con `/` |
| `source` | `polyhaven_clip`, `triposr` oppure `mock` |
| `similarity_score` | miglior score nel catalogo, anche se usi TripoSR (`0.0` per il mock) |
| `.glb` | metri, Y-up nel file, fronte verso +Z, origine al centro della base |

Non modificare `contracts.py`, `interfaces.py` o le cartelle degli altri.

## 1. Struttura

```
src/asset_pipeline/
├── __init__.py
├── api.py          # resolve_asset(): solo orchestrazione
├── config.py       # percorsi, modello, soglia, device
├── download.py     # catalogo, miniature, modelli
├── dataset.py      # testi, split, Dataset PyTorch
├── train.py        # fine-tuning
├── evaluate.py     # Recall@K, metriche, soglia
├── retrieve.py     # indice di embedding e ricerca
├── convert.py      # export e normalizzazione .glb
├── generate.py     # testo -> immagine -> TripoSR: API e CLI
├── generate_common.py    # chiavi, percorsi, prompt, dimensioni
├── generate_mesh.py      # orientamento, pulizia, scala, pivot, export
├── generate_gpu.py       # SD-Turbo, rembg, TripoSR, pipeline
├── generate_selftest.py  # controlli senza GPU
└── cache.py
data/asset_pipeline/    # catalogo, miniature, pesi, indice (non su Git)
assets_cache/           # .glb pronti (non su Git)
```

## 2. Passi

### Passo 1: setup (giorno 1)

- [ ] `uv add torch open_clip_torch pillow numpy requests trimesh` (avvisa il gruppo: `pyproject.toml` è condiviso).
- [ ] Aggiungi `data/` e `assets_cache/` a `.gitignore`.
- [ ] In `config.py` scegli il device: `cuda`, altrimenti `mps`, altrimenti `cpu`.
- [ ] Crea `mocks/dummy_asset.glb`, se non c'è già:

```python
import trimesh
box = trimesh.creation.box(extents=(0.3, 0.3, 0.3))
box.apply_translation((0, 0.15, 0))   # base a Y=0
box.export("mocks/dummy_asset.glb")
```

### Passo 2: stub di `resolve_asset` (giorno 1)

Serve subito agli altri per integrare.

```python
def resolve_asset(description: str) -> AssetResult:
    return AssetResult(mesh_path="mocks/dummy_asset.glb",
                       source="mock", similarity_score=0.0)
```

- [ ] Fai il commit: il `main.py` del gruppo può già chiamarlo.

### Passo 3: download del catalogo (`download.py`)

- [ ] `GET https://api.polyhaven.com/assets?type=models` con un `User-Agent` tuo (es. `ProgettoC4/0.1`).
- [ ] Salva la risposta in `catalog.json`, così l'esperimento è riproducibile.
- [ ] Per ogni asset salva `name`, `description`, `tags`, `category`, `dimensions`, `thumbnail_url`.
- [ ] Scarica le miniature e convertile in RGB (se trasparenti, su sfondo bianco).
- [ ] Salta i file già scaricati, usa timeout e qualche tentativo ripetuto.
- [ ] Cita Poly Haven nel README.

**Fatto quando:** hai circa 520 modelli, ognuno con miniatura e testo. Controlla a mano una risposta: l'unità di `dimensions` dovrebbe essere il millimetro.

### Passo 4: dataset e split (`dataset.py`)

- [ ] Crea più testi per asset: nome; nome + tag; descrizione; "a 3D model of a {name}".
- [ ] Togli dalle descrizioni le parole ripetitive ("Free", "8K", "model of"): non aiutano a distinguere.
- [ ] Split 70/15/15 con seed fisso, salvato in `splits.json`.
- [ ] Tieni le varianti (`chair_01`, `chair_02`) nello **stesso** split, per evitare leakage.
- [ ] A ogni epoca scegli a caso uno dei testi dell'asset.

### Passo 5: query di valutazione (prima del training)

- [ ] Scrivi 50-100 query a mano in `eval_queries.json`, senza copiare i nomi.

```json
{"query": "small round wooden side table", "relevant_ids": ["..."]}
```

- [ ] Ammetti più risposte corrette per query.
- [ ] Prepara anche 30-40 oggetti **assenti** dal catalogo (servono per la soglia).
- [ ] Dividi queste query in due gruppi: validazione (per le scelte) e test (solo per i numeri finali).

### Passo 6: baseline zero-shot (`retrieve.py`, `evaluate.py`)

```python
import open_clip, torch
model, _, preprocess = open_clip.create_model_and_transforms(
    "ViT-B-32", pretrained="laion2b_s34b_b79k")
tokenizer = open_clip.get_tokenizer("ViT-B-32")
model.eval()

with torch.no_grad():
    img = model.encode_image(batch_images)
    img = img / img.norm(dim=-1, keepdim=True)
    txt = model.encode_text(tokenizer([query]))
    txt = txt / txt.norm(dim=-1, keepdim=True)
scores = (txt @ img.T).squeeze(0)
```

- [ ] Salva `index.pt`: ID, embedding delle miniature, nome del modello.
- [ ] Calcola Recall@1 e Recall@5 sugli asset di test e sulle query a mano.
- [ ] Per Recall@K conta un successo se **almeno uno** dei `relevant_ids` è nei primi K.

**Fatto quando:** i numeri della baseline sono salvati su file.

Il modello è CLIP ViT-B/32, con i pesi `laion2b_s34b_b79k`, caricato tramite la libreria `open_clip` (`config.CLIP_MODEL_NAME` e `config.CLIP_PRETRAINED`).

**Architettura**: CLIP ha due encoder, uno per le immagini (un Vision Transformer, ViT-B/32) e uno per il testo (un Transformer). Hanno addestramento contrastivo, quindi mettono immagini e testi nello stesso spazio di embedding.
**Origine dei pesi**: CLIP è stato introdotto da OpenAI. I pesi `laion2b_s34b_b79k` sono una versione open-source (OpenCLIP) addestrata dal progetto LAION su circa 2 miliardi di coppie immagine-testo.
**Cosa fa nel passo 6**: non "descrive" né "riconosce" le immagini. Ogni miniatura e ogni testo diventano un vettore normalizzato, e lo score è la similarità coseno tra il vettore del testo e quello della miniatura. Il Recall@K conta quante query hanno un asset corretto tra i primi K risultati.

Non è Claude né un modello di Ollama: è un modello separato, che gira in locale sulla CPU (`INFERENCE_DEVICE = "cpu"`).

### Passo 7: fine-tuning (`train.py`)

- [ ] Congela tutto, poi sblocca `model.visual.proj`, `model.text_projection` e `model.logit_scale`.
- [ ] Usa la InfoNCE simmetrica:

```python
logits = model.logit_scale.exp() * img @ txt.T   # img, txt normalizzati
labels = torch.arange(len(img), device=logits.device)
loss = (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels)) / 2
```

- [ ] Punto di partenza: AdamW, learning rate `1e-5`, batch 32-64, 10-20 epoche. Sono valori da regolare in validazione.
- [ ] Salva un checkpoint a ogni epoca (su Drive se usi Colab).
- [ ] Tieni il modello con il miglior Recall@5 di validazione.
- [ ] Registra le curve di loss (train e validazione).
- [ ] Facoltativo: prova a sbloccare anche l'ultimo blocco dei due encoder e confronta.
- [ ] **Ricrea `index.pt`** con i nuovi pesi.

Se non migliora, riporta il risultato e analizza gli errori: è un esito valido.

**Cosa è stato fatto nel passo 7**

Si parte da CLIP ViT-B/32 zero-shot (`laion2b_s34b_b79k`) e si addestrano solo `visual.proj`, `text_projection` e `logit_scale` (655.361 parametri), sui 366 asset di train. La loss è la InfoNCE simmetrica; le varianti dello stesso oggetto presenti nel batch non vengono usate come negativi l'una dell'altra. Parametri: AdamW, learning rate `1e-5`, weight decay 0,01 (solo sulle matrici), batch 32, 20 epoche, seed 42, su CPU. A ogni epoca ogni asset usa uno dei suoi testi, scelto a caso.

L'epoca migliore è scelta solo sulla validazione, con la media del Recall@5 tra le query scritte a mano e i gruppi di varianti: vince l'**epoca 8**. La loss di validazione scende da 0,193 a 0,141 in 20 epoche, ma dopo l'epoca 8 il Recall@5 sulle query cala da 92% a 88%. I nuovi pesi sono salvati in `clip_finetuned.pt` e `index.pt` è stato ricreato su 522 asset.

| Split | Testi | n | Baseline R@1 / R@5 | Fine-tuned R@1 / R@5 |
|---|---|---|---|---|
| val | assets | 78 | 71,8 / 92,3 | 73,1 / 96,2 |
| val | groups | 78 | 75,6 / 93,6 | 76,9 / 97,4 |
| val | queries | 50 | 78,0 / 92,0 | 78,0 / 92,0 |
| test | assets | 78 | 56,4 / 85,9 | 61,5 / 85,9 |
| test | groups | 78 | 60,3 / 89,7 | 70,5 / 89,7 |
| test | queries | 50 | 78,0 / 90,0 | 84,0 / 90,0 |

Sul test il Recall@1 migliora (assets +5,1, groups +10,3, queries +6,0 punti), mentre il Recall@5 resta invariato.

**Limiti:** in validazione il guadagno è piccolo (3 asset in più nel Recall@5 dei gruppi) e nullo sulle query scritte a mano. Non sono stati provati altri learning rate né lo sblocco dell'ultimo blocco (`--last-block`). Le query cercano in tutto il catalogo, quindi alcune risposte corrette sono asset visti in training.

**File:** `train.py` (nuovo); aggiornati `retrieve.py` (caricamento dei pesi fine-tuned), `evaluate.py` (`--finetuned`) e `config.py`. 

#### File non su github, per non rifare il training
clip_finetuned.pt e catalog.json $\rightarrow$ da mettere in data\asset_pipeline\

Ancora meglio allegare cartella data/asset_pipeline



### Passo 8: soglia di confidenza (`evaluate.py`)

- [ ] Con il modello finale calcola lo score top-1 per query presenti e assenti (gruppo di validazione).
- [ ] Scegli la soglia che separa meglio i due gruppi, per esempio massimizzando la balanced accuracy.
- [ ] Salvala in `config.py` e misura l'errore sul gruppo di test.

Le due distribuzioni si sovrapporranno: mostra il grafico nella relazione.

**Cosa è stato fatto nel passo 8**

Si usa CLIP fine-tuned (epoca 8) e si prende lo score top-1 di ogni query scritta a mano, calcolato con `retrieve.search`, lo stesso percorso di `resolve_asset` (`index.pt`, CPU). Ogni split contiene 50 query con almeno un asset corretto e 20 query di oggetti assenti dal catalogo. La regola è: se lo score è maggiore o uguale alla soglia si usa Poly Haven, altrimenti TripoSR.

La soglia è scelta solo sulla validazione, massimizzando la balanced accuracy tra query presenti e assenti. I candidati sono i punti medi tra score consecutivi; a parità vince l'intervallo più largo, poi la soglia più alta. La soglia scelta è **X,XXXX** e il test serve solo a misurare l'errore.

| Split | Presenti accettate | Assenti rifiutate | Balanced acc. | Errore | AUC | Top-1 corretto tra le accettate |
|---|---|---|---|---|---|---|
| val | XX,X | XX,X | XX,X | XX,X | 0,XXX | XX,X |
| test | XX,X | XX,X | XX,X | XX,X | 0,XXX | XX,X |

Sul test la balanced accuracy è XX,X%, con X oggetti assenti accettati per errore e X query presenti rifiutate. La distribuzione degli score dei due gruppi è mostrata in `threshold.svg`.
 
**Limiti:** ogni split ha solo 20 query assenti, quindi un singolo errore sposta quella percentuale di 5 punti. La soglia è calibrata su query descrittive e va ricontrollata con le descrizioni prodotte dal Modulo 2. Vale solo per i pesi con cui è stata calcolata: dopo un nuovo fine-tuning va rifatta.

**File:** aggiornati `evaluate.py` (`--threshold`) e `config.py` (`THRESHOLD`, `THRESHOLD_WEIGHTS_TAG`). I numeri e il grafico sono salvati in `threshold_metrics.json` e `threshold.svg`, in `data\asset_pipeline\` (non su Git).

### Passo 9: dal catalogo al `.glb` (`convert.py`)

- [ ] `GET /files/{id}`, scegli glTF a risoluzione `1k`.
- [ ] Scarica il `.gltf` **e tutti i file elencati in `include`**, rispettando i percorsi relativi (rifiuta percorsi assoluti o con `..`).
- [ ] Carica con `trimesh` ed esporta in `.glb`.
- [ ] Normalizza il pivot:

```python
scene = trimesh.load(gltf_path, force="scene")
(min_x, min_y, min_z), (max_x, _, max_z) = scene.bounds
scene.apply_translation((-(min_x + max_x) / 2, -min_y, -(min_z + max_z) / 2))
scene.export(out_path)
```

- [ ] Apri 5-10 risultati in Blender: scala, orientamento, texture, origine. Se `trimesh` perde i materiali, converti con Blender in background.

**Cosa è stato fatto nel passo 9**

`convert.from_polyhaven(asset_id)` chiede a `/files/{id}` il glTF a 1k, scarica il `.gltf` e tutti i file di `include` in `data/asset_pipeline/models/` (con controllo MD5; percorsi assoluti o con `..` rifiutati) e salva il `.glb` in `assets_cache/polyhaven/<id>_1k.glb`, restituendo il percorso relativo. Se il `.glb` esiste già non usa la rete.

A differenza della traccia, trimesh non riesporta il modello: serve solo a misurarlo e controllarlo. Il `.glb` è il glTF originale impacchettato in un unico file, quindi materiali, normali e texture restano identici. Per il pivot si aggiungono due nodi: `<id>_root` nell'origine e `<id>_offset`, che porta il centro della base sull'origine. Prima di salvare, il file viene riaperto per verificare che la base sia a Y=0 e centrata in X e Z.

**Limiti:** l'orientamento del fronte non viene corretto (dipende dal modello originale); un asset con più oggetti viene centrato come gruppo. Le dimensioni del glTF possono differire da quelle del catalogo: in `desk_lamp_arm_01` la larghezza è 0,202 m contro 0,408 m, e il file non contiene scheletri, animazioni o trasformazioni che lo spieghino. Il collegamento a `resolve_asset` arriva al passo 11.

**File:** `convert.py` (nuovo); aggiornato `config.py`.


### Passo 10: generazione (`generate.py`)

Sviluppa questa parte in un notebook Colab o in un ambiente separato: le dipendenze di TripoSR possono entrare in conflitto con le altre.

- [ ] Testo -> immagine (es. SD-Turbo): `a single {description}, full object, centered, three-quarter view, plain white background`.
- [ ] Rimuovi lo sfondo.
- [ ] Libera la memoria del generatore di immagini prima di caricare TripoSR (circa 6 GB di VRAM).
- [ ] Esegui `python run.py immagine.png --output-dir output/` (controlla con `--help` le opzioni per `.glb` e texture).
- [ ] Correggi l'orientamento (Y-up, fronte +Z), verificandolo in Blender.
- [ ] **Scala la mesh**: crea una tabella di altezze tipiche in metri (`lamp: 0.45`, `chair: 0.9`, ...), con un valore di default.
- [ ] Applica la stessa normalizzazione del pivot del passo 9.
- [ ] Pre-genera gli oggetti mancanti delle 30 scene e copiali in `assets_cache/`.

**Da decidere:** se sul PC della demo non c'è GPU, la generazione dal vivo non è garantita. Prepara la cache in anticipo.

**Cosa è stato fatto nel passo 10**

`generate.from_text(description)` genera un `.glb` in `assets_cache/triposr/<chiave>.glb` con la catena SD-Turbo (immagine 512×512, 1 passo) → rembg (`u2net`) → TripoSR (marching cubes a risoluzione 256, colori per vertice). La mesh grezza viene poi normalizzata: pulizia dei frammenti staccati, orientamento da Z-up a Y-up con correzione del fronte (`TRIPOSR_YAW_DEG = 180`), scala dalla tabella delle altezze tipiche (`TYPICAL_SIZE_M`), pivot con la base a Y=0 e centrata in X e Z. Il `.glb` viene riaperto e controllato prima di essere salvato. Se è già in cache, `from_text` risponde senza importare torch; se serve generare senza GPU o senza dipendenze, solleva `RuntimeError` (il mock è compito di `resolve_asset`, passo 11). Il codice è diviso in `generate.py` (API e riga di comando) e quattro moduli di supporto; `--filter-missing` produce la lista degli oggetti sotto soglia, generati in batch su Colab (T4) e copiati in locale con uno zip.

Sono stati generati 8 oggetti (3 di prova e i 5 di `missing_objects.txt`). Per oggetto servono in media circa 6,2 s: immagine 0,65 s, rimozione sfondo 1,42 s, TripoSR 3,65 s (massimo 4,25 s), normalizzazione 0,48 s, esclusi i caricamenti dei modelli. Il picco di VRAM è 4,15 GB.

Controllo in Blender su 3 asset (tazza, zaino, pianta): base a Y=0, origine al centro e altezza da tabella corrette in tutti e tre. Il fronte dello zaino risultava ruotato di 180°, da cui la correzione dello yaw (i `.glb` sono stati ricalcolati dalle mesh grezze). I colori per vertice sono visibili ma spenti. La tazza ha un'inclinazione nella mesh e fori sul retro; nella pianta il vaso è collassato in un sottovaso basso.

**Limiti:** il lato non visibile è ricostruito a stima (fori e superfici rumorose, soprattutto su oggetti con interni come le tazze); i colori sono per vertice, non texture, e risultano spenti; l'orientamento del fronte dipende dall'immagine generata e lo yaw è un valore unico per tutti gli oggetti; la scala viene dalla tabella delle altezze tipiche, con default 0,5 m per gli oggetti non elencati; senza GPU la generazione dal vivo non è garantita e la cache va preparata in anticipo; proporzioni interne errate (vasi, parti sottili) non sono correggibili da codice.

**File:** `generate.py`, `generate_common.py`, `generate_mesh.py`, `generate_gpu.py`, `generate_selftest.py` (nuovi); aggiornati `config.py`, `.gitignore`, `scene_objects.txt`, `missing_objects.txt`, `prove_terminale.bat`.

### Passo 11: cache e versione finale di `resolve_asset`

```python
def resolve_asset(description: str) -> AssetResult:
    score = 0.0
    try:
        key = cache.make_key(description)   # testo normalizzato + versione modello/soglia
        if hit := cache.get(key):
            return hit
        asset_id, score = retrieve.search(description)[0]
        if score >= config.THRESHOLD:
            path, source = convert.from_polyhaven(asset_id), "polyhaven_clip"
        else:
            path, source = generate.from_text(description), "triposr"
        result = AssetResult(mesh_path=path.as_posix(), source=source,
                             similarity_score=float(score),
                             metadata={"query": description, "nearest_id": asset_id})
        cache.put(key, result)
        return result
    except Exception as exc:
        logging.exception("resolve_asset fallita")
        return AssetResult(mesh_path="mocks/dummy_asset.glb", source="mock",
                           similarity_score=0.0,
                           metadata={"error": str(exc), "catalog_score": float(score)})
```

- I percorsi restituiti da `convert` e `generate` devono essere **relativi**.
- Non salvare mai il mock in cache.
- Carica modello e indice una sola volta. In esecuzione usa la CPU per CLIP, lasciando la GPU a Ollama e Blender.

### Passo 12: test

- [ ] Script con 30 descrizioni: ogni file esiste, si riapre con `trimesh`, ha la base a Y=0.
- [ ] Seconda chiamata uguale: arriva dalla cache.
- [ ] Rete assente o GPU assente: restituisce il mock senza crash.
- [ ] Misura i tempi di ricerca, download e generazione.
- [ ] Integra con il Modulo 1 usando una scrivania e una lampada.

### Passo 13: risultati per il Membro 4 e consegna

- [ ] Esporta `metrics.json` (concorda il formato):

```json
{
  "baseline":  {"recall@1": null, "recall@5": null},
  "finetuned": {"recall@1": null, "recall@5": null},
  "loss_curve": [{"epoch": 1, "train": null, "val": null}],
  "threshold": null,
  "examples": [{"query": "", "baseline_top1": "", "finetuned_top1": ""}]
}
```

- [ ] Scrivi nel README i comandi `uv run` per download, training e valutazione, e come ottenere i pesi.
- [ ] Prepara la tua parte della relazione: dati, split, parametri, risultati, errori, limiti.

## 3. Calendario

| Giorni | Passi | Traguardo |
|---|---|---|
| 1-2 | 1, 2 | stub utilizzabile dal gruppo |
| 3-7 | 3-6, 9 | baseline e primi `.glb` reali |
| 8-14 | 7, 8, 10, 11 | pipeline completa |
| 15-21 | 12, correzioni | supporto al benchmark |
| 22-28 | 13 | consegna e orale |

## 4. Domande per l'orale

- Come funziona CLIP e cosa fa la loss InfoNCE?
- Perché congelare quasi tutto il modello?
- Come hai evitato il leakage tra train e test?
- Come hai scelto la soglia, e quando sbaglia?
- Cosa fa TripoSR e quali sono i suoi limiti (per esempio sul lato non visibile)?

## 5. Come lavorare con Codex

Chiedi **un file alla volta**, allegando `contracts.py` e il passo corrispondente. Esegui e capisci il codice prima di passare al successivo. I frammenti di questa guida sono una traccia non ancora testata.
