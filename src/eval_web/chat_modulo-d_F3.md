# Chat con Claude — Checklist di controlli (F3 / Modulo D)

## Utente
Dammi la checklist completa di controlli da fare per rendere definitivo il passo

## Claude
Eseguo prima ogni controllo su un clone pulito, così i risultati attesi che vi do sono quelli reali.

*Eseguiti 2 comandi >*

Eseguite i controlli in ordine, in PowerShell, dalla radice del progetto. Ho ricavato i risultati attesi eseguendo i controlli 1–5 su un clone pulito di `b85f5f1`. Se un risultato è diverso, fermatevi e mandatemi l'output.

### 0. Preparazione

```powershell
git switch modulo-d-eval-web
git pull
git log -1 --oneline
Expand-Archive -Force "$HOME\Downloads\F3_modulo_D.zip" -DestinationPath .
git status --short
```

- [ ] L'ultimo commit è `b85f5f1`. Se è diverso non estrae lo zip, perché sovrascrive file interi.
- [ ] `git status` mostra 10 file: 5 modificati (`M`) e 5 nuovi (`??`).

### 1. Test e dataset

```powershell
uv run --with pytest python -m pytest src/eval_web/tests -q
uv run python -m src.eval_web check-dataset
```

- [ ] `148 passed`
- [ ] `30 scene, 47 turni, 87 relazioni finali`

### 2. Metriche sui dati finti

```powershell
uv run python -m src.eval_web mock-logs
uv run python -m src.eval_web bench eval data/mock_runs/mock
```

| Voce | baseline | verified |
| :--- | :--- | :--- |
| RSR | 86.2% (75/87) | 95.4% (83/87) |
| Scene con tutte le relazioni | 70.0% | 90.0% |
| Compenetrazioni / sospesi | 2 / 1 | 0 / 0 |
| Chiamate VLM (saltate) | 0 (0) | 59 (0) |

- [ ] I valori coincidono con la tabella.
- [ ] Recuperate 7, peggiorate 1 (S07), fallite in entrambe 2 (S15, S28), McNemar p = 0.0703.
- [ ] Esiste `data/mock_runs/mock/results.json`.

### 3. Controlli a mano su quattro scene

```powershell
uv run python -m src.eval_web bench eval data/mock_runs/mock --scene S09
```

Ripetete con `S20`, `S21` e `S22`.

- [ ] **S09 baseline:** `books on_top_of desk` è NO. La base dei libri è a 0 e il piano a 0,75, quindi -0,75. Il centro è a x = 1,25, oltre la semi-larghezza di 0,7.
- [ ] **S09 verified:** pianta a x = -(0,7 + 0,175 + 0,05) = -0,925. Sedia a y = -(0,35 + 0,25 + 0,05) = -0,65. Lampada a z = 0,75 + 0,15 = 0,90.
- [ ] **S20 baseline:** sono NO `monitor on_top_of desk` e `keyboard in_front_of monitor`.
- [ ] **S21, turno 3:** focale 50 e camera da z 2,00 a 1,50, entrambe OK.
- [ ] **S22:** dal turno 2 la sedia risulta rimossa. Al turno 3 il materiale è `walnut_wood`, e solo in baseline `window behind desk` è NO.

### 4. Regole «sopra» e «vicino a»

Copiate tutto il blocco, con `'@` a inizio riga:

```powershell
@'
from src.contracts import SceneObject
from src.eval_web.benchmark.geometry_eval import Box, check_relation

desk = Box.of(SceneObject(id="desk_01", description="desk", position=(0, 0, 0), bbox_size=(1.4, 0.7, 0.75)))
cases = {"A": (0, 0, 0.75), "B": (-1.0, 0, 0), "C": (-0.3, 0, 0.75), "D": (-1.0, -1.2, 0), "E": (-1.0, 0, 0.75)}
for name, position in cases.items():
    lamp = Box.of(SceneObject(id="lamp_01", description="lamp", position=position, bbox_size=(0.25, 0.25, 0.45)))
    print(name, position)
    for relation in ("on_top_of", "left_of", "in_front_of", "next_to"):
        ok, detail = check_relation(relation, lamp, desk)
        print("  ", "SI" if ok else "NO", relation, "|", detail)
'@ | uv run python -
```

| Caso | Posizione della lampada | Relazioni con SI |
| :--- | :--- | :--- |
| A | sul piano | `on_top_of` |
| B | a terra, a sinistra | `left_of`, `next_to` |
| C | sul piano, spostata a sinistra | `on_top_of` |
| D | in diagonale, più avanti che a sinistra | `in_front_of` |
| E | sospesa a sinistra | `left_of`, `next_to` |

- [ ] I SI coincidono con la tabella, e secondo voi corrispondono al significato italiano delle relazioni.
- [ ] In D la distanza è √(0,175² + 0,725²) = 0,746 m, oltre il limite di 0,60.

Potete cambiare le posizioni in `cases` per provare altre situazioni.

### 5. Esecuzione fallita

```powershell
Remove-Item data/mock_runs/mock/baseline/S01/log.jsonl
uv run python -m src.eval_web bench eval data/mock_runs/mock
uv run python -m src.eval_web mock-logs
```

- [ ] In baseline compaiono `30 (1)` e RSR `85.1% (74/87)`: la scena persa conta come fallita e non sparisce. L'ultimo comando ripristina i dati.

### 6. Decisioni del gruppo

- [ ] **Soglie** (in `GeoTol`, dentro `geometry_eval.py`): appoggio 0,05 m, sovrapposizione 0,02 m, «vicino» 0,60 m, focale 0,5 mm, altezza camera 0,05 m. Vanno fissate prima del run vero.
- [ ] **Oggetti sospesi** (caso E): consiglio di lasciare la relazione valida e riportare i sospesi a parte.
- [ ] **Sinonimi** in `scenes_30.json`: controllate che nessuno indichi un oggetto diverso da quello della scena.
- [ ] **Differenze dalla scaletta** elencate nel messaggio precedente: approvate.

### 7. Chiusura

```powershell
git add src/eval_web
git status --short
git commit -m "F3 (Modulo D): valutatore geometrico e metriche del benchmark"
git push
```

- [ ] Prima del commit ci sono solo i 10 file, nessuno dentro `data/`.

F3 è definitiva quando tutte le caselle sono spuntate. I difetti del solver (S20, S23, S25, S27, S29, S30) vanno segnalati al Membro 1 ma non bloccano F3. I numeri sperimentali arriveranno con F4 e con i moduli A, B e C integrati.