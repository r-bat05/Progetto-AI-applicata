# Integrazione: cosa risulta dal Modulo D

Verificato il 22/12/2026 unendo `main` 3cc014f, `feat/modulo-a-blender` dbcb3eb,
`modulo_3__asset_pipeline` 931dc16, `feature/moduloB` 67912d9. La pipeline completa arriva in fondo
(LLM e VLM simulati, Blender 5.3.1 reale, asset in fallback `mock`).

## Conflitti di merge
Prova del 24/12 (A dbcb3eb, poi C 931dc16, poi B 4f81d80, sopra il Modulo D con F6):

| Unione | File in conflitto | Come risolvere |
|---|---|---|
| A | `.gitignore` | tenere le righe di entrambi |
| C | `.gitignore`, `mocks/_generate.py`, `mocks/sample_scene_graph.json`, `uv.lock` | `.gitignore` entrambi, `mocks/` versione di C, `uv lock` |
| B | `mocks/sample_scene_graph.json`, `pyproject.toml`, `uv.lock` | in `pyproject.toml` tenere le dipendenze di tutti e un solo `pythonpath`, poi `uv lock` |

Dopo l'unione i test di D passano (204), `session` registra con i Moduli A e B veri (LLM e VLM simulati,
asset in fallback `mock` perche' nella prova mancavano torch e trimesh) e la Dashboard legge
`src/asset_pipeline/metrics/metrics.json`.

## Membro 1 (Modulo A): patch in `fix_modulo_A.patch`
| Problema | Effetto |
|---|---|
| `position` assoluta ri-sommata come offset in `on_top_of` | gli oggetti derivano a ogni turno |
| pivot dei cubi segnaposto al centro | i cubi salgono a ogni render |
| le relazioni laterali non toccano z | l'oggetto tolto dal piano resta a mezz'aria |
| `on_top_of` applicato nell'ordine della lista | può annullare una relazione laterale |
| `engine.py` non chiama `load_dotenv()` | `BLENDER_PATH` del `.env` ignorato da `main.py` |
| manca `--python-exit-code 1` | un errore del worker esce con codice 0 (comportamento documentato di Blender, non provato con `blender.exe`) |

Resta aperto: se un target viene posizionato dopo chi dipende da lui, serve un ordinamento per dipendenze.

## Membro 2 (Modulo B)
- **Rettifica:** il branch NON ha modificato i file bloccati. È partito da un `main` vecchio: conviene fare
  `git merge origin/main` sul branch.
- `.env.example` passa a `LLM_MODEL=qwen3:1.7b` (solo testo): aggiungere `VLM_MODEL=qwen3-vl:8b`.

## File condivisi (da decidere in gruppo)
- `main.py`: passa a `verify_render` il comando grezzo (con un audio serve `plan.transcript`); ogni tentativo
  sovrascrive `outputs/latest/step.png`; nel log `render_path` è assoluto, il contratto lo vuole relativo.
  Per le sessioni dimostrative usate `python -m src.eval_web session`, che non ha questi limiti.
- `.env.example`: manca `BLENDER_PATH`.
