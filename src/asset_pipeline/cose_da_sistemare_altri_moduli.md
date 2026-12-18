# Cose da sistemare negli altri moduli

## Membro 1 (Modulo A, Blender): `load_and_normalize_glb`

Nel branch `feat/modulo-a-blender`, `load_and_normalize_glb` (in `worker.py`) ridimensiona ogni modello in modo che il lato più lungo sia 1 m × `scale`. Così una lampada e una scrivania risultano grandi uguali e le misure reali del Modulo 3 vanno perse.

Tutti i `.glb` del Modulo C (Poly Haven in `assets_cache/polyhaven/`, TripoSR in `assets_cache/triposr/`) sono già in metri, Y-up nel file, con base a Y=0, origine al centro della base e fronte verso +Z (in Blender, dopo l'import, il fronte è su -Y). Non vanno ridimensionati: l'altezza è già quella reale o tipica dell'oggetto.

Correzione: sostituire il blocco che va da `min_v, max_v = get_world_bbox(obj)` fino alla fine di `if max_dim > 1e-6:` (il primo dei due calcoli della bbox) con:

```python
    # Il .glb del Modulo C è già in metri: si applica solo la scala richiesta
    obj.scale = tuple(v * scale_factor for v in obj.scale)
```

Differenza importante per i `.glb` di TripoSR: non hanno texture ma **colori per vertice**. In Blender si vedono in Material Preview; se il worker sostituisce o azzera i materiali degli oggetti importati, i colori spariscono, quindi il materiale non va sovrascritto. Il lato non visibile è ricostruito a stima e può avere piccoli difetti.

---

## Membro 2 (Modulo B, voce e LLM): stub in `src/voice_agent/api.py`

`uv run python main.py "sposta la lampada a sinistra"` dà `ValidationError` perché lo stub del Modulo 2 (`src/voice_agent/api.py`) usa ancora il vecchio formato di `contracts.py`. Lo stesso file è così anche su `main`. Su una copia temporanea, con questa correzione, funziona:

```python
from ..contracts import Action, SceneActionPlan, SceneGraph, SpatialRelation, VLMFeedback
```

```python
        Action(op="move_relative", object_id="lamp_01",
               relations=[SpatialRelation(relation="left_of", target_id="desk_01")])])
```

Nel branch `feature/moduloB` lo stub è già stato sostituito.
