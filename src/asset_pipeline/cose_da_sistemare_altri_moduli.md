Da segnalare però al Membro 1. Nel branch feat/modulo-a-blender, load_and_normalize_glb (in worker.py) ridimensiona ogni modello in modo che il lato più lungo sia 1 m × scale. Così una lampada e una scrivania risultano grandi uguali e le misure reali del Modulo 3 vanno perse. Deve sostituire il blocco che va da min_v, max_v = get_world_bbox(obj) fino alla fine di if max_dim > 1e-6: (il primo dei due calcoli della bbox) con:

python
    # Il .glb del Modulo C è già in metri: si applica solo la scala richiesta
    obj.scale = tuple(v * scale_factor for v in obj.scale)


---

1. Errore vero, ma non del passo 9: uv run python main.py "sposta la lampada a sinistra"

Dà ValidationError perché lo stub del Modulo 2 (src/voice_agent/api.py) usa ancora il vecchio formato di contracts.py. Lo stesso file è così anche su main. Su una copia temporanea, con questa correzione, funziona:

python
from ..contracts import Action, SceneActionPlan, SceneGraph, SpatialRelation, VLMFeedback
python
        Action(op="move_relative", object_id="lamp_01",
               relations=[SpatialRelation(relation="left_of", target_id="desk_01")])])

È un file del Membro 2: segnalaglielo. Nel branch feature/moduloB lo stub è già stato sostituito.

---

Per il Membro 1: i `.glb` generati da TripoSR (`assets_cache/triposr/`) sono in metri, Y-up nel file, con base a Y=0, origine al centro della base e fronte verso +Z (in Blender, dopo l'import, il fronte è su -Y). Come quelli di Poly Haven, non vanno ridimensionati: l'altezza è già quella tipica dell'oggetto, quindi vale la stessa correzione di `load_and_normalize_glb` (solo `scale_factor`). Differenza importante: non hanno texture ma **colori per vertice**. In Blender si vedono in Material Preview; se il worker sostituisce o azzera i materiali degli oggetti importati, i colori spariscono, quindi il materiale non va sovrascritto. Il lato non visibile è ricostruito a stima e può avere piccoli difetti.