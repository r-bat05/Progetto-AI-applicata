# Cose da sistemare negli altri moduli

## Membro 1 (Modulo A, Blender): `load_and_normalize_glb` ridimensiona ogni modello a 1 m

**Dove:** branch `feat/modulo-a-blender` (verificato sul commit `e139889`), file `src/blender_engine/worker.py`, funzione `load_and_normalize_glb`.

### Il problema

La funzione porta il lato più lungo di ogni modello importato a `1 m × scale`, qualunque sia la dimensione reale. Una scrivania e una lampada risultano quindi entrambe grandi 1 m e le misure del Modulo 3 vanno perse.

I `.glb` del Modulo C (Poly Haven in `assets_cache/polyhaven/`, TripoSR in `assets_cache/triposr/`) sono già in metri, Y-up nel file, con base a Y=0, origine al centro della base e fronte verso +Z (in Blender, dopo l'import, il fronte è su -Y). L'altezza è già quella reale (Poly Haven) o tipica (TripoSR, per esempio lampada 0,45 m, sedia 0,9 m). **Non vanno ridimensionati.**

Conseguenza sul significato di `scale` (campo di `SceneObject`, `Field(1.0, gt=0)`): dopo la correzione è un **moltiplicatore della dimensione reale** (`1.0` = misura originale, `2.0` = doppia). Coincide con l'uso già presente in `apply_plan` (`transform_object` con `scale_factor` moltiplica `obj.scale`). Non serve cambiare `contracts.py`.

### La modifica (obbligatoria, in un solo punto)

In `load_and_normalize_glb`, **elimina** queste righe (dal commento fino alla parentesi che chiude l'`if`):

```python
    # Normalizza la dimensione massima a 1.0 m * scale_factor e mette il pivot alla base (bottom-center)
    min_v, max_v = get_world_bbox(obj)
    size = max_v - min_v
    max_dim = max(size.x, size.y, size.z)
    if max_dim > 1e-6:
        norm_factor = scale_factor / max_dim
        obj.scale = (
            obj.scale.x * norm_factor,
            obj.scale.y * norm_factor,
            obj.scale.z * norm_factor,
        )
```

e **mettici al loro posto**:

```python
    # Il .glb del Modulo C e' gia' in metri: si applica solo il moltiplicatore richiesto
    # (scale = 1.0 -> dimensioni reali dell'oggetto) e poi si ricentra il pivot alla base.
    obj.scale = tuple(v * scale_factor for v in obj.scale)
```

**Non toccare** le righe che seguono (`min_v, max_v = get_world_bbox(obj)`, il calcolo di `cx`, `cy`, `bz`, lo spostamento di `obj.location`, `transform_apply`): ricentrano il pivot al centro della base dopo la conversione Y-up/Z-up dell'import, e servono ancora. Il risultato per i `.glb` già normalizzati è uno spostamento nullo, per gli altri (per esempio un `.glb` scaricato altrove) il pivot resta corretto.

Il resto del file non cambia. Aggiorna solo il commento nel blocco `RESOCONTO RIASSUNTIVO` in fondo a `worker.py`, che descrive ancora la normalizzazione a 1 m.

### Come verificare (due controlli)

**1. Controllo rapido, senza il Modulo 3.** Da radice del repository:

```
uv run python -m src.blender_engine.test_local
```

Nell'elenco finale `plant_01` è l'unico oggetto che usa un `.glb` (`mocks/dummy_asset.glb`, cubo di 0,3 m); `desk_01` e `lamp_01` partono senza `mesh_path` e sono segnaposto.

| Oggetto | `bbox_size` prima | `bbox_size` dopo la correzione |
|---|---|---|
| `plant_01` (cubo 0,3 m) | `[1.0, 1.0, 1.0]` | `[0.3, 0.3, 0.3]` |
| `desk_01` (segnaposto) | `[1.6, 0.8, 0.75]` | invariato |
| `lamp_01` (segnaposto) | `[0.25, 0.25, 0.4]` | invariato |

**2. Controllo con asset reali** (dopo il passo 12b del Modulo 3). Le dimensioni di `bbox_size` devono coincidere con quelle del file `.glb` dell'asset, tenendo conto dell'asse: file `(x, y, z)` Y-up diventa Blender `(x, z, y)`, cioè `bbox_size = (ex, ez, ey) × scale`. Le dimensioni del file si leggono con:

```
uv run python -c "import trimesh; print(trimesh.load('assets_cache/triposr/<chiave>.glb', force='scene').extents.round(3))"
```

Esempio atteso: una lampada TripoSR alta 0,45 m deve avere `bbox_size[2]` ≈ 0,45 con `scale = 1.0`.

### Effetti collaterali da conoscere

- Se il `.glb` non contiene mesh, la funzione crea un cubo da 1 m e lo restituisce senza applicare `scale_factor`. Resta com'è (caso di errore), ma si noti che non è in metri reali.
- Se `mesh_path` non esiste su disco, `import_or_create_object` mette un cubo segnaposto in silenzio (scrivania 1,6×0,8×0,75, lampada 0,25×0,25×0,4, altro 0,5³). È un fallback del Modulo 1 e non va confuso con un asset reale.
- Dopo la correzione gli oggetti hanno altezze diverse tra loro: le relazioni `on_top_of`, `left_of` ecc. usano già le bbox reali (`get_world_bbox`) e non richiedono modifiche.

### Secondo punto da verificare: colori dei `.glb` di TripoSR

I `.glb` di TripoSR non hanno texture né materiale: hanno solo **colori per vertice**. In `assign_material`, se `material_preset` è `None` e la mesh non ha materiali (`len(obj.data.materials) == 0`), il worker assegna un materiale base (ottone se la descrizione contiene "lamp" o "brass", legno se "desk", "table" o "wood", grigio altrimenti). In quel caso i colori per vertice non vengono usati e l'oggetto appare uniforme.

Cosa controllare (dipende da come l'importer glTF di Blender gestisce una mesh con colori e senza materiale):

1. Importa a mano un `.glb` di TripoSR (per esempio `assets_cache/triposr/vintage_brass_desk_lamp_*.glb`) e stampa `len(obj.data.materials)` e `[a.name for a in obj.data.color_attributes]`.
2. Se `materials == 0` e `color_attributes` non è vuoto, in `assign_material` la mesh viene sovrascritta. Correzione suggerita, prima del ramo "materiale base": se la mesh ha un attributo colore, crea un materiale che lo usa.

```python
def create_vertex_color_material(name: str, attribute_name: str):
    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    nodes, links = mat.node_tree.nodes, mat.node_tree.links
    bsdf = nodes.get("Principled BSDF")
    color_node = nodes.new("ShaderNodeVertexColor")   # nodo "Color Attribute"
    color_node.layer_name = attribute_name
    links.new(color_node.outputs["Color"], bsdf.inputs["Base Color"])
    bsdf.inputs["Roughness"].default_value = 0.6
    return mat
```

e in `assign_material`, subito prima di `desc = spec.get(...)`:

```python
    if len(obj.data.color_attributes) > 0:
        attribute = obj.data.color_attributes[0].name
        obj.data.materials.append(create_vertex_color_material(f"Mat_{spec['id']}_vc", attribute))
        return
```

3. Controllo finale: nel **render** (`.png`), non solo nel viewport, la lampada deve mostrare i suoi colori. I colori di TripoSR risultano già spenti di loro, quindi non aspettarsi tinte vivaci.

Se `materials` è già > 0 dopo l'import, non c'è nulla da cambiare.

### Terzo punto, da verificare: `rotation_deg`

Dopo l'import e `parent_clear`, `import_or_create_object` imposta `obj.rotation_euler`. Se l'oggetto importato è in modalità di rotazione `QUATERNION` (accade con gli oggetti creati dall'importer glTF), l'assegnazione non ha effetto visibile e `rotation_deg` viene ignorato. Controllo: aggiungi `rotation_deg=(0, 0, 90)` a un oggetto con `.glb` e confronta `bbox_size`: con una rotazione di 90° attorno a Z, `x` e `y` devono scambiarsi. Se non si scambiano, imposta `obj.rotation_mode = "XYZ"` subito prima di assegnare `rotation_euler`.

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