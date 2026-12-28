"""CONTRATTI CONDIVISI - [BLOCCATO]: modificare solo previo accordo di gruppo.
Ammesse solo aggiunte di campi opzionali: mai rinominare o rimuovere.

Unico vocabolario dei dati scambiati tra i 4 moduli.

CONVENZIONI
- Unita' in metri, Z verso l'alto (scena Blender), rotazioni in GRADI.
- Assi: destra = +X, sinistra = -X, davanti = -Y, dietro = +Y
  (riferiti al mondo, NON alla posizione corrente della camera).
- Origine oggetti (pivot): centro della base inferiore (bottom-center della bbox).
- Percorsi: relativi alla radice del repository, con "/".
"""
from __future__ import annotations # per usare Vec3 = tuple[float, float, float] senza import TYPE_CHECKING

from typing import Literal, Optional # per i campi opzionali e per i Literal

# Cos'è pydantic:
# pydantic è una libreria Python per la validazione dei dati e la gestione dei modelli di dati.
# Ad esempio, puoi definire una classe che rappresenta un oggetto con determinati attributi e tipi di dati, e pydantic si occuperà di verificare che i dati forniti siano conformi a tali specifiche.
from pydantic import BaseModel, ConfigDict, Field, model_validator

Vec3 = tuple[float, float, float] # vettore 3D (x, y, z) per posizioni, rotazioni, dimensioni. In metri e gradi.

# Definiamo alcuni tipi letterali per rappresentare relazioni spaziali, preset di volo, preset di illuminazione e preset di materiali.
Relation = Literal["on_top_of", "next_to", "left_of", "right_of", "in_front_of", "behind"]
FlythroughPreset = Literal["orbit", "dolly_in", "pan_left", "pan_right"]
LightingPreset = Literal["morning_sun", "midday", "evening_warm", "night", "studio"]
MaterialPreset = Literal["oak_wood", "walnut_wood", "brushed_brass",
                         "black_metal", "white_plastic", "gray_fabric", "glass"]

# Definiamo una classe base Contract che eredita da BaseModel di pydantic. Questa classe serve come base per tutti i modelli di dati condivisi tra i moduli. La configurazione extra="forbid" indica che qualsiasi campo sconosciuto nei dati genererà un errore.
class Contract(BaseModel):
    """Base comune: i campi sconosciuti generano errore."""
    model_config = ConfigDict(extra="forbid") #Invece di incollare model_config = ConfigDict(extra="forbid") dentro ogni singola classe del file (SpatialRelation, SceneObject, CameraKeyframe, SceneGraph, Action), lo scrivi una volta sola in Contract e fai ereditare tutte le altre da Contract


class SpatialRelation(Contract):
    relation: Relation
    target_id: str                            # es. "desk_01"
    offset_m: float = 0.05                    # margine; ignorato per on_top_of


class SceneObject(Contract):
    id: str                                   # es. "lamp_01", id dell'oggetto nella scena, scelto dal Modulo B
    description: str                          # in INGLESE, usata da CLIP/TripoSR
    mesh_path: Optional[str] = None           # .glb trovato o generato (str perché è un percorso relativo, non un file aperto)
    position: Vec3 = (0.0, 0.0, 0.0)
    rotation_deg: Vec3 = (0.0, 0.0, 0.0)      # la rotazione serve solo per il rendering
    scale: float = Field(1.0, gt=0)           # fattore di scala uniforme (1.0 = dimensioni originali), Field serve per validare che sia >0
    material_preset: Optional[MaterialPreset] = None  # None = materiale originale
    bbox_size: Optional[Vec3] = None          # dimensioni reali (scritte dal Modulo A) della scatola di delimitazione (bounding box) dell'oggetto, in metri. None = non noto.
    spatial_relations: list[SpatialRelation] = Field(default_factory=list)  # relazioni spaziali con altri oggetti della scena (es. "lamp_01 on_top_of desk_01"). La lista può essere vuota se non ci sono relazioni, Field(default_factory=list) serve per inizializzare la lista vuota di default.
    
    # # Validazione: gli id degli oggetti devono essere univoci, @model_validator(mode="after") (che è una funzione che viene da pydantic) indica che questa funzione viene eseguita dopo la validazione dei campi del modello. La funzione _unique_ids() controlla se ci sono duplicati negli identificatori degli oggetti nella scena. Se vengono trovati duplicati, viene sollevata un'eccezione ValueError con un messaggio appropriato.
    # @model_validator(mode="after")
    # def _unique_ids(self):
    #     ids = [o.id for o in self.objects]
    #     if len(ids) != len(set(ids)): # Se la lunghezza della lista degli id è diversa dalla lunghezza del set degli id (che rimuove i duplicati), significa che ci sono duplicati.
    #         raise ValueError("Gli id degli oggetti devono essere univoci.")
    #     return self


class CameraKeyframe(Contract): # classe per rappresentare un fotogramma chiave della telecamera in una scena 3D
    frame: int # numero del fotogramma chiave (frame) nella sequenza temporale della scena
    position: Vec3 # posizione della telecamera nello spazio 3D, rappresentata come una tupla di tre valori (x, y, z) in metri
    target: Vec3 # punto verso cui la telecamera è rivolta, rappresentato come una tupla di tre valori (x, y, z) in metri
    focal_mm: float = Field(35.0, gt=0) # lunghezza focale della telecamera in millimetri, con un valore predefinito di 35.0 mm e vincolo che deve essere maggiore di 0


class SceneGraph(Contract):
    scene_id: str # identificatore univoco della scena, utile per distinguere tra diverse scene o progetti
    lighting_preset: LightingPreset = "morning_sun"
    camera_position: Vec3 = (0.0, -4.0, 2.0) # posizione della telecamera nello spazio 3D, rappresentata come una tupla di tre valori (x, y, z) in metri
    camera_target: Vec3 = (0.0, 0.0, 0.8) # punto verso cui la telecamera è rivolta, rappresentato come una tupla di tre valori (x, y, z) in metri
    camera_focal_mm: float = Field(35.0, gt=0) # lunghezza focale della telecamera in millimetri, con un valore predefinito di 35.0 mm e vincolo che deve essere maggiore di 0
    flythrough_keyframes: list[CameraKeyframe] = Field(default_factory=list) # lista di fotogrammi chiave della telecamera per creare un'animazione di volo attraverso la scena. Ogni fotogramma chiave contiene informazioni sulla posizione della telecamera, il punto verso cui è rivolta e la lunghezza focale. La lista può essere vuota se non ci sono fotogrammi chiave, Field(default_factory=list) serve per inizializzare la lista vuota di default.
    objects: list[SceneObject] = Field(default_factory=list) # lista di SceneObject presenti nella scena. Ogni oggetto contiene informazioni come l'identificatore univoco, la descrizione, il percorso del modello 3D, la posizione, la rotazione, la scala, il preset del materiale e le relazioni spaziali con altri oggetti. La lista può essere vuota se non ci sono oggetti nella scena, Field(default_factory=list) serve per inizializzare la lista vuota di default.

    # Validazione: gli id degli oggetti devono essere univoci, @model_validator(mode="after") (che è una funzione che viene da pydantic) indica che questa funzione viene eseguita dopo la validazione dei campi del modello. La funzione _unique_ids() controlla se ci sono duplicati negli identificatori degli oggetti nella scena. Se vengono trovati duplicati, viene sollevata un'eccezione ValueError con un messaggio appropriato.
    @model_validator(mode="after")
    def _unique_ids(self):
        ids = [o.id for o in self.objects]
        if len(ids) != len(set(ids)): # Se la lunghezza della lista degli id è diversa dalla lunghezza del set degli id (che rimuove i duplicati), significa che ci sono duplicati.
            raise ValueError("id degli oggetti duplicati")
        return self


class Action(Contract): # classe per rappresentare un'azione da eseguire su un oggetto nella scena 3D. Ogni azione può essere di diversi tipi, come aggiungere un oggetto, rimuovere un oggetto, spostare un oggetto, trasformare un oggetto, impostare il materiale di un oggetto, impostare l'illuminazione della scena, impostare la telecamera o animare la telecamera.
    """Campi usati da ciascuna op (* = obbligatorio):

    add_object       object_id*, description*, relations, material_preset
    remove_object    object_id*
    move_relative    object_id*, relations*  (sostituiscono quelle esistenti)
    transform_object object_id*, position_delta, rotation_delta_deg, scale_factor
    set_material     object_id*, material_preset*
    set_light        lighting_preset*
    set_camera       camera_focal_mm, camera_height_delta,
                     camera_distance_factor, camera_orbit_deg
    animate_camera   flythrough_preset*

    object_id in add_object e' scelto dal Modulo B (es. "lamp_01"), cosi'
    le azioni successive dello stesso piano possono riferirsi all'oggetto.
    position_delta mantiene la relazione on_top_of e rimuove le altre.
    """
    op: Literal[
        "add_object",
        "remove_object",
        "move_relative",
        "transform_object",
        "set_material",
        "set_light",
        "set_camera",
        "animate_camera",
    ]
    object_id: Optional[str] = None
    description: Optional[str] = None         # in INGLESE
    relations: list[SpatialRelation] = Field(default_factory=list)
    position_delta: Optional[Vec3] = None     # metri, assi del mondo
    rotation_delta_deg: Optional[Vec3] = None
    scale_factor: Optional[float] = Field(None, gt=0)
    material_preset: Optional[MaterialPreset] = None
    lighting_preset: Optional[LightingPreset] = None
    camera_focal_mm: Optional[float] = Field(None, gt=0)
    camera_height_delta: Optional[float] = None       # metri, positivo = piu' alta
    camera_distance_factor: Optional[float] = Field(None, gt=0)  # <1 = piu' vicina
    camera_orbit_deg: Optional[float] = None  # attorno al target, positivo = antiorario dall'alto
    flythrough_preset: Optional[FlythroughPreset] = None

    # Validazione: alcuni campi sono obbligatori per ciascun tipo di azione, @model_validator(mode="after") (che è una funzione che viene da pydantic) indica che questa funzione viene eseguita dopo la validazione dei campi del modello. La funzione _required_fields() controlla se i campi obbligatori per il tipo di azione specificato sono presenti. Se mancano campi obbligatori, viene sollevata un'eccezione ValueError con un messaggio appropriato.
    @model_validator(mode="after")
    def _required_fields(self):
        required = {
            "add_object": ("object_id", "description"),
            "remove_object": ("object_id",),
            "move_relative": ("object_id", "relations"),
            "transform_object": ("object_id",),
            "set_material": ("object_id", "material_preset"),
            "set_light": ("lighting_preset",),
            "set_camera": (),
            "animate_camera": ("flythrough_preset",),
        }
        missing = [f for f in required[self.op] if not getattr(self, f)]
        if missing:
            raise ValueError(f"{self.op}: campi mancanti {missing}")
        return self

'''
Gli if e il raise ValueError dentro ci sono comunque (non te li risparmia). 
Quello che ti risparmia @model_validator è il lavoro di agganciarli a mano: 
in una classe Pydantic non scrivi un normale __init__ 
(ci pensa già BaseModel a costruire l'oggetto e leggere i JSON), 
e non vuoi dover ricordare a tutti i moduli di chiamare grafo.controlla() prima di usarlo. 
Il decoratore @model_validator dice semplicemente a Pydantic: 
«esegui automaticamente questo controllo ogni volta che nasce un'istanza di questa classe».

Pydantic controlla già da solo ogni campo preso singolarmente: per esempio scale: 
float = Field(1.0, gt=0) blocca subito una scala negativa, e Literal[...] impedisce stringhe inventate. 
Non può però capire da solo regole che coinvolgono più campi insieme o un'intera lista; 
lì serve @model_validator(mode="after").

Quel mode="after" significa: prima lascia che Pydantic trasformi e controlli ogni singolo campo; 
dopo, sull'oggetto ormai costruito (self), fai gli ultimi controlli incrociati e restituiscilo con return self.
'''

class SceneActionPlan(Contract): # semplice classe che racchiude una lista di azioni da eseguire su una scena 3D. Ogni azione è rappresentata da un'istanza della classe Action, che contiene informazioni sul tipo di azione e sui parametri necessari per eseguirla.
    transcript: str = ""
    actions: list[Action]


class AssetResult(Contract):
    """Risultato del Modulo C.

    mesh_path: .glb in metri, dimensioni plausibili, origine al centro della
      base. Nel file e' Y-up (standard glTF) con il fronte verso +Z; Blender
      lo converte in Z-up con il fronte verso -Y.
    similarity_score: miglior punteggio nel catalogo, anche se si usa TripoSR.
    Se tutto fallisce: cubo di prova, source="mock", score 0.0, senza eccezioni.
    """
    mesh_path: str # percorso relativo del file .glb generato o trovato dal Modulo C, che rappresenta l'oggetto nella scena 3D. Il file .glb è in metri, con dimensioni plausibili e l'origine al centro della base dell'oggetto. Nel file .glb, l'asse Y è verso l'alto (Y-up), con il fronte dell'oggetto verso l'asse +Z. Quando il file viene importato in Blender, viene convertito in Z-up, con il fronte dell'oggetto verso l'asse -Y.
    source: Literal["polyhaven_clip", "triposr", "mock"] # "mock" = cubo di prova, senza eccezioni
    similarity_score: float # punteggio di similarità tra l'oggetto richiesto e quello trovato nel catalogo, anche se si utilizza TripoSR. Il punteggio è un valore numerico che indica quanto l'oggetto trovato sia simile a quello richiesto. Un punteggio più alto indica una maggiore somiglianza.
    metadata: dict = Field(default_factory=dict) # dizionario opzionale per memorizzare informazioni aggiuntive sull'oggetto, come il nome del modello, l'autore, la licenza, ecc. Il dizionario può essere vuoto se non ci sono informazioni aggiuntive, Field(default_factory=dict) serve per inizializzare il dizionario vuoto di default.


class VLMFeedback(Contract): # Il VLM è un modello di linguaggio visivo che fornisce feedback sulla validità della scena generata. La classe VLMFeedback rappresenta il feedback fornito dal VLM, indicando se la scena è valida o meno, quali oggetti mancano e quali relazioni spaziali non sono state rispettate. Inoltre, può fornire suggerimenti su come correggere eventuali problemi nella scena.
    is_valid: bool # indica se la scena generata è valida o meno, in base al feedback del VLM. Se is_valid è True, significa che la scena soddisfa i requisiti e le relazioni spaziali specificate. Se is_valid è False, significa che ci sono problemi nella scena che devono essere risolti.
    missing_objects: list[str] = Field(default_factory=list)
    failed_relations: list[str] = Field(default_factory=list)
    fix_suggestion: str = "" # suggerimenti su come correggere eventuali problemi nella scena, forniti dal VLM. Il campo fix_suggestion può contenere istruzioni su come aggiungere oggetti mancanti, modificare le relazioni spaziali o apportare altre modifiche necessarie per rendere la scena valida. Se non ci sono suggerimenti specifici, il campo può essere una stringa vuota.



class RunLog(Contract): # La classe RunLog rappresenta una singola iterazione della pipeline, utilizzata dalle pagine HTML (Modulo D).
    """Una iterazione della pipeline: usata dalle pagine HTML (Modulo D)."""
    run_id: str
    turn: int
    user_command: str
    verification_enabled: bool = True         # benchmark con/senza ciclo VLM
    audio_path: Optional[str] = None
    plan: Optional[SceneActionPlan] = None
    graph_before: Optional[SceneGraph] = None
    graph_after: Optional[SceneGraph] = None
    render_path: Optional[str] = None
    glb_path: Optional[str] = None
    assets: list[AssetResult] = Field(default_factory=list)
    vlm_feedback: Optional[VLMFeedback] = None
    attempt: int = 0
    duration_s: float = 0.0