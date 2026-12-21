"""Modulo 3 - Configurazione: percorsi, modello CLIP, soglia e device.

Importare questo file e' leggero: torch viene caricato solo da get_device().
"""
import os
from pathlib import Path

# Percorsi interni (assoluti: non dipendono dalla cartella di lancio)
REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = REPO_ROOT / "data" / "asset_pipeline"   # catalogo, miniature, pesi, indice
CACHE_DIR = REPO_ROOT / "assets_cache"             # .glb pronti

CATALOG_PATH = DATA_DIR / "catalog.json" #file del catalogo da cui prende il dataset di training
THUMBNAILS_DIR = DATA_DIR / "thumbnails"

# Split del dataset (passo 4): 70% va in train
SPLITS_PATH = DATA_DIR / "splits.json" #file che contiene il dataset splittato 
SPLIT_SEED = 42 #split random
VAL_FRACTION = 0.15 #15% dei dati come eval durante il training
TEST_FRACTION = 0.15 #15% dei dati come testing a fine addestramento

# Query di valutazione scritte a mano
EVAL_QUERIES_PATH = Path(__file__).resolve().parent / "eval_queries.json"
EVAL_REVIEW_PATH = DATA_DIR / "eval_review.html"   # pagina per il controllo a occhio
EVAL_CATALOG_FINGERPRINT = "4364a7a1a857eb52"      # catalogo (522 modelli) usato per le query

# API di Poly Haven: richiede uno User-Agent che identifichi il progetto
POLYHAVEN_API_URL = "https://api.polyhaven.com"
USER_AGENT = "ProgettoC4/0.1 (+https://github.com/r-bat05/Progetto-AI-applicata)"
HTTP_TIMEOUT_S = 30
HTTP_ATTEMPTS = 5

# mesh_path del cubo di prova: relativo alla radice, con "/" (vedi contracts.py)
MOCK_MESH_PATH = "mocks/dummy_asset.glb"

# Modello CLIP (open_clip)
CLIP_MODEL_NAME = "ViT-B-32"
CLIP_PRETRAINED = "laion2b_s34b_b79k"

# Indice e valutazione (passo 6)
INDEX_PATH = DATA_DIR / "index.pt"                          # embedding delle miniature
BASELINE_METRICS_PATH = DATA_DIR / "baseline_metrics.json"
EMBED_BATCH_SIZE = 64                                       # immagini o testi per volta
RECALL_KS = (1, 5)

# Fine-tuning (passo 7)
WEIGHTS_PATH = DATA_DIR / "clip_finetuned.pt"   # pesi attivi: se esiste, viene usato
CHECKPOINTS_DIR = DATA_DIR / "checkpoints"      # una cartella per ogni run
FINETUNED_METRICS_PATH = DATA_DIR / "finetuned_metrics.json"
TRAIN_EPOCHS = 20
TRAIN_BATCH_SIZE = 32
TRAIN_LR = 1e-5
TRAIN_WEIGHT_DECAY = 0.01
TRAIN_SEED = 42

# Soglia di confidenza (passo 8): score CLIP minimo per usare Poly Haven invece
# di TripoSR. I due valori li stampa "evaluate --threshold" e valgono solo per i
# pesi indicati dal tag: dopo un nuovo fine-tuning vanno ricalcolati.
THRESHOLD: float | None = 0.253958
THRESHOLD_WEIGHTS_TAG: str | None = "finetuned-5dadb02918aa"
THRESHOLD_METRICS_PATH = DATA_DIR / "threshold_metrics.json"
THRESHOLD_PLOT_PATH = DATA_DIR / "threshold.svg"   # grafico per la relazione


# Risultati per il Membro 4 e la relazione (passo 13): su Git, a differenza di data/
METRICS_EXPORT_PATH = Path(__file__).resolve().parent / "metrics.json"
THRESHOLD_PLOT_EXPORT_PATH = Path(__file__).resolve().parent / "threshold.svg"

# In esecuzione CLIP gira su CPU: la GPU resta a Ollama e Blender
INFERENCE_DEVICE = "cpu"

# Dal catalogo al .glb (passo 9)
MODEL_RESOLUTION = "1k"                        # risoluzione delle texture glTF
MODELS_DIR = DATA_DIR / "models"               # glTF originali scaricati
POLYHAVEN_GLB_DIR = CACHE_DIR / "polyhaven"    # .glb pronti

# Generazione con TripoSR (passo 10)
THIRD_PARTY_DIR = REPO_ROOT / "third_party"                    # repo clonate a mano (non su Git)
TRIPOSR_DIR = Path(os.environ.get("TRIPOSR_DIR", THIRD_PARTY_DIR / "TripoSR"))
GENERATED_GLB_DIR = CACHE_DIR / "triposr"                      # .glb pronti
GENERATED_WORK_DIR = DATA_DIR / "generated"                    # intermedi: image.png, mesh_raw.ply, meta.json
SCENE_OBJECTS_PATH = Path(__file__).resolve().parent / "scene_objects.txt"      # input: oggetti delle scene
MISSING_OBJECTS_PATH = Path(__file__).resolve().parent / "missing_objects.txt"  # output di --filter-missing

# Descrizioni che vanno SEMPRE a TripoSR, anche se lo score CLIP supera la soglia: il primo
# risultato del catalogo e' sbagliato (controllato a mano con --filter-missing). Testo come
# nelle scene; il confronto avviene sul testo normalizzato. La soglia (passo 8) non cambia.
FORCE_GENERATE: tuple[str, ...] = (
    "vintage brass desk lamp",   # -> brass_vase_02 (0.2686)
    "wool rug",                  # -> coast_land_rocks_02 (0.2691): nel catalogo non ci sono tappeti
    "computer monitor",          # -> classic_laptop (0.2546): nel catalogo non ci sono monitor
)

# Oggetti piatti: TripoSR parte da una vista frontale e ricostruisce un tappeto come un muro
# verticale (wool rug: 2 m di altezza). Si costruiscono quindi come lastra procedurale, senza
# GPU: nome -> (lunghezza X, spessore Y, larghezza Z) in metri. Il nome e' una chiave di
# TYPICAL_SIZE_M; vale se e' il sostantivo principale della descrizione.
FLAT_OBJECTS_M: dict[str, tuple[float, float, float]] = {
    "rug": (2.0, 0.015, 1.4),
    "carpet": (2.0, 0.015, 1.4),
}
FLAT_DEFAULT_COLOR = (190, 172, 145)             # beige, se la descrizione non nomina un colore
FLAT_COLORS: dict[str, tuple[int, int, int]] = {  # parola nella descrizione -> RGB
    "red": (150, 40, 40), "blue": (50, 80, 150), "green": (60, 120, 70),
    "grey": (140, 140, 140), "gray": (140, 140, 140), "black": (40, 40, 40),
    "white": (235, 235, 230), "brown": (110, 75, 50), "beige": (200, 182, 150),
    "cream": (230, 220, 190), "yellow": (210, 180, 60), "pink": (210, 140, 160),
    "orange": (200, 110, 40), "purple": (110, 60, 130),
}

# Testo -> immagine (SD-Turbo)
SD_MODEL_ID = "stabilityai/sd-turbo"
SD_IMAGE_SIZE = 512
SD_STEPS = 1
SD_GUIDANCE = 0.0
GEN_PROMPT_TEMPLATE = "a single {description}, full object, centered, front view, eye level, plain white background"

# Rimozione dello sfondo (rembg): modello fissato, il predefinito cambia tra versioni
REMBG_MODEL_ID = "u2net"

# Immagine -> mesh (TripoSR)
TRIPOSR_MODEL_ID = "stabilityai/TripoSR"
TRIPOSR_CHUNK_SIZE = 8192
TRIPOSR_MC_RESOLUTION = 256
TRIPOSR_FOREGROUND_RATIO = 0.85
TRIPOSR_YAW_DEG = 180.0          # fronte ruotato di 180 gradi (controllo in Blender su school_backpack)

# Pulizia, pivot e scala della mesh
MESH_MIN_COMPONENT_RATIO = 0.01  # frammenti sotto l'1% delle facce del pezzo principale vengono tolti
GEN_PIVOT_TOLERANCE_M = 1e-3
GEN_SIZE_TOLERANCE = 0.01
DEFAULT_SIZE_M: tuple[str, float] = ("height", 0.5)

# Dimensioni tipiche: parola chiave -> (misura, metri). "height" = altezza (asse Y),
# "longest" = lato piu' lungo (per oggetti piatti o larghi).
TYPICAL_SIZE_M: dict[str, tuple[str, float]] = {
    **{key: ("height", meters) for key, meters in {
        "desk lamp": 0.45, "floor lamp": 1.5, "lamp": 0.45,
        "chair": 0.9, "armchair": 0.85, "office chair": 1.0, "stool": 0.45,
        "sofa": 0.85, "couch": 0.85, "bed": 0.55,
        "desk": 0.75, "table": 0.75, "side table": 0.5, "coffee table": 0.45,
        "bookshelf": 1.8, "shelf": 1.2, "shelves": 1.2, "wardrobe": 2.0,
        "cabinet": 0.9, "drawer": 0.8, "bean bag": 0.7, "backpack": 0.45,
        "plant": 0.6, "vase": 0.35, "mug": 0.10, "cup": 0.10, "bottle": 0.28,
        "monitor": 0.4, "laptop": 0.25, "books": 0.25, "book": 0.25,
        "trash can": 0.5, "basket": 0.4, "candle": 0.12,
    }.items()},
    **{key: ("longest", meters) for key, meters in {
        "rug": 2.0, "carpet": 2.0, "painting": 0.8, "picture frame": 0.3,
        "poster": 0.7, "clock": 0.3, "mirror": 0.8, "keyboard": 0.45,
        "pillow": 0.45, "cushion": 0.45,
    }.items()},
}


def get_device() -> str:
    """Device per training e indicizzazione: cuda, altrimenti mps, altrimenti cpu."""
    import torch  # import locale: e' lento e allo stub non serve

    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"