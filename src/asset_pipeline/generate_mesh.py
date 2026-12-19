"""Modulo 3 - Passo 10: normalizzazione della mesh di TripoSR (solo CPU).

Pulizia -> orientamento -> scala -> pivot -> export .glb, con controllo del file
prima di scriverlo. Non importa torch, diffusers, rembg ne' tsr.

Non si lancia direttamente. Si usa da (dalla radice del repository):
    uv run python -m src.asset_pipeline.generate --from-mesh mesh_grezza.ply "a bean bag"
"""
import io
import re
from pathlib import Path

import numpy as np
import trimesh

from src.asset_pipeline import config
from src.asset_pipeline.generate_common import (_display_path, _write_atomic, flat_slab_for,
                                                generated_path, normalize_description,
                                                size_for)


# Matrice 4x4 TripoSR (Z-up) -> glTF (Y-up): (x, y, z) -> (-y, z, -x).
# Equivale a to_gradio_3d_orientation di TripoSR (rot. -90 gradi su X, poi +90 su Y).
_TSR_TO_GLTF = np.array([[0.0, -1.0, 0.0, 0.0],
                         [0.0, 0.0, 1.0, 0.0],
                         [-1.0, 0.0, 0.0, 0.0],
                         [0.0, 0.0, 0.0, 1.0]])


# --- Orientamento, pulizia, scala, pivot


def _orient(mesh: trimesh.Trimesh) -> trimesh.Trimesh:
    """Copia della mesh dal sistema di TripoSR (Z-up) a quello glTF (Y-up, fronte +Z).

    Dopo la matrice applica TRIPOSR_YAW_DEG gradi attorno a Y (saltata se 0).
    Non modifica l'oggetto in ingresso.
    """
    oriented = mesh.copy()
    oriented.apply_transform(_TSR_TO_GLTF)
    if config.TRIPOSR_YAW_DEG:
        yaw = trimesh.transformations.rotation_matrix(
            np.deg2rad(config.TRIPOSR_YAW_DEG), [0.0, 1.0, 0.0])
        oriented.apply_transform(yaw)
    return oriented


def _vertex_components(edges: np.ndarray, n_vertices: int) -> np.ndarray:
    """Etichetta di componente connessa per ogni vertice (solo numpy, senza scipy).

    Propagazione del minimo con "pointer jumping": ogni etichetta e' l'indice del
    vertice piu' basso del proprio componente. Termina perche' le etichette
    possono solo diminuire.
    """
    labels = np.arange(n_vertices)
    if len(edges) == 0:
        return labels
    a, b = edges[:, 0], edges[:, 1]
    while True:
        low = np.minimum(labels[a], labels[b])
        new = labels.copy()
        np.minimum.at(new, labels[a], low)
        np.minimum.at(new, labels[b], low)
        while True:                      # appiattisce le catene di etichette
            jumped = new[new]
            if np.array_equal(jumped, new):
                break
            new = jumped
        if np.array_equal(new, labels):
            return labels
        labels = new


def _clean(mesh: trimesh.Trimesh) -> trimesh.Trimesh:
    """Toglie i frammenti staccati, tenendo i colori per vertice.

    Un componente connesso resta se ha almeno MESH_MIN_COMPONENT_RATIO x le facce
    del componente piu' grande. ValueError se non resta geometria.
    """
    faces = np.asarray(mesh.faces)
    if len(faces) == 0:
        raise ValueError("mesh senza facce")
    edges = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    labels = _vertex_components(edges, len(mesh.vertices))
    face_labels = labels[faces[:, 0]]            # i tre vertici di una faccia sono nello stesso componente
    sizes = np.bincount(face_labels, minlength=len(mesh.vertices))
    keep = sizes >= config.MESH_MIN_COMPONENT_RATIO * sizes.max()
    face_mask = keep[face_labels]

    cleaned = mesh.copy()
    cleaned.update_faces(face_mask)
    cleaned.remove_unreferenced_vertices()
    if len(cleaned.faces) == 0 or len(cleaned.vertices) == 0:
        raise ValueError("nessuna geometria dopo la pulizia")
    return cleaned


def _scale_to_target(mesh: trimesh.Trimesh,
                     description: str) -> tuple[trimesh.Trimesh, tuple[str, float]]:
    """Scala uniforme: altezza (estensione Y) o lato piu' lungo = metri della tabella.

    Da chiamare DOPO _orient (l'altezza e' l'asse Y). Restituisce (mesh, (modo, metri)).
    """
    mode, meters = size_for(description)
    if mode not in ("height", "longest"):
        raise ValueError(f"modo di misura sconosciuto: {mode!r}")
    extents = np.asarray(mesh.extents, dtype=float)
    measure = float(extents[1]) if mode == "height" else float(extents.max())
    if measure < 1e-6:
        raise ValueError(f"mesh degenere: {mode} = {measure:g}")
    scaled = mesh.copy()
    scaled.apply_scale(meters / measure)
    return scaled, (mode, meters)


def _pivot(mesh: trimesh.Trimesh) -> trimesh.Trimesh:
    """Copia con la base a Y=0 e il centro della base su X=Z=0 (formula di convert.py)."""
    pivoted = mesh.copy()
    (min_x, min_y, min_z), (max_x, _, max_z) = pivoted.bounds
    pivoted.apply_translation((-(min_x + max_x) / 2, -min_y, -(min_z + max_z) / 2))
    return pivoted


# --- Controllo ed export


def _measure(extents, mode: str) -> float:
    """Misura di riferimento delle estensioni: altezza (Y) o lato piu' lungo."""
    extents = np.asarray(extents, dtype=float)
    return float(extents[1]) if mode == "height" else float(extents.max())


def _scene_bounds(data: bytes) -> np.ndarray:
    """Riapre un .glb in memoria e restituisce i limiti [[min x,y,z], [max x,y,z]]."""
    scene = trimesh.load(io.BytesIO(data), file_type="glb", force="scene")
    bounds = scene.bounds
    if bounds is None:
        raise ValueError("il .glb non contiene geometria")
    bounds = np.asarray(bounds, dtype=float)
    if not np.all(np.isfinite(bounds)):
        raise ValueError("il .glb contiene coordinate non valide")
    return bounds


def _check_glb(data: bytes, expected: tuple[str, float]) -> None:
    """Riapre il .glb e verifica pivot e misura. ValueError se qualcosa non torna.

    expected = (modo, metri). Tolleranze: GEN_PIVOT_TOLERANCE_M (metri) per base e
    centro, GEN_SIZE_TOLERANCE (relativa) per la misura.
    """
    low, high = _scene_bounds(data)
    tol = config.GEN_PIVOT_TOLERANCE_M
    base = float(low[1])
    center_x = float((low[0] + high[0]) / 2)
    center_z = float((low[2] + high[2]) / 2)
    if abs(base) > tol:
        raise ValueError(f"base a Y={base:g} m, attesa 0")
    if abs(center_x) > tol or abs(center_z) > tol:
        raise ValueError(f"centro non sull'origine: X={center_x:g}, Z={center_z:g}")
    mode, meters = expected
    measure = _measure(high - low, mode)
    if abs(measure - meters) > config.GEN_SIZE_TOLERANCE * meters:
        raise ValueError(f"{mode} = {measure:g} m, attesa {meters:g} m")


def normalize_mesh(mesh: trimesh.Trimesh, description: str, out_path: Path) -> dict:
    """Mesh grezza di TripoSR -> .glb pronto (metri, Y-up, base a Y=0, centrata).

    Ordine fisso: _clean -> _orient -> _scale_to_target -> _pivot -> export.
    Il .glb viene prima esportato in memoria e controllato: se il controllo
    fallisce (ValueError) non viene scritto nulla. Sovrascrive out_path.
    Restituisce {"size_mode", "size_m", "extents_m", "faces"}.
    """
    if not isinstance(mesh, trimesh.Trimesh):
        raise ValueError("serve una trimesh.Trimesh")
    cleaned = _clean(mesh)
    oriented = _orient(cleaned)
    scaled, target = _scale_to_target(oriented, description)
    final = _pivot(scaled)
    data = final.export(file_type="glb")
    _check_glb(data, target)
    _write_atomic(Path(out_path), data)
    return {
        "size_mode": target[0],
        "size_m": float(target[1]),
        "extents_m": [round(float(v), 6) for v in final.extents],
        "faces": int(len(final.faces)),
    }


# --- Mesh grezza su file


def _load_raw_mesh(mesh_path) -> trimesh.Trimesh:
    """Carica una mesh grezza (.ply/.obj/.glb) come unica Trimesh con facce."""
    mesh = trimesh.load(Path(mesh_path), force="mesh")
    if not isinstance(mesh, trimesh.Trimesh) or len(mesh.faces) == 0:
        raise ValueError("il file non contiene una mesh con facce")
    return mesh


def _from_raw_mesh_info(mesh_path, description: str,
                        out_path: Path | None = None) -> tuple[Path, dict]:
    """Come from_raw_mesh, ma restituisce anche il dizionario di normalize_mesh."""
    target = Path(out_path) if out_path is not None else generated_path(description)
    info = normalize_mesh(_load_raw_mesh(mesh_path), description, target)
    return _display_path(target), info


def from_raw_mesh(mesh_path, description: str, out_path: Path | None = None) -> Path:
    """Mesh grezza (.ply/.obj/.glb, sistema TripoSR) -> .glb normalizzato.

    out_path di default: generated_path(description) (sovrascrive se esiste).
    Restituisce il percorso relativo alla radice (assoluto solo se out_path e'
    fuori dal repository).
    """
    return _from_raw_mesh_info(mesh_path, description, out_path)[0]


# --- Oggetti piatti (tappeti): lastra procedurale, senza TripoSR


def _flat_color(description: str) -> tuple[int, int, int]:
    """Colore della lastra: la prima parola di config.FLAT_COLORS nella descrizione."""
    words = re.findall(r"[a-z]+", normalize_description(description))
    for word in words:
        if word in config.FLAT_COLORS:
            return config.FLAT_COLORS[word]
    return config.FLAT_DEFAULT_COLOR


def build_flat_glb(description: str, out_path: Path | None = None) -> Path:
    """Costruisce il .glb di un oggetto piatto (tappeto) senza GPU. Sovrascrive out_path.

    Lastra di config.FLAT_OBJECTS_M con colore per vertice, in metri, Y-up, base a Y=0,
    centrata in X e Z. Il .glb e' controllato come quelli di TripoSR prima di essere
    scritto. ValueError se la descrizione non e' un oggetto piatto. Restituisce il
    percorso (relativo alla radice se nel repository).
    """
    slab = flat_slab_for(description)
    if slab is None:
        raise ValueError(f"{description!r} non e' un oggetto piatto (config.FLAT_OBJECTS_M)")
    length, thickness, width = slab
    mesh = trimesh.creation.box(extents=(length, thickness, width))
    mesh.unmerge_vertices()                       # vertici separati: ombreggiatura piatta
    rgba = np.array([*_flat_color(description), 255], dtype=np.uint8)
    mesh.visual.vertex_colors = np.tile(rgba, (len(mesh.vertices), 1))
    data = _pivot(mesh).export(file_type="glb")
    _check_glb(data, ("longest", float(max(slab))))
    target = Path(out_path) if out_path is not None else generated_path(description)
    _write_atomic(target, data)
    return _display_path(target)
