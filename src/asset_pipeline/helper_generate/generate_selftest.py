"""Modulo 3 - Passo 10: controlli senza GPU su normalizzazione e dimensioni.

Scrive solo in una cartella temporanea.

Uso (dalla radice del repository):
    uv run python -m src.asset_pipeline.generate --selftest
"""
import tempfile
from pathlib import Path

import numpy as np
import trimesh

from src.asset_pipeline import config
from src.asset_pipeline.generate_common import (flat_slab_for, is_forced_generate, make_key,
                                                normalize_description, size_for)
from src.asset_pipeline.helper_generate.generate_mesh import (_check_glb, _clean, _measure, _orient,
                                              _scale_to_target, _scene_bounds,
                                              build_flat_glb, normalize_mesh)


# Estensioni (x, y, z) del corpo della mesh sintetica, senza il frammento
_SYNTH_BODY_EXTENTS = (0.4, 0.7, 1.2)


def _synthetic_raw_mesh() -> tuple[trimesh.Trimesh, int]:
    """Mesh sintetica nel sistema TripoSR (Z-up): asimmetrica, fuori dall'origine.

    Corpo: parallelepipedo 0.4 x 0.7 x 1.2 (x, y, z), suddiviso 4 volte (3072 facce),
    centrato in (5, -3, 2). Piu' un cubetto staccato di 12 facce (0,4% del corpo,
    sotto la soglia MESH_MIN_COMPONENT_RATIO) che _clean deve eliminare.
    Restituisce (mesh, facce del corpo).
    """
    body = trimesh.creation.box(extents=_SYNTH_BODY_EXTENTS)
    for _ in range(4):
        body = body.subdivide()
    body.apply_translation((5.0, -3.0, 2.0))
    fragment = trimesh.creation.box(extents=(0.02, 0.02, 0.02))
    fragment.apply_translation((9.0, 8.0, 7.0))
    return trimesh.util.concatenate([body, fragment]), int(len(body.faces))


def selftest() -> bool:
    """Controlli senza GPU su orientamento, pulizia, scala, pivot ed export.

    Scrive solo in una cartella temporanea. Restituisce True se tutto e' OK.
    """
    results: list[bool] = []

    def check(label: str, ok: bool, detail: str = "") -> None:
        results.append(bool(ok))
        suffix = f"  [{detail}]" if detail else ""
        print(f"{'OK    ' if ok else 'ERRORE'} {label}{suffix}")

    try:
        raw, body_faces = _synthetic_raw_mesh()
        raw_extents = np.asarray(raw.extents, dtype=float)       # x, y, z grezzi
        bounds_before = np.array(raw.bounds)
        description = "a desk lamp"

        # Orientamento
        oriented = _orient(raw)
        o_ext = np.asarray(oriented.extents, dtype=float)
        check("orientamento: estensione Y = estensione Z grezza",
              np.isclose(o_ext[1], raw_extents[2], atol=1e-9),
              f"{o_ext[1]:.4f} vs {raw_extents[2]:.4f}")
        if config.TRIPOSR_YAW_DEG % 180 == 0:
            check("orientamento: X = Y grezza, Z = X grezza",
                  np.allclose(o_ext, [raw_extents[1], raw_extents[2], raw_extents[0]], atol=1e-9),
                  f"{o_ext.round(4).tolist()}")
        else:
            print("SALTATO orientamento X/Z: TRIPOSR_YAW_DEG non multiplo di 180")
        check("orientamento: mesh in ingresso non modificata",
              np.allclose(raw.bounds, bounds_before))

        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            out = Path(tmp) / "selftest.glb"
            info = normalize_mesh(raw, description, out)
            data = out.read_bytes()
            low, high = _scene_bounds(data)
            extents = high - low

            # Scala
            mode, meters = size_for(description)
            check(f"misura finale = tabella ({mode} {meters:g} m)",
                  abs(_measure(extents, mode) - meters) < 1e-4,
                  f"{_measure(extents, mode):.5f}")
            # Pivot
            check("base a Y=0", abs(low[1]) < 1e-4, f"{low[1]:.6f}")
            check("centro X/Z = 0",
                  abs((low[0] + high[0]) / 2) < 1e-4 and abs((low[2] + high[2]) / 2) < 1e-4,
                  f"{(low[0] + high[0]) / 2:.6f}, {(low[2] + high[2]) / 2:.6f}")
            # Pulizia
            check("frammento staccato rimosso", info["faces"] == body_faces,
                  f"facce {info['faces']} vs corpo {body_faces}")
            # Estensioni complete del .glb riaperto
            # Attese calcolate sul corpo: il frammento e' stato tolto da _clean
            body = np.asarray(_SYNTH_BODY_EXTENTS, dtype=float)
            measure_body = float(body[2]) if mode == "height" else float(body.max())
            expected = np.array([body[1], body[2], body[0]]) * (meters / measure_body)
            axes = slice(None) if config.TRIPOSR_YAW_DEG % 180 == 0 else slice(1, 2)
            check(".glb riaperto: estensioni attese",
                  np.allclose(extents[axes], expected[axes], atol=1e-4),
                  f"{extents.round(4).tolist()} vs {expected.round(4).tolist()}")
            # Determinismo / sovrascrittura
            normalize_mesh(raw, description, out)
            check("secondo run (sovrascrittura) identico", out.read_bytes() == data)

            # Modo "longest"
            rug_mode, rug_m = size_for("a wool rug")
            out_rug = Path(tmp) / "selftest_rug.glb"
            normalize_mesh(raw, "a wool rug", out_rug)
            low_r, high_r = _scene_bounds(out_rug.read_bytes())
            check(f"misura finale = tabella (rug: {rug_mode} {rug_m:g} m)",
                  abs(_measure(high_r - low_r, rug_mode) - rug_m) < 1e-4,
                  f"{_measure(high_r - low_r, rug_mode):.5f}")

        # Oggetti piatti: lastra procedurale (nessuna GPU)
        check("flat_slab_for: 'a wool rug' e 'a table rug' sono piatti, 'a table with a rug' no",
              flat_slab_for("a wool rug") is not None and flat_slab_for("a table rug") is not None
              and flat_slab_for("a table with a rug") is None)
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            flat_out = Path(tmp) / "selftest_flat.glb"
            build_flat_glb("a red wool rug", flat_out)
            low_f, high_f = _scene_bounds(flat_out.read_bytes())
            ext_f = high_f - low_f
            length, thickness, width = config.FLAT_OBJECTS_M["rug"]
            check("tappeto: estensioni = lastra (X lunga, Y sottile, Z larga)",
                  np.allclose(ext_f, [length, thickness, width], atol=1e-4),
                  f"{ext_f.round(4).tolist()}")
            check("tappeto: base a Y=0 e centrato",
                  abs(low_f[1]) < 1e-4 and abs(low_f[0] + high_f[0]) < 1e-4
                  and abs(low_f[2] + high_f[2]) < 1e-4)
            flat_mesh = trimesh.load(flat_out, force="mesh")
            colors = np.asarray(flat_mesh.visual.vertex_colors)[:, :3]
            check("tappeto: colore 'red' dalla descrizione",
                  np.all(colors == config.FLAT_COLORS["red"]), f"{colors[0].tolist()}")
            try:
                build_flat_glb("a desk lamp", Path(tmp) / "no.glb")
                refused = False
            except ValueError:
                refused = True
            check("build_flat_glb rifiuta un oggetto non piatto", refused)

        # Il controllo deve rifiutare un .glb non centrato
        scaled, target = _scale_to_target(_orient(_clean(raw)), description)
        try:
            _check_glb(scaled.export(file_type="glb"), target)
            rejected = False
        except ValueError:
            rejected = True
        check("_check_glb rifiuta un pivot sbagliato", rejected)

        # size_for
        cases = [("floor lamp", config.TYPICAL_SIZE_M["floor lamp"]),
                 ("a side table", config.TYPICAL_SIZE_M["side table"]),
                 ("a wool rug", config.TYPICAL_SIZE_M["rug"]),
                 ("a strange gadget", config.DEFAULT_SIZE_M)]
        # Sostantivo principale: ultima parola chiave prima della prima preposizione
        cases += [("a table lamp", config.TYPICAL_SIZE_M["lamp"]),
                  ("a side table lamp", config.TYPICAL_SIZE_M["lamp"]),
                  ("a book on a table", config.TYPICAL_SIZE_M["book"]),
                  ("a vase with a plant", config.TYPICAL_SIZE_M["vase"]),
                  ("a rubber plant in a pot", config.TYPICAL_SIZE_M["plant"]),
                  ("a stack of books", config.TYPICAL_SIZE_M["books"]),
                  ("a built-in shelf", config.TYPICAL_SIZE_M["shelf"])]
        for text, wanted in cases:
            got = size_for(text)
            check(f"size_for({text!a})", got == wanted, f"{got[0]} {got[1]:g}")

        # Chiave di cache: articolo, maiuscole e punteggiatura finale non contano
        variants = ["bean bag", "a bean bag", "The Bean Bag", "  AN bean   bag. ", "a the bean bag"]
        keys = {make_key(text) for text in variants}
        check("make_key: 5 varianti di 'bean bag' -> una sola chiave", len(keys) == 1,
              ", ".join(sorted(keys)))
        check("normalize_description: articolo e punteggiatura tolti",
              normalize_description("The Wooden Desk!") == "wooden desk")
        check("is_forced_generate: 'A Wool Rug.' e' forzato", is_forced_generate("A Wool Rug."))
        check("is_forced_generate: 'wooden desk' non e' forzato",
              not is_forced_generate("wooden desk"))
        for bad in ("the", "a.", "   "):
            try:
                normalize_description(bad)
                raised = False
            except ValueError:
                raised = True
            check(f"normalize_description({bad!a}) solleva ValueError", raised)
    except Exception as exc:  # errore imprevisto: il selftest fallisce, non crasha
        print(f"ERRORE imprevisto: {type(exc).__name__}: {exc}")
        return False

    errors = results.count(False)
    print(f"\nSelftest: {len(results)} controlli, {errors} errori")
    return errors == 0
