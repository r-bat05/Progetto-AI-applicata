"""Modulo 3: generazione 3D gratuita via cloud (Pollinations.ai + HF InstantMesh).

Usato come fallback automatico quando TripoSR/CUDA non e' disponibile in locale,
senza richiedere GPU locale ne' Colab.
"""
from __future__ import annotations

import logging
import os
import urllib.parse
from pathlib import Path

import requests
import trimesh

from src.asset_pipeline import config
from src.asset_pipeline.generate_common import (
    _display_path,
    _write_atomic,
    build_prompt,
    generated_path,
    make_key,
    normalize_description,
    seed_from_key,
    work_dir,
)
from src.asset_pipeline.helper_generate.generate_mesh import (
    _check_glb,
    _pivot,
    _scale_to_target,
)

log = logging.getLogger(__name__)
INSTANTMESH_SPACE = "TencentARC/InstantMesh"
POLLINATIONS_URL = "https://image.pollinations.ai/prompt/{prompt}?width=512&height=512&nologo=true&seed={seed}"


def _fetch_reference_image(description: str, out_path: Path) -> Path:
    """Genera un'immagine 2D su sfondo bianco via Pollinations.ai."""
    prompt = urllib.parse.quote(build_prompt(description))
    seed = seed_from_key(make_key(description)) % 1_000_000
    url = POLLINATIONS_URL.format(prompt=prompt, seed=seed)
    resp = requests.get(url, timeout=30)
    resp.raise_for_status()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    _write_atomic(out_path, resp.content)
    return out_path


def _normalize_cloud_glb(raw_glb: Path, description: str, out_path: Path) -> Path:
    """Scala il .glb cloud alle misure reali e centra il pivot alla base (Y=0)."""
    loaded = trimesh.load(str(raw_glb), force="scene")
    if isinstance(loaded, trimesh.Scene):
        meshes = [g for g in loaded.geometry.values() if isinstance(g, trimesh.Trimesh)]
        if not meshes:
            raise ValueError("il .glb generato dal cloud non contiene geometria")
        mesh = trimesh.util.concatenate(meshes) if len(meshes) > 1 else meshes[0]
    else:
        mesh = loaded

    scaled, expected = _scale_to_target(mesh, description)
    pivoted = _pivot(scaled)
    data = pivoted.export(file_type="glb")
    _check_glb(data, expected)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    _write_atomic(out_path, data)
    return _display_path(out_path)


def generate_cloud_glb(description: str) -> Path:
    """Genera un .glb da testo usando Pollinations.ai + HF Space InstantMesh."""
    from gradio_client import Client, handle_file

    normalized = normalize_description(description)
    target = generated_path(normalized)
    wdir = work_dir(normalized)
    img_path = _fetch_reference_image(normalized, wdir / "image.jpg")

    log.info("Generazione 3D cloud (%s) per %r...", INSTANTMESH_SPACE, normalized)
    hf_token = os.getenv("HF_TOKEN") or None
    client = Client(INSTANTMESH_SPACE, token=hf_token)
    prep = client.predict(
        input_image=handle_file(str(img_path)),
        do_remove_background=True,
        api_name="/preprocess",
    )
    client.predict(
        input_image=handle_file(prep),
        sample_steps=30,
        sample_seed=42,
        api_name="/generate_mvs",
    )
    result = client.predict(api_name="/make3d")
    raw_glb = Path(result[1] if isinstance(result, (list, tuple)) else result)
    return _normalize_cloud_glb(raw_glb, normalized, target)
