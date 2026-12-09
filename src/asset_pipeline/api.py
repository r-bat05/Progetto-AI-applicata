"""MEMBRO 3 - STUB. Sostituire con CLIP fine-tuned + fallback TripoSR."""
from pathlib import Path
from ..contracts import AssetResult

MOCKS = Path(__file__).resolve().parents[2] / "mocks"


def resolve_asset(description: str) -> AssetResult:
    return AssetResult(mesh_path=str(MOCKS / "dummy_asset.glb"), source="polyhaven_clip",
                       similarity_score=1.0, metadata={"stub": True})
