"""Modulo 3 (Asset pipeline) - STUB: restituisce sempre il cubo di prova.

Dal passo 11 questo file fara' solo orchestrazione:
cache -> ricerca CLIP -> Poly Haven oppure TripoSR.
"""
from src.asset_pipeline import config
from src.contracts import AssetResult


def resolve_asset(description: str) -> AssetResult:
    """description: descrizione dell'oggetto, in inglese."""
    return AssetResult(
        mesh_path=config.MOCK_MESH_PATH,
        source="mock",
        similarity_score=0.0,
        metadata={"stub": True, "query": description},
    )
