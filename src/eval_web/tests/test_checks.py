import pytest

from src.eval_web.checks import run_probe


def _fake_render(drift: float, bbox=True):
    def render(graph, out_dir, tag):
        g = graph.model_copy(deep=True)
        desk, lamp = g.objects
        if bbox:
            desk.bbox_size, lamp.bbox_size = (1.6, 0.8, 0.75), (0.25, 0.25, 0.4)
        on_top = lamp.spatial_relations[0].relation == "on_top_of"
        x = lamp.position[0] + drift if tag != "r1" else desk.position[0]
        lamp.position = (x, 0.0, 0.75 if on_top else drift)
        return g, out_dir / f"{tag}.png", out_dir / f"{tag}.glb"

    return render


def test_correct_placement_passes(tmp_path):
    assert all(ok for _, ok, _ in run_probe(_fake_render(0.0), tmp_path))


def test_drift_is_detected(tmp_path):
    assert [ok for _, ok, _ in run_probe(_fake_render(1.0), tmp_path)] == [True, True, False, False]


def test_stub_is_reported(tmp_path):
    with pytest.raises(RuntimeError, match="merge"):
        run_probe(_fake_render(0.0, bbox=False), tmp_path)
