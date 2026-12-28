import json
import re

import pytest

from src.eval_web import __main__ as cli
from src.eval_web.site.dashboard import clip_metrics

# stesso formato di src/asset_pipeline/metrics/metrics.json (export_metrics.py del Modulo C)
MODULE_C = {"baseline": {"recall@1": 0.78, "recall@5": 0.9},
            "finetuned": {"recall@1": 0.84, "recall@5": 0.9},
            "loss_curve": [{"epoch": 0, "train": None, "val": 0.19},
                           {"epoch": 1, "train": 0.56, "val": 0.18}],
            "threshold": 0.25}


def payload(path):
    """window.X = {...};  ->  dict"""
    return json.loads(path.read_text(encoding="utf-8").split("=", 1)[1].strip().rstrip(";"))


@pytest.fixture(scope="module")
def site(tmp_path_factory):
    """I comandi del README per il sito di prova, in cartelle temporanee."""
    tmp = tmp_path_factory.mktemp("readme")
    batch, out = tmp / "runs" / "mock", tmp / "site"
    clip = tmp / "metrics.json"
    clip.write_text(json.dumps(MODULE_C), encoding="utf-8")
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(cli, "load_dotenv", lambda: None)     # il .env dell'utente non entra nei test
        assert cli.main(["mock-logs", "--out", str(tmp / "runs")]) == 0
        assert cli.main(["bench", "eval", str(batch)]) == 0
        assert cli.main(["site", "--bench", str(batch), "--clip-metrics", str(clip),
                         "--out", str(out)]) == 0
    return out


def test_mock_site_is_complete(site):
    data = payload(site / "data" / "sessions.js")
    assert data["mock"] is True and len(data["sessions"]) == 60
    for session in data["sessions"]:
        for turn in session["turns"]:
            assert all((site / a["render"]).is_file() for a in turn["attempts"])
            assert (site / "data" / "glb" / f"{turn['view']['glb']}.js").is_file()
    bench = payload(site / "data" / "bench.js")
    assert bench["benchmark"]["mock"] is True
    assert bench["clip"]["recall"]["fine_tuned"] == {"R@1": 0.84, "R@5": 0.9}


def test_pages_work_from_file(site):
    """Niente rete, niente fetch, niente moduli ES: la cartella si apre con un doppio clic."""
    for page in ("index.html", "viewer.html", "benchmark.html"):
        html = (site / page).read_text(encoding="utf-8")
        assert 'type="module"' not in html and "http" not in html
        for ref in re.findall(r'(?:src|href)="([^"#]+)"', html):
            assert (site / ref).is_file(), f"{page}: manca {ref}"
    for script in ("sessions.js", "viewer.js", "benchmark.js"):
        assert "fetch(" not in (site / script).read_text(encoding="utf-8")


@pytest.mark.parametrize("content", [
    None, "non json", "{}",
    json.dumps({**MODULE_C, "baseline": {}}),
    json.dumps({**MODULE_C, "loss_curve": [1]}),
])
def test_unusable_clip_metrics_are_skipped(tmp_path, content):
    path = tmp_path / "metrics.json"
    if content is not None:
        path.write_text(content, encoding="utf-8")
    assert clip_metrics(path) is None
