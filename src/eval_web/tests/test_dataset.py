import pytest

from src.eval_web.benchmark.schema import load_dataset, validate_dataset


@pytest.fixture(scope="module")
def dataset():
    return load_dataset()


def test_composition(dataset):
    assert len(dataset.scenes) == 30
    assert sum(len(s.final.relations) for s in dataset.scenes) >= 80
    assert sum(s.trap for s in dataset.scenes) == 4


@pytest.mark.parametrize("damage, message", [
    (lambda d: d.scenes[0].final.relations[0].__setattr__("target", "ghost"), "non presente"),
    (lambda d: d.scenes[0].objects[0].keywords.append("lamp"), "keyword ambigue"),
    (lambda d: d.scenes[8].final.relations.pop(2), "senza alcuna relazione"),
    (lambda d: d.scenes.pop(), "categorie attese"),
])
def test_validator_catches_mistakes(dataset, damage, message):
    broken = dataset.model_copy(deep=True)
    damage(broken)
    assert any(message in e for e in validate_dataset(broken))
