import pytest

from src.contracts import SceneGraph, SceneObject
from src.eval_web.benchmark.geometry_eval import (Box, GeoTol, check_relation, collisions,
                                                  evaluate_turn, floating, head_phrase,
                                                  match_objects)
from src.eval_web.benchmark.schema import GTObject, load_dataset
from src.eval_web.fixtures.mock_data import graph_for

SCENES = {s.scene_id: s for s in load_dataset().scenes}


def obj(oid, description, position=(0, 0, 0), size=(0.25, 0.25, 0.45), **extra):
    return SceneObject(id=oid, description=description, position=position, bbox_size=size, **extra)


def graph(*objects, **extra):
    return SceneGraph(scene_id="t", objects=list(objects), **extra)


DESK = obj("desk_01", "wooden desk", size=(1.4, 0.7, 0.75))     # x +-0.7, y +-0.35


@pytest.mark.parametrize("relation, position, expected", [
    ("on_top_of", (0, 0, 0.75), True),
    ("on_top_of", (0, 0, 0.79), True),          # entro 5 cm
    ("on_top_of", (0, 0, 0.82), False),         # sospeso
    ("on_top_of", (0.9, 0, 0.75), False),       # centro fuori dal piano
    ("on_top_of", (0, 0, 0), False),
    ("left_of", (-1.0, 0, 0), True),
    ("left_of", (1.0, 0, 0), False),
    ("left_of", (-0.3, 0, 0.75), False),        # ancora SOPRA la scrivania
    ("left_of", (-0.3, 0, 1.3), False),         # sospeso sopra la scrivania
    ("left_of", (-1.0, -1.2, 0), False),        # prevale "davanti"
    ("right_of", (1.0, 0, 0), True),
    ("right_of", (-1.0, 0, 0), False),
    ("in_front_of", (0, -0.7, 0), True),
    ("in_front_of", (0, 0.7, 0), False),
    ("in_front_of", (0, -0.3, 0), False),       # compenetrato
    ("behind", (0, 0.7, 0), True),
    ("behind", (0, -0.7, 0), False),
    ("next_to", (1.0, 0, 0), True),
    ("next_to", (0, -1.0, 0), True),            # "vicino" non ha direzione
    ("next_to", (1.5, 0, 0), False),            # distanza 0.675 m
    ("next_to", (0.7, 0, 0), False),            # compenetrato
    ("next_to", (0, 0, 0.75), False),           # impilato
])
def test_relations(relation, position, expected):
    ok, detail = check_relation(relation, Box.of(obj("lamp_01", "lamp", position)), Box.of(DESK))
    assert ok is expected, detail


def test_overlap_tolerance():
    left = lambda x: check_relation("left_of", Box.of(obj("a", "box", (x, 0, 0))), Box.of(DESK))[0]
    assert left(-0.805) and not left(-0.79)     # 2 cm esatti ammessi, 3.5 cm no


def test_bbox_is_already_in_world_axes():
    """Il Modulo A misura l'ingombro DOPO la rotazione: rotation_deg non va riapplicata."""
    turned = obj("desk_01", "desk", size=(0.7, 1.4, 0.75), rotation_deg=(0, 0, 90))
    assert Box.of(turned).hi == pytest.approx((0.35, 0.7, 0.75))


@pytest.mark.parametrize("description, object_id, keywords, found", [
    ("brass desk lamp", "lamp_01", ["lamp"], True),
    ("brass desk lamp", "lamp_01", ["desk"], False),
    ("lamp with a fabric shade", "x_01", ["lamp"], True),
    ("stack of old books", "x_01", ["book"], True),
    ("wooden bookshelf", "x_01", ["book"], False),
    ("chest of drawers", "x_01", ["dresser", "drawers"], True),
    ("flat screen television set", "x_01", ["television", "tv"], True),
    ("wooden bedside table", "x_01", ["nightstand", "bedside table"], True),
    ("tv stand", "x_01", ["television", "tv"], False),
    ("world map on a stand", "globe_01", ["globe"], True),      # ripiego sull'id
])
def test_matching_uses_the_head_noun(description, object_id, keywords, found):
    matched = match_objects([GTObject(label="l", keywords=keywords)],
                            graph(obj(object_id, description)))
    assert (matched["l"] is not None) is found


def test_matching_is_one_to_one():
    gts = [GTObject(label="desk", keywords=["desk"]), GTObject(label="lamp", keywords=["lamp"])]
    g = graph(obj("lamp_01", "desk lamp"), obj("desk_01", "desk"), obj("lamp_02", "floor lamp"))
    matched = match_objects(gts, g)
    assert (matched["desk"].id, matched["lamp"].id) == ("desk_01", "lamp_01")

@pytest.mark.parametrize("description, head", [
    ("floor lamp next to the sofa", "lamp"),
    ("stool beside the sofa", "stool"),
    ("lamp behind the desk", "lamp"),
    ("vase atop the table", "vase"),
    ("desk made of wood", "desk"),
    ("built-in wardrobe", "wardrobe"),
    ("south-facing window", "window"),
])
def test_position_phrases_do_not_change_the_head_noun(description, head):
    assert head_phrase(description)[-1] == head


def test_reference_object_in_a_description_is_not_stolen():
    gts = [GTObject(label="sofa", keywords=["sofa"]), GTObject(label="lamp", keywords=["lamp"])]
    g = graph(obj("lamp_01", "floor lamp next to the sofa"), obj("sofa_01", "gray sofa"))
    matched = match_objects(gts, g)
    assert (matched["sofa"].id, matched["lamp"].id) == ("sofa_01", "lamp_01")

def test_collisions_and_floating():
    g = graph(DESK, obj("a_01", "box", (0.6, 0, 0)), obj("b_01", "box", (0, 0, 0.75)),
              obj("c_01", "box", (2, 0, 0.5)))
    assert collisions(g) == ["desk_01 / a_01"]
    assert floating(g) == ["c_01"]


def test_missing_object_and_missing_bbox():
    scene = SCENES["S01"]                       # lamp on_top_of desk
    only_desk = evaluate_turn(scene, 1, graph(DESK))
    assert only_desk.relations[0].status == "missing_object"
    assert not only_desk.objects_ok and not only_desk.relations_ok

    no_bbox = evaluate_turn(scene, 1, graph(DESK, obj("lamp_01", "lamp", size=None)))
    assert no_bbox.relations[0].status == "not_evaluable"

    no_graph = evaluate_turn(SCENES["S22"], 2, None)
    assert not no_graph.full_ok and not no_graph.absent[0].ok


def _turns(scene):
    previous, result = SceneGraph(scene_id=scene.scene_id), []
    for spec in scene.turns:
        previous = graph_for(scene, spec.expect, previous)
        result.append(previous)
    return result


@pytest.mark.parametrize("scene_id", sorted(SCENES))
def test_every_ground_truth_turn_is_satisfiable(scene_id):
    """Dataset, aggancio dei nomi e soglie sono compatibili: una scena corretta passa tutto."""
    scene, previous = SCENES[scene_id], None
    for turn, correct in enumerate(_turns(scene), 1):
        result = evaluate_turn(scene, turn, correct, previous)
        assert result.full_ok, (turn, result.relations, result.state, result.present)
        assert result.collisions == result.floating == result.extra_objects == []
        previous = correct


@pytest.mark.parametrize("scene_id, turn, change, failed", [
    ("S21", 3, {"camera_focal_mm": 35.0}, "camera_focal_mm"),
    ("S21", 3, {"camera_position": (0.0, -4.0, 2.0)}, "camera_height"),
    ("S21", 3, {"lighting_preset": "night"}, "lighting_preset"),
    ("S22", 3, {}, "material:desk"),
])
def test_state_checks(scene_id, turn, change, failed):
    scene, graphs = SCENES[scene_id], _turns(SCENES[scene_id])
    broken = graphs[turn - 1].model_copy(update=change, deep=True)
    if failed == "material:desk":
        broken.objects[0].material_preset = "oak_wood"
    result = evaluate_turn(scene, turn, broken, graphs[turn - 2])
    assert [o.name for o in result.state if not o.ok] == [failed]


def test_removed_object_still_there():
    graphs = _turns(SCENES["S22"])
    result = evaluate_turn(SCENES["S22"], 2, graphs[0], graphs[0])     # la sedia e' rimasta
    assert not result.absent[0].ok and result.relations_ok and not result.full_ok


def test_tolerances_are_configurable():
    lamp = Box.of(obj("lamp_01", "lamp", (0, 0, 0.82)))
    assert check_relation("on_top_of", lamp, Box.of(DESK), GeoTol(support_m=0.1))[0]
