from src.contracts import CameraKeyframe, SceneGraph, SceneObject, SpatialRelation
from src.eval_web.site.graph_diff import diff_graphs


def scene(*objects, **kwargs):
    return SceneGraph(scene_id="s", objects=list(objects), **kwargs)


def obj(oid="desk_01", **kwargs):
    return SceneObject(id=oid, description="desk", **kwargs)


def texts(before, after, kind):
    return [d["text"] for d in diff_graphs(before, after) if d["kind"] == kind]


def test_no_change_or_missing_graph_gives_empty_list():
    graph = scene(obj())
    assert diff_graphs(graph, graph.model_copy(deep=True)) == []
    assert diff_graphs(None, graph) == diff_graphs(graph, None) == []


def test_float_noise_is_ignored():
    assert diff_graphs(scene(obj(position=(1, 0, 0))), scene(obj(position=(1.0001, 0, 0)))) == []


def test_added_and_removed():
    before, after = scene(obj("desk_01")), scene(obj("chair_01", position=(1, 0, 0)))
    assert texts(before, after, "added") == ["chair_01 (desk) in (1.00, 0.00, 0.00)"]
    assert texts(before, after, "removed") == ["desk_01"]


def test_every_object_property_is_reported():
    before = scene(obj(position=(0, 0, 0)))
    after = scene(obj(position=(0.5, 0, 0), rotation_deg=(0, 0, 90), scale=2,
                      material_preset="walnut_wood",
                      spatial_relations=[SpatialRelation(relation="left_of", target_id="x")]))
    (line,) = texts(before, after, "changed")
    for part in ("spostato di (0.50, 0.00, 0.00) m", "rotazione", "scala 1", "walnut_wood", "left_of x"):
        assert part in line


def test_scene_settings_are_reported():
    after = scene(lighting_preset="night", camera_focal_mm=24, camera_position=(0, -3, 1),
                  camera_target=(0, 0, 1),
                  flythrough_keyframes=[CameraKeyframe(frame=1, position=(0, -3, 1), target=(0, 0, 1))])
    lines = " | ".join(texts(scene(), after, "changed"))
    for part in ("luce:", "focale:", "posizione camera:", "bersaglio camera:", "flythrough: 1 keyframe"):
        assert part in lines
