import pytest

from src.eval_web.vlm.camera_geometry import camera_axes, describe_relation

TARGET = (0.0, 0.0, 0.8)
CAMERAS = {0: (0, -4, 2), 90: (4, 0, 2), 180: (0, 4, 2), 270: (-4, 0, 2)}


def test_default_camera_right_is_world_plus_x():
    _, right, _ = camera_axes(CAMERAS[0], TARGET)
    assert right == pytest.approx((1.0, 0.0))


@pytest.mark.parametrize("angle, expected", [
    (0, "LEFT"), (90, "FARTHER from the camera"), (180, "RIGHT"), (270, "CLOSER to the camera")])
def test_left_of_follows_the_camera(angle, expected):
    assert expected in describe_relation("left_of", "A", "B", CAMERAS[angle], TARGET)


def test_diagonal_view_states_both_components():
    text = describe_relation("right_of", "A", "B", (2.8, -2.8, 2), TARGET)
    assert "diagonally" in text and "RIGHT" in text and "CLOSER" in text


def test_top_down_camera_uses_vertical_image_axis():
    assert "HIGHER in the image" in describe_relation("behind", "A", "B", (0, 0, 6), TARGET)


@pytest.mark.parametrize("relation", ["on_top_of", "next_to"])
def test_view_independent_relations(relation):
    texts = {describe_relation(relation, "A", "B", p, TARGET) for p in CAMERAS.values()}
    assert len(texts) == 1
