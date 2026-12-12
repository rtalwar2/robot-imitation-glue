import pytest

demo_loop = pytest.importorskip("robot_imitation_glue.ur5station.plugs.demo_loop")


def test_held_from_gripper_width():
    assert demo_loop.held(0.0133, None) == "stick"
    assert demo_loop.held(0.025, None) == "plug"
    assert demo_loop.held(0.0225, None) == "plug"  # white
    assert demo_loop.held(0.029, {"tool_back": {}}) == "empty"  # released after the stick went back
    assert demo_loop.held(0.045, None) == "empty"
    assert demo_loop.held(0.002, None) == "empty"  # closed on nothing


def test_recipes_are_the_locked_ones():
    r = demo_loop.RECIPES
    assert r["big_round_black"] == ["--type", "big_round_black", "--hole", "4", "--seat-force", "60", "--fused-snap-only"]
    assert r["big_oval_black"] == ["--type", "big_oval_black", "--hole", "1", "--seat-force", "70", "--fused-snap-only",
                                   "--sides-mm", "2"]  # fmt: skip
    assert r["white"] == ["--type", "white", "--hole", "5"]
    assert demo_loop.RUN_ARGS == ["--dashboard", "--demo"]
