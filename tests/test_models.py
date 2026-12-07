import numpy as np

from src.models import GridMap, Pose


def test_maps_have_free_poses():
    rng = np.random.default_rng(1)
    for map_ in (GridMap.symmetric(), GridMap.corridor()):
        pose = map_.random_free_pose(rng)
        assert map_.in_bounds(pose.x, pose.y)
        assert not map_.is_occupied(pose.x, pose.y)


def test_map_boundaries_are_occupied():
    map_ = GridMap.symmetric()
    assert map_.is_occupied(-1.0, 1.0)
    assert map_.is_occupied(1.0, -1.0)
