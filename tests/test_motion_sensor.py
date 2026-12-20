import numpy as np

from src.models import Control, GridMap, Pose
from src.motion_model import predict_pose
from src.sensor_model import sense


def test_motion_is_deterministic_without_noise():
    rng = np.random.default_rng(1)
    pose = predict_pose(Pose(1.0, 1.0, 0.0), Control(1.0, 0.0), 1.0, rng,
                        velocity_std=0.0, angular_std=0.0, orientation_std=0.0)
    assert np.allclose((pose.x, pose.y, pose.theta), (2.0, 1.0, 0.0))


def test_sensor_reading_shape():
    reading = sense(GridMap.symmetric(), Pose(1.0, 1.0, 0.0), num_beams=36)
    assert reading.ranges.shape == (36,)
    assert reading.angles.shape == (36,)
