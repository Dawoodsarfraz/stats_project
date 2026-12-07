import numpy as np

from src.models import GridMap, Pose
from src.particle_filter import AugmentedMCL, ParticleFilter
from src.sensor_model import sense


def test_uniform_initialization_has_weights():
    pf = ParticleFilter(GridMap.symmetric(), num_particles=100, seed=7)
    pf.initialize_uniform()
    assert np.isclose(pf.weights.sum(), 1.0)
    assert pf.poses.shape == (100, 3)


def test_update_does_not_diverge():
    map_ = GridMap.symmetric()
    pf = ParticleFilter(map_, num_particles=100, seed=7)
    pf.initialize_around(Pose(1.0, 1.0, 0.0), sigma_xy=0.2)
    reading = sense(map_, Pose(1.0, 1.0, 0.0), rng=np.random.default_rng(2))
    effective = pf.update(reading)
    assert 0 < effective <= 100
    assert np.isfinite(pf.estimate()).all()


# --- Augmented MCL tests ---

def test_augmented_mcl_initializes():
    pf = AugmentedMCL(GridMap.symmetric(), num_particles=100, seed=7)
    pf.initialize_uniform()
    assert np.isclose(pf.weights.sum(), 1.0)
    assert pf.poses.shape == (100, 3)
    assert pf.last_injection_rate == 0.0


def test_augmented_mcl_low_injection_when_tracking():
    """When observations match the particle cloud, injection rate stays at the floor."""
    map_ = GridMap.symmetric()
    pf = AugmentedMCL(map_, num_particles=200, seed=7)
    true_pose = Pose(1.0, 1.0, 0.0)
    pf.initialize_around(true_pose, sigma_xy=0.2)
    rng = np.random.default_rng(2)
    # Run several consistent updates so the averages stabilize.
    for _ in range(20):
        reading = sense(map_, true_pose, rng=rng)
        pf.update(reading)
    # With a 5% injection floor, the rate should be at or near the floor
    # when tracking is good (adaptive component ≈ 0).
    assert pf.last_injection_rate <= 0.06


def test_augmented_mcl_high_injection_on_mismatch():
    """When observations suddenly mismatch, injection rate should rise above floor."""
    map_ = GridMap.symmetric()
    pf = AugmentedMCL(map_, num_particles=200, seed=7)
    true_pose = Pose(1.0, 1.0, 0.0)
    pf.initialize_around(true_pose, sigma_xy=0.2)
    rng = np.random.default_rng(2)
    # Stabilize with correct observations.
    for _ in range(20):
        reading = sense(map_, true_pose, rng=rng)
        pf.update(reading)
    # Now feed observations from a completely different location (simulate kidnap).
    wrong_pose = Pose(9.0, 9.0, 0.0)
    for _ in range(30):
        reading = sense(map_, wrong_pose, rng=rng)
        pf.update(reading)
    # Injection rate should rise above the 5% floor.
    assert pf.last_injection_rate > 0.05
