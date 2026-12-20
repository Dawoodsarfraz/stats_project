from dataclasses import dataclass

import numpy as np

from .models import Control, GridMap, Pose
from .motion_model import predict_pose
from .particle_filter import AugmentedMCL, ParticleFilter
from .sensor_model import sense


@dataclass
class StepResult:
    true_pose: Pose
    estimated_pose: tuple[float, float, float]
    position_error: float
    effective_particles: float
    particle_poses: np.ndarray | None = None
    particle_weights: np.ndarray | None = None
    # Augmented MCL field — adaptive injection rate (0.0 for basic PF).
    injection_rate: float = 0.0


def _path_blocked(map_: GridMap, x1: float, y1: float,
                  x2: float, y2: float, use_margin: bool = False) -> bool:
    """Return True if the straight line from (x1,y1) to (x2,y2) crosses an obstacle.

    When use_margin=True, also reject paths that come too close to obstacles.
    """
    dist = np.hypot(x2 - x1, y2 - y1)
    n = max(3, int(dist / (map_.resolution * 0.5)))
    check = map_.is_near_obstacle if use_margin else map_.is_occupied
    for t in np.linspace(0, 1, n + 1)[1:]:
        if check(x1 + t * (x2 - x1), y1 + t * (y2 - y1)):
            return True
    return False


def run_simulation(map_: GridMap, num_particles: int = 800,
                   steps: int = 180, seed: int = 42,
                   kidnapping_step: int | None = 90,
                   kidnapping_pose: Pose | None = None,
                   start_pose: Pose | None = None,
                   known_initial_pose: bool = True,
                   return_trace: bool = True,
                   save_particles: bool = False,
                   use_augmented_mcl: bool = False):
    rng = np.random.default_rng(seed)
    dt = 0.1

    true_pose = start_pose if start_pose is not None else Pose(1.0, 1.0, 0.0)

    # Choose filter algorithm.
    if use_augmented_mcl:
        pf = AugmentedMCL(map_, num_particles=num_particles, seed=seed)
    else:
        pf = ParticleFilter(map_, num_particles=num_particles, seed=seed,
                            injection_fraction=0.05)

    if known_initial_pose:
        pf.initialize_around(true_pose)
    else:
        pf.initialize_uniform()

    trace = []

    # Number of steps after kidnapping to keep high injection (basic PF only).
    recovery_window = 100

    for step in range(steps):
        if kidnapping_step == step:
            true_pose = kidnapping_pose or map_.random_free_pose(rng)
            if not use_augmented_mcl:
                # Basic PF needs manual help — redistribute all particles
                # uniformly. The sensor-guided injection in subsequent steps
                # will steer them toward the correct location.
                pf.initialize_uniform()
            # Augmented MCL detects the kidnapping automatically from the
            # likelihood drop — no manual injection needed.

        # Continuous gentle turning so the robot loops around the map.
        control = Control(linear=0.35, angular=0.15)

        prev_pose = true_pose
        true_pose = predict_pose(true_pose, control, dt, rng,
                                 velocity_std=0.025,
                                 angular_std=0.02,
                                 orientation_std=0.015)
        # Check the full path with a safety margin so the robot
        # doesn't hug obstacles.
        if _path_blocked(map_, prev_pose.x, prev_pose.y,
                         true_pose.x, true_pose.y, use_margin=True):
            true_pose = prev_pose
            # Turn in place to find a free direction.
            control = Control(linear=0.0, angular=0.8)
            true_pose = predict_pose(true_pose, control, dt, rng,
                                     velocity_std=0.01,
                                     angular_std=0.02,
                                     orientation_std=0.01)
            # If the turn also hits a wall, stay put.
            if _path_blocked(map_, prev_pose.x, prev_pose.y,
                             true_pose.x, true_pose.y):
                true_pose = Pose(prev_pose.x, prev_pose.y, true_pose.theta)

        pf.predict(control, dt)
        reading = sense(map_, true_pose, num_beams=36, max_range=5.0,
                       rng=rng, range_std=0.12)

        if use_augmented_mcl:
            effective = pf.update(reading, max_range=5.0)
            inj_rate = pf.last_injection_rate
        else:
            # Keep injecting at a higher rate for several steps after
            # kidnapping so the filter can explore the new location.
            steps_since_kidnap = (step - kidnapping_step
                                  if kidnapping_step is not None and step >= kidnapping_step
                                  else None)
            if steps_since_kidnap is not None and steps_since_kidnap <= recovery_window:
                injection = 0.30
                use_guided = True
            else:
                injection = pf.injection_fraction
                use_guided = False
            effective = pf.update(reading, max_range=5.0,
                                  injection_fraction=injection,
                                  guided=use_guided)
            inj_rate = 0.0

        estimate = pf.estimate()
        position_error = float(np.hypot(estimate[0] - true_pose.x,
                                        estimate[1] - true_pose.y))

        if return_trace:
            trace.append(StepResult(
                true_pose=true_pose,
                estimated_pose=estimate,
                position_error=position_error,
                effective_particles=effective,
                particle_poses=pf.poses.copy() if save_particles else None,
                particle_weights=pf.weights.copy() if save_particles else None,
                injection_rate=inj_rate,
            ))

    return pf, trace
