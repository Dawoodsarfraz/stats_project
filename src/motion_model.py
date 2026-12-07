import numpy as np

from .models import Control, Pose


def predict_pose(pose: Pose, control: Control, dt: float, rng: np.random.Generator,
                 velocity_std: float = 0.08, angular_std: float = 0.05,
                 orientation_std: float = 0.03) -> Pose:
    """Unicycle motion model with additive velocity and angular noise."""
    linear_noise = rng.normal(0.0, velocity_std)
    angular_noise = rng.normal(0.0, angular_std)
    heading_noise = rng.normal(0.0, orientation_std)

    v = control.linear + linear_noise
    omega = control.angular + angular_noise
    theta = pose.theta + omega * dt

    if abs(omega) < 1e-6:
        dx = v * np.cos(theta) * dt
        dy = v * np.sin(theta) * dt
    else:
        dx = v / omega * (np.sin(theta) - np.sin(pose.theta))
        dy = v / omega * (-np.cos(theta) + np.cos(pose.theta))

    return Pose(pose.x + dx, pose.y + dy, theta + heading_noise)


def sample_control(velocity: float, angular_velocity: float, rng: np.random.Generator,
                   velocity_std: float = 0.04, angular_std: float = 0.03) -> Control:
    return Control(
        rng.normal(velocity, velocity_std),
        rng.normal(angular_velocity, angular_std),
    )
