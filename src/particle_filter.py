import numpy as np

from .models import Control, GridMap, SensorReading
from .motion_model import predict_pose
from .sensor_model import _batch_raycast, likelihood, sensor_guided_poses


class ParticleFilter:
    def __init__(self, map_: GridMap, num_particles: int = 800,
                 seed: int = 42, injection_fraction: float = 0.02):
        self.map = map_
        self.num_particles = num_particles
        self.rng = np.random.default_rng(seed)
        self.injection_fraction = injection_fraction
        self.poses = np.empty((num_particles, 3), dtype=float)
        self.weights = np.full(num_particles, 1.0 / num_particles)

    def initialize_uniform(self) -> None:
        for i in range(self.num_particles):
            pose = self.map.random_free_pose(self.rng)
            self.poses[i] = (pose.x, pose.y, pose.theta)
        self.weights.fill(1.0 / self.num_particles)

    def initialize_around(self, pose, sigma_xy: float = 0.5, sigma_theta: float = 0.3) -> None:
        for i in range(self.num_particles):
            while True:
                x = self.rng.normal(pose.x, sigma_xy)
                y = self.rng.normal(pose.y, sigma_xy)
                if not self.map.is_occupied(x, y):
                    break
            theta = self.rng.normal(pose.theta, sigma_theta)
            self.poses[i] = (x, y, ((theta + np.pi) % (2 * np.pi)) - np.pi)
        self.weights.fill(1.0 / self.num_particles)

    def initialize_uniform_fraction(self, fraction: float = 0.5) -> None:
        """Redistribute a fraction of particles uniformly across free space."""
        count = max(1, int(self.num_particles * fraction))
        indices = self.rng.choice(self.num_particles, count, replace=False)
        for i in indices:
            pose = self.map.random_free_pose(self.rng)
            self.poses[i] = (pose.x, pose.y, pose.theta)
        self.weights.fill(1.0 / self.num_particles)

    def predict(self, control: Control, dt: float) -> None:
        for i, (x, y, theta) in enumerate(self.poses):
            from .models import Pose
            pose = predict_pose(Pose(x, y, theta), control, dt, self.rng)
            if self._path_blocked(x, y, pose.x, pose.y):
                pose.x, pose.y = x, y
            pose.theta = (pose.theta + np.pi) % (2 * np.pi) - np.pi
            self.poses[i] = (pose.x, pose.y, pose.theta)

    def _path_blocked(self, x1: float, y1: float, x2: float, y2: float) -> bool:
        """Check if the straight-line path between two points crosses an obstacle.

        Excludes the start point (t=0) so particles adjacent to obstacles
        can still move away from them.
        """
        dist = np.hypot(x2 - x1, y2 - y1)
        n_checks = max(2, int(dist / (self.map.resolution * 0.5)))
        # Start from t>0 to skip the origin (which may already be near a wall).
        for t in np.linspace(0, 1, n_checks + 1)[1:]:
            if self.map.is_occupied(x1 + t * (x2 - x1), y1 + t * (y2 - y1)):
                return True
        return False

    def update(self, reading: SensorReading, max_range: float = 5.0,
               injection_fraction: float | None = None,
               guided: bool = False) -> float:
        self.weights *= likelihood(self.map, self.poses, reading, max_range)
        total = float(np.sum(self.weights))
        if not np.isfinite(total) or total <= 1e-300:
            self.weights.fill(1.0 / self.num_particles)
            total = 1.0
        self.weights /= total

        fraction = self.injection_fraction if injection_fraction is None else injection_fraction
        if fraction > 0:
            count = max(1, int(self.num_particles * fraction))
            indices = self.rng.choice(self.num_particles, count, replace=False)
            if guided:
                new_poses = sensor_guided_poses(
                    self.map, reading, self.rng, count, max_range)
                for j, i in enumerate(indices):
                    self.poses[i] = new_poses[j]
                    self.weights[i] = 1.0 / self.num_particles
            else:
                for i in indices:
                    pose = self.map.random_free_pose(self.rng)
                    self.poses[i] = (pose.x, pose.y, pose.theta)
                    self.weights[i] = 1.0 / self.num_particles
            self.weights /= np.sum(self.weights)

        effective_particles = 1.0 / float(np.sum(self.weights ** 2))
        if effective_particles < 0.5 * self.num_particles:
            self.resample()
        return effective_particles

    def resample(self) -> None:
        positions = (self.rng.random() + np.arange(self.num_particles)) / self.num_particles
        cumulative = np.cumsum(self.weights)
        indices = np.searchsorted(cumulative, positions)
        indices = np.clip(indices, 0, self.num_particles - 1)
        self.poses = self.poses[indices].copy()
        self.weights.fill(1.0 / self.num_particles)

    def estimate(self) -> tuple[float, float, float]:
        x = float(np.average(self.poses[:, 0], weights=self.weights))
        y = float(np.average(self.poses[:, 1], weights=self.weights))
        sin_sum = float(np.sum(self.weights * np.sin(self.poses[:, 2])))
        cos_sum = float(np.sum(self.weights * np.cos(self.poses[:, 2])))
        theta = np.arctan2(sin_sum, cos_sum)
        # If the weighted mean lands on an obstacle, use the best particle instead.
        if self.map.is_occupied(x, y):
            best = int(np.argmax(self.weights))
            x, y = float(self.poses[best, 0]), float(self.poses[best, 1])
            theta = float(self.poses[best, 2])
        return x, y, theta

    def covariance_xy(self) -> np.ndarray:
        mean = np.array(self.estimate()[:2])
        differences = self.poses[:, :2] - mean
        return differences.T @ (differences * self.weights[:, None])


class AugmentedMCL(ParticleFilter):
    """Augmented Monte Carlo Localization (Thrun et al., Probabilistic Robotics).

    Tracks short-term and long-term observation likelihood averages.  When the
    short-term average drops below the long-term (e.g. after kidnapping), the
    algorithm automatically injects random particles proportional to the gap.
    No manual injection tuning is needed.
    """

    def __init__(self, map_: GridMap, num_particles: int = 800,
                 seed: int = 42,
                 alpha_slow: float = 0.005, alpha_fast: float = 0.10):
        super().__init__(map_, num_particles, seed, injection_fraction=0.0)
        self.alpha_slow = alpha_slow
        self.alpha_fast = alpha_fast
        self.w_slow = 0.0
        self.w_fast = 0.0
        self.last_injection_rate = 0.0

    def _observation_quality(self, raw_weights: np.ndarray,
                             reading: SensorReading,
                             max_range: float) -> float:
        """Compute an absolute observation quality metric (0–1).

        Finds the particle with the highest raw likelihood this step, then
        computes its mean per-beam Gaussian likelihood as an absolute score.
        Unlike the normalized log-product weights, this metric genuinely
        drops when no particle matches the sensor reading.
        """
        best = int(np.argmax(raw_weights))
        origin = self.poses[best:best + 1]
        predicted = _batch_raycast(self.map, origin, reading.angles, max_range)[0]
        residual = np.abs(predicted - reading.ranges)
        beam_likelihoods = np.exp(-0.5 * (residual / 0.15) ** 2)
        return float(np.mean(beam_likelihoods))

    def update(self, reading: SensorReading, max_range: float = 5.0,
               **_kwargs) -> float:
        raw_weights = likelihood(self.map, self.poses, reading, max_range)

        # Compute an absolute observation quality for the exponential
        # averages — uses the best particle by raw likelihood (not stale
        # weights, which are all 1/N after resampling).
        w_avg = self._observation_quality(raw_weights, reading, max_range)

        # Update exponential averages.
        if self.w_slow == 0.0:
            self.w_slow = w_avg
            self.w_fast = w_avg
        else:
            self.w_slow += self.alpha_slow * (w_avg - self.w_slow)
            self.w_fast += self.alpha_fast * (w_avg - self.w_fast)

        # Adaptive injection probability: p = max(0, 1 - w_fast / w_slow).
        # When w_fast < w_slow (poor recent observations), inject random
        # particles to explore.  Minimum floor of 5% ensures the filter
        # never stops exploring entirely — this is what allows recovery
        # even when the filter has converged to the wrong location.
        p_adaptive = max(0.0, 1.0 - self.w_fast / (self.w_slow + 1e-300))
        # Clamp between 5% floor (always explore) and 30% ceiling.
        p_random = min(0.30, max(0.05, p_adaptive))
        self.last_injection_rate = p_random

        # Apply raw weights.
        self.weights *= raw_weights
        total = float(np.sum(self.weights))
        if not np.isfinite(total) or total <= 1e-300:
            self.weights.fill(1.0 / self.num_particles)
            total = 1.0
        self.weights /= total

        # Inject particles proportional to p_random.
        # Use sensor-guided injection when p_adaptive is elevated (recovery),
        # random injection at the floor (normal tracking).
        count = max(1, min(int(self.num_particles * p_random),
                           self.num_particles))
        indices = self.rng.choice(self.num_particles, count, replace=False)
        if p_adaptive > 0.05:
            new_poses = sensor_guided_poses(
                self.map, reading, self.rng, count, max_range)
            for j, i in enumerate(indices):
                self.poses[i] = new_poses[j]
                self.weights[i] = 1.0 / self.num_particles
        else:
            for i in indices:
                pose = self.map.random_free_pose(self.rng)
                self.poses[i] = (pose.x, pose.y, pose.theta)
                self.weights[i] = 1.0 / self.num_particles
        self.weights /= np.sum(self.weights)

        # Resample if needed.
        effective = 1.0 / float(np.sum(self.weights ** 2))
        if effective < 0.5 * self.num_particles:
            self.resample()
        return effective
