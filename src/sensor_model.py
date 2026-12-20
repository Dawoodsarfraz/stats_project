import numpy as np

from .models import GridMap, Pose, SensorReading


def _batch_raycast(map_: GridMap, origins: np.ndarray, angles: np.ndarray,
                   max_range: float) -> np.ndarray:
    """Vectorized raycasting for many origins × many angles at once.

    Parameters
    ----------
    origins : (N, 3) array — x, y, theta per origin.
    angles  : (B,) array — beam angles relative to heading.
    max_range : maximum sensor range.

    Returns
    -------
    ranges : (N, B) array of hit distances.
    """
    n = len(origins)
    b = len(angles)
    step = map_.resolution * 0.5
    n_steps = int(np.ceil(max_range / step))

    # Global angle for every (origin, beam) pair — shape (N, B).
    global_angles = origins[:, 2, np.newaxis] + angles[np.newaxis, :]  # (N, B)
    cos_a = np.cos(global_angles)  # (N, B)
    sin_a = np.sin(global_angles)  # (N, B)
    ox = origins[:, 0, np.newaxis]  # (N, 1)
    oy = origins[:, 1, np.newaxis]  # (N, 1)

    # Start with max_range everywhere — overwrite when we find a hit.
    ranges = np.full((n, b), max_range, dtype=float)
    active = np.ones((n, b), dtype=bool)  # still searching

    ny, nx = map_.occupied.shape
    inv_res = 1.0 / map_.resolution

    for s in range(1, n_steps + 1):
        d = s * step
        x = ox + d * cos_a  # (N, B)
        y = oy + d * sin_a  # (N, B)

        # Grid indices — only where still active.
        ix = (x * inv_res).astype(np.intp)
        iy = (y * inv_res).astype(np.intp)

        # Out of bounds → occupied.
        oob = (ix < 0) | (ix >= nx) | (iy < 0) | (iy >= ny)
        safe = ~oob & active

        # Check occupancy for in-bounds cells.
        hit = oob.copy()
        if np.any(safe):
            hit[safe] = map_.occupied[iy[safe], ix[safe]]

        # Record first hit.
        new_hit = hit & active
        ranges[new_hit] = min(d, max_range)
        active &= ~hit

        if not np.any(active):
            break

    return ranges


def raycast(map_: GridMap, pose: Pose, angle: float, max_range: float) -> float:
    """Single-ray cast (kept for backward compatibility)."""
    origins = np.array([[pose.x, pose.y, pose.theta]])
    angles = np.array([angle])
    return float(_batch_raycast(map_, origins, angles, max_range)[0, 0])


def sense(map_: GridMap, pose: Pose, num_beams: int = 36,
          max_range: float = 5.0, rng: np.random.Generator | None = None,
          range_std: float = 0.12,
          fov: float = np.pi * 1.5) -> SensorReading:
    """Simulate a LiDAR scan with limited field of view (default 270 degrees).

    A limited FOV means the scan depends on the robot's heading, so
    particles with wrong heading get penalized by the likelihood function.
    """
    half_fov = fov / 2.0
    angles = np.linspace(-half_fov, half_fov, num_beams, endpoint=False)
    origins = np.array([[pose.x, pose.y, pose.theta]])
    ranges = _batch_raycast(map_, origins, angles, max_range)[0]
    if rng is not None:
        ranges += rng.normal(0.0, range_std, size=ranges.shape)
        ranges = np.clip(ranges, 0.0, max_range)
    return SensorReading(ranges=ranges, angles=angles)


def likelihood(map_: GridMap, particle_poses: np.ndarray,
               reading: SensorReading, max_range: float,
               range_std: float = 0.15) -> np.ndarray:
    """Calculate one likelihood per particle from a LiDAR scan.

    Uses the sum of log-likelihoods across beams (equivalent to the product
    of per-beam Gaussian likelihoods).  This is far more discriminative than
    the mean — a single strongly mismatched beam drives the whole weight
    down, which is essential for distinguishing similar-looking locations
    after kidnapping.
    """
    # Use all beams for maximum location discrimination.
    beam_angles = reading.angles
    observed = reading.ranges

    # Batch raycast: all particles × all beams at once.
    predicted = _batch_raycast(map_, particle_poses, beam_angles, max_range)

    # Log-likelihood per beam: -0.5 * (residual / std)^2
    residual = predicted - observed[np.newaxis, :]
    log_beam = -0.5 * (residual / range_std) ** 2

    # Sum across beams → total log-likelihood per particle.
    log_total = np.sum(log_beam, axis=1)

    # Shift by max to avoid underflow when exponentiating.
    log_total -= np.max(log_total)
    weights = np.exp(log_total)

    return np.clip(weights, 1e-300, 1.0)


def sensor_guided_poses(map_: GridMap, reading: SensorReading,
                        rng: np.random.Generator, n_poses: int,
                        max_range: float = 5.0,
                        n_candidates: int | None = None) -> np.ndarray:
    """Generate pose hypotheses biased toward sensor-consistent locations.

    Generates many random candidate poses, scores them with a coarse
    likelihood (fewer beams, wider std), and samples proportionally.
    This produces particles near the true pose much more reliably than
    purely random injection — critical for recovery after kidnapping.

    Returns an (n_poses, 3) array of [x, y, theta].
    """
    if n_candidates is None:
        # Fixed pool of candidates — enough to cover the map well,
        # but capped so raycasting stays fast at high particle counts.
        n_candidates = min(n_poses * 30, 3000)

    # Generate random candidate poses.
    cands = np.empty((n_candidates, 3))
    for i in range(n_candidates):
        p = map_.random_free_pose(rng)
        cands[i] = (p.x, p.y, p.theta)

    # Score with a coarse likelihood: every 4th beam (9 beams), std=0.4.
    coarse_idx = np.arange(0, len(reading.angles), 4)
    coarse_angles = reading.angles[coarse_idx]
    coarse_ranges = reading.ranges[coarse_idx]

    predicted = _batch_raycast(map_, cands, coarse_angles, max_range)
    residual = predicted - coarse_ranges[np.newaxis, :]
    log_beam = -0.5 * (residual / 0.4) ** 2
    log_total = np.sum(log_beam, axis=1)
    log_total -= np.max(log_total)
    scores = np.exp(log_total)

    total = np.sum(scores)
    if total > 0:
        probs = scores / total
        chosen = rng.choice(n_candidates, n_poses, p=probs, replace=True)
    else:
        chosen = rng.choice(n_candidates, n_poses, replace=True)

    return cands[chosen]
