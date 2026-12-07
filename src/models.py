from dataclasses import dataclass

import numpy as np


@dataclass
class Pose:
    x: float
    y: float
    theta: float


@dataclass
class Control:
    linear: float
    angular: float


@dataclass
class SensorReading:
    ranges: np.ndarray
    angles: np.ndarray


@dataclass
class GridMap:
    width: float
    height: float
    resolution: float
    occupied: np.ndarray

    @classmethod
    def corridor(cls, width: float = 12.0, height: float = 8.0, resolution: float = 0.1):
        nx = int(width / resolution)
        ny = int(height / resolution)
        occupied = np.zeros((ny, nx), dtype=bool)

        # Three repeated corridor walls make the environment perceptually ambiguous.
        for x_start in (3.5, 7.0):
            cx = int(x_start / resolution)
            for y in range(int(2.2 / resolution), int(5.8 / resolution)):
                occupied[y, cx] = True

        # Openings on alternating sides create repeated, but not identical, sections.
        for x in (3.5, 7.0):
            cx = int(x / resolution)
            for y in range(int(2.2 / resolution), int(3.2 / resolution)):
                occupied[y, cx] = False

        occupied[0, :] = True
        occupied[-1, :] = True
        occupied[:, 0] = True
        occupied[:, -1] = True
        return cls(width, height, resolution, occupied)

    @classmethod
    def symmetric(cls, width: float = 12.0, height: float = 12.0, resolution: float = 0.1):
        nx = int(width / resolution)
        ny = int(height / resolution)
        occupied = np.zeros((ny, nx), dtype=bool)

        occupied[0, :] = True
        occupied[-1, :] = True
        occupied[:, 0] = True
        occupied[:, -1] = True

        # Asymmetric obstacles — each has a different size and position so
        # every location produces a unique LiDAR signature, enabling the
        # particle filter to re-localize after kidnapping.
        obstacles = [
            (3.0, 3.0, 1.0),   # bottom-left: medium
            (8.5, 2.5, 0.6),   # bottom-right: small
            (3.5, 9.0, 1.4),   # top-left: large
            (9.0, 8.0, 0.9),   # top-right: medium-small
            (6.0, 5.5, 0.7),   # center: small
        ]
        y, x = np.ogrid[:ny, :nx]
        for cx, cy, r in obstacles:
            ix, iy = int(cx / resolution), int(cy / resolution)
            ri = int(r / resolution)
            occupied |= (x - ix) ** 2 + (y - iy) ** 2 < ri ** 2
        return cls(width, height, resolution, occupied)

    def in_bounds(self, x: float, y: float) -> bool:
        return 0.0 <= x < self.width and 0.0 <= y < self.height

    def is_occupied(self, x: float, y: float) -> bool:
        if not self.in_bounds(x, y):
            return True
        ix = min(int(x / self.resolution), self.occupied.shape[1] - 1)
        iy = min(int(y / self.resolution), self.occupied.shape[0] - 1)
        return bool(self.occupied[iy, ix])

    def is_near_obstacle(self, x: float, y: float, margin: float = 0.2) -> bool:
        """Check if (x, y) is within `margin` meters of any occupied cell."""
        if not self.in_bounds(x, y):
            return True
        r = int(np.ceil(margin / self.resolution))
        cx = int(x / self.resolution)
        cy = int(y / self.resolution)
        ny, nx = self.occupied.shape
        for dy in range(-r, r + 1):
            for dx in range(-r, r + 1):
                ix, iy = cx + dx, cy + dy
                if ix < 0 or ix >= nx or iy < 0 or iy >= ny:
                    return True
                if self.occupied[iy, ix]:
                    return True
        return False

    def random_free_pose(self, rng: np.random.Generator) -> Pose:
        while True:
            x = rng.uniform(0.5, self.width - 0.5)
            y = rng.uniform(0.5, self.height - 0.5)
            if not self.is_occupied(x, y):
                return Pose(x, y, rng.uniform(-np.pi, np.pi))
