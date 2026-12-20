# Resilient 2D Mobile Robot Localization Under Kidnapping and Perceptual Aliasing

A 2D mobile robot localization system using particle filters with simulated LiDAR, demonstrating autonomous recovery from the **kidnapped robot problem**. Implements both a **Basic Particle Filter** and **Augmented Monte Carlo Localization (MCL)** with sensor-guided particle injection for reliable re-localization.

![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue)

---

## Table of Contents

- [Overview](#overview)
- [Problem Statement](#problem-statement)
- [Algorithms](#algorithms)
  - [Basic Particle Filter](#basic-particle-filter)
  - [Augmented MCL](#augmented-mcl)
  - [Sensor-Guided Injection](#sensor-guided-injection)
- [Project Structure](#project-structure)
- [Setup](#setup)
- [Usage](#usage)
  - [Interactive GUI](#interactive-gui)
  - [Command-Line Animation](#command-line-animation)
  - [Batch Experiments](#batch-experiments)
- [Configuration](#configuration)
- [Testing](#testing)
- [Results](#results)
- [Technical Details](#technical-details)

---

## Overview

A robot navigates a 2D grid world equipped with a 270° LiDAR sensor. At a designated step, the robot is **kidnapped** instantly teleported to a random location without warning. The particle filter must detect this event and re-localize the robot using only sensor observations.

Two map environments are provided:

| Map | Description |
|-----|-------------|
| **Symmetric** | Open room with asymmetric circular obstacles. Obstacle asymmetry helps disambiguate locations. |
| **Corridor** | Repeated wall structures creating perceptually ambiguous corridors a harder localization challenge. |

## Problem Statement

The **kidnapped robot problem** is a classic challenge in probabilistic robotics. After kidnapping:

1. All particles are clustered at the **wrong location** (the pre-kidnap pose).
2. The filter must detect that observations no longer match predictions.
3. New particles must be generated near the **correct location**.
4. The filter must converge to the new pose while discarding the old hypothesis.

The core difficulty: a standard log-product likelihood function creates a **razor-thin acceptance peak** in (x, y, θ) space. Out of thousands of randomly placed particles, very few land close enough to receive meaningful weight. This project solves this with **sensor-guided particle injection**.

## Algorithms

### Basic Particle Filter

Standard Sequential Monte Carlo with:

- **Motion model**: Unicycle kinematics with Gaussian velocity and angular noise.
- **Sensor model**: 36-beam LiDAR with 270° FOV. Per-particle likelihood computed as the product of Gaussian beam likelihoods (implemented as sum of log-likelihoods for numerical stability).
- **Resampling**: Low-variance (systematic) resampling triggered when effective particle count drops below 50% of total.
- **Kidnapping recovery**: At the kidnap step, all particles are redistributed uniformly across free space. For the next 100 steps, 30% of particles per step are replaced via **sensor-guided injection** to steer the filter toward the correct location.

### Augmented MCL

Extends the basic filter with adaptive injection (Thrun et al., *Probabilistic Robotics*, Ch. 8.3.4):

- Tracks **short-term** (`w_fast`) and **long-term** (`w_slow`) exponential averages of observation quality.
- Injection rate: `p = max(0, 1 − w_fast / w_slow)`, clamped to [5%, 30%].
- When observations suddenly degrade (kidnapping), `w_fast` drops below `w_slow`, automatically triggering elevated particle injection — **no manual detection or reset needed**.
- Uses **sensor-guided injection** when `p_adaptive > 5%` (recovery mode); switches to random injection at the 5% floor (normal tracking) to avoid false re-localization.

### Sensor-Guided Injection

The key technique enabling reliable recovery. Instead of injecting particles at purely random locations:

1. **Generate candidates**: Sample ~3,000 random poses across free space.
2. **Coarse scoring**: Evaluate each candidate with a coarse likelihood every 4th beam (9 beams), relaxed std (σ = 0.4). This creates a wide acceptance region around sensor-consistent locations.
3. **Proportional sampling**: Draw the required number of particles from candidates, weighted by their coarse scores.

This produces particles near the true pose far more reliably than random injection, while keeping computational cost bounded (candidate pool capped at 3,000).

## Project Structure

```
stats_project/
├── main.py                        # Entry point — launches the GUI
├── requirements.txt               # Python dependencies
├── pyproject.toml                 # Project metadata
├── README.md
│
├── src/                           # Core library
│   ├── __init__.py
│   ├── models.py                  # Pose, Control, SensorReading, GridMap
│   ├── motion_model.py            # Unicycle motion model with noise
│   ├── sensor_model.py            # LiDAR simulation, likelihood, sensor-guided poses
│   ├── particle_filter.py         # ParticleFilter and AugmentedMCL classes
│   └── simulation.py              # Simulation loop with kidnapping logic
│
├── simulations/                   # Visualization and experiments
│   ├── __init__.py
│   ├── gui.py                     # Interactive matplotlib GUI
│   ├── animate.py                 # CLI animation and comparison tool
│   └── run_experiment.py          # Batch experiment runner
│
├── tests/                         # Unit tests
│   ├── __init__.py
│   ├── test_models.py             # Map and model tests
│   ├── test_motion_sensor.py      # Motion and sensor model tests
│   ├── test_particle_filter.py    # Filter convergence and injection tests
│   └── test_gui.py                # GUI instantiation and widget tests
│
└── results/                       # Output directory for saved animations/plots
```

## Setup

### Prerequisites

- **Python 3.11** or higher
- **pip** or **uv** package manager

### Installation

1. **Clone the repository**:

```bash
git clone https://github.com/Dawoodsarfraz/stats_project.git
cd stats_project
```

2. **Create a virtual environment** (recommended):

```bash
python -m venv .venv
source .venv/bin/activate        # macOS / Linux
# .venv\Scripts\activate         # Windows
```

3. **Install dependencies**:

```bash
pip install -r requirements.txt
```

Or using uv:

```bash
uv sync
```

The only dependencies are:

| Package | Version | Purpose |
|---------|---------|---------|
| numpy | ≥ 1.26 | Numerical computation, vectorized raycasting |
| matplotlib | ≥ 3.8 | Visualization, GUI widgets, animation |
| pytest | ≥ 8.0 | Testing |

### Verify Installation

```bash
python -m pytest tests/ -v
```

All 16 tests should pass.

## Usage

### Interactive GUI

The primary interface. Launch with:

```bash
python main.py
```

**Controls:**

| Control | Description |
|---------|-------------|
| **Map** | Choose `symmetric` or `corridor` environment |
| **Algorithm** | `Basic PF` or `Augmented MCL` |
| **Particles** | Number of particles (100–5000, default 800) |
| **Steps** | Simulation length (50–500, default 300) |
| **Kidnap at** | Step at which kidnapping occurs (default 90) |
| **Speed** | Animation speed in ms per frame (default 80) |
| **Known start** | Whether the robot knows its initial pose |
| **Set Start** | Click on the map to place the starting position |
| **Set Kidnap** | Click on the map to place the kidnapping destination |
| **Start** | Run the simulation and animate results |
| **Pause / Resume** | Pause or resume the running animation |
| **Reset** | Clear everything and return to initial state |

The left panel shows the map with particles (color-coded by weight), the true trajectory (green), and the estimated trajectory (red). The right panel shows position error over time and the current injection rate for Augmented MCL.

### Command-Line Animation

For quick visualizations without the GUI:

```bash
# Basic particle filter animation
python simulations/animate.py --map symmetric --particles 800 --steps 180

# Augmented MCL
python simulations/animate.py --map symmetric --augmented --particles 800

# Side-by-side comparison
python simulations/animate.py --compare --map symmetric --particles 800

# Save to GIF
python simulations/animate.py --save results/animation.gif
python simulations/animate.py --compare --save results/comparison.gif
```

### Batch Experiments

Run simulations and view results as static plots:

```bash
# Basic PF on symmetric map
python simulations/run_experiment.py --map symmetric --particles 800

# Augmented MCL on corridor map
python simulations/run_experiment.py --map corridor --augmented --particles 2000

# Comparison mode
python simulations/run_experiment.py --compare --map symmetric
```

## Configuration

Key simulation parameters in `src/simulation.py`:

| Parameter | Value | Description |
|-----------|-------|-------------|
| `dt` | 0.1 | Time step (seconds) |
| `linear velocity` | 0.35 | Robot forward speed |
| `angular velocity` | 0.15 | Continuous turning rate |
| `num_beams` | 36 | LiDAR beams per scan |
| `max_range` | 5.0 | Maximum sensor range (meters) |
| `range_std` | 0.12 | Sensor noise standard deviation |
| `FOV` | 270° | LiDAR field of view |
| `recovery_window` | 100 | Steps of elevated injection after kidnapping (Basic PF) |
| `injection_rate` | 30% | Injection fraction during recovery (Basic PF) |

Augmented MCL parameters in `src/particle_filter.py`:

| Parameter | Value | Description |
|-----------|-------|-------------|
| `alpha_slow` | 0.005 | Long-term average decay rate |
| `alpha_fast` | 0.10 | Short-term average decay rate |
| `floor` | 5% | Minimum injection rate (always exploring) |
| `ceiling` | 30% | Maximum injection rate |

## Testing

Run the full test suite:

```bash
python -m pytest tests/ -v
```

Tests cover:

- **Models**: Map generation, free-space sampling, boundary detection
- **Motion & Sensor**: Deterministic motion, LiDAR beam dimensions
- **Particle Filter**: Weight normalization, update stability, Augmented MCL injection behavior (low during tracking, high on mismatch)
- **GUI**: Widget defaults, reset behavior, click modes, text parsing

## Results

Recovery success rates across particle counts (symmetric map, 10 random seeds, 300 steps, kidnapping at step 90, threshold < 3.0m):

| Algorithm | 400p | 800p | 2000p | 3000p |
|-----------|------|------|-------|-------|
| **Basic PF** | 9/10 | 10/10 | 10/10 | 10/10 |
| **Augmented MCL** | 10/10 | 10/10 | 10/10 | 10/10 |

Augmented MCL achieves perfect recovery even at low particle counts due to its adaptive injection mechanism. Basic PF requires at least 800 particles for consistent recovery.

## Technical Details

### Likelihood Function

The per-particle likelihood is computed as the **product of Gaussian beam likelihoods** (implemented as sum of log-likelihoods):

```
log L(particle) = Σ_beams [ -0.5 × ((predicted - observed) / σ)² ]
```

With 36 beams and σ = 0.15, this creates extremely sharp discrimination — a particle must match nearly all beams simultaneously to receive significant weight. This is excellent for precise tracking but makes random recovery difficult, motivating sensor-guided injection.

### Vectorized Raycasting

All raycasting is fully vectorized: `_batch_raycast()` computes ranges for all particles × all beams in a single call using NumPy broadcasting. Each ray is marched through the occupancy grid at half-resolution steps until hitting an obstacle or reaching max range.

### Observation Quality (Augmented MCL)

Instead of using normalized particle weights (which are uniform after resampling), observation quality is computed from the **best particle by raw likelihood**:

```
quality = mean per-beam Gaussian likelihood of best particle
```

This provides an absolute metric (0–1) that genuinely drops when no particle matches the sensor reading, enabling reliable kidnapping detection.

---

**References:**

- Thrun, S., Burgard, W., & Fox, D. (2005). *Probabilistic Robotics*. MIT Press. Chapter 8: Mobile Robot Localization.
