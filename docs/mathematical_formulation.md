# Mathematical Formulation Particle Filter Localization

This document presents the complete mathematical framework behind both localization algorithms: the **Basic Particle Filter** and **Augmented Monte Carlo Localization (MCL)**. It covers the motion model, sensor model, weight update, resampling, and the sensor-guided injection technique used for kidnapping recovery.

---

## 1. State and Notation

| Symbol | Meaning |
|--------|---------|
| $x_t = (x, y, \theta)$ | Robot pose at time $t$ (position + heading) |
| $u_t = (v, \omega)$ | Control input: linear velocity $v$, angular velocity $\omega$ |
| $z_t = \{r_1, r_2, \dots, r_B\}$ | Sensor reading: $B$ range measurements from LiDAR |
| $m$ | Occupancy grid map (known, static) |
| $N$ | Number of particles |
| $x_t^{(i)}$ | Pose of particle $i$ at time $t$ |
| $w_t^{(i)}$ | Weight of particle $i$ at time $t$ |
| $\Delta t$ | Time step (0.1 s) |

The goal of localization is to estimate the **posterior belief** over the robot's pose:

$$\text{Bel}(x_t) = p(x_t \mid z_{1:t}, u_{1:t}, m)$$

The particle filter approximates this belief with a weighted set of samples:

$$\text{Bel}(x_t) \approx \{(x_t^{(i)}, w_t^{(i)})\}_{i=1}^{N}$$

---

## 2. Motion Model (Prediction Step)

We use the **velocity-based unicycle model** with additive Gaussian noise.

### 2.1 Noisy Control

Given a commanded control $u_t = (v, \omega)$, the actual velocities are:

$$\hat{v} = v + \epsilon_v, \quad \epsilon_v \sim \mathcal{N}(0, \sigma_v^2)$$

$$\hat{\omega} = \omega + \epsilon_\omega, \quad \epsilon_\omega \sim \mathcal{N}(0, \sigma_\omega^2)$$

Default noise parameters: $\sigma_v = 0.025$, $\sigma_\omega = 0.02$.

### 2.2 Pose Update

The new heading is computed first:

$$\theta' = \theta + \hat{\omega} \cdot \Delta t$$

**Case 1** — Non-zero angular velocity ($|\hat{\omega}| \geq 10^{-6}$):

$$x' = x + \frac{\hat{v}}{\hat{\omega}} \left[\sin(\theta') - \sin(\theta)\right]$$

$$y' = y + \frac{\hat{v}}{\hat{\omega}} \left[-\cos(\theta') + \cos(\theta)\right]$$

**Case 2** — Nearly straight-line motion ($|\hat{\omega}| < 10^{-6}$):

$$x' = x + \hat{v} \cos(\theta') \cdot \Delta t$$

$$y' = y + \hat{v} \sin(\theta') \cdot \Delta t$$

A final heading perturbation is applied:

$$\theta'' = \theta' + \epsilon_\theta, \quad \epsilon_\theta \sim \mathcal{N}(0, \sigma_\theta^2)$$

with $\sigma_\theta = 0.015$.

The predicted pose is $x_{t+1}^{(i)} = (x', y', \theta'')$, subject to collision checking against the map.

### 2.3 Collision Handling

For each particle, the straight-line path from $(x, y)$ to $(x', y')$ is checked for obstacle intersection. The path is sampled at intervals of half the map resolution:

$$n_{\text{checks}} = \max\left(2, \left\lfloor \frac{\|(x', y') - (x, y)\|}{0.5 \cdot r_{\text{map}}} \right\rfloor\right)$$

If any sample point along $t \in (0, 1]$ lies on an occupied cell, the position is reverted to $(x, y)$ while keeping the new heading.

---

## 3. Sensor Model (LiDAR)

### 3.1 Simulated LiDAR

The robot carries a **270-degree field-of-view LiDAR** with $B = 36$ beams, evenly spaced:

$$\alpha_k = -\frac{\text{FOV}}{2} + k \cdot \frac{\text{FOV}}{B}, \quad k = 0, 1, \dots, B-1$$

where FOV $= \frac{3\pi}{2}$ (270 degrees).

Each beam is cast from the robot's pose at global angle $\theta + \alpha_k$. The ray is marched through the occupancy grid at steps of $0.5 \cdot r_{\text{map}}$ until it hits an occupied cell or reaches the maximum range $r_{\max} = 5.0$ m.

The observed range includes Gaussian noise:

$$z_k = \hat{r}_k + \epsilon_r, \quad \epsilon_r \sim \mathcal{N}(0, \sigma_r^2)$$

with $\sigma_r = 0.12$ m, clamped to $[0, r_{\max}]$.

### 3.2 Vectorized Raycasting

For efficiency, raycasting is fully vectorized across all $N$ particles and all $B$ beams simultaneously. For each step distance $d = s \cdot 0.5 \cdot r_{\text{map}}$:

$$x_{i,k} = x^{(i)} + d \cos(\theta^{(i)} + \alpha_k)$$

$$y_{i,k} = y^{(i)} + d \sin(\theta^{(i)} + \alpha_k)$$

Grid occupancy is checked in batch using integer indexing into the occupancy array.

---

## 4. Weight Update (Measurement Step)

### 4.1 Per-Beam Likelihood

For particle $i$ and beam $k$, the predicted range $\hat{r}_{i,k}$ is obtained by raycasting from the particle's pose. The per-beam log-likelihood under a Gaussian model is:

$$\ell_{i,k} = -\frac{1}{2}\left(\frac{\hat{r}_{i,k} - z_k}{\sigma}\right)^2$$

where $\sigma = 0.15$ m (slightly wider than the sensor noise to account for map discretization).

### 4.2 Total Log-Likelihood

The total log-likelihood for particle $i$ is the **sum across all beams** (equivalent to the product of per-beam likelihoods):

$$\log L_i = \sum_{k=1}^{B} \ell_{i,k} = -\frac{1}{2\sigma^2} \sum_{k=1}^{B} (\hat{r}_{i,k} - z_k)^2$$

### 4.3 Numerical Stability

To prevent underflow, the log-likelihoods are shifted by the maximum:

$$\log \tilde{L}_i = \log L_i - \max_j(\log L_j)$$

$$L_i = \exp(\log \tilde{L}_i), \quad \text{clipped to } [10^{-300}, 1.0]$$

### 4.4 Weight Update Rule

Weights are updated multiplicatively and then normalized:

$$w_t^{(i)} = w_{t-1}^{(i)} \cdot L_i$$

$$\bar{w}_t^{(i)} = \frac{w_t^{(i)}}{\sum_{j=1}^{N} w_t^{(j)}}$$

If the total weight is zero or non-finite (all particles have negligible likelihood), weights are reset to uniform: $\bar{w}_t^{(i)} = 1/N$.

---

## 5. Resampling

### 5.1 Effective Sample Size

The effective number of particles measures weight concentration:

$$N_{\text{eff}} = \frac{1}{\sum_{i=1}^{N} \left(\bar{w}_t^{(i)}\right)^2}$$

Resampling is triggered when $N_{\text{eff}} < 0.5 \cdot N$.

### 5.2 Low-Variance (Systematic) Resampling

This method ensures proportional representation with minimal variance:

1. Draw a single random number $r \sim \text{Uniform}(0, 1/N)$
2. Compute positions: $p_i = r + (i - 1) / N$ for $i = 1, \dots, N$
3. Build the cumulative distribution: $C_j = \sum_{k=1}^{j} \bar{w}_t^{(k)}$
4. For each $p_i$, select the particle index $j$ such that $C_{j-1} < p_i \leq C_j$
5. Replace the particle set with the selected particles
6. Reset all weights: $\bar{w}_t^{(i)} = 1/N$

This ensures that a particle with weight $\bar{w} = k/N$ is selected approximately $k$ times.

---

## 6. Particle Injection

### 6.1 Random Injection

A fraction $f$ of particles are replaced each step by sampling uniformly from free space:

$$x^{(i)} \sim \text{Uniform}(\text{free cells}), \quad w^{(i)} = 1/N$$

This prevents the filter from losing diversity but is inefficient for recovery because the likelihood function is so sharp that random poses almost never match.

### 6.2 Sensor-Guided Injection

The key improvement for kidnapping recovery. Instead of random placement:

**Step 1 Generate candidates**: Draw $M$ random poses from free space ($M = \min(30n, 3000)$ where $n$ is the number of particles to inject):

$$c_j = (x_j, y_j, \theta_j) \sim \text{Uniform}(\text{free cells}), \quad j = 1, \dots, M$$

**Step 2 Coarse scoring**: Evaluate each candidate using a **coarse likelihood** with a subset of beams (every 4th beam, $B_c = 9$) and a relaxed standard deviation ($\sigma_c = 0.4$):

$$\log S_j = \sum_{k \in \text{coarse}} -\frac{1}{2}\left(\frac{\hat{r}_{j,k} - z_k}{\sigma_c}\right)^2$$

The coarse likelihood has a much wider acceptance region than the full likelihood a candidate within ~1 meter of the true pose gets meaningful score, versus ~0.1 meters for the full 36-beam likelihood.

**Step 3 — Proportional sampling**: Convert scores to probabilities and sample:

$$\tilde{S}_j = \exp(\log S_j - \max_k \log S_k)$$

$$P_j = \frac{\tilde{S}_j}{\sum_{k=1}^{M} \tilde{S}_k}$$

Draw $n$ indices from $\{1, \dots, M\}$ with probabilities $P_j$ (with replacement). The selected candidate poses replace the chosen particles, with weights reset to $1/N$.

---

## 7. Basic Particle Filter Complete Algorithm

At each time step $t$:

```
BASIC PARTICLE FILTER(particles, control, sensor_reading):

  1. PREDICT — For each particle i = 1, ..., N:
     x_t^(i) ~ p(x_t | x_{t-1}^(i), u_t)       [Section 2]

  2. UPDATE — Compute likelihoods:
     L_i = p(z_t | x_t^(i), m)                    [Section 4]
     w_t^(i) = w_{t-1}^(i) * L_i
     Normalize: w_t^(i) /= Σ w_t^(j)

  3. INJECT — Replace fraction f of particles:
     If in recovery window (100 steps after kidnapping):
       f = 0.30, use sensor-guided injection       [Section 6.2]
     Else:
       f = 0.05, use random injection              [Section 6.1]
     Select f*N random indices → replace with new poses
     Normalize weights

  4. RESAMPLE — If N_eff < 0.5 * N:
     Low-variance resampling                       [Section 5.2]

  5. ESTIMATE — Weighted mean pose:
     x̂ = Σ w^(i) * x^(i)
     ŷ = Σ w^(i) * y^(i)
     θ̂ = atan2(Σ w^(i) sin(θ^(i)), Σ w^(i) cos(θ^(i)))

  Return N_eff
```

**Kidnapping handling**: At the kidnap step, all particles are redistributed uniformly across free space. The simulation sets the recovery flag for the next 100 steps, during which 30% sensor-guided injection actively steers particles toward the correct location.

---

## 8. Augmented MCL Complete Algorithm

Augmented MCL replaces manual kidnapping detection with automatic detection using exponential averages.

### 8.1 Observation Quality

Rather than using normalized particle weights (which are $1/N$ after resampling and therefore uninformative), we compute an **absolute quality metric**:

1. Find the best particle by raw likelihood: $i^* = \arg\max_i L_i$
2. Raycast from $x^{(i^*)}$ to get predicted ranges $\hat{r}_{i^*,k}$
3. Compute per-beam Gaussian likelihoods:

$$q_k = \exp\left(-\frac{1}{2}\left(\frac{|\hat{r}_{i^*,k} - z_k|}{0.15}\right)^2\right)$$

4. Average across beams:

$$w_{\text{avg}} = \frac{1}{B}\sum_{k=1}^{B} q_k$$

This yields a value in $(0, 1)$ that **genuinely drops** when the best particle doesn't match the sensor reading.

### 8.2 Exponential Averages

Two exponential moving averages track observation quality over different timescales:

**Long-term** (slow, $\alpha_s = 0.005$):

$$w_{\text{slow}} \leftarrow w_{\text{slow}} + \alpha_s \cdot (w_{\text{avg}} - w_{\text{slow}})$$

**Short-term** (fast, $\alpha_f = 0.10$):

$$w_{\text{fast}} \leftarrow w_{\text{fast}} + \alpha_f \cdot (w_{\text{avg}} - w_{\text{fast}})$$

Both are initialized to $w_{\text{avg}}$ on the first step.

$w_{\text{slow}}$ captures the long-run average observation quality. $w_{\text{fast}}$ reacts quickly to changes. During normal tracking, both are approximately equal. After kidnapping, $w_{\text{fast}}$ drops rapidly while $w_{\text{slow}}$ remains near its previous level.

### 8.3 Adaptive Injection Rate

The injection probability is:

$$p_{\text{adaptive}} = \max\left(0, \; 1 - \frac{w_{\text{fast}}}{w_{\text{slow}} + 10^{-300}}\right)$$

Clamped to bounds:

$$p_{\text{random}} = \text{clamp}(p_{\text{adaptive}}, \; 0.05, \; 0.30)$$

| Scenario | $w_{\text{fast}}$ vs $w_{\text{slow}}$ | $p_{\text{adaptive}}$ | $p_{\text{random}}$ | Injection type |
|----------|---------------------------------------|----------------------|---------------------|----------------|
| Normal tracking | $w_{\text{fast}} \approx w_{\text{slow}}$ | $\approx 0$ | 5% (floor) | Random |
| Just kidnapped | $w_{\text{fast}} \ll w_{\text{slow}}$ | $\approx 1.0$ | 30% (ceiling) | Sensor-guided |
| Recovering | $w_{\text{fast}} < w_{\text{slow}}$ | 0.1–0.5 | 10%–30% | Sensor-guided |
| Recovered | $w_{\text{fast}} \approx w_{\text{slow}}$ | $\approx 0$ | 5% (floor) | Random |

The 5% floor ensures the filter never stops exploring, so even gradual drift or undetected kidnapping can eventually be corrected. The 30% ceiling prevents too many particles from being replaced at once.

### 8.4 Conditional Guided Injection

Sensor-guided injection uses a **coarse likelihood** (9 beams, $\sigma = 0.4$) which creates a wide acceptance basin. During normal tracking this is harmful — it can pull particles toward sensor-consistent but incorrect locations. Therefore:

- When $p_{\text{adaptive}} > 0.05$ (recovery mode): use **sensor-guided** injection
- When $p_{\text{adaptive}} \leq 0.05$ (normal tracking): use **random** injection

This ensures the coarse likelihood is only used when the filter genuinely needs to re-localize.

### 8.5 Complete Augmented MCL Algorithm

```
AUGMENTED MCL(particles, control, sensor_reading):

  1. PREDICT — Same as Basic PF                    [Section 2]

  2. COMPUTE RAW LIKELIHOODS:
     L_i = p(z_t | x_t^(i), m)                    [Section 4]

  3. OBSERVATION QUALITY:
     w_avg = quality(best particle by L_i, z_t)    [Section 8.1]

  4. UPDATE EXPONENTIAL AVERAGES:
     w_slow += α_s * (w_avg - w_slow)              [Section 8.2]
     w_fast += α_f * (w_avg - w_fast)

  5. COMPUTE INJECTION RATE:
     p_adaptive = max(0, 1 - w_fast / w_slow)      [Section 8.3]
     p_random = clamp(p_adaptive, 0.05, 0.30)

  6. APPLY RAW WEIGHTS:
     w_t^(i) = w_{t-1}^(i) * L_i
     Normalize: w_t^(i) /= Σ w_t^(j)

  7. INJECT — Replace p_random * N particles:
     If p_adaptive > 0.05:
       Sensor-guided injection                      [Section 6.2]
     Else:
       Random injection                             [Section 6.1]
     Normalize weights

  8. RESAMPLE — If N_eff < 0.5 * N:
     Low-variance resampling                        [Section 5.2]

  9. ESTIMATE — Same as Basic PF

  Return N_eff
```

**Key difference from Basic PF**: No manual kidnapping detection is needed. The exponential averages automatically detect when observations degrade and increase injection accordingly. No particles are manually redistributed at the kidnap step.

---

## 9. Pose Estimation

The estimated pose is a weighted mean:

$$\hat{x} = \sum_{i=1}^{N} \bar{w}^{(i)} x^{(i)}, \quad \hat{y} = \sum_{i=1}^{N} \bar{w}^{(i)} y^{(i)}$$

Heading is estimated using circular mean to handle the wraparound at $\pm\pi$:

$$\hat{\theta} = \text{atan2}\left(\sum_{i=1}^{N} \bar{w}^{(i)} \sin(\theta^{(i)}), \; \sum_{i=1}^{N} \bar{w}^{(i)} \cos(\theta^{(i)})\right)$$

**Obstacle fallback**: If the weighted mean position $(\hat{x}, \hat{y})$ falls on an occupied cell, the estimate is replaced by the **highest-weight particle's pose**.

### Position Error

$$e_t = \sqrt{(\hat{x}_t - x_t^{\text{true}})^2 + (\hat{y}_t - y_t^{\text{true}})^2}$$

Recovery is considered successful if $e_T < 3.0$ m at the final step $T$.

---

## 10. Why Sensor-Guided Injection Is Necessary

### The Sharpness Problem

With $B = 36$ beams and $\sigma = 0.15$, the log-likelihood function is:

$$\log L = -\frac{1}{2 \cdot 0.15^2} \sum_{k=1}^{36} (\hat{r}_k - z_k)^2 = -\frac{1}{0.045} \|\hat{r} - z\|^2$$

A particle 0.5 meters from the true pose might have a residual of $\sim 0.3$ m per beam. The resulting log-likelihood:

$$\log L \approx -\frac{36 \cdot 0.09}{0.045} = -72$$

$$L \approx e^{-72} \approx 10^{-31}$$

This means only particles within $\sim$0.1 m of the true pose (in both position and heading) receive non-negligible likelihood. In a 12 m $\times$ 12 m map, the probability of a random particle landing in this region is roughly:

$$P(\text{near true pose}) \approx \frac{0.1 \times 0.1}{12 \times 12} \approx 7 \times 10^{-5}$$

With 800 particles and 5% random injection (40 particles), the expected number near the true pose is $\approx 0.003$ per step. Even over 100 recovery steps, only $\sim 0.3$ particles would ever land close enough — far too few for reliable convergence.

### How Sensor-Guided Injection Solves This

The coarse likelihood (9 beams, $\sigma_c = 0.4$) has a much wider acceptance:

$$\log S \approx -\frac{9 \cdot 0.09}{0.32} = -2.5$$

$$S \approx e^{-2.5} \approx 0.08$$

A particle 0.5 m away retains $\sim$8% of the maximum score, versus $10^{-31}$ under the full likelihood. This means out of 3,000 candidates, dozens will score well enough to be selected, and they will be concentrated near the correct location.

---

## 11. Summary of Differences

| Aspect | Basic PF | Augmented MCL |
|--------|----------|---------------|
| Kidnap detection | Manual (simulation knows the kidnap step) | Automatic (exponential averages) |
| Particle reset at kidnap | Full uniform redistribution | None — handled by injection |
| Injection rate (normal) | 5% random | 5% random |
| Injection rate (recovery) | 30% sensor-guided for 100 steps | 5%–30% sensor-guided, self-regulating |
| Recovery trigger | Known kidnap step | $w_{\text{fast}} < w_{\text{slow}}$ |
| Extra parameters | `recovery_window`, `injection_rate` | $\alpha_s$, $\alpha_f$ |
| Advantage | Simple, predictable | Autonomous, no prior knowledge needed |

---

**References:**

- Thrun, S., Burgard, W., & Fox, D. (2005). *Probabilistic Robotics*. MIT Press.
  - Ch. 4: Nonparametric Filters (Particle Filters)
  - Ch. 5: Robot Motion (Velocity Motion Model)
  - Ch. 6: Robot Perception (Beam Model)
  - Ch. 8.3.4: Augmented MCL
