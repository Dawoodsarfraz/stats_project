"""Animated visualization of the particle filter during a kidnapping scenario.

Usage:
    python simulations/animate.py --map symmetric --particles 500 --steps 180
    python simulations/animate.py --map symmetric --augmented
    python simulations/animate.py --compare --save results/comparison.gif
    python simulations/animate.py --save results/animation.gif
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation

from src.models import GridMap
from src.simulation import run_simulation


def build_animation(map_: GridMap, trace, kidnapping_step: int | None,
                    interval: int = 80, show_injection_rate: bool = False):
    fig, (ax_map, ax_err) = plt.subplots(1, 2, figsize=(13, 5.5),
                                          gridspec_kw={"width_ratios": [1.3, 1]})

    # --- left panel: map, particles, trajectory ---
    extent = (0, map_.width, 0, map_.height)
    ax_map.imshow(map_.occupied, origin="lower", extent=extent,
                  cmap="gray_r", alpha=0.35)
    ax_map.set_aspect("equal")
    title = "Augmented MCL" if show_injection_rate else "Particle Filter Localization"
    ax_map.set_title(title)

    # Artists that get updated each frame
    particles_sc = ax_map.scatter([], [], s=3, alpha=0.4, c=[], cmap="plasma",
                                  vmin=0, vmax=1, label="Particles")
    true_line, = ax_map.plot([], [], color="black", lw=1.5, label="True path")
    est_line, = ax_map.plot([], [], color="tab:orange", lw=1.5, label="Estimated")
    true_dot, = ax_map.plot([], [], "ko", ms=7)
    est_dot, = ax_map.plot([], [], "o", color="tab:orange", ms=7)
    kidnap_marker = ax_map.scatter([], [], marker="x", color="red", s=100,
                                   zorder=5, label="Kidnap")
    step_text = ax_map.text(0.02, 0.97, "", transform=ax_map.transAxes,
                            fontsize=10, va="top",
                            bbox=dict(boxstyle="round", fc="white", alpha=0.8))

    ax_map.legend(loc="lower right", fontsize=7)

    # --- right panel: error over time ---
    ax_err.set_xlim(0, len(trace))
    max_err = max(r.position_error for r in trace) * 1.15
    ax_err.set_ylim(0, max(max_err, 1.5))
    ax_err.set_xlabel("Time step")
    ax_err.set_ylabel("Position error (m)", color="tab:blue")
    ax_err.set_title("Tracking Error")
    ax_err.axhline(1.0, color="gray", ls="--", lw=0.8, label="1 m threshold")
    if kidnapping_step is not None and kidnapping_step < len(trace):
        ax_err.axvline(kidnapping_step, color="red", ls="--", lw=0.8,
                       label="Kidnap")
    err_line, = ax_err.plot([], [], color="tab:blue", lw=1.5, label="Error")

    # --- injection rate on secondary axis (augmented MCL only) ---
    inj_line = None
    ax_inj = None
    if show_injection_rate:
        ax_inj = ax_err.twinx()
        ax_inj.set_ylabel("Injection rate", color="tab:green")
        ax_inj.set_ylim(0, 1.05)
        ax_inj.tick_params(axis="y", labelcolor="tab:green")
        inj_line, = ax_inj.plot([], [], color="tab:green", lw=1.2,
                                alpha=0.8, label="Injection rate")
        lines_err, labels_err = ax_err.get_legend_handles_labels()
        lines_inj, labels_inj = ax_inj.get_legend_handles_labels()
        ax_err.legend(lines_err + lines_inj, labels_err + labels_inj,
                      loc="upper right", fontsize=7)
    else:
        ax_err.legend(loc="upper right", fontsize=8)

    fig.tight_layout()

    # Pre-compute arrays for speed
    true_xs = [r.true_pose.x for r in trace]
    true_ys = [r.true_pose.y for r in trace]
    est_xs = [r.estimated_pose[0] for r in trace]
    est_ys = [r.estimated_pose[1] for r in trace]
    errors = [r.position_error for r in trace]
    inj_rates = [r.injection_rate for r in trace]

    artists = [particles_sc, true_line, est_line, true_dot, est_dot,
               kidnap_marker, step_text, err_line]
    if inj_line is not None:
        artists.append(inj_line)

    def init():
        return tuple(artists)

    def update(frame):
        step = trace[frame]

        # Particles
        if step.particle_poses is not None:
            particles_sc.set_offsets(step.particle_poses[:, :2])
            w = step.particle_weights
            w_norm = w / (w.max() + 1e-300)
            particles_sc.set_array(w_norm)
        else:
            particles_sc.set_offsets(np.empty((0, 2)))

        # Trajectory up to current frame
        true_line.set_data(true_xs[:frame + 1], true_ys[:frame + 1])
        est_line.set_data(est_xs[:frame + 1], est_ys[:frame + 1])

        # Current position dots
        true_dot.set_data([true_xs[frame]], [true_ys[frame]])
        est_dot.set_data([est_xs[frame]], [est_ys[frame]])

        # Kidnap marker
        if kidnapping_step is not None and frame >= kidnapping_step and kidnapping_step < len(trace):
            kidnap_marker.set_offsets([[true_xs[kidnapping_step],
                                        true_ys[kidnapping_step]]])
        else:
            kidnap_marker.set_offsets(np.empty((0, 2)))

        # Step label
        label = f"Step {frame}"
        if kidnapping_step is not None and frame == kidnapping_step:
            label += "  — KIDNAPPED!"
        step_text.set_text(label)

        # Error plot
        err_line.set_data(range(frame + 1), errors[:frame + 1])

        # Injection rate plot
        if inj_line is not None:
            inj_line.set_data(range(frame + 1), inj_rates[:frame + 1])

        return tuple(artists)

    anim = FuncAnimation(fig, update, frames=len(trace), init_func=init,
                         interval=interval, blit=True, repeat=True)
    return fig, anim


def _setup_map_panel(ax, map_: GridMap, title: str):
    """Draw the static map background on a given axes."""
    extent = (0, map_.width, 0, map_.height)
    ax.imshow(map_.occupied, origin="lower", extent=extent,
              cmap="gray_r", alpha=0.35)
    ax.set_aspect("equal")
    ax.set_title(title, fontsize=10)


def _create_map_artists(ax):
    """Create the per-frame artists for one map panel. Returns a dict."""
    a = {}
    a["particles"] = ax.scatter([], [], s=2, alpha=0.35, c=[], cmap="plasma",
                                vmin=0, vmax=1)
    a["true_line"], = ax.plot([], [], color="black", lw=1.2, label="True")
    a["est_line"], = ax.plot([], [], color="tab:orange", lw=1.2, label="Est.")
    a["true_dot"], = ax.plot([], [], "ko", ms=5)
    a["est_dot"], = ax.plot([], [], "o", color="tab:orange", ms=5)
    a["kidnap"] = ax.scatter([], [], marker="x", color="red", s=80, zorder=5)
    a["text"] = ax.text(0.02, 0.97, "", transform=ax.transAxes, fontsize=8,
                        va="top",
                        bbox=dict(boxstyle="round", fc="white", alpha=0.8))
    ax.legend(loc="lower right", fontsize=6)
    return a


def _update_map_artists(a, trace, frame, kidnapping_step):
    """Update all artists in one map panel for a given frame."""
    step = trace[frame]
    true_xs = [r.true_pose.x for r in trace[:frame + 1]]
    true_ys = [r.true_pose.y for r in trace[:frame + 1]]
    est_xs = [r.estimated_pose[0] for r in trace[:frame + 1]]
    est_ys = [r.estimated_pose[1] for r in trace[:frame + 1]]

    if step.particle_poses is not None:
        a["particles"].set_offsets(step.particle_poses[:, :2])
        w = step.particle_weights
        a["particles"].set_array(w / (w.max() + 1e-300))
    else:
        a["particles"].set_offsets(np.empty((0, 2)))

    a["true_line"].set_data(true_xs, true_ys)
    a["est_line"].set_data(est_xs, est_ys)
    a["true_dot"].set_data([true_xs[-1]], [true_ys[-1]])
    a["est_dot"].set_data([est_xs[-1]], [est_ys[-1]])

    if kidnapping_step is not None and frame >= kidnapping_step and kidnapping_step < len(trace):
        kx = trace[kidnapping_step].true_pose.x
        ky = trace[kidnapping_step].true_pose.y
        a["kidnap"].set_offsets([[kx, ky]])
    else:
        a["kidnap"].set_offsets(np.empty((0, 2)))

    label = f"Step {frame}"
    if kidnapping_step is not None and frame == kidnapping_step:
        label += " — KIDNAPPED!"
    a["text"].set_text(label)


def build_comparison_animation(map_: GridMap, trace_basic, trace_augmented,
                               kidnapping_step: int | None,
                               interval: int = 80):
    """Side-by-side animation: Basic PF (left) vs Augmented MCL (right)."""
    fig = plt.figure(figsize=(15, 7), layout="constrained")
    gs = fig.add_gridspec(2, 2, height_ratios=[2, 1], hspace=0.15, wspace=0.15)

    ax_pf = fig.add_subplot(gs[0, 0])
    ax_aug = fig.add_subplot(gs[0, 1])
    ax_err = fig.add_subplot(gs[1, :])

    # --- top panels: maps ---
    _setup_map_panel(ax_pf, map_, "Basic Particle Filter")
    _setup_map_panel(ax_aug, map_, "Augmented MCL")
    a_pf = _create_map_artists(ax_pf)
    a_aug = _create_map_artists(ax_aug)

    # --- bottom panel: error comparison + injection rate ---
    n_frames = len(trace_basic)
    max_err = max(
        max(r.position_error for r in trace_basic),
        max(r.position_error for r in trace_augmented),
    ) * 1.15
    ax_err.set_xlim(0, n_frames)
    ax_err.set_ylim(0, max(max_err, 1.5))
    ax_err.set_xlabel("Time step")
    ax_err.set_ylabel("Position error (m)")
    ax_err.set_title("Error Comparison")
    ax_err.axhline(1.0, color="gray", ls="--", lw=0.8)
    if kidnapping_step is not None and kidnapping_step < n_frames:
        ax_err.axvline(kidnapping_step, color="red", ls="--", lw=0.8,
                       label="Kidnap")

    err_pf_line, = ax_err.plot([], [], color="tab:blue", lw=1.5,
                               label="Basic PF error")
    err_aug_line, = ax_err.plot([], [], color="tab:orange", lw=1.5,
                                label="Augmented MCL error")

    ax_inj = ax_err.twinx()
    ax_inj.set_ylabel("Injection rate", color="tab:green")
    ax_inj.set_ylim(0, 1.05)
    ax_inj.tick_params(axis="y", labelcolor="tab:green")
    inj_line, = ax_inj.plot([], [], color="tab:green", lw=1.0, alpha=0.7,
                            label="Injection rate")

    lines_e, labels_e = ax_err.get_legend_handles_labels()
    lines_i, labels_i = ax_inj.get_legend_handles_labels()
    ax_err.legend(lines_e + lines_i, labels_e + labels_i,
                  loc="upper right", fontsize=7)

    # Pre-compute error / injection arrays.
    errors_pf = [r.position_error for r in trace_basic]
    errors_aug = [r.position_error for r in trace_augmented]
    inj_rates = [r.injection_rate for r in trace_augmented]

    # Collect all animated artists.
    all_artists = (list(a_pf.values()) + list(a_aug.values()) +
                   [err_pf_line, err_aug_line, inj_line])

    def init():
        return tuple(all_artists)

    def update(frame):
        _update_map_artists(a_pf, trace_basic, frame, kidnapping_step)
        _update_map_artists(a_aug, trace_augmented, frame, kidnapping_step)

        err_pf_line.set_data(range(frame + 1), errors_pf[:frame + 1])
        err_aug_line.set_data(range(frame + 1), errors_aug[:frame + 1])
        inj_line.set_data(range(frame + 1), inj_rates[:frame + 1])

        return tuple(all_artists)

    anim = FuncAnimation(fig, update, frames=n_frames, init_func=init,
                         interval=interval, blit=True, repeat=True)
    return fig, anim


def main():
    parser = argparse.ArgumentParser(
        description="Animate particle filter localization with kidnapping")
    parser.add_argument("--map", choices=("symmetric", "corridor"),
                        default="symmetric")
    parser.add_argument("--particles", type=int, default=500)
    parser.add_argument("--steps", type=int, default=180)
    parser.add_argument("--kidnapping", type=int, default=90)
    parser.add_argument("--no-known-start", action="store_true")
    parser.add_argument("--augmented", action="store_true",
                        help="Use Augmented MCL instead of basic particle filter")
    parser.add_argument("--compare", action="store_true",
                        help="Side-by-side: Basic PF vs Augmented MCL")
    parser.add_argument("--speed", type=int, default=80,
                        help="Milliseconds per frame (lower = faster)")
    parser.add_argument("--save", default=None,
                        help="Save animation to file (e.g. results/animation.gif)")
    args = parser.parse_args()

    map_ = GridMap.corridor() if args.map == "corridor" else GridMap.symmetric()

    sim_kwargs = dict(
        num_particles=args.particles, steps=args.steps,
        kidnapping_step=args.kidnapping,
        known_initial_pose=not args.no_known_start,
        save_particles=True,
    )

    if args.compare:
        print(f"Running Basic PF: {args.particles} particles, {args.steps} "
              f"steps, kidnap at {args.kidnapping}, map={args.map} ...")
        _, trace_basic = run_simulation(map_, **sim_kwargs,
                                        use_augmented_mcl=False)
        print("Running Augmented MCL (same scenario) ...")
        _, trace_aug = run_simulation(map_, **sim_kwargs,
                                      use_augmented_mcl=True)
        print("Building comparison animation ...")
        fig, anim = build_comparison_animation(
            map_, trace_basic, trace_aug, args.kidnapping,
            interval=args.speed)
    else:
        algo = "Augmented MCL" if args.augmented else "Basic PF"
        print(f"Running simulation: {algo}, {args.particles} particles, "
              f"{args.steps} steps, kidnap at step {args.kidnapping}, "
              f"map={args.map} ...")
        _, trace = run_simulation(map_, **sim_kwargs,
                                  use_augmented_mcl=args.augmented)
        print("Building animation ...")
        fig, anim = build_animation(map_, trace, args.kidnapping,
                                    interval=args.speed,
                                    show_injection_rate=args.augmented)

    if args.save:
        print(f"Saving to {args.save} ...")
        anim.save(args.save, writer="pillow", fps=max(1, 1000 // args.speed))
        print(f"Saved animation to {args.save}")
    else:
        plt.show()


if __name__ == "__main__":
    main()
