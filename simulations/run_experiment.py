import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import matplotlib.pyplot as plt

from src.models import GridMap
from src.simulation import run_simulation


def main():
    parser = argparse.ArgumentParser(description="Run a 2D particle-filter localization experiment")
    parser.add_argument("--map", choices=("symmetric", "corridor"),
                        default="symmetric")
    parser.add_argument("--particles", type=int, default=800)
    parser.add_argument("--steps", type=int, default=180)
    parser.add_argument("--kidnapping", type=int, default=90)
    parser.add_argument("--no-known-start", action="store_true")
    parser.add_argument("--save", default="results/localization.png")
    parser.add_argument("--animate", action="store_true",
                        help="Show animated visualization instead of static plot")
    parser.add_argument("--save-animation", default=None,
                        help="Save animation to file (e.g. results/animation.gif)")
    parser.add_argument("--augmented", action="store_true",
                        help="Use Augmented MCL instead of basic particle filter")
    parser.add_argument("--compare", action="store_true",
                        help="Side-by-side animated comparison: Basic PF vs Augmented MCL")
    args = parser.parse_args()

    map_ = GridMap.corridor() if args.map == "corridor" else GridMap.symmetric()

    sim_kwargs = dict(
        num_particles=args.particles, steps=args.steps,
        kidnapping_step=args.kidnapping,
        known_initial_pose=not args.no_known_start,
    )

    if args.compare:
        from simulations.animate import build_comparison_animation
        _, trace_basic = run_simulation(map_, **sim_kwargs,
                                        save_particles=True,
                                        use_augmented_mcl=False)
        _, trace_aug = run_simulation(map_, **sim_kwargs,
                                      save_particles=True,
                                      use_augmented_mcl=True)
        fig, anim = build_comparison_animation(
            map_, trace_basic, trace_aug, args.kidnapping)
        if args.save_animation:
            anim.save(args.save_animation, writer="pillow", fps=12)
            print(f"Saved animation to {args.save_animation}")
        else:
            plt.show()
        return

    if args.animate or args.save_animation:
        from simulations.animate import build_animation
        _, trace = run_simulation(map_, **sim_kwargs,
                                  save_particles=True,
                                  use_augmented_mcl=args.augmented)
        fig, anim = build_animation(map_, trace, args.kidnapping,
                                    show_injection_rate=args.augmented)
        if args.save_animation:
            anim.save(args.save_animation, writer="pillow", fps=12)
            print(f"Saved animation to {args.save_animation}")
        else:
            plt.show()
        return

    pf, trace = run_simulation(map_, **sim_kwargs,
                               use_augmented_mcl=args.augmented)

    true_x = [r.true_pose.x for r in trace]
    true_y = [r.true_pose.y for r in trace]
    est_x = [r.estimated_pose[0] for r in trace]
    est_y = [r.estimated_pose[1] for r in trace]
    errors = [r.position_error for r in trace]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    extent = (0, map_.width, 0, map_.height)
    ax1.imshow(map_.occupied, origin="lower", extent=extent, cmap="gray_r", alpha=0.35)
    ax1.plot(true_x, true_y, label="True pose", color="black")
    ax1.plot(est_x, est_y, label="Estimated pose", color="tab:orange")
    ax1.scatter([true_x[0]], [true_y[0]], marker="o", color="green", label="Start")
    if args.kidnapping is not None and args.kidnapping < len(trace):
        ax1.scatter([true_x[args.kidnapping]], [true_y[args.kidnapping]],
                    marker="x", color="red", s=80, label="Kidnapping")
    ax1.set_aspect("equal")
    ax1.legend()
    ax1.set_title("Trajectory and localization")

    ax2.plot(errors)
    ax2.axhline(1.0, color="gray", linestyle="--", label="1 m threshold")
    if args.kidnapping is not None:
        ax2.axvline(args.kidnapping, color="red", linestyle="--", label="Kidnapping")
    ax2.set_xlabel("Time step")
    ax2.set_ylabel("Position error (m)")
    ax2.set_title("Tracking error")
    ax2.legend()

    fig.tight_layout()
    fig.savefig(args.save, dpi=160)
    print(f"Mean error: {sum(errors) / len(errors):.3f} m")
    print(f"Final error: {errors[-1]:.3f} m")
    print(f"Saved plot to {args.save}")


if __name__ == "__main__":
    main()
