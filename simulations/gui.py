"""Interactive GUI for particle filter localization with kidnapping.

Click on the map to place start and kidnap points before running.

Usage:
    python simulations/gui.py
    python main.py
"""
import sys
import threading
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation
from matplotlib.widgets import Button, CheckButtons, RadioButtons, TextBox

from src.models import GridMap, Pose
from src.simulation import run_simulation


class ParticleFilterGUI:
    def __init__(self):
        self.fig = plt.figure("Particle Filter Localization", figsize=(16, 9))
        self.fig.set_facecolor("#f5f5f5")

        # --- Layout with gridspec ---
        gs = self.fig.add_gridspec(
            2, 2, width_ratios=[1.4, 1], height_ratios=[1, 1],
            left=0.04, right=0.96, top=0.94, bottom=0.04,
            wspace=0.25, hspace=0.25,
        )
        self.ax_map = self.fig.add_subplot(gs[:, 0])
        self.ax_err = self.fig.add_subplot(gs[0, 1])
        self.ax_controls = self.fig.add_subplot(gs[1, 1])
        self.ax_controls.set_visible(False)

        # --- Widget axes (positioned in figure coordinates) ---
        right_left = 0.60
        label_x = right_left - 0.01
        w_input = 0.08
        h_input = 0.03

        # Text input fields
        ax_particles = self.fig.add_axes([right_left, 0.42, w_input, h_input])
        ax_steps = self.fig.add_axes([right_left, 0.37, w_input, h_input])
        ax_kidnap = self.fig.add_axes([right_left, 0.32, w_input, h_input])
        ax_speed = self.fig.add_axes([right_left, 0.27, w_input, h_input])

        self.tb_particles = TextBox(ax_particles, "Particles  ", initial="800")
        self.tb_steps = TextBox(ax_steps, "Steps  ", initial="300")
        self.tb_kidnap = TextBox(ax_kidnap, "Kidnap at  ", initial="90")
        self.tb_speed = TextBox(ax_speed, "Speed (ms)  ", initial="80")

        # Radio buttons — map
        ax_map_radio = self.fig.add_axes([right_left, 0.14, 0.12, 0.10])
        self.radio_map = RadioButtons(ax_map_radio, ["symmetric", "corridor"],
                                      active=0)
        ax_map_radio.set_title("Map", fontsize=9, fontweight="bold")
        self.radio_map.on_clicked(self._on_map_changed)

        # Radio buttons — algorithm
        ax_algo_radio = self.fig.add_axes([right_left + 0.14, 0.14, 0.12, 0.10])
        self.radio_algo = RadioButtons(ax_algo_radio, ["Basic PF", "Augmented MCL"],
                                       active=0)
        ax_algo_radio.set_title("Algorithm", fontsize=9, fontweight="bold")

        # Checkbox — known start
        ax_check = self.fig.add_axes([right_left + 0.28, 0.14, 0.08, 0.10])
        self.check_known = CheckButtons(ax_check, ["Known\nstart"], [True])

        # --- Point placement buttons ---
        pbtn_w = 0.10
        pbtn_h = 0.035
        pbtn_y = 0.08
        ax_set_start = self.fig.add_axes([right_left, pbtn_y, pbtn_w, pbtn_h])
        ax_set_kidnap = self.fig.add_axes([right_left + 0.12, pbtn_y, pbtn_w, pbtn_h])
        ax_clear_pts = self.fig.add_axes([right_left + 0.24, pbtn_y, pbtn_w, pbtn_h])

        self.btn_set_start = Button(ax_set_start, "Set Start",
                                    color="#81D4FA", hovercolor="#4FC3F7")
        self.btn_set_kidnap = Button(ax_set_kidnap, "Set Kidnap",
                                     color="#FFAB91", hovercolor="#FF8A65")
        self.btn_clear_pts = Button(ax_clear_pts, "Clear Points",
                                    color="#E0E0E0", hovercolor="#BDBDBD")

        self.btn_set_start.on_clicked(self._on_set_start)
        self.btn_set_kidnap.on_clicked(self._on_set_kidnap)
        self.btn_clear_pts.on_clicked(self._on_clear_points)

        # --- Action buttons ---
        btn_w = 0.08
        btn_h = 0.04
        btn_y = 0.03
        ax_start = self.fig.add_axes([right_left, btn_y, btn_w, btn_h])
        ax_pause = self.fig.add_axes([right_left + 0.10, btn_y, btn_w, btn_h])
        ax_reset = self.fig.add_axes([right_left + 0.20, btn_y, btn_w, btn_h])

        self.btn_start = Button(ax_start, "Start", color="#4CAF50",
                                hovercolor="#66BB6A")
        self.btn_pause = Button(ax_pause, "Pause", color="#FFC107",
                                hovercolor="#FFD54F")
        self.btn_reset = Button(ax_reset, "Reset", color="#f44336",
                                hovercolor="#ef5350")

        self.btn_start.on_clicked(self._on_start)
        self.btn_pause.on_clicked(self._on_pause)
        self.btn_reset.on_clicked(self._on_reset)

        # State
        self.anim = None
        self.trace = None
        self.map_ = None
        self.running = False
        self.paused = False
        self._sim_thread = None
        self._sim_result = None
        self._poll_timer = None
        self._ax_inj = None
        self._inj_line = None

        # Click-to-place state
        self._click_mode = None  # None, "start", or "kidnap"
        self._start_point = None  # (x, y) or None
        self._kidnap_point = None  # (x, y) or None
        self._start_marker = None  # matplotlib artist
        self._kidnap_marker_preview = None  # matplotlib artist
        self._click_cid = None  # connection id for click event

        # Store widget axes for enable/disable
        self._widget_axes = [
            ax_particles, ax_steps, ax_kidnap, ax_speed,
            ax_map_radio, ax_algo_radio, ax_check,
        ]
        self._textboxes = [self.tb_particles, self.tb_steps, self.tb_kidnap,
                           self.tb_speed]

        # Initial map display
        self._draw_empty_map()

        # Status text
        self.status_text = self.fig.text(
            0.30, 0.97,
            "Ready — Set points on map or click Start",
            ha="center", va="top", fontsize=11,
            bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="gray", alpha=0.9),
        )

    # ------------------------------------------------------------------
    # Read parameters from text boxes
    # ------------------------------------------------------------------
    def _get_int(self, textbox, default: int, lo: int = 1, hi: int = 10000) -> int:
        try:
            val = int(textbox.text.strip())
            return max(lo, min(hi, val))
        except ValueError:
            return default

    @property
    def _particles(self) -> int:
        return self._get_int(self.tb_particles, 800, 50, 5000)

    @property
    def _steps(self) -> int:
        return self._get_int(self.tb_steps, 180, 10, 2000)

    @property
    def _kidnap_at(self) -> int:
        return self._get_int(self.tb_kidnap, 90, 1, 2000)

    @property
    def _speed_ms(self) -> int:
        return self._get_int(self.tb_speed, 80, 10, 500)

    # ------------------------------------------------------------------
    # Map drawing
    # ------------------------------------------------------------------
    def _draw_empty_map(self):
        self.ax_map.clear()
        map_ = self._get_map()
        extent = (0, map_.width, 0, map_.height)
        self.ax_map.imshow(map_.occupied, origin="lower", extent=extent,
                           cmap="gray_r", alpha=0.35)
        self.ax_map.set_aspect("equal")
        self.ax_map.set_title("Map Preview (click to place points)")
        self._start_marker = None
        self._kidnap_marker_preview = None
        self._redraw_markers()
        self.fig.canvas.draw_idle()

    def _get_map(self) -> GridMap:
        label = self.radio_map.value_selected
        return GridMap.corridor() if label == "corridor" else GridMap.symmetric()

    def _on_map_changed(self, label):
        """Redraw map when user switches map type, keep placed points if valid."""
        if self.running:
            return
        map_ = self._get_map()
        # Clear points that land on obstacles in the new map.
        if self._start_point is not None:
            if map_.is_occupied(*self._start_point):
                self._start_point = None
        if self._kidnap_point is not None:
            if map_.is_occupied(*self._kidnap_point):
                self._kidnap_point = None
        self._draw_empty_map()

    def _redraw_markers(self):
        """Draw start and kidnap markers on the current map axes."""
        # Remove old markers if they exist
        if self._start_marker is not None:
            self._start_marker.remove()
            self._start_marker = None
        if self._kidnap_marker_preview is not None:
            self._kidnap_marker_preview.remove()
            self._kidnap_marker_preview = None

        if self._start_point is not None:
            self._start_marker = self.ax_map.scatter(
                [self._start_point[0]], [self._start_point[1]],
                marker="o", color="green", s=150, zorder=10,
                edgecolors="darkgreen", linewidths=2, label="Start")
        if self._kidnap_point is not None:
            self._kidnap_marker_preview = self.ax_map.scatter(
                [self._kidnap_point[0]], [self._kidnap_point[1]],
                marker="X", color="red", s=150, zorder=10,
                edgecolors="darkred", linewidths=2, label="Kidnap dest.")

        # Update legend if we have markers
        handles, labels = self.ax_map.get_legend_handles_labels()
        if handles:
            self.ax_map.legend(loc="lower right", fontsize=7)

    # ------------------------------------------------------------------
    # Click-to-place
    # ------------------------------------------------------------------
    def _on_set_start(self, event):
        if self.running:
            return
        self._click_mode = "start"
        self.status_text.set_text("Click on the map to place START point")
        self.status_text.get_bbox_patch().set_facecolor("#B3E5FC")
        self._connect_click()
        self.fig.canvas.draw_idle()

    def _on_set_kidnap(self, event):
        if self.running:
            return
        self._click_mode = "kidnap"
        self.status_text.set_text("Click on the map to place KIDNAP destination")
        self.status_text.get_bbox_patch().set_facecolor("#FFCCBC")
        self._connect_click()
        self.fig.canvas.draw_idle()

    def _on_clear_points(self, event):
        if self.running:
            return
        self._start_point = None
        self._kidnap_point = None
        self._click_mode = None
        self._disconnect_click()
        self._draw_empty_map()
        self.status_text.set_text("Points cleared — Set points or click Start")
        self.status_text.get_bbox_patch().set_facecolor("white")
        self.fig.canvas.draw_idle()

    def _connect_click(self):
        if self._click_cid is not None:
            self.fig.canvas.mpl_disconnect(self._click_cid)
        self._click_cid = self.fig.canvas.mpl_connect(
            "button_press_event", self._on_map_click)

    def _disconnect_click(self):
        if self._click_cid is not None:
            self.fig.canvas.mpl_disconnect(self._click_cid)
            self._click_cid = None

    def _on_map_click(self, event):
        if event.inaxes != self.ax_map:
            return
        if self._click_mode is None:
            return

        x, y = event.xdata, event.ydata
        map_ = self._get_map()

        # Reject clicks on walls/obstacles
        if map_.is_occupied(x, y):
            self.status_text.set_text(
                f"({x:.1f}, {y:.1f}) is on an obstacle — click free space")
            self.fig.canvas.draw_idle()
            return

        if self._click_mode == "start":
            self._start_point = (x, y)
            self.status_text.set_text(
                f"Start set at ({x:.1f}, {y:.1f}) — click Start to run")
        elif self._click_mode == "kidnap":
            self._kidnap_point = (x, y)
            self.status_text.set_text(
                f"Kidnap destination set at ({x:.1f}, {y:.1f}) — click Start to run")

        self._click_mode = None
        self.status_text.get_bbox_patch().set_facecolor("white")
        self._disconnect_click()
        self._redraw_markers()
        self.fig.canvas.draw_idle()

    # ------------------------------------------------------------------
    # Start / simulation
    # ------------------------------------------------------------------
    def _on_start(self, event):
        if self.running:
            return
        self.running = True
        self._click_mode = None
        self._disconnect_click()
        self._set_widgets_enabled(False)
        self.status_text.set_text("Running simulation...")
        self.status_text.get_bbox_patch().set_facecolor("white")
        self.fig.canvas.draw_idle()

        # Read parameters
        num_particles = self._particles
        steps = self._steps
        kidnap = self._kidnap_at
        use_augmented = self.radio_algo.value_selected == "Augmented MCL"
        known_start = bool(self.check_known.get_status()[0])
        self.map_ = self._get_map()

        # Build pose objects from click points
        start_pose = None
        if self._start_point is not None:
            start_pose = Pose(self._start_point[0], self._start_point[1], 0.0)

        kidnap_pose = None
        if self._kidnap_point is not None:
            kidnap_pose = Pose(self._kidnap_point[0], self._kidnap_point[1], 0.0)

        def _run():
            _, trace = run_simulation(
                self.map_,
                num_particles=num_particles,
                steps=steps,
                kidnapping_step=kidnap if kidnap < steps else None,
                kidnapping_pose=kidnap_pose,
                start_pose=start_pose,
                known_initial_pose=known_start,
                save_particles=True,
                use_augmented_mcl=use_augmented,
            )
            self._sim_result = trace

        self._sim_result = None
        self._sim_thread = threading.Thread(target=_run, daemon=True)
        self._sim_thread.start()

        # Poll for completion
        self._poll_timer = self.fig.canvas.new_timer(interval=200)
        self._poll_timer.add_callback(self._check_sim_done)
        self._poll_timer.start()

    def _check_sim_done(self):
        if self._sim_result is None:
            return
        self._poll_timer.stop()
        self.trace = self._sim_result
        self._sim_result = None
        self.status_text.set_text("Simulation done — playing animation")
        self._start_animation()

    # ------------------------------------------------------------------
    # Animation
    # ------------------------------------------------------------------
    def _start_animation(self):
        trace = self.trace
        map_ = self.map_
        kidnap = self._kidnap_at
        steps = self._steps
        kidnap_step = kidnap if kidnap < steps else None
        show_inj = self.radio_algo.value_selected == "Augmented MCL"
        interval = self._speed_ms

        # --- Clear and set up map panel ---
        self.ax_map.clear()
        extent = (0, map_.width, 0, map_.height)
        self.ax_map.imshow(map_.occupied, origin="lower", extent=extent,
                           cmap="gray_r", alpha=0.35)
        self.ax_map.set_aspect("equal")
        title = "Augmented MCL" if show_inj else "Basic Particle Filter"
        self.ax_map.set_title(title)

        # Artists
        self._particles_sc = self.ax_map.scatter(
            [], [], s=3, alpha=0.4, c=[], cmap="plasma", vmin=0, vmax=1)
        self._true_line, = self.ax_map.plot([], [], color="black", lw=1.5,
                                             label="True path")
        self._est_line, = self.ax_map.plot([], [], color="tab:orange", lw=1.5,
                                            label="Estimated")
        self._true_dot, = self.ax_map.plot([], [], "ko", ms=7)
        self._est_dot, = self.ax_map.plot([], [], "o", color="tab:orange", ms=7)
        self._kidnap_marker = self.ax_map.scatter(
            [], [], marker="x", color="red", s=100, zorder=5, label="Kidnap")
        self._step_text = self.ax_map.text(
            0.02, 0.97, "", transform=self.ax_map.transAxes, fontsize=10,
            va="top", bbox=dict(boxstyle="round", fc="white", alpha=0.8))
        self.ax_map.legend(loc="lower right", fontsize=7)

        # --- Error panel ---
        self.ax_err.clear()
        self.ax_err.set_xlim(0, len(trace))
        max_err = max(r.position_error for r in trace) * 1.15
        self.ax_err.set_ylim(0, max(max_err, 1.5))
        self.ax_err.set_xlabel("Time step")
        self.ax_err.set_ylabel("Position error (m)", color="tab:blue")
        self.ax_err.set_title("Tracking Error")
        self.ax_err.axhline(1.0, color="gray", ls="--", lw=0.8)
        if kidnap_step is not None and kidnap_step < len(trace):
            self.ax_err.axvline(kidnap_step, color="red", ls="--", lw=0.8,
                                label="Kidnap")
        self._err_line, = self.ax_err.plot([], [], color="tab:blue", lw=1.5,
                                            label="Error")

        # Injection rate on secondary axis
        self._inj_line = None
        self._ax_inj = None
        if show_inj:
            self._ax_inj = self.ax_err.twinx()
            self._ax_inj.set_ylabel("Injection rate", color="tab:green")
            self._ax_inj.set_ylim(0, 1.05)
            self._ax_inj.tick_params(axis="y", labelcolor="tab:green")
            self._inj_line, = self._ax_inj.plot(
                [], [], color="tab:green", lw=1.2, alpha=0.8, label="Inj. rate")
            lines_e, labels_e = self.ax_err.get_legend_handles_labels()
            lines_i, labels_i = self._ax_inj.get_legend_handles_labels()
            self.ax_err.legend(lines_e + lines_i, labels_e + labels_i,
                               loc="upper right", fontsize=7)
        else:
            self.ax_err.legend(loc="upper right", fontsize=8)

        # Pre-compute arrays
        self._true_xs = [r.true_pose.x for r in trace]
        self._true_ys = [r.true_pose.y for r in trace]
        self._est_xs = [r.estimated_pose[0] for r in trace]
        self._est_ys = [r.estimated_pose[1] for r in trace]
        self._errors = [r.position_error for r in trace]
        self._inj_rates = [r.injection_rate for r in trace]
        self._kidnap_step = kidnap_step

        def _update(frame):
            step = trace[frame]
            if step.particle_poses is not None:
                self._particles_sc.set_offsets(step.particle_poses[:, :2])
                w = step.particle_weights
                self._particles_sc.set_array(w / (w.max() + 1e-300))
            else:
                self._particles_sc.set_offsets(np.empty((0, 2)))

            self._true_line.set_data(self._true_xs[:frame + 1],
                                     self._true_ys[:frame + 1])
            self._est_line.set_data(self._est_xs[:frame + 1],
                                    self._est_ys[:frame + 1])
            self._true_dot.set_data([self._true_xs[frame]],
                                    [self._true_ys[frame]])
            self._est_dot.set_data([self._est_xs[frame]],
                                   [self._est_ys[frame]])

            if (self._kidnap_step is not None and frame >= self._kidnap_step
                    and self._kidnap_step < len(trace)):
                kx = self._true_xs[self._kidnap_step]
                ky = self._true_ys[self._kidnap_step]
                self._kidnap_marker.set_offsets([[kx, ky]])
            else:
                self._kidnap_marker.set_offsets(np.empty((0, 2)))

            label = f"Step {frame}/{len(trace)}"
            if self._kidnap_step is not None and frame == self._kidnap_step:
                label += "  — KIDNAPPED!"
            err = self._errors[frame]
            label += f"\nError: {err:.2f} m"
            self._step_text.set_text(label)

            self._err_line.set_data(range(frame + 1), self._errors[:frame + 1])

            if self._inj_line is not None:
                self._inj_line.set_data(range(frame + 1),
                                        self._inj_rates[:frame + 1])

            artists = [self._particles_sc, self._true_line, self._est_line,
                        self._true_dot, self._est_dot, self._kidnap_marker,
                        self._step_text, self._err_line]
            if self._inj_line is not None:
                artists.append(self._inj_line)
            return tuple(artists)

        def _on_anim_done(*args):
            self.status_text.set_text(
                f"Done — final error: {self._errors[-1]:.3f} m  |  "
                "Click Reset to run again"
            )
            self.running = False
            self.fig.canvas.draw_idle()

        self.anim = FuncAnimation(
            self.fig, _update, frames=len(trace),
            interval=interval, blit=False, repeat=False,
        )
        self.anim.event_source.add_callback(_on_anim_done)
        self.paused = False
        self.fig.canvas.draw_idle()

    # ------------------------------------------------------------------
    # Pause / Resume
    # ------------------------------------------------------------------
    def _on_pause(self, event):
        if self.anim is None:
            return
        if self.paused:
            self.anim.resume()
            self.btn_pause.label.set_text("Pause")
            self.status_text.set_text("Playing...")
            self.paused = False
        else:
            self.anim.pause()
            self.btn_pause.label.set_text("Resume")
            self.status_text.set_text("Paused")
            self.paused = True
        self.fig.canvas.draw_idle()

    # ------------------------------------------------------------------
    # Reset
    # ------------------------------------------------------------------
    def _on_reset(self, event):
        if self.anim is not None:
            if self.anim.event_source is not None:
                self.anim.event_source.stop()
            self.anim = None
        if self._ax_inj is not None:
            self._ax_inj.remove()
            self._ax_inj = None
        self.ax_err.clear()
        self.ax_err.set_title("Tracking Error")
        self.ax_err.set_xlabel("Time step")
        self.ax_err.set_ylabel("Position error (m)")
        self.trace = None
        self.running = False
        self.paused = False
        self._click_mode = None
        self._disconnect_click()
        self.btn_pause.label.set_text("Pause")
        self._set_widgets_enabled(True)
        self._draw_empty_map()
        self.status_text.set_text("Ready — Set points on map or click Start")
        self.status_text.get_bbox_patch().set_facecolor("white")
        self.fig.canvas.draw_idle()

    # ------------------------------------------------------------------
    # Enable / disable widgets
    # ------------------------------------------------------------------
    def _set_widgets_enabled(self, enabled: bool):
        alpha = 1.0 if enabled else 0.4
        for ax in self._widget_axes:
            ax.set_alpha(alpha)
        for tb in self._textboxes:
            tb.set_active(enabled)

    def show(self):
        plt.show()


def main():
    gui = ParticleFilterGUI()
    gui.show()


if __name__ == "__main__":
    main()
