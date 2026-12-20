import matplotlib
matplotlib.use("Agg")  # Non-interactive backend for testing.

from simulations.gui import ParticleFilterGUI


def test_gui_instantiates():
    """GUI window can be created without errors on a headless backend."""
    gui = ParticleFilterGUI()
    assert gui.fig is not None
    assert gui.anim is None
    assert gui.running is False


def test_gui_default_widget_values():
    gui = ParticleFilterGUI()
    assert gui._particles == 800
    assert gui._steps == 300
    assert gui._kidnap_at == 90
    assert gui._speed_ms == 80
    assert gui.radio_map.value_selected == "symmetric"
    assert gui.radio_algo.value_selected == "Basic PF"


def test_gui_reset_clears_state():
    gui = ParticleFilterGUI()
    gui.running = True
    gui.paused = True
    gui._on_reset(None)
    assert gui.running is False
    assert gui.paused is False
    assert gui.trace is None
    assert gui.anim is None


def test_gui_click_mode_start():
    gui = ParticleFilterGUI()
    gui._on_set_start(None)
    assert gui._click_mode == "start"
    assert gui._click_cid is not None


def test_gui_click_mode_kidnap():
    gui = ParticleFilterGUI()
    gui._on_set_kidnap(None)
    assert gui._click_mode == "kidnap"
    assert gui._click_cid is not None


def test_gui_clear_points():
    gui = ParticleFilterGUI()
    gui._start_point = (1.0, 1.0)
    gui._kidnap_point = (5.0, 5.0)
    gui._on_clear_points(None)
    assert gui._start_point is None
    assert gui._kidnap_point is None
    assert gui._click_mode is None


def test_gui_textbox_parsing():
    gui = ParticleFilterGUI()
    # Type a custom value
    gui.tb_particles.set_val("1200")
    assert gui._particles == 1200
    # Invalid input falls back to default
    gui.tb_particles.set_val("abc")
    assert gui._particles == 800
