"""The page: the setup column on the left, the 3D view top right, the results area below it, the notice at the foot.

``run`` starts the interface; it is called only by the command line's
``gui`` command. Nothing starts at import: the search's worker processes
are started with ``spawn`` and import modules again, so ``ui.run`` is
called nowhere else and no page is registered until ``run`` is called (the
page is ``ui.run``'s root function).

Any change in the setup column rebuilds the model through ``to_config``
and ``build`` and redraws the body at the neutral posture with the utensil
at the typed pose, the dishes and the tested dish positions. A mistake is
shown beside the field that caused it, and nothing is redrawn. A dish
dropped after dragging is pulled back onto the table (``clamp_dish``), and
the two position fields follow it.
"""

from __future__ import annotations

import ipaddress
import sys

from nicegui import app as nicegui_app
from nicegui import ui

from easybite.evaluate import RunConfig, build, run_defaults
from easybite.gui.panels import SetupPanel
from easybite.gui.scene3d import MESH_URL, SceneView, mesh_folder
from easybite.gui.state import FieldError, GuiState, clamp_dish, to_config
from easybite.model import SimModel
from easybite.scene import dish_points
from easybite.utensil import KINDS
from easybite.values import NOTICE, ConfigError, load_defaults

TITLE = "easybite"
OPEN_ADDRESS_WARNING = ("easybite: warning: the interface has no login; anyone who can reach {host}:{port} "
                        "can use it and upload files to this computer")


def is_loopback(host: str) -> bool:
    """Whether ``host`` is reachable from this computer only."""
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def run(host: str = "127.0.0.1", port: int = 8080, show: bool = True) -> None:
    """Start the interface at ``host:port``; with ``show``, open it in the browser. Returns when the server stops.

    For an address other than a loopback one, a one-line warning goes to
    standard error first.
    """
    if not is_loopback(host):
        print(OPEN_ADDRESS_WARNING.format(host=host, port=port), file=sys.stderr)
    nicegui_app.add_static_files(MESH_URL, mesh_folder())
    ui.run(_page, host=host, port=port, show=show, reload=False, title=TITLE, show_welcome_message=show)


def _page() -> None:
    _Page(GuiState())


class _Page:
    """One open page: its state, setup column, 3D view and results area."""

    def __init__(self, state: GuiState) -> None:
        self.state = state
        self.cfg: RunConfig | None = None
        self.sim: SimModel | None = None
        with ui.row().classes("w-full no-wrap items-start gap-4"):
            with ui.card().classes("w-96 shrink-0"):
                self.panel = SetupPanel(state, on_change=self.refresh)
            with ui.column().classes("grow min-w-0 gap-4"):
                with ui.card().classes("w-full p-1"):
                    self.view = SceneView(on_dish_moved=self.dish_moved)
                with ui.card().classes("w-full"):
                    ui.label("RESULTS").classes("text-xs font-bold tracking-wider text-grey-8")
                    self.results = ui.column().classes("w-full")
                    with self.results:
                        ui.label("Score this pose or search for the best poses; the results appear here.") \
                            .classes("text-grey-7")
        ui.separator().classes("mt-4")
        ui.label(NOTICE).classes("text-sm text-grey-8")
        self.refresh()

    def refresh(self) -> None:
        """Rebuild the model from the setup and redraw it; on a mistake, show it and leave the drawing as it was."""
        try:
            cfg = to_config(self.state)
            try:
                sim = build(cfg)
            except FieldError:
                raise
            except ConfigError as e:          # left for building: the utensil's own file, the hand posture
                raise FieldError(str(e), "conditions" if cfg.utensil in KINDS else "utensil") from None
        except ConfigError as e:
            self.panel.show_error(e)
            return
        self.panel.clear_errors()
        sim.set_pose(self.state.pose)
        self.cfg, self.sim = cfg, sim
        self.view.rebuild(sim, cfg.person.arm)
        self.view.show(sim.frame(sim.neutral_q()))
        position = (cfg.scene.from_edge_cm / 100.0, cfg.scene.sideways_cm / 100.0)
        self.view.show_dish({kind: position for kind in cfg.scene.dishes})
        self.view.show_points(dish_points(cfg.scene, run_defaults(cfg)))

    def dish_moved(self, from_edge_m: float, sideways_m: float) -> None:
        """A dish was dropped at ``(from_edge_m, sideways_m)``: keep it on the table, show the numbers, redraw."""
        defaults = run_defaults(self.cfg) if self.cfg is not None else load_defaults()
        position = clamp_dish(self.state, round(from_edge_m * 100.0, 1), round(sideways_m * 100.0, 1), defaults)
        self.panel.set_dish_position(*position)
        self.refresh()
