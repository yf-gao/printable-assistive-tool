"""The interface as NiceGUI's ``user`` fixture starts it for every page test (``main_file`` in pyproject.toml).

In a simulated run ``ui.run`` only sets the app up: no server starts and no browser opens.
"""

from easybite.gui.app import run

run(show=False)
