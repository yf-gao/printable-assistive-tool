# Pen-grasp probe

These scripts reproduce the measurements in `docs/validation.md`, section "Why the pen grasp has no movement": why acceptance check 1 finds no movement for the pen grasp `ORDINARY_GRIP`. They run the solver's first stage (stage A, the key instants only) from many starts, with rules left out or numbers changed one at a time, and they measure the rigid hand-and-spoon geometry without the arm. They change nothing in easybite, but they call private functions of `src/easybite/solver.py` and `src/easybite/problems.py`, and `probe_common.StageAX` is a copy of `problems.StageA` that can leave rules out. That is accepted for a diagnostic outside `src/`; if the solver changes, these scripts may have to follow it. Outputs go to `results/validation/pen-grip-probe/` (git-ignored); `--quick` runs a few starts only, writes under `quick/` and takes seconds. Stage B and C refinements are not part of these scripts.

Run from the repository root (at most 8 worker processes; `--workers` lowers it):

    OMP_NUM_THREADS=1 MUJOCO_GL=egl uv run python tools/pen_grip_probe/many_starts.py       # many_starts.{txt,json}
    OMP_NUM_THREADS=1 MUJOCO_GL=egl uv run python tools/pen_grip_probe/stroke_rules.py      # stroke_rules.{txt,json}
    OMP_NUM_THREADS=1 MUJOCO_GL=egl uv run python tools/pen_grip_probe/single_changes.py    # single_changes.{txt,json}
    OMP_NUM_THREADS=1 MUJOCO_GL=egl uv run python tools/pen_grip_probe/free_hand_bound.py   # free_hand_bound.{txt,json}
    OMP_NUM_THREADS=1 MUJOCO_GL=egl uv run python tools/pen_grip_probe/level_geometry.py    # level_geometry.txt

    OMP_NUM_THREADS=1 MUJOCO_GL=egl uv run python tools/pen_grip_probe/free_hand_bound.py --pose pen --tilt 10 --starts 200
    OMP_NUM_THREADS=1 MUJOCO_GL=egl uv run python tools/pen_grip_probe/many_starts.py --quick

On a 24-core machine with 8 workers: about 3 minutes for `many_starts.py`, 1 minute for `stroke_rules.py`, 12 minutes for `single_changes.py`, and seconds for the other two. `tests/test_pen_grip_probe.py` checks the free-hand bound with fewer starts.
