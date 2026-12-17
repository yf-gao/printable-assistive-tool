import json
import os
import subprocess
import sys

from easybite.threads import THREAD_VARIABLES, one_numerical_thread

# Run in a fresh interpreter whose environment asks for 8 threads: what the variables and NumPy's
# OpenBLAS say after `import easybite.cli`, and the variables after `main(["presets"])`.
_PROBE = r"""
import ctypes, io, json, os, contextlib
import easybite.cli
from easybite.threads import THREAD_VARIABLES
after_import = {name: os.environ.get(name) for name in THREAD_VARIABLES}
numpy_threads = None
for line in open("/proc/self/maps") if os.path.exists("/proc/self/maps") else ():
    path = line.split()[-1]
    if "libscipy_openblas64_" in path and path.endswith(".so"):
        numpy_threads = ctypes.CDLL(path).scipy_openblas_get_num_threads64_()
        break
os.environ["OMP_NUM_THREADS"] = "8"                 # a caller changing it after the import
with contextlib.redirect_stdout(io.StringIO()):
    code = easybite.cli.main(["presets"])
after_main = {name: os.environ.get(name) for name in THREAD_VARIABLES}
print(json.dumps({"after_import": after_import, "numpy_threads": numpy_threads, "after_main": after_main,
                  "code": code}))
"""


def test_one_numerical_thread_overrides_every_variable():
    environ = {"OMP_NUM_THREADS": "8", "OPENBLAS_NUM_THREADS": "4", "PATH": "/bin"}
    one_numerical_thread(environ)
    assert environ == {**{name: "1" for name in THREAD_VARIABLES}, "PATH": "/bin"}


def test_the_command_pins_one_thread_before_numpy_is_loaded():
    env = {**os.environ, **{name: "8" for name in THREAD_VARIABLES}}
    out = subprocess.run([sys.executable, "-c", _PROBE], env=env, capture_output=True, text=True, check=True)
    got = json.loads(out.stdout)
    ones = {name: "1" for name in THREAD_VARIABLES}
    assert got["after_import"] == ones and got["after_main"] == ones and got["code"] == 0
    if got["numpy_threads"] is not None:                # found only where /proc and NumPy's OpenBLAS are as here
        assert got["numpy_threads"] == 1


def test_the_tests_run_with_one_numerical_thread():
    # Deferred [288]: tests/conftest.py pins the variables before it loads NumPy, so every test runs as a
    # command does, whichever test file is run alone.
    import ctypes
    assert all(os.environ[name] == "1" for name in THREAD_VARIABLES)
    maps = "/proc/self/maps"
    for line in open(maps) if os.path.exists(maps) else ():
        path = line.split()[-1]
        if "libscipy_openblas64_" in path and path.endswith(".so"):
            assert ctypes.CDLL(path).scipy_openblas_get_num_threads64_() == 1
            break
