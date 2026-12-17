"""One numerical thread, so the same setup gives the same numbers whatever the number of cores.

Only that independence was shown: on one 24-core machine the same result
file came out with the thread-count variables set to 8 and with them
unset. Whether other processors, systems or library builds give the same
last digits has not been tested.

The linear algebra under the solver (the OpenBLAS that CasADi bundles for
IPOPT and MUMPS) adds up numbers in an order that depends on how many
threads it uses, so a bite solved with 24 threads ends slightly differently
from one solved with 1 (a fork bite's shoulder lift: 74.10° against
73.43°). OpenBLAS takes its thread count from ``OPENBLAS_NUM_THREADS``,
else ``GOTO_NUM_THREADS``, else ``OMP_NUM_THREADS``, else the number of
cores, when the library is loaded. NumPy and SciPy bundle OpenBLAS copies
that read the same variables. Each was checked by experiment: with
``OMP_NUM_THREADS=1``, setting either of the other two to 8 changed the
result.

This module imports nothing numerical, so it can run before NumPy, SciPy,
CasADi and MuJoCo are loaded.
"""

from __future__ import annotations

import os
from collections.abc import MutableMapping

# Every variable that sets a thread count for the libraries easybite loads, in OpenBLAS's order of precedence.
THREAD_VARIABLES: tuple[str, ...] = ("OPENBLAS_NUM_THREADS", "GOTO_NUM_THREADS", "OMP_NUM_THREADS")


def one_numerical_thread(environ: MutableMapping[str, str] | None = None) -> None:
    """Set every ``THREAD_VARIABLES`` entry of ``environ`` (default ``os.environ``) to ``"1"``.

    A value the user set is overridden: results must not depend on it. It
    only takes effect for a library loaded after the call, and for the
    processes started after it. ``easybite.cli`` calls it before its own
    imports, so every ``easybite`` command (and the search's worker
    processes, which inherit the environment) solves with one thread. When
    easybite is imported as a library instead, this is not guaranteed: a
    program that loaded NumPy, SciPy or CasADi before calling this may run
    them with more threads.
    """
    environ = os.environ if environ is None else environ
    for name in THREAD_VARIABLES:
        environ[name] = "1"
