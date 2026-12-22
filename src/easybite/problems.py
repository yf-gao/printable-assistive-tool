"""The two CasADi problems the solver solves for one scoop variant.

**Stage A** works at the key instants of the timeline. Its unknowns are
the free joints at each key instant, the scoop choice (heading, offset_x,
offset_y) and one slack ``s_i ≥ 0`` per rule value. It minimises
``Σ s_i + w (Σ_k Σ_j posture_j(q_k) + Σ_k Σ_j ((q_{k+1,j} − q_{k,j}) / (hi_j − lo_j))²)``, with
``w`` the ``[solver] stage_a_regularisation`` (10⁻³),
subject to ``value_i ≤ s_i``, so it is always solvable, and the slacks
say which rule could not be met where.

**Stage B** works on the whole curve. Its unknowns are the control points
of the free joints and the scoop choice. Postures and velocities at the
instants of a grid of step ``dt`` (every segment boundary included) are
the control points times the rows of ``basis`` and ``basis_derivative``.
It minimises ``cost_expression(...)["total"]`` subject to every rule at
every grid instant and the choice rules, all at or below 0.

Stage B also has a fixed number of collision **slots**, which the
verification fills where the curve fails between grid instants. A slot is
the collision rules at one more instant, given as parameters: the
instant's basis row and, per pair of ``SLOT_PAIRS``, an extra margin. It
asks ``clearance ≥ collision margin + extra``. A pair that does not apply
at the slot's instant gets ``SLOT_OFF_M``; an unused slot repeats instant 0
with extras 0. The slot's posture is an auxiliary unknown tied to the
control points by ``z = controlᵀ · basis row``, so that each slot's rows
depend on 11 unknowns rather than on every control point (a dense basis
row parameter would otherwise couple every column of the Jacobian).

Both are built from ``bite.rule_expressions`` and ``cost.cost_expression``
with ``casadi.MX`` symbols, so the model's large functions (clearances,
kinematics, torques) are called rather than copied into each instant. The
pose, the dish and the collision margin are the problems' parameter
``p`` (``symbolic.Params.vector``), followed in stage B by the slot
parameters: a new pose or dish changes only the numbers passed in. Locked
joints are fixed at their lock and are not unknowns. A fork has no scoop:
its choice is held at 0 by its bounds.

IPOPT runs with a limited-memory Hessian and stops at the acceptable level
set in ``[solver]``. Stage B also starts from its initial point as a warm
start (``IpoptSettings.options(warm=True)``): a small initial barrier
parameter and bound pushes of ``WARM_PUSH``, so a good curve is not pushed
away from its active bounds.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import casadi as cs
import numpy as np

from easybite.bite import (COLLISION_SCALE_M, PAIRS, ScoopChoice, Timeline, choice_expressions, external_force,
                           rule_expressions)
from easybite.cost import cost_expression, posture_expression
from easybite.curve import basis, basis_derivative, n_control
from easybite.model import SimModel
from easybite.symbolic import Params, SymModel

WARM_PUSH = 1e-8                  # IPOPT's bound and warm-start pushes in stage B
SLOT_PAIRS: tuple[tuple[str, str], ...] = (*PAIRS, ("utensil", "head"))
SLOT_OFF_M = -1.0                 # the extra margin that switches a slot's pair off


@dataclass(frozen=True)
class IpoptSettings:
    max_iter: int
    tol: float
    acceptable_tol: float
    acceptable_constr_viol_tol: float
    acceptable_compl_inf_tol: float
    acceptable_obj_change_tol: float
    acceptable_iter: int
    mu_init: float

    def options(self, warm: bool) -> dict:
        out = {"print_time": 0, "ipopt.print_level": 0, "ipopt.sb": "yes", "ipopt.linear_solver": "mumps",
               "ipopt.hessian_approximation": "limited-memory",
               "ipopt.max_iter": self.max_iter, "ipopt.tol": self.tol,
               "ipopt.acceptable_tol": self.acceptable_tol,
               "ipopt.acceptable_constr_viol_tol": self.acceptable_constr_viol_tol,
               "ipopt.acceptable_compl_inf_tol": self.acceptable_compl_inf_tol,
               "ipopt.acceptable_obj_change_tol": self.acceptable_obj_change_tol,
               "ipopt.acceptable_iter": self.acceptable_iter}
        if warm:
            out.update({"ipopt.mu_init": self.mu_init, "ipopt.mu_strategy": "monotone",
                        "ipopt.warm_start_init_point": "yes", "ipopt.warm_start_bound_push": WARM_PUSH,
                        "ipopt.warm_start_mult_bound_push": WARM_PUSH, "ipopt.warm_start_slack_bound_push": WARM_PUSH,
                        "ipopt.bound_push": WARM_PUSH, "ipopt.bound_frac": WARM_PUSH})
        return out


@dataclass(frozen=True)
class Solved:
    """What one IPOPT run returned."""

    x: np.ndarray
    objective: float
    status: str
    iterations: int

    @property
    def converged(self) -> bool:
        return self.status in ("Solve_Succeeded", "Solved_To_Acceptable_Level")


@dataclass(frozen=True)
class Slot:
    """Extra collision rules at instant ``t``: per pair of ``SLOT_PAIRS``, an extra margin in metres."""

    t: float
    extras: tuple[float, ...]


def segment_grid(tl: Timeline, dt: float) -> np.ndarray:
    """Instants from 0 to ``tl.T``: every segment boundary, and steps of at most ``dt`` inside each segment."""
    pieces = [np.linspace(seg.t0, seg.t1, max(1, math.ceil((seg.t1 - seg.t0) / dt - 1e-9)) + 1)[:-1]
              for seg in tl.segments]
    return np.concatenate([*pieces, [tl.T]])


def _run(solver: cs.Function, x0: np.ndarray, lbx: np.ndarray, ubx: np.ndarray, lbg: np.ndarray,
         p: np.ndarray) -> Solved:
    out = solver(x0=x0, lbx=lbx, ubx=ubx, lbg=lbg, ubg=np.zeros(len(lbg)), p=p)
    stats = solver.stats()
    return Solved(np.asarray(out["x"]).ravel(), float(out["f"]), str(stats["return_status"]),
                  int(stats["iter_count"]))


class _Joints:
    """Which joints are unknowns, and how a vector of free angles becomes a full posture."""

    def __init__(self, sim: SimModel) -> None:
        self.free = np.flatnonzero(sim.free)
        self.lo, self.hi = sim.lo[self.free], sim.hi[self.free]
        self.locked = np.where(sim.free, 0.0, sim.lo)
        self._pick = cs.DM(cs.Sparsity.triplet(len(sim.free), len(self.free), list(map(int, self.free)),
                                               list(range(len(self.free)))), 1.0)
        self.span = cs.DM(self.hi - self.lo)

    def full(self, x_free: cs.MX) -> cs.MX:
        return cs.mtimes(self._pick, x_free) + cs.DM(self.locked)

    def full_rate(self, xdot_free: cs.MX) -> cs.MX:
        return cs.mtimes(self._pick, xdot_free)


def _choice_bounds(tl: Timeline, inner_radius: float) -> tuple[np.ndarray, np.ndarray]:
    """Heading free, offsets within the dish's inner radius; a fork's choice held at 0."""
    if tl.kind == "fork":
        return np.zeros(3), np.zeros(3)
    return np.array([-np.inf, -inner_radius, -inner_radius]), np.array([np.inf, inner_radius, inner_radius])


def _choice_unknowns(choice: ScoopChoice, tl: Timeline, inner_radius: float) -> np.ndarray:
    return np.clip(choice.vector(), *_choice_bounds(tl, inner_radius))


def _choice_rules(sym: SymModel, tl: Timeline, choice: cs.MX, p: cs.MX, defaults: dict) -> list:
    return choice_expressions(sym, choice, p, defaults) if tl.kind == "spoon" else []


class StageA:
    """The key-instant problem of one variant, built once."""

    def __init__(self, sim: SimModel, sym: SymModel, tl: Timeline, defaults: dict, regularisation: float,
                 ipopt: IpoptSettings) -> None:
        self.tl = tl
        self.instants = tuple(tl.key_instants())
        self.joints = j = _Joints(sim)
        nf, K = len(j.free), len(self.instants)
        X = cs.MX.sym("q", nf, K)
        choice, p = cs.MX.sym("choice", 3), cs.MX.sym("p", Params.N)
        qs = [j.full(X[:, k]) for k in range(K)]
        values = [rule[3] for k, t in enumerate(self.instants)
                  for rule in rule_expressions(sym, tl, t, qs[k], choice, p, defaults)]
        values += [rule[3] for rule in _choice_rules(sym, tl, choice, p, defaults)]
        V = cs.vertcat(*values)
        S = cs.MX.sym("s", V.numel())
        posture = sum(cs.sum1(posture_expression(sim, q, defaults)) for q in qs)
        steps = sum(cs.sumsqr((X[:, k + 1] - X[:, k]) / j.span) for k in range(K - 1))
        objective = cs.sum1(S) + regularisation * (posture + steps)
        self.n_q = nf * K
        self.n_slack = int(V.numel())
        x = cs.vertcat(cs.vec(X), choice, S)
        self.solver = cs.nlpsol(f"stage_a_{tl.kind}_{tl.style}", "ipopt",
                                {"x": x, "p": p, "f": objective, "g": V - S}, ipopt.options(warm=False))
        self.values = cs.Function("stage_a_values", [cs.vec(X), choice, p], [V])

    def solve(self, Q_key: np.ndarray, choice: ScoopChoice, params: Params) -> tuple[Solved, np.ndarray, ScoopChoice]:
        """Solve from postures ``Q_key`` (one full posture per key instant) and ``choice``.

        Returns IPOPT's answer, the full postures at the key instants and the scoop choice it found.
        """
        j = self.joints
        xq = np.clip(np.asarray(Q_key, dtype=float)[:, j.free], j.lo, j.hi).ravel()
        c0 = _choice_unknowns(choice, self.tl, params.inner_radius)
        clo, chi = _choice_bounds(self.tl, params.inner_radius)
        p = params.vector()
        slack = np.maximum(self.values(xq, c0, p).full().ravel(), 0.0)
        K = len(self.instants)
        lbx = np.concatenate([np.tile(j.lo, K), clo, np.zeros(self.n_slack)])
        ubx = np.concatenate([np.tile(j.hi, K), chi, np.full(self.n_slack, np.inf)])
        out = _run(self.solver, np.concatenate([xq, c0, slack]), lbx, ubx, np.full(self.n_slack, -np.inf), p)
        Q = np.tile(j.locked, (K, 1))
        Q[:, j.free] = np.clip(out.x[:self.n_q].reshape(K, len(j.free)), j.lo, j.hi)
        return out, Q, ScoopChoice(*(float(x) for x in out.x[self.n_q:self.n_q + 3]))


class StageB:
    """The whole-curve problem of one variant at one grid step, built once."""

    def __init__(self, sim: SimModel, sym: SymModel, tl: Timeline, dt: float, control_spacing: float, n_slots: int,
                 defaults: dict, ipopt: IpoptSettings) -> None:
        self.tl, self.dt, self.n_slots = tl, dt, n_slots
        self.times = segment_grid(tl, dt)
        self.n = n = n_control(tl.T, control_spacing)
        self.joints = j = _Joints(sim)
        nf = len(j.free)
        C = cs.MX.sym("control", n, nf)
        choice, p = cs.MX.sym("choice", 3), cs.MX.sym("p", Params.N)
        B, dB = basis(tl.T, n, self.times), basis_derivative(tl.T, n, self.times)
        heading = cs.vertcat(cs.horzcat(cs.cos(choice[0]), -cs.sin(choice[0]), 0),
                             cs.horzcat(cs.sin(choice[0]), cs.cos(choice[0]), 0), cs.DM([[0, 0, 1]]))
        values, Qs, Qdots, torques, points = [], [], [], [], []
        for i, t in enumerate(self.times):
            t = float(t)
            used = np.flatnonzero((B[i] != 0) | (dB[i] != 0))
            rows = C[int(used[0]):int(used[-1]) + 1, :].T          # nf x (control points that matter here)
            q = j.full(cs.mtimes(rows, cs.DM(B[i, used[0]:used[-1] + 1])))
            Qs.append(q)
            Qdots.append(j.full_rate(cs.mtimes(rows, cs.DM(dB[i, used[0]:used[-1] + 1]))))
            values += [r[3] for r in rule_expressions(sym, tl, t, q, choice, p, defaults)]
            # The force turns with the stroke's heading; external_force gives it at heading 0.
            force = external_force(sim, tl, ScoopChoice(), t, defaults)
            force = cs.mtimes(heading, cs.DM(force)) if np.any(force) else cs.DM.zeros(3)
            torques.append(sym.holding_torque(q, p, force, tl.segment_at(t).food_on))
            points.append(sym.working_point(q, p)[0])
        values += [r[3] for r in _choice_rules(sym, tl, choice, p, defaults)]

        width = n + len(SLOT_PAIRS)
        slot_p = cs.MX.sym("slots", n_slots * width)
        Z = cs.MX.sym("slot_q", nf, n_slots)
        margin = sym.unpack(p)["collision_margin_m"]
        ties = []
        for k in range(n_slots):
            row, extra = slot_p[k * width:k * width + n], slot_p[k * width + n:(k + 1) * width]
            ties.append(Z[:, k] - cs.mtimes(C.T, row))
            q = j.full(Z[:, k])
            values += [(margin + extra[m] - sym.clearance(q, p, pair)) / COLLISION_SCALE_M
                       for m, pair in enumerate(SLOT_PAIRS)]
        G = cs.vertcat(*values)
        self.lbg = np.concatenate([np.full(G.numel(), -np.inf), np.zeros(nf * n_slots)])
        objective = cost_expression(sim, self.times, Qs, Qdots, torques, defaults, points)["total"]
        self._n_c = n * nf
        self.solver = cs.nlpsol(f"stage_b_{tl.kind}_{tl.style}_{round(dt * 1e6)}us", "ipopt",
                                {"x": cs.vertcat(cs.vec(C), choice, cs.vec(Z)), "p": cs.vertcat(p, slot_p),
                                 "f": objective, "g": cs.vertcat(G, *ties)},
                                ipopt.options(warm=True))

    def _slot_vector(self, slots: Sequence[Slot]) -> tuple[np.ndarray, np.ndarray]:
        """The slot parameters, and each slot's basis row (n_slots x n)."""
        if len(slots) > self.n_slots:
            raise ValueError(f"stage B has {self.n_slots} collision slots, {len(slots)} were given")
        unused = Slot(0.0, (SLOT_OFF_M,) * len(SLOT_PAIRS))
        filled = [*slots, *[unused] * (self.n_slots - len(slots))]
        rows = basis(self.tl.T, self.n, np.array([s.t for s in filled])) if filled else np.zeros((0, self.n))
        vector = np.concatenate([np.concatenate([row, s.extras]) for row, s in zip(rows, filled)]) if filled \
            else np.zeros(0)
        return vector, rows

    def solve(self, control: np.ndarray, choice: ScoopChoice, params: Params,
              slots: Sequence[Slot] = ()) -> tuple[Solved, np.ndarray, ScoopChoice]:
        """Solve from full control points ``control`` (n x 11) and ``choice``, with collision ``slots``.

        Returns IPOPT's answer, the full control points and the scoop choice it found.
        """
        j, n = self.joints, self.n
        nf = len(j.free)
        clo, chi = _choice_bounds(self.tl, params.inner_radius)
        start = np.clip(np.asarray(control, dtype=float)[:, j.free], j.lo, j.hi)
        slot_vector, rows = self._slot_vector(slots)
        Z0 = (rows @ start).T                                   # nf x n_slots, column-major in vec
        x0 = np.concatenate([start.ravel(order="F"), _choice_unknowns(choice, self.tl, params.inner_radius),
                             Z0.ravel(order="F")])
        lbx = np.concatenate([np.repeat(j.lo, n), clo, np.tile(j.lo, self.n_slots)])
        ubx = np.concatenate([np.repeat(j.hi, n), chi, np.tile(j.hi, self.n_slots)])
        out = _run(self.solver, x0, lbx, ubx, self.lbg, np.concatenate([params.vector(), slot_vector]))
        control = np.tile(j.locked, (n, 1))
        control[:, j.free] = np.clip(out.x[:self._n_c].reshape(n, nf, order="F"), j.lo, j.hi)
        return out, control, ScoopChoice(*(float(x) for x in out.x[self._n_c:self._n_c + 3]))
